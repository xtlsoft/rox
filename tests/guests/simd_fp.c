// Advanced SIMD floating-point differential fixture.
//
// Runs every encoding of the T0 AdvSIMD FP slice on hand-picked operands (NaN payloads,
// signed zeros, infinities, subnormals and saturation boundaries) and prints the destination
// vector plus FPSR. qemu-aarch64 is the reference: the e2e sweep compares both runs byte for
// byte. Built freestanding by `cargo xtask guest-tests`.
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

static u32 exec(u32 word, struct vec *v0, struct vec *v1, struct vec *v2, u64 *g0, u64 *g1, u32 fpcr) {
    u32 fpsr = 0;
    switch (word) {
    case 0x0e22d420u: /* fadd v0.2s,v1.2s,v2.2s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x0e22d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e22d420u: /* fadd v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e22d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e62d420u: /* fadd v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e62d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea2d420u: /* fsub v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea2d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ee2d420u: /* fsub v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ee2d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e22dc20u: /* fmul v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e22dc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e62dc20u: /* fmul v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e62dc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e22fc20u: /* fdiv v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e22fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e62fc20u: /* fdiv v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e62fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e22f420u: /* fmax v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e22f420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea2f420u: /* fmin v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea2f420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e62f420u: /* fmax v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e62f420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e22c420u: /* fmaxnm v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e22c420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea2c420u: /* fminnm v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea2c420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e62c420u: /* fmaxnm v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e62c420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e22cc20u: /* fmla v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e22cc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea2cc20u: /* fmls v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea2cc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e62cc20u: /* fmla v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e62cc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e22d420u: /* faddp v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e22d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e62d420u: /* faddp v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e62d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea2d420u: /* fabd v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea2d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ee2d420u: /* fabd v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ee2d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e22fc20u: /* frecps v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e22fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea2fc20u: /* frsqrts v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea2fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e22dc20u: /* fmulx v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e22dc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e62dc20u: /* fmulx v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e62dc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e22e420u: /* fcmeq v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e22e420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e22e420u: /* fcmge v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e22e420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea2e420u: /* fcmgt v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea2e420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e22ec20u: /* facge v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e22ec20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea2ec20u: /* facgt v0.4s,v1.4s,v2.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea2ec20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e62e420u: /* fcmeq v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e62e420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e62e420u: /* fcmge v0.2d,v1.2d,v2.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e62e420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7ea2d420u: /* fabd s0,s1,s2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7ea2d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7ee2d420u: /* fabd d0,d1,d2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7ee2d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7e22ec20u: /* facge s0,s1,s2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7e22ec20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7e62ec20u: /* facge d0,d1,d2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7e62ec20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7ea2ec20u: /* facgt s0,s1,s2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7ea2ec20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7ee2ec20u: /* facgt d0,d1,d2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7ee2ec20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7e30d820u: /* faddp s0,v1.2s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7e30d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7e70d820u: /* faddp d0,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7e70d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e22fc20u: /* frecps s0,s1,s2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e22fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e62fc20u: /* frecps d0,d1,d2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e62fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5ea2fc20u: /* frsqrts s0,s1,s2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5ea2fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5ee2fc20u: /* frsqrts d0,d1,d2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5ee2fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e22dc20u: /* fmulx s0,s1,s2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e22dc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e62dc20u: /* fmulx d0,d1,d2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e62dc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea0f820u: /* fabs v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea0f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea0f820u: /* fneg v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea0f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea1f820u: /* fsqrt v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea1f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ee1f820u: /* fsqrt v0.2d,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ee1f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e218820u: /* frintn v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e218820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea18820u: /* frintp v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea18820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e219820u: /* frintm v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e219820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea19820u: /* frintz v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea19820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e218820u: /* frinta v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e218820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e219820u: /* frintx v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e219820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea19820u: /* frinti v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea19820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e618820u: /* frintn v0.2d,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e618820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea1d820u: /* frecpe v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea1d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea1d820u: /* frsqrte v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea1d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea0c820u: /* fcmgt v0.4s,v1.4s,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea0c820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea0c820u: /* fcmge v0.4s,v1.4s,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea0c820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea0d820u: /* fcmeq v0.4s,v1.4s,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea0d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea0d820u: /* fcmle v0.4s,v1.4s,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea0d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea0e820u: /* fcmlt v0.4s,v1.4s,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea0e820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e21a820u: /* fcvtns v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e21a820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e21a820u: /* fcvtnu v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e21a820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea1a820u: /* fcvtps v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea1a820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea1a820u: /* fcvtpu v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea1a820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e21b820u: /* fcvtms v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e21b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e21b820u: /* fcvtmu v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e21b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e21c820u: /* fcvtas v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e21c820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e21c820u: /* fcvtau v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e21c820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ea1b820u: /* fcvtzs v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ea1b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ea1b820u: /* fcvtzu v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ea1b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e61a820u: /* fcvtns v0.2d,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e61a820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ee1b820u: /* fcvtzs v0.2d,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ee1b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ee1b820u: /* fcvtzu v0.2d,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ee1b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e21d820u: /* scvtf v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e21d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e21d820u: /* ucvtf v0.4s,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e21d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e61d820u: /* scvtf v0.2d,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e61d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6e61d820u: /* ucvtf v0.2d,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6e61d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x0e616820u: /* fcvtn v0.2s,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x0e616820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e616820u: /* fcvtn2 v0.4s,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e616820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x2e616820u: /* fcvtxn v0.2s,v1.2d */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x2e616820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x0e617820u: /* fcvtl v0.2d,v1.2s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x0e617820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e617820u: /* fcvtl2 v0.2d,v1.4s */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e617820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5ea1f820u: /* frecpx s0,s1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5ea1f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5ee1f820u: /* frecpx d0,d1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5ee1f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5ea0c820u: /* fcmgt s0,s1,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5ea0c820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5ea0d820u: /* fcmeq s0,s1,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5ea0d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7ea0d820u: /* fcmle s0,s1,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7ea0d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5ea0e820u: /* fcmlt s0,s1,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5ea0e820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7ee0c820u: /* fcmge d0,d1,#0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7ee0c820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e21a820u: /* fcvtns s0,s1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e21a820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7e21a820u: /* fcvtnu s0,s1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7e21a820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e61b820u: /* fcvtms d0,d1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e61b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e21b820u: /* fcvtms s0,s1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e21b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5ee1b820u: /* fcvtzs d0,d1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5ee1b820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e21d820u: /* scvtf s0,s1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e21d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5e61d820u: /* scvtf d0,d1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5e61d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7e61d820u: /* ucvtf d0,d1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7e61d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x7e21d820u: /* ucvtf s0,s1 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x7e21d820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4f3ce420u: /* scvtf v0.4s,v1.4s,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4f3ce420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6f3ce420u: /* ucvtf v0.4s,v1.4s,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6f3ce420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4f3cfc20u: /* fcvtzs v0.4s,v1.4s,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4f3cfc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6f3cfc20u: /* fcvtzu v0.4s,v1.4s,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6f3cfc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x0f3ce420u: /* scvtf v0.2s,v1.2s,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x0f3ce420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4f7ce420u: /* scvtf v0.2d,v1.2d,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4f7ce420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4f7cfc20u: /* fcvtzs v0.2d,v1.2d,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4f7cfc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5f3ce420u: /* scvtf s0,s1,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5f3ce420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5f3cfc20u: /* fcvtzs s0,s1,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5f3cfc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5f7ce420u: /* scvtf d0,d1,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5f7ce420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x5f7cfc20u: /* fcvtzs d0,d1,#4 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x5f7cfc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4f03f600u: /* fmov v0.4s,#1.0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4f03f600\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x0f03f600u: /* fmov v0.2s,#1.0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x0f03f600\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6f03f600u: /* fmov v0.2d,#1.0 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6f03f600\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4f07f700u: /* fmov v0.4s,#-1.5 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4f07f700\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x0f07ff00u: /* fmov v0.4h,#-1.5 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x0f07ff00\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4f02fc00u: /* fmov v0.8h,#0.125 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4f02fc00\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6f07f700u: /* fmov v0.2d,#-1.5 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6f07f700\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x1e02f820u: /* scvtf s0, w1, #2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x1e02f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x9e02f820u: /* scvtf s0, x1, #2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x9e02f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x1e42f820u: /* scvtf d0, w1, #2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x1e42f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x9e420020u: /* scvtf d0, x1, #64 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x9e420020\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x9e43f820u: /* ucvtf d0, x1, #2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x9e43f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x1e18f820u: /* fcvtzs w0, s1, #2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x1e18f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x1e58f820u: /* fcvtzs w0, d1, #2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x1e58f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x9e580020u: /* fcvtzs x0, d1, #64 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x9e580020\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x9e59f820u: /* fcvtzu x0, d1, #2 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x9e59f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x1e198020u: /* fcvtzu w0, s1, #32 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x1e198020\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4e62fc20u: /* extra 0x4e62fc20 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4e62fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x4ee2fc20u: /* extra 0x4ee2fc20 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x4ee2fc20\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x2e22d420u: /* extra 0x2e22d420 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x2e22d420\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x6ee19820u: /* extra 0x6ee19820 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x6ee19820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    case 0x2ea1f820u: /* extra 0x2ea1f820 */
        __asm__ volatile("msr fpcr, %[f]\n isb\n msr fpsr, xzr\n ldr x0,[%[q0]]\n ldr x1,[%[q1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n .inst 0x2ea1f820\n str x0,[%[q0]]\n str x1,[%[q1]]\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [f] "r"(fpcr), [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [q0] "r"(g0), [q1] "r"(g1)
            : "memory", "v0", "v1", "v2", "x0", "x1");
        break;
    default: break;
    }
    return fpsr;
}


// Binary16, FMLAL and I8MM differential section: every case executes one raw word with
// q0..q3 preloaded and prints the destination registers, FPSR and NZCV.
struct vec4 { u64 lo, hi; };
static u32 exec_fp16(unsigned i, struct vec4 *q0, struct vec4 *q1, struct vec4 *q2, struct vec4 *q3, u64 *g0, u64 *g1, u32 fpcr) {
    u32 fpsr = 0, nz = 0;
    u64 x0 = *g0, x1 = *g1;
    switch (i) {
    case 0: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e421420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 1: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e421420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 2: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0e421420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 3: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0e421420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 4: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec21420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 5: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec21420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 6: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e421c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 7: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e421c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 8: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e423c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 9: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e423c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 10: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e420c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 11: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e420c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 12: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec20c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 13: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec20c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 14: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e421420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 15: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e421420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 16: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ec21420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 17: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ec21420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 18: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e422420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 19: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e422420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 20: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e422420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 21: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e422420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 22: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ec22420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 23: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ec22420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 24: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e422c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 25: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e422c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 26: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ec22c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 27: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ec22c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 28: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e423c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 29: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e423c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 30: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec23c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 31: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec23c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 32: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e421c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 33: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e421c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 34: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e423420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 35: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e423420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 36: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec23420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 37: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec23420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 38: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e420420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 39: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e420420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 40: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec20420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 41: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ec20420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 42: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ec21420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 43: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ec21420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 44: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5e422420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 45: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5e422420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 46: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7e422420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 47: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7e422420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 48: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ec22420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 49: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ec22420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 50: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7e422c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 51: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7e422c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 52: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ec22c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 53: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ec22c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 54: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5e423c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 55: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5e423c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 56: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5ec23c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 57: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5ec23c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 58: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5e421c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 59: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5e421c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 60: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef8f820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 61: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef8f820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 62: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef8f820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 63: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef8f820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 64: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef9f820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 65: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef9f820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 66: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e798820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 67: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e798820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 68: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef99820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 69: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef99820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 70: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef98820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 71: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef98820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 72: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e799820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 73: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e799820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 74: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e798820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 75: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e798820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 76: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e799820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 77: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e799820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 78: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef99820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 79: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef99820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 80: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef8d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 81: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef8d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 82: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef8c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 83: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef8c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 84: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef8c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 85: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef8c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 86: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef8e820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 87: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef8e820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 88: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef8d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 89: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef8d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 90: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e79a820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 91: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e79a820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 92: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e79a820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 93: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e79a820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 94: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef9a820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 95: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef9a820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 96: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef9a820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 97: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef9a820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 98: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e79b820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 99: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e79b820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 100: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e79b820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 101: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e79b820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 102: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef9b820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 103: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ef9b820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 104: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef9b820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 105: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ef9b820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 106: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e79c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 107: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e79c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 108: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e79c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 109: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e79c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 110: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e79d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 111: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e79d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 112: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e79d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 113: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e79d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 114: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0e216820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 115: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0e216820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 116: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e216820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 117: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e216820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 118: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0e217820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 119: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0e217820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 120: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e217820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 121: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e217820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 122: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0f1fe420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 123: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0f1fe420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 124: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6f1de420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 125: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6f1de420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 126: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0f1ffc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 127: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0f1ffc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 128: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6f1cfc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 129: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6f1cfc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 130: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5f1fe400\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 131: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5f1fe400\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 132: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5f1dfc00\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 133: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5f1dfc00\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 134: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee22820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 135: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee22820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 136: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee23820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 137: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee23820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 138: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee20820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 139: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee20820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 140: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee21820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 141: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee21820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 142: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee24820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 143: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee24820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 144: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee25820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 145: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee25820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 146: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee26820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 147: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee26820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 148: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee27820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 149: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee27820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 150: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1fc20c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 151: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1fc20c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 152: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1fc28c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 153: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1fc28c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 154: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1fe20c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 155: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1fe20c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 156: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1fe28c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 157: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1fe28c20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 158: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee0c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 159: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee0c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 160: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee14020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 161: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee14020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 162: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee1c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 163: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee1c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 164: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee44020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 165: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee44020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 166: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee4c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 167: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee4c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 168: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee54020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 169: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee54020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 170: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee5c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 171: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee5c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 172: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee64020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 173: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee64020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 174: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee74020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 175: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee74020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 176: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee7c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 177: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee7c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 178: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5ef8d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 179: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5ef8d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 180: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ef8c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 181: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ef8c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 182: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5ef8c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 183: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5ef8c820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 184: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5ef8e820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 185: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5ef8e820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 186: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ef8d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 187: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x7ef8d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 188: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5e30d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 189: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x5e30d820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 190: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee12000\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 191: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee12000\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 192: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee12010\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 193: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee12010\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 194: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee02008\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 195: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee02008\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 196: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1e23c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 197: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1e23c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 198: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1e63c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 199: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1e63c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 200: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee24020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 201: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee24020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 202: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee2c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 203: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee2c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 204: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee04020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 205: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee04020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 206: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee70020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 207: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee70020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 208: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee60020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 209: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1ee60020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 210: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x9ee70020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 211: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x9ee70020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 212: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x9ee60020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 213: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x9ee60020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 214: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1eee1000\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 215: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x1eee1000\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 216: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e22ec20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 217: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e22ec20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 218: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e22cc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 219: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e22cc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 220: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ea2ec20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 221: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4ea2ec20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 222: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ea2cc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 223: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6ea2cc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 224: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0e22ec20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 225: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0e22ec20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 226: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x2e22cc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 227: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x2e22cc20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 228: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4f820020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 229: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4f820020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 230: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4fb20820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 231: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4fb20820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 232: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6fb28020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 233: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6fb28020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 234: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4f924820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 235: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4f924820\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 236: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6fa2c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 237: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6fa2c020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 238: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0f920020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 239: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x0f920020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 240: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x2fb28020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 241: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x2fb28020\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 242: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e82a420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 243: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e82a420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 244: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e82a420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 245: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x6e82a420\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 246: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e82ac20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    case 247: __asm__ volatile("msr fpcr,%[f]\n isb\n msr fpsr,xzr\n msr nzcv,xzr\n ldr x0,[%[g0]]\n ldr x1,[%[g1]]\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr q3,[%[p3]]\n .inst 0x4e82ac20\n str q0,[%[p0]]\n str q1,[%[p1]]\n str x0,[%[g0]]\n str x1,[%[g1]]\n mrs %[s],fpsr\n mrs %[n],nzcv" : [s]"=r"(fpsr),[n]"=r"(nz) : [f]"r"(fpcr),[p0]"r"(q0),[p1]"r"(q1),[p2]"r"(q2),[p3]"r"(q3),[g0]"r"(g0),[g1]"r"(g1) : "memory","v0","v1","v2","v3","x0","x1"); break;
    default: break;
    }
    *g0 = x0; *g1 = x1;
    return fpsr | (nz & 0xf0000000u);
}

static void run_fp16(void) {
    static const struct { u32 word, fpcr; u64 v0lo,v0hi,v1lo,v1hi,v2lo,v2hi,v3lo,v3hi,g0,g1; } c[] = {
        { 0x4e421420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e421420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x0e421420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x0e421420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ec21420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ec21420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6e421c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6e421c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e423c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e423c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4e420c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4e420c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ec20c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ec20c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e421420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e421420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ec21420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ec21420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e422420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e422420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e422420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e422420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ec22420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ec22420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6e422c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6e422c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6ec22c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6ec22c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4e423c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4e423c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ec23c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ec23c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e421c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e421c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4e423420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4e423420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ec23420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ec23420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e420420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e420420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ec20420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ec20420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x7ec21420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x7ec21420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x5e422420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x5e422420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x7e422420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x7e422420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x7ec22420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x7ec22420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x7e422c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x7e422c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x7ec22c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x7ec22c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x5e423c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x5e423c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x5ec23c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x5ec23c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x5e421c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x5e421c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ef8f820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ef8f820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6ef8f820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6ef8f820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ef9f820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ef9f820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e798820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e798820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4ef99820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4ef99820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ef98820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ef98820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e799820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e799820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e798820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e798820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6e799820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6e799820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6ef99820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6ef99820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4ef8d820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4ef8d820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ef8c820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ef8c820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ef8c820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ef8c820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4ef8e820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4ef8e820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ef8d820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6ef8d820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e79a820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e79a820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e79a820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e79a820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ef9a820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ef9a820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6ef9a820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6ef9a820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e79b820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e79b820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6e79b820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6e79b820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ef9b820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4ef9b820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6ef9b820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6ef9b820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4e79c820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4e79c820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6e79c820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6e79c820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e79d820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e79d820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6e79d820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6e79d820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x0e216820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x0e216820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e216820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e216820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x0e217820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x0e217820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e217820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e217820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x0f1fe420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x0f1fe420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6f1de420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6f1de420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x0f1ffc20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x0f1ffc20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6f1cfc20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6f1cfc20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x5f1fe400u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x5f1fe400u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x5f1dfc00u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x5f1dfc00u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee22820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee22820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee23820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee23820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee20820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee20820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee21820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee21820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee24820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee24820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee25820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee25820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee26820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee26820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee27820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee27820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1fc20c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1fc20c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1fc28c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1fc28c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1fe20c20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1fe20c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1fe28c20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1fe28c20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee0c020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee0c020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee14020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee14020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee1c020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee1c020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee44020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee44020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee4c020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee4c020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee54020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee54020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee5c020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee5c020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee64020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee64020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee74020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee74020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee7c020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee7c020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x5ef8d820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x5ef8d820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x7ef8c820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x7ef8c820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x5ef8c820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x5ef8c820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x5ef8e820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x5ef8e820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x7ef8d820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x7ef8d820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x5e30d820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x5e30d820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee12000u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee12000u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee12010u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee12010u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee02008u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee02008u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1e23c020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1e23c020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1e63c020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1e63c020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee24020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee24020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee2c020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee2c020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee04020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x1ee04020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee70020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x1ee70020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee60020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1ee60020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x9ee70020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x9ee70020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x9ee60020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x9ee60020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1eee1000u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x1eee1000u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e22ec20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e22ec20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e22cc20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6e22cc20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ea2ec20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x4ea2ec20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6ea2cc20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x6ea2cc20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x0e22ec20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x0e22ec20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x2e22cc20u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x2e22cc20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4f820020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4f820020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4fb20820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4fb20820u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6fb28020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6fb28020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4f924820u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4f924820u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6fa2c020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x6fa2c020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x0f920020u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x0f920020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x2fb28020u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x2fb28020u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e82a420u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
        { 0x4e82a420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6e82a420u, 0x00800000u, 0x000080003c00bc00ULL, 0x7bfffbff00018001ULL, 0x40003c0000008000ULL, 0x7c00fc007e00fe00ULL, 0x0001800100020003ULL, 0x3c003c00bc00bc00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000009ULL, 0xffffffffffffffffULL },
        { 0x6e82a420u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e82ac20u, 0x00000000u, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x4000400040004000ULL, 0x4000400040004000ULL, 0x4200420042004200ULL, 0x4200420042004200ULL, 0x3c003c003c003c00ULL, 0x3c003c003c003c00ULL, 0x0003000200010000ULL, 0xffffffffffffffffULL },
        { 0x4e82ac20u, 0x00000000u, 0x7c00fc007e01fe00ULL, 0x000180013c00bc00ULL, 0x40003c00bc000001ULL, 0x7c007e0100013c00ULL, 0x3c00bc0040000001ULL, 0x7c007e01fc00fe00ULL, 0x3c004000bc000000ULL, 0x0001000200034000ULL, 0x0000000000000002ULL, 0x7fffffffffffffffULL },
    };
    for (unsigned i = 0; i < sizeof c / sizeof c[0]; i++) {
        u64 g0 = c[i].g0, g1 = c[i].g1;
        struct vec4 q0 = { c[i].v0lo, c[i].v0hi }, q1 = { c[i].v1lo, c[i].v1hi };
        struct vec4 q2 = { c[i].v2lo, c[i].v2hi }, q3 = { c[i].v3lo, c[i].v3hi };
        u32 f = exec_fp16(i, &q0, &q1, &q2, &q3, &g0, &g1, c[i].fpcr);
        put_hex(i, 4);
        put_hex(c[i].word, 8);
        put_hex(q0.lo, 16);
        put_hex(q0.hi, 16);
        put_hex(q1.lo, 16);
        put_hex(f, 8);
        put_hex(g0, 16);
        put_hex(g1, 16);
        { static const char nl = 10; sys3(64, 1, (i64)&nl, 1); }
    }
}

int run(void) {
    static const struct {
        u32 word;
        u32 fpcr;
        u64 v0lo, v0hi, v1lo, v1hi, v2lo, v2hi;
        u64 g0, g1;
    } cases[] = {
        { 0x0e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x0000000000000000ULL, 0xbf80000040000000ULL, 0x0000000000000000ULL }, /* fadd v0.2s,v1.2s,v2.2s A */
        { 0x0e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x0000000000000000ULL, 0x7fc000003f800000ULL, 0x0000000000000000ULL }, /* fadd v0.2s,v1.2s,v2.2s nan */
        { 0x4e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fadd v0.4s,v1.4s,v2.4s A */
        { 0x4e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fadd v0.4s,v1.4s,v2.4s nan */
        { 0x4e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fadd v0.4s,v1.4s,v2.4s edge */
        { 0x4e62d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fadd v0.2d,v1.2d,v2.2d A */
        { 0x4e62d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fadd v0.2d,v1.2d,v2.2d nan */
        { 0x4e62d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* fadd v0.2d,v1.2d,v2.2d edge */
        { 0x4ea2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fsub v0.4s,v1.4s,v2.4s A */
        { 0x4ea2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fsub v0.4s,v1.4s,v2.4s nan */
        { 0x4ea2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fsub v0.4s,v1.4s,v2.4s edge */
        { 0x4ee2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fsub v0.2d,v1.2d,v2.2d A */
        { 0x4ee2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fsub v0.2d,v1.2d,v2.2d nan */
        { 0x4ee2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* fsub v0.2d,v1.2d,v2.2d edge */
        { 0x6e22dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fmul v0.4s,v1.4s,v2.4s A */
        { 0x6e22dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fmul v0.4s,v1.4s,v2.4s nan */
        { 0x6e22dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fmul v0.4s,v1.4s,v2.4s edge */
        { 0x6e62dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fmul v0.2d,v1.2d,v2.2d A */
        { 0x6e62dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fmul v0.2d,v1.2d,v2.2d nan */
        { 0x6e62dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* fmul v0.2d,v1.2d,v2.2d edge */
        { 0x6e22fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fdiv v0.4s,v1.4s,v2.4s A */
        { 0x6e22fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fdiv v0.4s,v1.4s,v2.4s nan */
        { 0x6e22fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fdiv v0.4s,v1.4s,v2.4s edge */
        { 0x6e62fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fdiv v0.2d,v1.2d,v2.2d A */
        { 0x6e62fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fdiv v0.2d,v1.2d,v2.2d nan */
        { 0x6e62fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* fdiv v0.2d,v1.2d,v2.2d edge */
        { 0x4e22f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fmax v0.4s,v1.4s,v2.4s A */
        { 0x4e22f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fmax v0.4s,v1.4s,v2.4s nan */
        { 0x4e22f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fmax v0.4s,v1.4s,v2.4s edge */
        { 0x4ea2f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fmin v0.4s,v1.4s,v2.4s A */
        { 0x4ea2f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fmin v0.4s,v1.4s,v2.4s nan */
        { 0x4ea2f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fmin v0.4s,v1.4s,v2.4s edge */
        { 0x4e62f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fmax v0.2d,v1.2d,v2.2d A */
        { 0x4e62f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fmax v0.2d,v1.2d,v2.2d nan */
        { 0x4e62f420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* fmax v0.2d,v1.2d,v2.2d edge */
        { 0x4e22c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fmaxnm v0.4s,v1.4s,v2.4s A */
        { 0x4e22c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fmaxnm v0.4s,v1.4s,v2.4s nan */
        { 0x4e22c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fmaxnm v0.4s,v1.4s,v2.4s edge */
        { 0x4ea2c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fminnm v0.4s,v1.4s,v2.4s A */
        { 0x4ea2c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fminnm v0.4s,v1.4s,v2.4s nan */
        { 0x4ea2c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fminnm v0.4s,v1.4s,v2.4s edge */
        { 0x4e62c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fmaxnm v0.2d,v1.2d,v2.2d A */
        { 0x4e62c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fmaxnm v0.2d,v1.2d,v2.2d nan */
        { 0x4e62c420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* fmaxnm v0.2d,v1.2d,v2.2d edge */
        { 0x4e22cc20u, 0x00000000u, 0x3f80000040400000ULL, 0x7fc000003f800000ULL, 0x400000003f800000ULL, 0x40000000ffc00000ULL, 0xbf80000040000000ULL, 0x404000003f800000ULL }, /* fmla v0.4s,v1.4s,v2.4s A */
        { 0x4e22cc20u, 0x00000000u, 0x3f800000ff800000ULL, 0x3f8000007f7fffffULL, 0x000000007f800000ULL, 0x800000007f7fffffULL, 0x7f8000003f800000ULL, 0x7f80000040000000ULL }, /* fmla v0.4s,v1.4s,v2.4s edge */
        { 0x4ea2cc20u, 0x00000000u, 0x3f80000040400000ULL, 0x7fc000003f800000ULL, 0x400000003f800000ULL, 0x40000000ffc00000ULL, 0xbf80000040000000ULL, 0x404000003f800000ULL }, /* fmls v0.4s,v1.4s,v2.4s A */
        { 0x4ea2cc20u, 0x00000000u, 0x3f800000ff800000ULL, 0x3f8000007f7fffffULL, 0x000000007f800000ULL, 0x800000007f7fffffULL, 0x7f8000003f800000ULL, 0x7f80000040000000ULL }, /* fmls v0.4s,v1.4s,v2.4s edge */
        { 0x4e62cc20u, 0x00000000u, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fmla v0.2d,v1.2d,v2.2d A */
        { 0x4e62cc20u, 0x00000000u, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fmla v0.2d,v1.2d,v2.2d nan */
        { 0x6e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* faddp v0.4s,v1.4s,v2.4s A */
        { 0x6e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* faddp v0.4s,v1.4s,v2.4s nan */
        { 0x6e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* faddp v0.4s,v1.4s,v2.4s edge */
        { 0x6e62d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* faddp v0.2d,v1.2d,v2.2d A */
        { 0x6e62d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* faddp v0.2d,v1.2d,v2.2d nan */
        { 0x6e62d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* faddp v0.2d,v1.2d,v2.2d edge */
        { 0x6ea2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fabd v0.4s,v1.4s,v2.4s A */
        { 0x6ea2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fabd v0.4s,v1.4s,v2.4s nan */
        { 0x6ea2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fabd v0.4s,v1.4s,v2.4s edge */
        { 0x6ee2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fabd v0.2d,v1.2d,v2.2d A */
        { 0x6ee2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fabd v0.2d,v1.2d,v2.2d nan */
        { 0x6ee2d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* fabd v0.2d,v1.2d,v2.2d edge */
        { 0x4e22fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* frecps v0.4s,v1.4s,v2.4s A */
        { 0x4e22fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* frecps v0.4s,v1.4s,v2.4s nan */
        { 0x4e22fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* frecps v0.4s,v1.4s,v2.4s edge */
        { 0x4ea2fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* frsqrts v0.4s,v1.4s,v2.4s A */
        { 0x4ea2fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* frsqrts v0.4s,v1.4s,v2.4s nan */
        { 0x4ea2fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* frsqrts v0.4s,v1.4s,v2.4s edge */
        { 0x4e22dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x8000000000000000ULL, 0xbf80000040000000ULL, 0x0000000080000000ULL }, /* fmulx v0.4s,v1.4s,v2.4s A */
        { 0x4e22dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f800000ffc00000ULL, 0x400000007f800001ULL, 0x7fc000003f800000ULL, 0x404000003f800000ULL }, /* fmulx v0.4s,v1.4s,v2.4s nan */
        { 0x4e22dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x7f8000007f800000ULL, 0x000000017f800000ULL }, /* fmulx v0.4s,v1.4s,v2.4s edge */
        { 0x4e62dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x4000000000000000ULL, 0xbff0000000000000ULL }, /* fmulx v0.2d,v1.2d,v2.2d A */
        { 0x4e62dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL }, /* fmulx v0.2d,v1.2d,v2.2d nan */
        { 0x4e62dc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x8000000000000000ULL }, /* fmulx v0.2d,v1.2d,v2.2d edge */
        { 0x4e22e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fc000003f800000ULL, 0x7f80000100000000ULL, 0x3f8000003f800000ULL, 0x3f80000080000000ULL }, /* fcmeq v0.4s,v1.4s,v2.4s A */
        { 0x4e22e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x00000000bf800000ULL, 0xff80000040000000ULL, 0x800000003f800000ULL, 0x7f80000040400000ULL }, /* fcmeq v0.4s,v1.4s,v2.4s B */
        { 0x6e22e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fc000003f800000ULL, 0x7f80000100000000ULL, 0x3f8000003f800000ULL, 0x3f80000080000000ULL }, /* fcmge v0.4s,v1.4s,v2.4s A */
        { 0x6e22e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x00000000bf800000ULL, 0xff80000040000000ULL, 0x800000003f800000ULL, 0x7f80000040400000ULL }, /* fcmge v0.4s,v1.4s,v2.4s B */
        { 0x6ea2e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fc000003f800000ULL, 0x7f80000100000000ULL, 0x3f8000003f800000ULL, 0x3f80000080000000ULL }, /* fcmgt v0.4s,v1.4s,v2.4s A */
        { 0x6ea2e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x00000000bf800000ULL, 0xff80000040000000ULL, 0x800000003f800000ULL, 0x7f80000040400000ULL }, /* fcmgt v0.4s,v1.4s,v2.4s B */
        { 0x6e22ec20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fc000003f800000ULL, 0x7f80000100000000ULL, 0x3f8000003f800000ULL, 0x3f80000080000000ULL }, /* facge v0.4s,v1.4s,v2.4s A */
        { 0x6e22ec20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x00000000bf800000ULL, 0xff80000040000000ULL, 0x800000003f800000ULL, 0x7f80000040400000ULL }, /* facge v0.4s,v1.4s,v2.4s B */
        { 0x6ea2ec20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fc000003f800000ULL, 0x7f80000100000000ULL, 0x3f8000003f800000ULL, 0x3f80000080000000ULL }, /* facgt v0.4s,v1.4s,v2.4s A */
        { 0x6ea2ec20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x00000000bf800000ULL, 0xff80000040000000ULL, 0x800000003f800000ULL, 0x7f80000040400000ULL }, /* facgt v0.4s,v1.4s,v2.4s B */
        { 0x4e62e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL }, /* fcmeq v0.2d,v1.2d,v2.2d A */
        { 0x4e62e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0xfff0000000000000ULL }, /* fcmeq v0.2d,v1.2d,v2.2d B */
        { 0x6e62e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL }, /* fcmge v0.2d,v1.2d,v2.2d A */
        { 0x6e62e420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0xfff0000000000000ULL }, /* fcmge v0.2d,v1.2d,v2.2d B */
        { 0x7ea2d420u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fabd s0,s1,s2 A */
        { 0x7ea2d420u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fabd s0,s1,s2 B */
        { 0x7ea2d420u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fabd s0,s1,s2 C */
        { 0x7ea2d420u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fabd s0,s1,s2 D */
        { 0x7ea2d420u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fabd s0,s1,s2 E */
        { 0x7ee2d420u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* fabd d0,d1,d2 A */
        { 0x7ee2d420u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* fabd d0,d1,d2 B */
        { 0x7ee2d420u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fabd d0,d1,d2 C */
        { 0x7ee2d420u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* fabd d0,d1,d2 D */
        { 0x7ee2d420u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* fabd d0,d1,d2 E */
        { 0x7e22ec20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* facge s0,s1,s2 A */
        { 0x7e22ec20u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* facge s0,s1,s2 B */
        { 0x7e22ec20u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* facge s0,s1,s2 C */
        { 0x7e22ec20u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* facge s0,s1,s2 D */
        { 0x7e22ec20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* facge s0,s1,s2 E */
        { 0x7e62ec20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* facge d0,d1,d2 A */
        { 0x7e62ec20u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* facge d0,d1,d2 B */
        { 0x7e62ec20u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* facge d0,d1,d2 C */
        { 0x7e62ec20u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* facge d0,d1,d2 D */
        { 0x7e62ec20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* facge d0,d1,d2 E */
        { 0x7ea2ec20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* facgt s0,s1,s2 A */
        { 0x7ea2ec20u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* facgt s0,s1,s2 B */
        { 0x7ea2ec20u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* facgt s0,s1,s2 C */
        { 0x7ea2ec20u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* facgt s0,s1,s2 D */
        { 0x7ea2ec20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* facgt s0,s1,s2 E */
        { 0x7ee2ec20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* facgt d0,d1,d2 A */
        { 0x7ee2ec20u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* facgt d0,d1,d2 B */
        { 0x7ee2ec20u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* facgt d0,d1,d2 C */
        { 0x7ee2ec20u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* facgt d0,d1,d2 D */
        { 0x7ee2ec20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* facgt d0,d1,d2 E */
        { 0x7e30d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* faddp s0,v1.2s A */
        { 0x7e30d820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* faddp s0,v1.2s B */
        { 0x7e30d820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* faddp s0,v1.2s C */
        { 0x7e30d820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* faddp s0,v1.2s D */
        { 0x7e30d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* faddp s0,v1.2s E */
        { 0x7e70d820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* faddp d0,v1.2d A */
        { 0x7e70d820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* faddp d0,v1.2d B */
        { 0x7e70d820u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* faddp d0,v1.2d C */
        { 0x7e70d820u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* faddp d0,v1.2d D */
        { 0x7e70d820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* faddp d0,v1.2d E */
        { 0x5e22fc20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* frecps s0,s1,s2 A */
        { 0x5e22fc20u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* frecps s0,s1,s2 B */
        { 0x5e22fc20u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frecps s0,s1,s2 C */
        { 0x5e22fc20u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* frecps s0,s1,s2 D */
        { 0x5e22fc20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* frecps s0,s1,s2 E */
        { 0x5e62fc20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* frecps d0,d1,d2 A */
        { 0x5e62fc20u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* frecps d0,d1,d2 B */
        { 0x5e62fc20u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frecps d0,d1,d2 C */
        { 0x5e62fc20u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* frecps d0,d1,d2 D */
        { 0x5e62fc20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* frecps d0,d1,d2 E */
        { 0x5ea2fc20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* frsqrts s0,s1,s2 A */
        { 0x5ea2fc20u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* frsqrts s0,s1,s2 B */
        { 0x5ea2fc20u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frsqrts s0,s1,s2 C */
        { 0x5ea2fc20u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* frsqrts s0,s1,s2 D */
        { 0x5ea2fc20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* frsqrts s0,s1,s2 E */
        { 0x5ee2fc20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* frsqrts d0,d1,d2 A */
        { 0x5ee2fc20u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* frsqrts d0,d1,d2 B */
        { 0x5ee2fc20u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frsqrts d0,d1,d2 C */
        { 0x5ee2fc20u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* frsqrts d0,d1,d2 D */
        { 0x5ee2fc20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* frsqrts d0,d1,d2 E */
        { 0x5e22dc20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fmulx s0,s1,s2 A */
        { 0x5e22dc20u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fmulx s0,s1,s2 B */
        { 0x5e22dc20u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmulx s0,s1,s2 C */
        { 0x5e22dc20u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fmulx s0,s1,s2 D */
        { 0x5e22dc20u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fmulx s0,s1,s2 E */
        { 0x5e62dc20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* fmulx d0,d1,d2 A */
        { 0x5e62dc20u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* fmulx d0,d1,d2 B */
        { 0x5e62dc20u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmulx d0,d1,d2 C */
        { 0x5e62dc20u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* fmulx d0,d1,d2 D */
        { 0x5e62dc20u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* fmulx d0,d1,d2 E */
        { 0x4ea0f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fabs v0.4s,v1.4s A */
        { 0x4ea0f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fabs v0.4s,v1.4s B */
        { 0x4ea0f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fabs v0.4s,v1.4s C */
        { 0x6ea0f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fneg v0.4s,v1.4s A */
        { 0x6ea0f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fneg v0.4s,v1.4s B */
        { 0x6ea0f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fneg v0.4s,v1.4s C */
        { 0x6ea1f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fsqrt v0.4s,v1.4s A */
        { 0x6ea1f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fsqrt v0.4s,v1.4s B */
        { 0x6ea1f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fsqrt v0.4s,v1.4s C */
        { 0x6ee1f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fsqrt v0.2d,v1.2d A */
        { 0x6ee1f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fsqrt v0.2d,v1.2d B */
        { 0x6ee1f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fsqrt v0.2d,v1.2d C */
        { 0x4e218820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintn v0.4s,v1.4s A */
        { 0x4e218820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintn v0.4s,v1.4s B */
        { 0x4e218820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintn v0.4s,v1.4s C */
        { 0x4ea18820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintp v0.4s,v1.4s A */
        { 0x4ea18820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintp v0.4s,v1.4s B */
        { 0x4ea18820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintp v0.4s,v1.4s C */
        { 0x4e219820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintm v0.4s,v1.4s A */
        { 0x4e219820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintm v0.4s,v1.4s B */
        { 0x4e219820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintm v0.4s,v1.4s C */
        { 0x4ea19820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintz v0.4s,v1.4s A */
        { 0x4ea19820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintz v0.4s,v1.4s B */
        { 0x4ea19820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintz v0.4s,v1.4s C */
        { 0x6e218820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frinta v0.4s,v1.4s A */
        { 0x6e218820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frinta v0.4s,v1.4s B */
        { 0x6e218820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frinta v0.4s,v1.4s C */
        { 0x6e219820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintx v0.4s,v1.4s A */
        { 0x6e219820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintx v0.4s,v1.4s B */
        { 0x6e219820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintx v0.4s,v1.4s C */
        { 0x6ea19820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frinti v0.4s,v1.4s A */
        { 0x6ea19820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frinti v0.4s,v1.4s B */
        { 0x6ea19820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frinti v0.4s,v1.4s C */
        { 0x4e618820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintn v0.2d,v1.2d A */
        { 0x4e618820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintn v0.2d,v1.2d B */
        { 0x4e618820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintn v0.2d,v1.2d C */
        { 0x4ea1d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frecpe v0.4s,v1.4s A */
        { 0x4ea1d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frecpe v0.4s,v1.4s B */
        { 0x4ea1d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frecpe v0.4s,v1.4s C */
        { 0x6ea1d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frsqrte v0.4s,v1.4s A */
        { 0x6ea1d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frsqrte v0.4s,v1.4s B */
        { 0x6ea1d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frsqrte v0.4s,v1.4s C */
        { 0x4ea0c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmgt v0.4s,v1.4s,#0 A */
        { 0x4ea0c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmgt v0.4s,v1.4s,#0 B */
        { 0x4ea0c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmgt v0.4s,v1.4s,#0 C */
        { 0x6ea0c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmge v0.4s,v1.4s,#0 A */
        { 0x6ea0c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmge v0.4s,v1.4s,#0 B */
        { 0x6ea0c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmge v0.4s,v1.4s,#0 C */
        { 0x4ea0d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmeq v0.4s,v1.4s,#0 A */
        { 0x4ea0d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmeq v0.4s,v1.4s,#0 B */
        { 0x4ea0d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmeq v0.4s,v1.4s,#0 C */
        { 0x6ea0d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmle v0.4s,v1.4s,#0 A */
        { 0x6ea0d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmle v0.4s,v1.4s,#0 B */
        { 0x6ea0d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmle v0.4s,v1.4s,#0 C */
        { 0x4ea0e820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x3f8000017fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmlt v0.4s,v1.4s,#0 A */
        { 0x4ea0e820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x000000017f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmlt v0.4s,v1.4s,#0 B */
        { 0x4ea0e820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4f0000007f7fffffULL, 0x40400000ff800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmlt v0.4s,v1.4s,#0 C */
        { 0x4e21a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns v0.4s,v1.4s A */
        { 0x4e21a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns v0.4s,v1.4s B */
        { 0x4e21a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns v0.4s,v1.4s C */
        { 0x4e21a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns v0.4s,v1.4s D */
        { 0x6e21a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtnu v0.4s,v1.4s A */
        { 0x6e21a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtnu v0.4s,v1.4s B */
        { 0x6e21a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtnu v0.4s,v1.4s C */
        { 0x6e21a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtnu v0.4s,v1.4s D */
        { 0x4ea1a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtps v0.4s,v1.4s A */
        { 0x4ea1a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtps v0.4s,v1.4s B */
        { 0x4ea1a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtps v0.4s,v1.4s C */
        { 0x4ea1a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtps v0.4s,v1.4s D */
        { 0x6ea1a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtpu v0.4s,v1.4s A */
        { 0x6ea1a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtpu v0.4s,v1.4s B */
        { 0x6ea1a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtpu v0.4s,v1.4s C */
        { 0x6ea1a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtpu v0.4s,v1.4s D */
        { 0x4e21b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtms v0.4s,v1.4s A */
        { 0x4e21b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtms v0.4s,v1.4s B */
        { 0x4e21b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtms v0.4s,v1.4s C */
        { 0x4e21b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtms v0.4s,v1.4s D */
        { 0x6e21b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtmu v0.4s,v1.4s A */
        { 0x6e21b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtmu v0.4s,v1.4s B */
        { 0x6e21b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtmu v0.4s,v1.4s C */
        { 0x6e21b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtmu v0.4s,v1.4s D */
        { 0x4e21c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtas v0.4s,v1.4s A */
        { 0x4e21c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtas v0.4s,v1.4s B */
        { 0x4e21c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtas v0.4s,v1.4s C */
        { 0x4e21c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtas v0.4s,v1.4s D */
        { 0x6e21c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtau v0.4s,v1.4s A */
        { 0x6e21c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtau v0.4s,v1.4s B */
        { 0x6e21c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtau v0.4s,v1.4s C */
        { 0x6e21c820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtau v0.4s,v1.4s D */
        { 0x4ea1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.4s,v1.4s A */
        { 0x4ea1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.4s,v1.4s B */
        { 0x4ea1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.4s,v1.4s C */
        { 0x4ea1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.4s,v1.4s D */
        { 0x6ea1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.4s,v1.4s A */
        { 0x6ea1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.4s,v1.4s B */
        { 0x6ea1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.4s,v1.4s C */
        { 0x6ea1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.4s,v1.4s D */
        { 0x4e61a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns v0.2d,v1.2d A */
        { 0x4e61a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x41e0000000000000ULL, 0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns v0.2d,v1.2d B */
        { 0x4e61a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns v0.2d,v1.2d C */
        { 0x4e61a820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns v0.2d,v1.2d D */
        { 0x4ee1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.2d,v1.2d A */
        { 0x4ee1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x41e0000000000000ULL, 0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.2d,v1.2d B */
        { 0x4ee1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.2d,v1.2d C */
        { 0x4ee1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.2d,v1.2d D */
        { 0x6ee1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.2d,v1.2d A */
        { 0x6ee1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x41e0000000000000ULL, 0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.2d,v1.2d B */
        { 0x6ee1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.2d,v1.2d C */
        { 0x6ee1b820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.2d,v1.2d D */
        { 0x4e21d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.4s,v1.4s A */
        { 0x4e21d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.4s,v1.4s B */
        { 0x4e21d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.4s,v1.4s C */
        { 0x4e21d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.4s,v1.4s D */
        { 0x6e21d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xbf0000003fc00000ULL, 0x4f0000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.4s,v1.4s A */
        { 0x6e21d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xff8000007f800000ULL, 0x7f7fffff00000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.4s,v1.4s B */
        { 0x6e21d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffffffffffffULL, 0x0000000380000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.4s,v1.4s C */
        { 0x6e21d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000002ULL, 0x00000100fffffffeULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.4s,v1.4s D */
        { 0x4e61d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2d,v1.2d A */
        { 0x4e61d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x41e0000000000000ULL, 0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2d,v1.2d B */
        { 0x4e61d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2d,v1.2d C */
        { 0x4e61d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2d,v1.2d D */
        { 0x6e61d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.2d,v1.2d A */
        { 0x6e61d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x41e0000000000000ULL, 0x0000000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.2d,v1.2d B */
        { 0x6e61d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.2d,v1.2d C */
        { 0x6e61d820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.2d,v1.2d D */
        { 0x0e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn v0.2s,v1.2d A */
        { 0x0e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn v0.2s,v1.2d B */
        { 0x0e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x3ff0000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn v0.2s,v1.2d C */
        { 0x0e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000001ULL, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn v0.2s,v1.2d D */
        { 0x4e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn2 v0.4s,v1.2d A */
        { 0x4e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn2 v0.4s,v1.2d B */
        { 0x4e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x3ff0000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn2 v0.4s,v1.2d C */
        { 0x4e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000001ULL, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn2 v0.4s,v1.2d D */
        { 0x2e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7ff8000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtxn v0.2s,v1.2d A */
        { 0x2e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtxn v0.2s,v1.2d B */
        { 0x2e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x3ff0000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtxn v0.2s,v1.2d C */
        { 0x2e616820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000001ULL, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtxn v0.2s,v1.2d D */
        { 0x0e617820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fc000003f800000ULL, 0x4040000040000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtl v0.2d,v1.2s A */
        { 0x0e617820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7f7fffff00000001ULL, 0xbf8000003fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtl v0.2d,v1.2s B */
        { 0x4e617820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fc000003f800000ULL, 0x4040000040000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtl2 v0.2d,v1.4s A */
        { 0x4e617820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7f7fffff00000001ULL, 0xbf8000003fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtl2 v0.2d,v1.4s B */
        { 0x5ea1f820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* frecpx s0,s1 A */
        { 0x5ea1f820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* frecpx s0,s1 B */
        { 0x5ea1f820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frecpx s0,s1 C */
        { 0x5ea1f820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* frecpx s0,s1 D */
        { 0x5ea1f820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* frecpx s0,s1 E */
        { 0x5ee1f820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* frecpx d0,d1 A */
        { 0x5ee1f820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* frecpx d0,d1 B */
        { 0x5ee1f820u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frecpx d0,d1 C */
        { 0x5ee1f820u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* frecpx d0,d1 D */
        { 0x5ee1f820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* frecpx d0,d1 E */
        { 0x5ea0c820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fcmgt s0,s1,#0 A */
        { 0x5ea0c820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fcmgt s0,s1,#0 B */
        { 0x5ea0c820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmgt s0,s1,#0 C */
        { 0x5ea0c820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fcmgt s0,s1,#0 D */
        { 0x5ea0c820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fcmgt s0,s1,#0 E */
        { 0x5ea0d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fcmeq s0,s1,#0 A */
        { 0x5ea0d820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fcmeq s0,s1,#0 B */
        { 0x5ea0d820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmeq s0,s1,#0 C */
        { 0x5ea0d820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fcmeq s0,s1,#0 D */
        { 0x5ea0d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fcmeq s0,s1,#0 E */
        { 0x7ea0d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fcmle s0,s1,#0 A */
        { 0x7ea0d820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fcmle s0,s1,#0 B */
        { 0x7ea0d820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmle s0,s1,#0 C */
        { 0x7ea0d820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fcmle s0,s1,#0 D */
        { 0x7ea0d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fcmle s0,s1,#0 E */
        { 0x5ea0e820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fcmlt s0,s1,#0 A */
        { 0x5ea0e820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fcmlt s0,s1,#0 B */
        { 0x5ea0e820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmlt s0,s1,#0 C */
        { 0x5ea0e820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fcmlt s0,s1,#0 D */
        { 0x5ea0e820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fcmlt s0,s1,#0 E */
        { 0x7ee0c820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* fcmge d0,d1,#0 A */
        { 0x7ee0c820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* fcmge d0,d1,#0 B */
        { 0x7ee0c820u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcmge d0,d1,#0 C */
        { 0x7ee0c820u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* fcmge d0,d1,#0 D */
        { 0x7ee0c820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* fcmge d0,d1,#0 E */
        { 0x5e21a820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fcvtns s0,s1 A */
        { 0x5e21a820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fcvtns s0,s1 B */
        { 0x5e21a820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtns s0,s1 C */
        { 0x5e21a820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fcvtns s0,s1 D */
        { 0x5e21a820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fcvtns s0,s1 E */
        { 0x7e21a820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fcvtnu s0,s1 A */
        { 0x7e21a820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fcvtnu s0,s1 B */
        { 0x7e21a820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtnu s0,s1 C */
        { 0x7e21a820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fcvtnu s0,s1 D */
        { 0x7e21a820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fcvtnu s0,s1 E */
        { 0x5e61b820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* fcvtms d0,d1 A */
        { 0x5e61b820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* fcvtms d0,d1 B */
        { 0x5e61b820u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtms d0,d1 C */
        { 0x5e61b820u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* fcvtms d0,d1 D */
        { 0x5e61b820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* fcvtms d0,d1 E */
        { 0x5e21b820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* fcvtms s0,s1 A */
        { 0x5e21b820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* fcvtms s0,s1 B */
        { 0x5e21b820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtms s0,s1 C */
        { 0x5e21b820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* fcvtms s0,s1 D */
        { 0x5e21b820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* fcvtms s0,s1 E */
        { 0x5ee1b820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1 A */
        { 0x5ee1b820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1 B */
        { 0x5ee1b820u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1 C */
        { 0x5ee1b820u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1 D */
        { 0x5ee1b820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1 E */
        { 0x5e21d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1 A */
        { 0x5e21d820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1 B */
        { 0x5e21d820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1 C */
        { 0x5e21d820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1 D */
        { 0x5e21d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1 E */
        { 0x5e61d820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* scvtf d0,d1 A */
        { 0x5e61d820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* scvtf d0,d1 B */
        { 0x5e61d820u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf d0,d1 C */
        { 0x5e61d820u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* scvtf d0,d1 D */
        { 0x5e61d820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* scvtf d0,d1 E */
        { 0x7e61d820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xfff8000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL }, /* ucvtf d0,d1 A */
        { 0x7e61d820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x4000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf d0,d1 B */
        { 0x7e61d820u, 0x00000000u, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf d0,d1 C */
        { 0x7e61d820u, 0x00000000u, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000003ULL, 0x0000000000000000ULL }, /* ucvtf d0,d1 D */
        { 0x7e61d820u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL, 0x7ff0000000000000ULL, 0x0000000000000000ULL }, /* ucvtf d0,d1 E */
        { 0x7e21d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x00000000ffc00000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL }, /* ucvtf s0,s1 A */
        { 0x7e21d820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x0000000040000000ULL, 0x0000000000000000ULL }, /* ucvtf s0,s1 B */
        { 0x7e21d820u, 0x00000000u, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf s0,s1 C */
        { 0x7e21d820u, 0x00000000u, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0x0000000080000000ULL, 0x0000000000000000ULL }, /* ucvtf s0,s1 D */
        { 0x7e21d820u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL, 0x000000007f800000ULL, 0x0000000000000000ULL }, /* ucvtf s0,s1 E */
        { 0x4f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xffffffff00000010ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.4s,v1.4s,#4 A */
        { 0x4f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x7f7fffffc0000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.4s,v1.4s,#4 B */
        { 0x4f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x800000007fc00000ULL, 0x3fc0000000000100ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.4s,v1.4s,#4 C */
        { 0x6f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xffffffff00000010ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.4s,v1.4s,#4 A */
        { 0x6f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x7f7fffffc0000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.4s,v1.4s,#4 B */
        { 0x6f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x800000007fc00000ULL, 0x3fc0000000000100ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* ucvtf v0.4s,v1.4s,#4 C */
        { 0x4f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xffffffff00000010ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.4s,v1.4s,#4 A */
        { 0x4f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x7f7fffffc0000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.4s,v1.4s,#4 B */
        { 0x4f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x800000007fc00000ULL, 0x3fc0000000000100ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.4s,v1.4s,#4 C */
        { 0x6f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xffffffff00000010ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.4s,v1.4s,#4 A */
        { 0x6f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x7f7fffffc0000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.4s,v1.4s,#4 B */
        { 0x6f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x800000007fc00000ULL, 0x3fc0000000000100ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzu v0.4s,v1.4s,#4 C */
        { 0x0f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xffffffff00000010ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2s,v1.2s,#4 A */
        { 0x0f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x400000003f800000ULL, 0x7f7fffffc0000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2s,v1.2s,#4 B */
        { 0x0f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x800000007fc00000ULL, 0x3fc0000000000100ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2s,v1.2s,#4 C */
        { 0x4f7ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000010ULL, 0xffffffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2d,v1.2d,#4 A */
        { 0x4f7ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2d,v1.2d,#4 B */
        { 0x4f7ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf v0.2d,v1.2d,#4 C */
        { 0x4f7cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000010ULL, 0xffffffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.2d,v1.2d,#4 A */
        { 0x4f7cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.2d,v1.2d,#4 B */
        { 0x4f7cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x8000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs v0.2d,v1.2d,#4 C */
        { 0x5f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1,#4 A */
        { 0x5f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1,#4 B */
        { 0x5f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x000000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1,#4 C */
        { 0x5f3ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x00000000fffffff0ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf s0,s1,#4 D */
        { 0x5f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs s0,s1,#4 A */
        { 0x5f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x000000007f7fffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs s0,s1,#4 B */
        { 0x5f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x000000007fc00000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs s0,s1,#4 C */
        { 0x5f3cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x00000000fffffff0ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs s0,s1,#4 D */
        { 0x5f7ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf d0,d1,#4 A */
        { 0x5f7ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf d0,d1,#4 B */
        { 0x5f7ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf d0,d1,#4 C */
        { 0x5f7ce420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xffffffffffffff00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* scvtf d0,d1,#4 D */
        { 0x5f7cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1,#4 A */
        { 0x5f7cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fefffffffffffffULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1,#4 B */
        { 0x5f7cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7ff8000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1,#4 C */
        { 0x5f7cfc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xffffffffffffff00ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtzs d0,d1,#4 D */
        { 0x4f03f600u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmov v0.4s,#1.0 A */
        { 0x0f03f600u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmov v0.2s,#1.0 A */
        { 0x6f03f600u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmov v0.2d,#1.0 A */
        { 0x4f07f700u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmov v0.4s,#-1.5 A */
        { 0x0f07ff00u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmov v0.4h,#-1.5 A */
        { 0x4f02fc00u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmov v0.8h,#0.125 A */
        { 0x6f07f700u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fmov v0.2d,#-1.5 A */
        { 0x1e02f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000007ULL }, /* scvtf s0,w1,#2 7/4 */
        { 0x1e02f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000080000000ULL }, /* scvtf s0,w1,#2 -2^31/4 */
        { 0x1e02f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x000000007fffffffULL }, /* scvtf s0,w1,#2 max/4 */
        { 0x1e02f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x00000000ffffffffULL }, /* scvtf s0,w1,#2 -1/4 */
        { 0x9e02f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0xffffffffffffffffULL }, /* scvtf s0,x1,#2 -1/4 */
        { 0x9e02f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x7fffffffffffffffULL }, /* scvtf s0,x1,#2 max/4 */
        { 0x9e02f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000003ULL }, /* scvtf s0,x1,#2 3/4 */
        { 0x1e42f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000007ULL }, /* scvtf d0,w1,#2 7/4 */
        { 0x1e42f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000080000000ULL }, /* scvtf d0,w1,#2 -2^31/4 */
        { 0x9e420020u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0xffffffffffffffffULL }, /* scvtf d0,x1,#64 -1/2^64 */
        { 0x9e420020u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x7fffffffffffffffULL }, /* scvtf d0,x1,#64 max/2^64 */
        { 0x9e43f820u, 0x00000000u, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0xffffffffffffffffULL }, /* ucvtf d0,x1,#2 2^64/4 */
        { 0x1e18f820u, 0x00000000u, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0x000000003fc00000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs w0,s1,#2 1.5 */
        { 0x1e18f820u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs w0,s1,#2 -0.5 */
        { 0x1e18f820u, 0x00000000u, 0x000000004f000000ULL, 0x0000000000000000ULL, 0x000000004f000000ULL, 0x0000000000000000ULL, 0x000000004f000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs w0,s1,#2 2^31 */
        { 0x1e18f820u, 0x00000000u, 0x000000007fc00000ULL, 0x0000000000000000ULL, 0x000000007fc00000ULL, 0x0000000000000000ULL, 0x000000007fc00000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs w0,s1,#2 qnan */
        { 0x1e18f820u, 0x00000000u, 0x000000003dcccccdULL, 0x0000000000000000ULL, 0x000000003dcccccdULL, 0x0000000000000000ULL, 0x000000003dcccccdULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs w0,s1,#2 0.1 */
        { 0x1e58f820u, 0x00000000u, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs w0,d1,#2 1.5 */
        { 0x1e58f820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs w0,d1,#2 -0.5 */
        { 0x9e580020u, 0x00000000u, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs x0,d1,#64 1.0 */
        { 0x9e580020u, 0x00000000u, 0xbff0000000000000ULL, 0x0000000000000000ULL, 0xbff0000000000000ULL, 0x0000000000000000ULL, 0xbff0000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs x0,d1,#64 -1.0 */
        { 0x9e580020u, 0x00000000u, 0x3fe0000000000000ULL, 0x0000000000000000ULL, 0x3fe0000000000000ULL, 0x0000000000000000ULL, 0x3fe0000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzs x0,d1,#64 0.5 */
        { 0x9e59f820u, 0x00000000u, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0x3ff8000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzu x0,d1,#2 1.5 */
        { 0x9e59f820u, 0x00000000u, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0xbfe0000000000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzu x0,d1,#2 -0.5 */
        { 0x1e198020u, 0x00000000u, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzu w0,s1,#32 1.0 */
        { 0x1e198020u, 0x00000000u, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0x00000000bf000000ULL, 0x0000000000000000ULL, 0xdeadbeefdeadbeefULL, 0x0000000000000000ULL }, /* fcvtzu w0,s1,#32 -0.5 */
        { 0x6ea19820u, 0x00400000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4020000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frinti v0.4s 2.5 FPCR=RP */
        { 0x6e219820u, 0x00400000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4020000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintx v0.4s 2.5 FPCR=RP */
        { 0x4e218820u, 0x00400000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4020000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* frintn v0.4s 2.5 FPCR=RP */
        { 0x0e616820u, 0x00400000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000020000000ULL, 0x3ff0000000000001ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* fcvtn v0.2s FPCR=RP */
        { 0x4e62fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7ff0000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL },
        { 0x4ee2fc20u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0x7ff0000000000000ULL, 0x3ff0000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL },
        { 0x2e22d420u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x3f80000040000000ULL, 0x0000000000000000ULL, 0x4040000040800000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL },
        { 0x6ee19820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4004000000000000ULL, 0xbff8000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL },
        { 0x2ea1f820u, 0x00000000u, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x4080000080000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL },
    };
    for (unsigned i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        u64 g0 = cases[i].g0, g1 = cases[i].g1;
        struct vec v0 = { cases[i].v0lo, cases[i].v0hi };
        struct vec v1 = { cases[i].v1lo, cases[i].v1hi };
        struct vec v2 = { cases[i].v2lo, cases[i].v2hi };
        u32 fpsr = exec(cases[i].word, &v0, &v1, &v2, &g0, &g1, cases[i].fpcr);
        put_hex(i, 4);
        put_hex(cases[i].word, 8);
        put_hex(v0.lo, 16);
        put_hex(v0.hi, 16);
        put_hex(fpsr, 8);
        put_hex(g0, 16);
        { static const char nl = 10; sys3(64, 1, (i64)&nl, 1); }
    }
    run_fp16();
    return 0;
}

void _start(void) {
    sys_exit(run());
}
