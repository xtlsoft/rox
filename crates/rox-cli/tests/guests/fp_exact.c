/* Guest for tests/fp_exact.rs: scalar and vector FADD/FSUB/FMUL/FDIV/FSQRT/FABS/FNEG over
 * boundary-rich random operands (zeros, infinities, quiet and signalling NaNs, subnormals,
 * the smallest normals, results at the underflow and overflow thresholds), hashing every
 * result bit pattern together with the fetestexcept() flags. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <fenv.h>
#include <math.h>
#include <arm_neon.h>
static uint64_t s = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void){ s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static double mkd(void){
    static const uint64_t sp[] = {0,0x8000000000000000ull,0x7ff0000000000000ull,0xfff0000000000000ull,
        0x7ff8000000000000ull,0x7ff4000000000001ull,0x0010000000000000ull,0x000fffffffffffffull,1,
        0x7fefffffffffffffull,0x3ff0000000000000ull,0x0020000000000000ull,0x1ff0000000000000ull,0x5fe0000000000000ull};
    uint64_t r = rnd(), b;
    if (r % 5 == 0) b = sp[(r >> 8) % 14] ^ ((r >> 20 & 1) << 63);
    else if (r % 5 == 1) { b = rnd(); b = (b & 0x800fffffffffffffull) | ((uint64_t)((r >> 8) % 6 + (r & 0x100000 ? 0x7f9 : 0)) << 52); }
    else if (r % 5 == 2) { b = rnd(); b = (b & 0x800fffffffffffffull) | ((uint64_t)(0x1fe + (r >> 8) % 5) << 52); }
    else b = rnd();
    double d; memcpy(&d, &b, 8); return d;
}
static float mkf(void){
    static const uint32_t sp[] = {0,0x80000000u,0x7f800000u,0xff800000u,0x7fc00000u,0x7fa00001u,0x00800000u,0x007fffffu,1,
        0x7f7fffffu,0x3f800000u,0x01000000u,0x1f800000u,0x5f000000u};
    uint64_t r = rnd(); uint32_t b;
    if (r % 5 == 0) b = sp[(r >> 8) % 14] ^ ((uint32_t)(r >> 20 & 1) << 31);
    else if (r % 5 == 1) { b = (uint32_t)rnd(); b = (b & 0x807fffffu) | ((uint32_t)((r >> 8) % 6 + (r & 0x100000 ? 0xf9 : 0)) << 23); }
    else if (r % 5 == 2) { b = (uint32_t)rnd(); b = (b & 0x807fffffu) | ((uint32_t)(0x3e + (r >> 8) % 5) << 23); }
    else b = (uint32_t)rnd();
    float f; memcpy(&f, &b, 4); return f;
}
static uint64_t du(double d){ uint64_t b; memcpy(&b,&d,8); return b; }
static uint32_t fu(float d){ uint32_t b; memcpy(&b,&d,4); return b; }
int main(void){
    uint64_t h = 0; int i;
    volatile double a, b; volatile float fa, fb;
    for (i = 0; i < 60000; i++) {
        a = mkd(); b = mkd(); fa = mkf(); fb = mkf();
        if ((i & 7) == 0) feclearexcept(FE_ALL_EXCEPT);
        double r1 = a + b, r2 = a - b, r3 = a * b, r4 = a / b, r5 = __builtin_sqrt(a);
        float g1 = fa + fb, g2 = fa - fb, g3 = fa * fb, g4 = fa / fb, g5 = __builtin_sqrtf(fa);
        float32x4_t va = {fa, fb, (float)a, g1}, vb = {fb, fa, g3, (float)b};
        float32x4_t v1 = vaddq_f32(va, vb), v2 = vmulq_f32(va, vb), v3 = vdivq_f32(va, vb), v4 = vsubq_f32(va, vb), v5 = vsqrtq_f32(va);
        float64x2_t wa = {a, b}, wb = {b, r3};
        float64x2_t w1 = vaddq_f64(wa, wb), w2 = vmulq_f64(wa, wb), w3 = vdivq_f64(wa, wb), w5 = vsqrtq_f64(wa);
#ifdef NO_FLAGS
        int ex = 0;
#else
        int ex = fetestexcept(FE_ALL_EXCEPT);
#endif
        uint64_t x = du(r1) ^ du(r2) * 3 ^ du(r3) * 5 ^ du(r4) * 7 ^ du(r5) * 11 ^ du(-r1) ^ du(__builtin_fabs(r2)) * 13;
        x ^= (uint64_t)fu(g1) << 1 ^ (uint64_t)fu(g2) << 9 ^ (uint64_t)fu(g3) << 17 ^ (uint64_t)fu(g4) << 25 ^ (uint64_t)fu(g5) << 31;
        uint32_t t[4]; uint64_t u[2];
        vst1q_u32(t, vreinterpretq_u32_f32(v1)); x ^= t[0] + 3ull*t[1] + 5ull*t[2] + 7ull*t[3];
        vst1q_u32(t, vreinterpretq_u32_f32(v2)); x ^= (t[0] + 3ull*t[1] + 5ull*t[2] + 7ull*t[3]) << 7;
        vst1q_u32(t, vreinterpretq_u32_f32(v3)); x ^= (t[0] + 3ull*t[1] + 5ull*t[2] + 7ull*t[3]) << 13;
        vst1q_u32(t, vreinterpretq_u32_f32(v4)); x ^= (t[0] + 3ull*t[1] + 5ull*t[2] + 7ull*t[3]) << 19;
        vst1q_u32(t, vreinterpretq_u32_f32(v5)); x ^= (t[0] + 3ull*t[1] + 5ull*t[2] + 7ull*t[3]) << 23;
        vst1q_u64(u, vreinterpretq_u64_f64(w1)); x ^= u[0] + 3*u[1];
        vst1q_u64(u, vreinterpretq_u64_f64(w2)); x ^= (u[0] + 3*u[1]) << 3;
        vst1q_u64(u, vreinterpretq_u64_f64(w3)); x ^= (u[0] + 3*u[1]) << 5;
        vst1q_u64(u, vreinterpretq_u64_f64(w5)); x ^= (u[0] + 3*u[1]) << 11;
        h = (h ^ x ^ (uint64_t)ex << 56) * 0x100000001b3ull;
        if (i % 10000 == 0) printf("%d %016llx ex=%x\n", i, (unsigned long long)h, ex);
    }
    printf("final %016llx\n", (unsigned long long)h);
    return 0;
}
