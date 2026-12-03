/* Guest for tests/fp_trap.rs: floating-point operations that raise FPSR flags (or produce
 * NaNs the host defines differently) at every position translated code has: the first
 * operation of a block, inside a hot loop (a region), right before and after a call-out,
 * under each rounding mode and with FZ/DN set, in parallel threads, with a timer signal
 * interrupting the loops, and with a guest SIGFPE handler installed. Every result bit pattern
 * and every fetestexcept() value is printed or hashed; the output must not depend on the
 * engine. `storm N` runs a subnormal-heavy loop instead (every operation is tiny). */
#define _GNU_SOURCE
#include <arm_neon.h>
#include <fenv.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

static uint64_t du(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }
static uint32_t fu(float d) { uint32_t b; memcpy(&b, &d, 4); return b; }
static double ud(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }
static float uf(uint32_t b) { float d; memcpy(&d, &b, 4); return d; }
static uint64_t mix(uint64_t h, uint64_t v) { h ^= v; h *= 0x100000001b3ull; return h ^ (h >> 29); }
static int flags(void) { int f = fetestexcept(FE_ALL_EXCEPT); return f; }

/* Operand pairs chosen to hit every exception and the NaN rules. */
static const uint64_t DV[][2] = {
    {0x3ff0000000000000ull, 0x4008000000000000ull}, /* 1, 3: inexact divide */
    {0x3ff0000000000000ull, 0x0000000000000000ull}, /* 1, 0: divide by zero */
    {0x0000000000000000ull, 0x0000000000000000ull}, /* 0, 0: invalid divide */
    {0x7fe0000000000000ull, 0x7fe0000000000000ull}, /* overflow */
    {0x0010000000000000ull, 0x3fe0000000000000ull}, /* min normal * 0.5: exact subnormal */
    {0x0010000000000000ull, 0x3fefffffffffffffull}, /* rounds up to min normal: UF on Arm */
    {0x001fffffffffffffull, 0x3fe0000000000000ull}, /* tiny and inexact */
    {0x0000000000000001ull, 0x3fe0000000000000ull}, /* underflow to zero */
    {0x7ff0000000000000ull, 0x7ff0000000000000ull}, /* inf, inf: invalid subtract/divide */
    {0x7ff0000000000000ull, 0x0000000000000000ull}, /* inf * 0 */
    {0x7ff8000000000123ull, 0x7ff8000000000456ull}, /* two quiet NaNs */
    {0x7ff8000000000123ull, 0x7ff4000000000456ull}, /* quiet, signalling */
    {0x7ff4000000000123ull, 0x3ff0000000000000ull}, /* signalling NaN */
    {0xbff0000000000000ull, 0x3ff0000000000000ull}, /* -1: invalid sqrt */
    {0x0000000000000003ull, 0x0000000000000005ull}, /* subnormal operands, exact sum */
    {0x4000000000000000ull, 0x4010000000000000ull}, /* exact */
    {0x0010000000000001ull, 0x8010000000000000ull}, /* subnormal difference */
    {0x2000000000000000ull, 0x1ff0000000000001ull}, /* product near the underflow boundary */
};
static const uint32_t FV[][2] = {
    {0x3f800000u, 0x40400000u}, {0x3f800000u, 0x00000000u}, {0x00000000u, 0x00000000u},
    {0x7f000000u, 0x7f000000u}, {0x00800000u, 0x3f000000u}, {0x00800000u, 0x3f7fffffu},
    {0x00ffffffu, 0x3f000000u}, {0x00000001u, 0x3f000000u}, {0x7f800000u, 0x7f800000u},
    {0x7f800000u, 0x00000000u}, {0x7fc00123u, 0x7fc00456u}, {0x7fc00123u, 0x7fa00456u},
    {0x7fa00123u, 0x3f800000u}, {0xbf800000u, 0x3f800000u}, {0x00000003u, 0x00000005u},
    {0x40000000u, 0x40800000u}, {0x00800001u, 0x80800000u}, {0x20000000u, 0x1f800001u},
};
#define NV ((int)(sizeof DV / sizeof DV[0]))

static volatile double sink;
static __attribute__((noinline)) void callout(const char *what, uint64_t bits) {
    printf("%s %016llx f=%02x\n", what, (unsigned long long)bits, flags());
}

/* Each case in a block of its own (the calls end the block), the operation first. */
static __attribute__((noinline)) void one(int i) {
    volatile double a = ud(DV[i][0]), b = ud(DV[i][1]);
    volatile float fa = uf(FV[i][0]), fb = uf(FV[i][1]);
    feclearexcept(FE_ALL_EXCEPT);
    callout("d+", du(a + b)); callout("d-", du(a - b)); callout("d*", du(a * b));
    callout("d/", du(a / b)); callout("dq", du(__builtin_sqrt(a)));
    callout("f+", fu(fa + fb)); callout("f-", fu(fa - fb)); callout("f*", fu(fa * fb));
    callout("f/", fu(fa / fb)); callout("fq", fu(__builtin_sqrtf(fa)));
    feclearexcept(FE_ALL_EXCEPT);
    float64x2_t va = {a, b}, vb = {b, a};
    float32x4_t wa = {fa, fb, fa, 1.5f}, wb = {fb, fa, fa, 3.0f};
    float32x2_t xa = {fa, fb}, xb = {fb, fa};
    float64x2_t r1 = vaddq_f64(va, vb), r2 = vmulq_f64(va, vb), r3 = vdivq_f64(va, vb),
                r4 = vsqrtq_f64(va), r5 = vsubq_f64(va, vb);
    callout("vd", du(r1[0]) ^ du(r1[1]) * 3 ^ du(r2[0]) * 5 ^ du(r2[1]) * 7 ^ du(r3[0]) * 11 ^
                      du(r3[1]) * 13 ^ du(r4[0]) * 17 ^ du(r4[1]) * 19 ^ du(r5[0]) * 23);
    float32x4_t s1 = vaddq_f32(wa, wb), s2 = vmulq_f32(wa, wb), s3 = vdivq_f32(wa, wb),
                s4 = vsqrtq_f32(wa);
    uint64_t h = 0;
    for (int k = 0; k < 4; k++) h = mix(mix(mix(mix(h, fu(s1[k])), fu(s2[k])), fu(s3[k])), fu(s4[k]));
    callout("vf", h);
    float32x2_t t1 = vadd_f32(xa, xb), t2 = vmul_f32(xa, xb), t3 = vdiv_f32(xa, xb),
                t4 = vsqrt_f32(xa);
    h = 0;
    for (int k = 0; k < 2; k++) h = mix(mix(mix(mix(h, fu(t1[k])), fu(t2[k])), fu(t3[k])), fu(t4[k]));
    callout("v2", h);
}

/* A hot loop (it becomes a region): mostly quiet arithmetic, with a flag-raising pair every
 * `period` iterations, the flags sampled and cleared now and then. */
static __attribute__((noinline)) uint64_t hot(int rounds, int period, uint64_t seed) {
    uint64_t h = seed;
    double acc = 1.0, x = 1.0 + (double)(seed & 7) / 16.0;
    float facc = 1.0f, fx = 1.25f;
    for (int i = 0; i < rounds; i++) {
        int j = i % period == 0 ? (int)((unsigned)(i / period + (int)seed) % (unsigned)NV) : 15;
        double a = ud(DV[j][0]), b = ud(DV[j][1]);
        float fa = uf(FV[j][0]), fb = uf(FV[j][1]);
        acc = acc * x + 0.125;
        if (acc > 1e6) acc = acc / 1048576.0;
        facc = facc * fx + 0.5f;
        if (facc > 1e4f) facc = facc / 16384.0f;
        double r = a * b, q = a / b, d = a - b, t = __builtin_sqrt(a) + acc;
        float g = fa * fb, k = fa / fb, m = fa + fb, n = __builtin_sqrtf(fa) + facc;
        h = mix(mix(mix(mix(h, du(r)), du(q)), du(d)), du(t));
        h = mix(mix(mix(mix(h, fu(g)), fu(k)), fu(m)), fu(n));
        if (i % 97 == 0) { h = mix(h, (uint64_t)flags()); }
        if (i % 389 == 0) feclearexcept(FE_ALL_EXCEPT);
    }
    return mix(h, (uint64_t)flags());
}

static void set_fpcr(uint64_t v) { __asm__ volatile("msr fpcr, %0" : : "r"(v)); }
static uint64_t get_fpcr(void) { uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }

static void *worker(void *arg) {
    uint64_t seed = (uint64_t)(uintptr_t)arg;
    feclearexcept(FE_ALL_EXCEPT);
    return (void *)(uintptr_t)hot(40000, 7 + (int)seed, seed);
}

static volatile sig_atomic_t ticks, fpe_seen;
static void on_tick(int signo) {
    (void)signo;
    /* Raise flags inside the handler: sigreturn restores the interrupted FPSR. */
    volatile double z = 0.0, o = 1.0;
    sink = o / z + z / z + o / 3.0;
    ticks++;
}
static void on_fpe(int signo, siginfo_t *info, void *uc) {
    (void)uc;
    fpe_seen = signo * 1000 + (info->si_code <= 0 ? 0 : info->si_code);
}

static int storm(long n) {
    volatile double tiny = 4e-320, third = 1.0 / 3.0;
    volatile float ftiny = 1e-42f;
    double s = 0, p = 1.0;
    float fs = 0;
    sink = third * third;
    for (long i = 0; i < n; i++) {
        s += tiny;
        if (s > 1e-310) s = 0;
        fs += ftiny;
        if (fs > 1e-39f) fs = 0;
        p = p * 0.5;
        if (p < 1e-300) p = tiny * 1e10;
    }
    printf("storm %016llx %08x %016llx f=%02x\n", (unsigned long long)du(s), fu(fs),
           (unsigned long long)du(p), flags());
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 2 && !strcmp(argv[1], "storm")) return storm(atol(argv[2]));
    setvbuf(stdout, NULL, _IOFBF, 1 << 16);
    for (int i = 0; i < NV; i++) one(i);

    feclearexcept(FE_ALL_EXCEPT);
    printf("hot %016llx\n", (unsigned long long)hot(120000, 11, 1));
    printf("hot %016llx\n", (unsigned long long)hot(120000, 1, 2));
    printf("hot %016llx\n", (unsigned long long)hot(120000, 100000, 3));

    static const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (int m = 0; m < 4; m++) {
        fesetround(modes[m]);
        feclearexcept(FE_ALL_EXCEPT);
        printf("round %d %016llx\n", m, (unsigned long long)hot(20000, 5, 4));
        one(0); one(5); one(6);
    }
    fesetround(FE_TONEAREST);
    for (int m = 0; m < 3; m++) {
        uint64_t bits = m == 0 ? 1ull << 24 : m == 1 ? 1ull << 25 : 3ull << 24; /* FZ, DN, both */
        set_fpcr(bits);
        feclearexcept(FE_ALL_EXCEPT);
        uint64_t h = hot(20000, 3, 5);
        one(4); one(10); one(14);
        uint64_t back = get_fpcr();
        set_fpcr(0);
        printf("fpcr %d %016llx %llx\n", m, (unsigned long long)h, (unsigned long long)back);
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fpe;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGFPE, &sa, NULL);
    feclearexcept(FE_ALL_EXCEPT);
    uint64_t h = hot(30000, 2, 6); /* exceptions do not reach the guest handler */
    printf("guest-handler %016llx seen=%d\n", (unsigned long long)h, (int)fpe_seen);
    raise(SIGFPE);
    printf("raise seen=%d\n", (int)fpe_seen);
    fpe_seen = 0;
    kill(getpid(), SIGFPE);
    printf("kill seen=%d\n", (int)fpe_seen);
    one(2);
    signal(SIGFPE, SIG_IGN);
    kill(getpid(), SIGFPE);
    h = hot(30000, 2, 7);
    printf("ignored %016llx\n", (unsigned long long)h);
    signal(SIGFPE, SIG_DFL);

    /* The timer section runs before any thread exists. */
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_tick;
    sigaction(SIGALRM, &sa, NULL);
    struct itimerval it = {{0, 500}, {0, 500}};
    setitimer(ITIMER_REAL, &it, NULL);
    feclearexcept(FE_ALL_EXCEPT);
    h = 0;
    for (int r = 0; r < 6 || (ticks < 20 && r < 400); r++) h = mix(h, hot(50000, 13, 8));
    /* The number of rounds depends on timing; fold only the first six. */
    memset(&it, 0, sizeof it);
    setitimer(ITIMER_REAL, &it, NULL);
    feclearexcept(FE_ALL_EXCEPT);
    uint64_t fixed = 0;
    it.it_interval.tv_usec = it.it_value.tv_usec = 300;
    setitimer(ITIMER_REAL, &it, NULL);
    for (int r = 0; r < 6; r++) fixed = mix(fixed, hot(50000, 13, 9 + (uint64_t)r));
    memset(&it, 0, sizeof it);
    setitimer(ITIMER_REAL, &it, NULL);
    printf("signals %016llx ticks=%d\n", (unsigned long long)fixed, ticks > 0);
    pthread_t th[4];
    for (uintptr_t i = 0; i < 4; i++) pthread_create(&th[i], NULL, worker, (void *)(i + 1));
    for (int i = 0; i < 4; i++) {
        void *r;
        pthread_join(th[i], &r);
        printf("thread %d %016llx\n", i, (unsigned long long)(uintptr_t)r);
    }

    (void)h;
    printf("final f=%02x\n", flags());
    return 0;
}
