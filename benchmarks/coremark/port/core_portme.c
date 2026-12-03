/* rox freestanding CoreMark port. */
#include "coremark.h"
#include "core_portme.h"

#if VALIDATION_RUN
volatile ee_s32 seed1_volatile = 0x3415;
volatile ee_s32 seed2_volatile = 0x3415;
volatile ee_s32 seed3_volatile = 0x66;
#endif
#if PERFORMANCE_RUN
volatile ee_s32 seed1_volatile = 0x0;
volatile ee_s32 seed2_volatile = 0x0;
volatile ee_s32 seed3_volatile = 0x66;
#endif
#if PROFILE_RUN
volatile ee_s32 seed1_volatile = 0x8;
volatile ee_s32 seed2_volatile = 0x8;
volatile ee_s32 seed3_volatile = 0x8;
#endif
volatile ee_s32 seed4_volatile = ITERATIONS;
#ifndef ROX_SEED5
#define ROX_SEED5 0
#endif
volatile ee_s32 seed5_volatile = ROX_SEED5;

ee_u32 default_num_contexts = 1;

/* The native x86-64 build (`cargo xtask coremark --native`) is the "% of native" baseline. */
#ifdef __x86_64__
#define NR_CLOCK_GETTIME 228
static long sys_call3(long nr, long a, long b, long c) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(nr), "D"(a), "S"(b), "d"(c) : "rcx", "r11", "memory");
    return r;
}
#else
#define NR_CLOCK_GETTIME 113
static long sys_call3(long nr, long a, long b, long c) {
    register long x8 __asm__("x8") = nr;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}
#endif

#if defined(ROX_NO_CLOCK) || defined(ROX_CLOCK_CALL_ONLY)
static unsigned long now_millis(void) {
#ifdef ROX_CLOCK_CALL_ONLY
    struct timespec { long sec; long nsec; } ts;
    sys_call3(NR_CLOCK_GETTIME, 1, (long)&ts, 0);
#endif
    return 0;
}
#else
static unsigned long now_millis(void) {
    struct timespec {
        long sec;
        long nsec;
    } ts;
    /* __NR_clock_gettime, CLOCK_MONOTONIC = 1 */
    long r = sys_call3(NR_CLOCK_GETTIME, 1, (long)&ts, 0);
    if (r < 0) return 0;
    return (unsigned long)ts.sec * 1000ul + (unsigned long)(ts.nsec / 1000000);
}
#endif

void start_time(void) {
    static unsigned long start;
    start = now_millis();
    (void)start;
    /* Store in a file-scope variable so stop_time can see it. */
    extern volatile unsigned long rox_coremark_start;
    rox_coremark_start = start;
}

volatile unsigned long rox_coremark_start;
unsigned long rox_coremark_stop;

#define EE_TICKS_PER_SEC 1000u

void stop_time(void) {
    rox_coremark_stop = now_millis();
}

CORE_TICKS get_time(void) {
    return (CORE_TICKS)(rox_coremark_stop - rox_coremark_start);
}

secs_ret time_in_secs(CORE_TICKS ticks) {
#if HAS_FLOAT
    return ((double)ticks) / (double)EE_TICKS_PER_SEC;
#else
    return (secs_ret)(ticks / EE_TICKS_PER_SEC);
#endif
}

void portable_init(core_portable *p, int *argc, char *argv[]) {
    (void)argc;
    (void)argv;
    if (sizeof(ee_ptr_int) != sizeof(ee_u8 *)) {
        ee_printf("ERROR! ee_ptr_int is not pointer-sized\n");
    }
    if (sizeof(ee_u32) != 4) {
        ee_printf("ERROR! ee_u32 is not 32 bits\n");
    }
    p->portable_id = 1;
}

void portable_fini(core_portable *p) {
    p->portable_id = 0;
}
