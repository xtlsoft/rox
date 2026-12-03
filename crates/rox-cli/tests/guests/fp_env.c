/* The guest FP environment: FPCR read-back and FPSR/FPCR/V across asynchronous signals.
 *
 *   fp_env fpcr     every FPCR write read back (the trap enables are RES0, as on qemu)
 *   fp_env sig      a thread is created and joined, then a 500us SIGALRM timer interrupts
 *                   an FP loop that reads FPSR inline; the handler raises flags, flips the
 *                   rounding mode and clobbers the caller-saved V registers, all of which
 *                   sigreturn must undo. The output is deterministic. */
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>

static inline uint64_t rd_fpsr(void) { uint64_t v; __asm__ volatile("mrs %0, fpsr" : "=r"(v)); return v; }
static inline void wr_fpsr(uint64_t v) { __asm__ volatile("msr fpsr, %0" ::"r"(v)); }
static inline uint64_t rd_fpcr(void) { uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }
static inline void wr_fpcr(uint64_t v) { __asm__ volatile("msr fpcr, %0" ::"r"(v)); }

static volatile int hits;

static void handler(int sig) {
    (void)sig;
    volatile double one = 1.0, zero = 0.0, big = 1e308, r;
    r = one / zero;
    r = big * big;
    (void)r;
    wr_fpcr(rd_fpcr() ^ (3u << 22));
    __asm__ volatile("movi v0.2d,#0\n movi v1.2d,#0\n movi v2.2d,#0\n movi v3.2d,#0\n"
                     "movi v4.2d,#0\n movi v5.2d,#0\n movi v6.2d,#0\n movi v7.2d,#0\n"
                     "movi v16.2d,#0\n movi v17.2d,#0\n movi v18.2d,#0\n movi v19.2d,#0\n"
                     "movi v20.2d,#0\n movi v21.2d,#0\n movi v22.2d,#0\n movi v23.2d,#0\n"
                     "movi v24.2d,#0\n movi v25.2d,#0\n movi v26.2d,#0\n movi v27.2d,#0\n"
                     "movi v28.2d,#0\n movi v29.2d,#0\n movi v30.2d,#0\n movi v31.2d,#0\n" ::
                         : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18",
                           "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
                           "v29", "v30", "v31");
    hits++;
}

static void *thread(void *arg) { return arg; }

static int fpcr_case(void) {
    static const uint64_t values[] = {0x1f00, 0x9f00, 0x8000, 0x100, 0x3c00000, 0x1000000,
                                      0x2000000, 0x80000, 0x7ffffff, 0xffffffffull, 0x4, 0x2, 0x1};
    for (unsigned i = 0; i < sizeof values / sizeof *values; i++) {
        wr_fpcr(values[i]);
        uint64_t back = rd_fpcr();
        wr_fpcr(0);
        printf("fpcr %llx -> %llx\n", (unsigned long long)values[i], (unsigned long long)back);
    }
    return 0;
}

static int sig_case(void) {
    pthread_t t;
    pthread_create(&t, 0, thread, 0);
    pthread_join(t, 0);
    signal(SIGALRM, handler);
    struct itimerval it = {{0, 500}, {0, 500}};
    setitimer(ITIMER_REAL, &it, 0);
    double acc = 0, acc2 = 1.0;
    uint64_t fx = 0, sum = 0, badcr = 0, cr0 = rd_fpcr();
    wr_fpsr(0);
    for (long i = 0; i < 6000000; i++) {
        double x = (double)(i & 1023) + 0.5;
        acc += x / 3.0;
        acc2 = acc2 * 1.0000001 + x * 1e-9;
        if ((i & 63) == 0) {
            volatile double zz = (double)(i & 64);
            volatile double q = x / zz;
            volatile double tiny = 1e-300 * (x * 1e-10);
            acc2 += (q > 1e300) + (tiny != 0);
        }
        uint64_t f = rd_fpsr();
        fx = fx * 31 + f;
        if ((i & 255) == 0) {
            sum += f;
            wr_fpsr(0);
        }
        if (rd_fpcr() != cr0) {
            badcr++;
            wr_fpcr(cr0);
        }
    }
    struct itimerval off = {{0, 0}, {0, 0}};
    setitimer(ITIMER_REAL, &off, 0);
    printf("acc=%.6f acc2=%.9g fx=%llx sum=%llx badcr=%llu\n", acc, acc2, (unsigned long long)fx,
           (unsigned long long)sum, (unsigned long long)badcr);
    fprintf(stderr, "hits=%d\n", hits);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "fpcr") == 0)
        return fpcr_case();
    if (argc > 1 && strcmp(argv[1], "sig") == 0)
        return sig_case();
    fprintf(stderr, "usage: fp_env fpcr|sig\n");
    return 2;
}
