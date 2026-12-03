// Async signal delivery into a hot loop.
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <ucontext.h>

#define K 1000000000ULL
#define WANT 20

static volatile int signals;
static volatile int bad_invariant, bad_flags, bad_vector, seen_bne;
extern char loop_bne[];

static struct fpsimd_context *find_fpsimd(ucontext_t *uc) {
    struct _aarch64_ctx *ctx = (struct _aarch64_ctx *)uc->uc_mcontext.__reserved;
    while (ctx->magic != 0) {
        if (ctx->magic == FPSIMD_MAGIC) return (struct fpsimd_context *)ctx;
        ctx = (struct _aarch64_ctx *)((char *)ctx + ctx->size);
    }
    return 0;
}

static void on_alarm(int signo, siginfo_t *info, void *raw) {
    (void)signo; (void)info;
    ucontext_t *uc = raw;
    mcontext_t *mc = &uc->uc_mcontext;
    uint64_t a = mc->regs[19], b = mc->regs[20];
    // x19 counts up and x20 counts down; between the two updates the sum is K + 1.
    if (a + b != K && a + b != K + 1) bad_invariant++;
    struct fpsimd_context *fp = find_fpsimd(uc);
    if (fp) {
        uint64_t lane0 = (uint64_t)fp->vregs[2];
        // v2.d[0] is incremented right after x19, so it trails it by at most one.
        if (lane0 != a && lane0 + 1 != a) bad_vector++;
    } else {
        bad_vector++;
    }
    if (mc->pc == (uint64_t)loop_bne) {
        // Between CMP x19, x23 and B.NE the flags describe that comparison.
        int z = (mc->pstate >> 30) & 1;
        int c = (mc->pstate >> 29) & 1;
        if (z != (a == mc->regs[23]) || c != (a >= mc->regs[23])) bad_flags++;
        seen_bne++;
    }
    // The handler owns x22: the loop never writes it, so the resumed loop must see the edit.
    mc->regs[22] += 1;
    signals++;
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_alarm;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGALRM, &sa, 0);
    struct itimerval it = {{0, 2000}, {0, 2000}};
    setitimer(ITIMER_REAL, &it, 0);
    uint64_t x22 = 0, iters = 0;
    register uint64_t limit __asm__("x23") = ~0ULL;
    __asm__ volatile(
        "mov x19, #0\n"
        "mov x20, #0xca00\n"
        "movk x20, #0x3b9a, lsl #16\n" // x20 = K
        "mov x22, #0\n"
        "movi v2.2d, #0\n"
        "mov x9, #1\n"
        "dup v3.2d, x9\n"
        "1:\n"
        "add x19, x19, #1\n"
        "add v2.2d, v2.2d, v3.2d\n"
        "sub x20, x20, #1\n"
        "ldr w10, [%[sig]]\n"
        "cmp w10, %[want]\n"
        "b.ge 2f\n"
        "cmp x19, x23\n"
        ".globl loop_bne\n"
        "loop_bne: b.ne 1b\n"
        "2:\n"
        "mov %[x22], x22\n"
        "mov %[iters], x19\n"
        : [x22] "=r"(x22), [iters] "=r"(iters), "+r"(limit)
        : [sig] "r"(&signals), [want] "i"(WANT)
        : "x9", "x10", "x19", "x20", "x22", "v2", "v3", "memory", "cc");
    struct itimerval off = {{0, 0}, {0, 0}};
    setitimer(ITIMER_REAL, &off, 0);
    printf("signals=%d x22_match=%d invariant_bad=%d vector_bad=%d flags_bad=%d loop_ran=%d\n",
           signals, x22 == (uint64_t)signals, bad_invariant, bad_vector, bad_flags, iters > 0);
    return 0;
}
