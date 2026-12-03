// SVE contiguous LD1D/ST1D faults (run with --persona=sve; qemu-aarch64 -cpu max).
// Built separately by rox-cli's sve_segv test with -march=armv8-a+sve; not an e2e fixture.
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define PAGE 4096UL
#define PAGES 16

static volatile int faults;
static volatile int last_code;
static volatile uintptr_t last_addr;
static volatile int jump;
static sigjmp_buf jump_buf;

static void handler(int signo, siginfo_t *info, void *uc) {
    (void)signo;
    (void)uc;
    faults++;
    last_code = info->si_code;
    last_addr = (uintptr_t)info->si_addr;
    if (jump) {
        siglongjmp(jump_buf, 1);
    }
    mprotect((void *)(last_addr & ~(PAGE - 1)), PAGE, PROT_READ | PROT_WRITE);
}

// Sum 64-bit words with LD1D, vector length agnostic (n is a multiple of 32 words).
__attribute__((noinline)) static uint64_t sve_sum(const uint64_t *p, uint64_t n) {
    uint64_t sum;
    __asm__ volatile("mov x9, #0\n"
                     "ptrue p0.d\n"
                     "mov z1.d, #0\n"
                     "1:\n"
                     "ld1d {z0.d}, p0/z, [%1, x9, lsl #3]\n"
                     "add z1.d, z1.d, z0.d\n"
                     "incd x9\n"
                     "cmp x9, %2\n"
                     "b.lo 1b\n"
                     "uaddv d2, p0, z1.d\n"
                     "fmov %0, d2\n"
                     : "=r"(sum)
                     : "r"(p), "r"(n)
                     : "x9", "p0", "z0", "z1", "z2", "memory", "cc");
    return sum;
}

// Fill 64-bit words with ST1D of a counter vector.
__attribute__((noinline)) static void sve_fill(uint64_t *p, uint64_t n, uint64_t seed) {
    __asm__ volatile("mov x9, #0\n"
                     "ptrue p0.d\n"
                     "index z0.d, %2, #1\n"
                     "1:\n"
                     "st1d {z0.d}, p0, [%0, x9, lsl #3]\n"
                     "incd z0.d\n"
                     "incd x9\n"
                     "cmp x9, %1\n"
                     "b.lo 1b\n"
                     :
                     : "r"(p), "r"(n), "r"(seed)
                     : "x9", "p0", "z0", "memory", "cc");
}

static const char *code_name(int code) {
    return code == SEGV_MAPERR ? "MAPERR" : code == SEGV_ACCERR ? "ACCERR" : "other";
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigaction(SIGSEGV, &sa, 0);

    uint64_t words = PAGES * PAGE / 8;
    uint64_t *p = mmap(0, PAGES * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    for (uint64_t i = 0; i < words; i++) {
        p[i] = i * 3 + 1;
    }
    uint64_t want = 0;
    for (int r = 0; r < 50; r++) {
        want += sve_sum(p, words);
    }
    for (int pg = 2; pg < PAGES; pg += 4) {
        mprotect((char *)p + pg * PAGE, PAGE, PROT_NONE);
    }
    uint64_t got = 0;
    for (int r = 0; r < 50; r++) {
        got += sve_sum(p, words);
    }
    printf("sve-ld1d: faults=%d code=%s last=+%#lx match=%d\n", faults, code_name(last_code),
           (unsigned long)(last_addr - (uintptr_t)p), got == want);
    faults = 0;

    for (int r = 0; r < 50; r++) {
        sve_fill(p, words, r);
    }
    for (int pg = 1; pg < PAGES; pg += 4) {
        mprotect((char *)p + pg * PAGE, PAGE, PROT_READ);
    }
    sve_fill(p, words, 1000);
    int ok = 1;
    for (uint64_t i = 0; i < words; i++) {
        ok &= p[i] == 1000 + i;
    }
    printf("sve-st1d: faults=%d code=%s last=+%#lx data=%d\n", faults, code_name(last_code),
           (unsigned long)(last_addr - (uintptr_t)p), ok);
    faults = 0;

    munmap((char *)p + 8 * PAGE, PAGE);
    jump = 1;
    long done = 0;
    if (sigsetjmp(jump_buf, 1) == 0) {
        sve_sum(p, words);
        done = 1;
    }
    printf("sve-unmapped: faults=%d code=%s last=+%#lx done=%ld\n", faults, code_name(last_code),
           (unsigned long)(last_addr - (uintptr_t)p), done);
    return 0;
}
