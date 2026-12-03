// Guest SIGSEGV delivery: a SA_SIGINFO handler must see the exact faulting address, si_code and
// register state, and must be able to either siglongjmp out or repair the page and return so
// the faulting instruction re-executes. Guest JITs (V8, the JVM) depend on exactly this.
//
// Every case runs in each tier; the loops are hot enough for the T1 dispatcher to translate
// them (superblocks, loop registers), so a fault in translated code is covered as well as a
// fault in the interpreter. All output is relative to the mapping base so it is deterministic.
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#define PAGE 4096UL

enum mode { MODE_JUMP, MODE_FIX, MODE_SKIP };

static sigjmp_buf jump_buf;
static volatile int mode;
static volatile int faults;
static volatile int last_code;
static volatile int last_signo;
static volatile uintptr_t last_addr;
static volatile uintptr_t fix_prot = PROT_READ | PROT_WRITE;
// For MODE_SKIP: the instruction the handler expects, the register values it checks and the
// value it plants in x0 before stepping over the instruction.
static volatile uintptr_t skip_pc;
static volatile uint64_t skip_regs_ok;
static volatile uint64_t skip_x0_seen;

extern char ucx_load[], ucx_load_end[], post_load[], pre_load[], ldp_alias[], st_pair[];

static void handler(int signo, siginfo_t *info, void *raw) {
    ucontext_t *uc = raw;
    faults++;
    last_signo = signo;
    last_code = info->si_code;
    last_addr = (uintptr_t)info->si_addr;
    if (mode == MODE_JUMP) {
        siglongjmp(jump_buf, 1);
    }
    if (mode == MODE_SKIP) {
        mcontext_t *mc = &uc->uc_mcontext;
        uint64_t ok = mc->pc == skip_pc;
        for (int r = 9; r <= 15; r++) {
            ok = ok && mc->regs[r] == 0x1111111111111111ULL * (uint64_t)(r - 8);
        }
        skip_regs_ok = ok;
        skip_x0_seen = mc->regs[0];
        mc->regs[0] = 0x1234;
        mc->pc += 4;
        return;
    }
    uintptr_t page = last_addr & ~(PAGE - 1);
    mprotect((void *)page, PAGE, fix_prot);
}

static void install(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, 0);
    sigaction(SIGBUS, &sa, 0);
}

static const char *code_name(int code) {
    switch (code) {
    case SEGV_MAPERR: return "MAPERR";
    case SEGV_ACCERR: return "ACCERR";
    default: return "other";
    }
}

static void report(const char *name, uintptr_t base, long value) {
    printf("%s: faults=%d sig=%d code=%s addr=+%#lx value=%ld\n", name, faults, last_signo,
           code_name(last_code), (unsigned long)(last_addr - base), value);
    faults = 0;
    last_code = 0;
    last_signo = 0;
    last_addr = base;
}

static unsigned char *map(unsigned long pages) {
    void *p = mmap(0, pages * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        printf("mmap failed\n");
        _exit(2);
    }
    return p;
}

// (a) Load and store through an unmapped pointer; the handler jumps out.
static void case_unmapped(void) {
    unsigned char *p = map(2);
    munmap(p + PAGE, PAGE);
    volatile long *bad = (volatile long *)(p + PAGE + 0x18);
    long value = -1;
    mode = MODE_JUMP;
    if (sigsetjmp(jump_buf, 1) == 0) {
        value = *bad;
    }
    report("unmapped-load", (uintptr_t)p, value);
    if (sigsetjmp(jump_buf, 1) == 0) {
        *bad = 7;
    }
    report("unmapped-store", (uintptr_t)p, value);
    munmap(p, PAGE);
}

// (b) Store to a PROT_READ page; the handler makes it writable and the store re-executes.
static void case_readonly(void) {
    unsigned char *p = map(1);
    p[0x40] = 1;
    mprotect(p, PAGE, PROT_READ);
    mode = MODE_FIX;
    *(volatile long *)(p + 0x48) = 4242;
    report("readonly-store", (uintptr_t)p, *(long *)(p + 0x48) + p[0x40]);
    munmap(p, PAGE);
}

// (c) A PROT_NONE page: the load faults with ACCERR, the handler repairs it and returns.
static void case_prot_none(void) {
    unsigned char *p = map(1);
    *(long *)(p + 0x100) = 99;
    mprotect(p, PAGE, PROT_NONE);
    mode = MODE_FIX;
    long value = *(volatile long *)(p + 0x100);
    report("protnone-load", (uintptr_t)p, value);
    munmap(p, PAGE);
}

// The handler inspects and edits the interrupted context: x9..x15 hold known values, the PC
// must be the faulting LDR, and the handler steps over it with x0 = 0x1234.
__attribute__((noinline)) static uint64_t ucontext_load(volatile uint64_t *addr) {
    register uint64_t x0 __asm__("x0") = (uint64_t)addr;
    __asm__ volatile(
        "mov x9, #0x1111111111111111\n"
        "add x10, x9, x9\n"
        "add x11, x10, x9\n"
        "add x12, x11, x9\n"
        "add x13, x12, x9\n"
        "add x14, x13, x9\n"
        "add x15, x14, x9\n"
        ".globl ucx_load\n"
        "ucx_load: ldr x0, [x0]\n"
        ".globl ucx_load_end\n"
        "ucx_load_end:\n"
        : "+r"(x0)
        :
        : "x9", "x10", "x11", "x12", "x13", "x14", "x15", "memory");
    return x0;
}

static void case_ucontext(void) {
    unsigned char *p = map(1);
    mprotect(p, PAGE, PROT_NONE);
    mode = MODE_SKIP;
    skip_pc = (uintptr_t)ucx_load;
    uint64_t total = 0;
    // Hot first with a readable page so the function is translated, then fault it.
    unsigned char *good = map(1);
    for (int i = 0; i < 20000; i++) {
        total += ucontext_load((volatile uint64_t *)good);
    }
    uint64_t v = ucontext_load((volatile uint64_t *)(p + 0x20));
    printf("ucontext: total=%lu value=%#lx regs_ok=%lu x0_base=+%#lx\n", (unsigned long)total,
           (unsigned long)v, (unsigned long)skip_regs_ok,
           (unsigned long)(skip_x0_seen - (uintptr_t)p));
    report("ucontext-fault", (uintptr_t)p, 0);
    munmap(p, PAGE);
    munmap(good, PAGE);
}

// A post-indexed load must not update its base before it faults: the handler sees the original
// pointer in x0 and steps over the load.
__attribute__((noinline)) static uint64_t post_index(uint64_t *addr) {
    register uint64_t x0 __asm__("x0") = (uint64_t)addr;
    register uint64_t x1 __asm__("x1") = 0;
    __asm__ volatile(
        "mov x9, #0x1111111111111111\n"
        "add x10, x9, x9\n"
        "add x11, x10, x9\n"
        "add x12, x11, x9\n"
        "add x13, x12, x9\n"
        "add x14, x13, x9\n"
        "add x15, x14, x9\n"
        ".globl post_load\n"
        "post_load: ldr x1, [x0], #16\n"
        : "+r"(x0), "+r"(x1)
        :
        : "x9", "x10", "x11", "x12", "x13", "x14", "x15", "memory");
    return x0 + x1;
}

static void case_post_index(void) {
    unsigned char *p = map(1);
    unsigned char *good = map(1);
    uint64_t total = 0;
    for (int i = 0; i < 20000; i++) {
        total += post_index((uint64_t *)good) - (uintptr_t)good;
    }
    mprotect(p, PAGE, PROT_NONE);
    mode = MODE_SKIP;
    skip_pc = (uintptr_t)post_load;
    uint64_t v = post_index((uint64_t *)(p + 0x30));
    // Skipped: x0 keeps the original base (no writeback), x0 was replaced by the handler.
    printf("post-index: total=%lu result=%#lx regs_ok=%lu x0_base=+%#lx\n",
           (unsigned long)total, (unsigned long)v, (unsigned long)skip_regs_ok,
           (unsigned long)(skip_x0_seen - (uintptr_t)p));
    report("post-index-fault", (uintptr_t)p, 0);
    munmap(p, PAGE);
    munmap(good, PAGE);
}

// LDP whose destination is also its base, straddling into a PROT_NONE page: after the repair
// the instruction must re-execute with the original base.
__attribute__((noinline)) static uint64_t ldp_base_alias(uint64_t *addr) {
    register uint64_t x0 __asm__("x0") = (uint64_t)addr;
    register uint64_t x1 __asm__("x1") = 0;
    __asm__ volatile(".globl ldp_alias\n"
                     "ldp_alias: ldp x0, x1, [x0]\n"
                     : "+r"(x0), "+r"(x1)
                     :
                     : "memory");
    return x0 * 3 + x1;
}

// STP straddling into a PROT_READ page.
__attribute__((noinline)) static void stp_pair(uint64_t *addr, uint64_t a, uint64_t b) {
    __asm__ volatile(".globl st_pair\n"
                     "st_pair: stp %1, %2, [%0]\n"
                     :
                     : "r"(addr), "r"(a), "r"(b)
                     : "memory");
}

static void case_pairs(void) {
    unsigned char *p = map(2);
    uint64_t total = 0;
    for (int i = 0; i < 20000; i++) {
        stp_pair((uint64_t *)(p + 0x100), i, i + 1);
        total += ldp_base_alias((uint64_t *)(p + 0x100));
    }
    uint64_t *straddle = (uint64_t *)(p + PAGE - 8);
    straddle[0] = 5;
    straddle[1] = 6;
    mprotect(p + PAGE, PAGE, PROT_NONE);
    mode = MODE_FIX;
    fix_prot = PROT_READ | PROT_WRITE;
    uint64_t v = ldp_base_alias(straddle);
    int in_range = last_addr >= (uintptr_t)straddle && last_addr < (uintptr_t)straddle + 16;
    printf("ldp-alias: total=%lu value=%lu faults=%d sig=%d code=%s addr_in_access=%d\n",
           (unsigned long)total, (unsigned long)v, faults, last_signo, code_name(last_code),
           in_range);
    faults = 0;
    mprotect(p + PAGE, PAGE, PROT_READ);
    stp_pair(straddle, 11, 12);
    in_range = last_addr >= (uintptr_t)straddle && last_addr < (uintptr_t)straddle + 16;
    printf("stp-straddle: faults=%d sig=%d code=%s addr_in_access=%d words=%lu,%lu\n", faults,
           last_signo, code_name(last_code), in_range, (unsigned long)straddle[0],
           (unsigned long)straddle[1]);
    faults = 0;
    munmap(p, 2 * PAGE);
}

// (d) Faults from inside hot loops: a read-only scan and a store loop over a buffer where every
// eighth page starts protected. The handler repairs each page and returns, so the loop resumes
// with its live accumulators intact.
#define LOOP_PAGES 64

__attribute__((noinline, optimize("no-tree-vectorize"))) static uint64_t
scan(const unsigned char *p, unsigned long n) {
    uint64_t a = 1, b = 2, c = 3, d = 4;
    for (unsigned long i = 0; i < n; i++) {
        uint64_t v = p[i];
        a += v;
        b ^= a * 31 + v;
        c = (c << 7 | c >> 57) + b;
        d += c ^ i;
    }
    return a ^ b ^ c ^ d;
}

__attribute__((noinline, optimize("no-tree-vectorize"))) static uint64_t
fill(uint32_t *p, unsigned long n, uint32_t seed) {
    uint64_t sum = 0;
    for (unsigned long i = 0; i < n; i++) {
        uint32_t v = seed * 2654435761u + (uint32_t)i;
        p[i] = v;
        sum += v;
        seed ^= v >> 3;
    }
    return sum;
}

static void case_hot_loops(void) {
    unsigned long bytes = LOOP_PAGES * PAGE;
    unsigned char *p = map(LOOP_PAGES);
    for (unsigned long i = 0; i < bytes; i++) {
        p[i] = (unsigned char)(i * 13 + (i >> 9));
    }
    uint64_t want = scan(p, bytes);
    for (int pg = 8; pg < LOOP_PAGES; pg += 8) {
        mprotect(p + pg * PAGE, PAGE, PROT_NONE);
    }
    mode = MODE_FIX;
    fix_prot = PROT_READ | PROT_WRITE;
    uint64_t got = scan(p, bytes);
    printf("hot-scan: faults=%d sig=%d code=%s last=+%#lx match=%d\n", faults, last_signo,
           code_name(last_code), (unsigned long)(last_addr - (uintptr_t)p), got == want);
    report("hot-scan-done", (uintptr_t)p, 0);

    uint32_t *w = (uint32_t *)p;
    unsigned long words = bytes / 4;
    uint64_t want_sum = fill(w, words, 77);
    uint64_t want_check = scan(p, bytes);
    memset(p, 0, bytes);
    for (int pg = 4; pg < LOOP_PAGES; pg += 8) {
        mprotect(p + pg * PAGE, PAGE, PROT_READ);
    }
    uint64_t got_sum = fill(w, words, 77);
    printf("hot-fill: faults=%d sig=%d code=%s last=+%#lx sum=%d data=%d\n", faults,
           last_signo, code_name(last_code), (unsigned long)(last_addr - (uintptr_t)p),
           got_sum == want_sum, scan(p, bytes) == want_check);
    report("hot-fill-done", (uintptr_t)p, 0);

    // The same scan, but the handler jumps out of the loop at the first protected page.
    mprotect(p + 40 * PAGE, PAGE, PROT_NONE);
    mode = MODE_JUMP;
    static volatile uint64_t sink;
    long done = 0;
    if (sigsetjmp(jump_buf, 1) == 0) {
        sink = scan(p, bytes);
        done = 1;
    }
    report("hot-jump", (uintptr_t)p, done);
    munmap(p, bytes);
}

// (f) NEON LD1/ST1 from protected pages, single instructions and a vector loop.
__attribute__((noinline)) static uint64_t neon_ld1(const unsigned char *addr) {
    uint64_t lo, hi;
    __asm__ volatile("ld1 {v0.16b, v1.16b}, [%2]\n"
                     "eor v0.16b, v0.16b, v1.16b\n"
                     "umov %0, v0.d[0]\n"
                     "umov %1, v0.d[1]\n"
                     : "=r"(lo), "=r"(hi)
                     : "r"(addr)
                     : "v0", "v1", "memory");
    return lo ^ (hi * 3);
}

__attribute__((noinline)) static void neon_st1(unsigned char *addr, uint64_t seed) {
    __asm__ volatile("dup v2.2d, %1\n"
                     "add v3.2d, v2.2d, v2.2d\n"
                     "st1 {v2.2d, v3.2d}, [%0]\n"
                     :
                     : "r"(addr), "r"(seed)
                     : "v2", "v3", "memory");
}

__attribute__((noinline)) static uint64_t neon_loop(const unsigned char *p, unsigned long n) {
    uint64_t acc0 = 0, acc1 = 0;
    __asm__ volatile("movi v4.2d, #0\n"
                     "movi v5.2d, #0\n"
                     "1:\n"
                     "ld1 {v6.16b}, [%2], #16\n"
                     "uadalp v4.8h, v6.16b\n"
                     "eor v5.16b, v5.16b, v6.16b\n"
                     "subs %3, %3, #16\n"
                     "b.ne 1b\n"
                     "uaddlv s4, v4.8h\n"
                     "fmov %w0, s4\n"
                     "umov %1, v5.d[0]\n"
                     : "=&r"(acc0), "=&r"(acc1), "+r"(p), "+r"(n)
                     :
                     : "v4", "v5", "v6", "memory", "cc");
    return acc0 * 1000003 + acc1;
}

static void case_neon(void) {
    unsigned char *p = map(LOOP_PAGES);
    unsigned long bytes = LOOP_PAGES * PAGE;
    for (unsigned long i = 0; i < bytes; i++) {
        p[i] = (unsigned char)(i * 7 + (i >> 11));
    }
    uint64_t want = 0;
    for (int i = 0; i < 2000; i++) {
        want += neon_ld1(p + 0x200);
    }
    mprotect(p, PAGE, PROT_NONE);
    mode = MODE_FIX;
    uint64_t got = 0;
    for (int i = 0; i < 2000; i++) {
        got += neon_ld1(p + 0x200);
    }
    printf("neon-ld1: faults=%d sig=%d code=%s addr=+%#lx match=%d\n", faults, last_signo,
           code_name(last_code), (unsigned long)(last_addr - (uintptr_t)p), got == want);
    report("neon-ld1-done", (uintptr_t)p, 0);

    for (int i = 0; i < 2000; i++) {
        neon_st1(p + 0x300, i);
    }
    mprotect(p, PAGE, PROT_READ);
    neon_st1(p + 0x300, 0x55);
    printf("neon-st1: faults=%d sig=%d code=%s addr=+%#lx words=%lu,%lu\n", faults, last_signo,
           code_name(last_code), (unsigned long)(last_addr - (uintptr_t)p),
           (unsigned long)*(uint64_t *)(p + 0x300), (unsigned long)*(uint64_t *)(p + 0x318));
    report("neon-st1-done", (uintptr_t)p, 0);

    uint64_t loop_want = neon_loop(p, bytes);
    for (int pg = 8; pg < LOOP_PAGES; pg += 8) {
        mprotect(p + pg * PAGE, PAGE, PROT_NONE);
    }
    uint64_t loop_got = neon_loop(p, bytes);
    printf("neon-loop: faults=%d sig=%d code=%s last=+%#lx match=%d\n", faults, last_signo,
           code_name(last_code), (unsigned long)(last_addr - (uintptr_t)p),
           loop_got == loop_want);
    report("neon-loop-done", (uintptr_t)p, 0);
    munmap(p, bytes);
}

// A pre-indexed load must not leave its base advanced when it faults: T1 updates the base
// register's home before the access, and the recovery has to undo that.
__attribute__((noinline)) static uint64_t pre_index(uint64_t *addr) {
    register uint64_t x0 __asm__("x0") = (uint64_t)addr;
    register uint64_t x1 __asm__("x1") = 0;
    __asm__ volatile(
        "mov x9, #0x1111111111111111\n"
        "add x10, x9, x9\n"
        "add x11, x10, x9\n"
        "add x12, x11, x9\n"
        "add x13, x12, x9\n"
        "add x14, x13, x9\n"
        "add x15, x14, x9\n"
        ".globl pre_load\n"
        "pre_load: ldr x1, [x0, #16]!\n"
        : "+r"(x0), "+r"(x1)
        :
        : "x9", "x10", "x11", "x12", "x13", "x14", "x15", "memory");
    return x0 + x1;
}

static void case_pre_index(void) {
    unsigned char *p = map(1);
    unsigned char *good = map(1);
    uint64_t total = 0;
    for (int i = 0; i < 20000; i++) {
        total += pre_index((uint64_t *)good) - (uintptr_t)good;
    }
    mprotect(p, PAGE, PROT_NONE);
    mode = MODE_SKIP;
    skip_pc = (uintptr_t)pre_load;
    uint64_t v = pre_index((uint64_t *)(p + 0x30));
    printf("pre-index: total=%lu result=%#lx regs_ok=%lu x0_base=+%#lx\n", (unsigned long)total,
           (unsigned long)v, (unsigned long)skip_regs_ok,
           (unsigned long)(skip_x0_seen - (uintptr_t)p));
    report("pre-index-fault", (uintptr_t)p, 0);
    munmap(p, PAGE);
    munmap(good, PAGE);
}

// Guest flags live in host EFLAGS across a faulting load: the compare before the load decides
// the select after it, so the recovery must make the flags architectural first.
__attribute__((noinline)) static uint64_t flags_across_load(const uint64_t *addr, uint64_t a,
                                                            uint64_t b) {
    uint64_t loaded, sel;
    __asm__ volatile("cmp %2, %3\n"
                     "ldr %0, [%4]\n"
                     "csel %1, %2, %3, lo\n"
                     : "=&r"(loaded), "=&r"(sel)
                     : "r"(a), "r"(b), "r"(addr)
                     : "memory", "cc");
    return loaded * 1000 + sel;
}

// A vector accumulator dirty in T1's vector-register cache while a scalar load in the same
// loop faults.
__attribute__((noinline)) static uint64_t vector_dirty_loop(const uint32_t *p, unsigned long n) {
    uint64_t lanes, scalar = 0;
    __asm__ volatile("movi v20.4s, #1\n"
                     "movi v21.4s, #0\n"
                     "1:\n"
                     "add v21.4s, v21.4s, v20.4s\n"
                     "ldr w9, [%1], #4\n"
                     "add %2, %2, x9\n"
                     "subs %3, %3, #1\n"
                     "b.ne 1b\n"
                     "addv s21, v21.4s\n"
                     "fmov %w0, s21\n"
                     : "=r"(lanes), "+r"(p), "+r"(scalar), "+r"(n)
                     :
                     : "x9", "v20", "v21", "memory", "cc");
    return lanes * 1000003 + scalar;
}

static void case_state_at_fault(void) {
    unsigned char *p = map(LOOP_PAGES);
    uint64_t total = 0;
    for (int i = 0; i < 20000; i++) {
        total += flags_across_load((const uint64_t *)p, (uint64_t)i, 10000);
    }
    *(uint64_t *)(p + 8) = 7;
    mprotect(p, PAGE, PROT_NONE);
    mode = MODE_FIX;
    uint64_t lo = flags_across_load((const uint64_t *)(p + 8), 1, 2);
    mprotect(p, PAGE, PROT_NONE);
    uint64_t hs = flags_across_load((const uint64_t *)(p + 8), 3, 2);
    printf("flags-across-load: total=%lu lo=%lu hs=%lu faults=%d code=%s\n", (unsigned long)total,
           (unsigned long)lo, (unsigned long)hs, faults, code_name(last_code));
    faults = 0;

    unsigned long words = LOOP_PAGES * PAGE / 4;
    uint32_t *w = (uint32_t *)p;
    for (unsigned long i = 0; i < words; i++) {
        w[i] = (uint32_t)(i * 7 + 3);
    }
    uint64_t want = vector_dirty_loop(w, words);
    for (int pg = 8; pg < LOOP_PAGES; pg += 8) {
        mprotect(p + pg * PAGE, PAGE, PROT_NONE);
    }
    uint64_t got = vector_dirty_loop(w, words);
    printf("vector-dirty-loop: faults=%d code=%s last=+%#lx match=%d\n", faults,
           code_name(last_code), (unsigned long)(last_addr - (uintptr_t)p), got == want);
    report("vector-dirty-loop-done", (uintptr_t)p, 0);
    munmap(p, LOOP_PAGES * PAGE);
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    install();
    case_unmapped();
    case_readonly();
    case_prot_none();
    case_ucontext();
    case_post_index();
    case_pre_index();
    case_pairs();
    case_hot_loops();
    case_neon();
    case_state_at_fault();
    printf("segv done\n");
    return 0;
}
