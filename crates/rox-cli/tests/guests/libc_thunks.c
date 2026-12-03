// Differential guest for rox's native libc routines (crates/rox-thunks): memcpy, memmove,
// memset, memcmp, strlen, strchr, strchrnul, memchr and strcmp over random sizes, alignments
// and overlaps, with buffers that end at PROT_NONE pages, and calls that fault into protected
// pages under a SIGSEGV handler that records the fault address and the destination's contents,
// unprotects the page and resumes. Every line must be identical under every rox engine, with
// ROX_THUNKS=0, and under qemu-aarch64.
//
// Built two ways by crates/rox-cli/tests/libc_thunks.rs: static against glibc, and (when the
// Alpine aarch64 root is available) dynamic against its musl with the small _start below
// (-DMUSL_CRT). Only raw system calls are used for memory and signals, so the program does not
// depend on either libc's struct layouts.

#define _GNU_SOURCE
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef MUSL_CRT
int __libc_start_main(int (*)(int, char **, char **), int, char **, void (*)(void), void (*)(void),
                      void (*)(void));
int main(int, char **);
static int main3(int argc, char **argv, char **envp) {
    (void)envp;
    return main(argc, argv);
}
void _start_c(long *p) {
    __libc_start_main(main3, (int)p[0], (char **)(p + 1), 0, 0, 0);
    for (;;) {
    }
}
__asm__(".text\n.global _start\n.type _start,%function\n_start:\n"
        "mov x29, #0\nmov x30, #0\nmov x0, sp\nand sp, x0, #-16\nb _start_c\n");
#endif

// The routines through volatile pointers: the compiler can neither inline nor elide a call.
static void *(*volatile p_memcpy)(void *, const void *, size_t) = memcpy;
static void *(*volatile p_memmove)(void *, const void *, size_t) = memmove;
static void *(*volatile p_memset)(void *, int, size_t) = memset;
static int (*volatile p_memcmp)(const void *, const void *, size_t) = memcmp;
static size_t (*volatile p_strlen)(const char *) = strlen;
static char *(*volatile p_strchr)(const char *, int) = strchr;
static char *(*volatile p_strchrnul)(const char *, int) = strchrnul;
static void *(*volatile p_memchr)(const void *, int, size_t) = memchr;
static int (*volatile p_strcmp)(const char *, const char *) = strcmp;

static long sys6(long nr, long a, long b, long c, long d, long e, long f) {
    register long x8 __asm__("x8") = nr;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    register long x3 __asm__("x3") = d;
    register long x4 __asm__("x4") = e;
    register long x5 __asm__("x5") = f;
    __asm__ volatile("svc #0"
                     : "+r"(x0)
                     : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5)
                     : "memory");
    return x0;
}

#define PAGE 4096
#define PROT_NONE 0
#define PROT_R 1
#define PROT_RW 3

static unsigned char *map(size_t len) {
    long r = sys6(222, 0, (long)len, PROT_RW, 0x22, -1, 0);
    if (r < 0 && r > -4096) {
        printf("mmap failed\n");
        exit(1);
    }
    return (unsigned char *)r;
}

static void protect(void *p, size_t len, int prot) {
    if (sys6(226, (long)p, (long)len, prot, 0, 0, 0) != 0) {
        printf("mprotect failed\n");
        exit(1);
    }
}

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t next(void) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 0x2545f4914f6cdd1dull;
}
static size_t below(size_t n) { return (size_t)(next() % n); }
static size_t length(size_t max) {
    switch (below(4)) {
    case 0: return below(17);
    case 1: return below(65);
    case 2: return below(300);
    default: return below(max + 1);
    }
}

static uint64_t hash = 0;
static void mix(uint64_t v) {
    hash ^= v;
    hash *= 0x100000001b3ull;
    hash ^= hash >> 29;
}
static void mix_bytes(const unsigned char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        mix(p[i]);
    }
}
static void line(const char *what) {
    printf("%s %016llx\n", what, (unsigned long long)hash);
    hash = 0;
}

static void fill(unsigned char *p, size_t n, unsigned alphabet) {
    for (size_t i = 0; i < n; i++) {
        p[i] = (unsigned char)(1 + next() % alphabet);
    }
}

// Fault handling: record the address relative to `fault_base` and a hash of `watch`, then make
// the page accessible (`fault_prot`) and return into the faulting instruction.
static unsigned char *fault_base;
static unsigned char *watch;
static size_t watch_len;
static int fault_prot;
static long faults;
static long fault_off[8];
static uint64_t fault_view[8];

struct ksigaction {
    void (*handler)(int, void *, void *);
    unsigned long flags;
    void (*restorer)(void);
    uint64_t mask;
};

static void on_segv(int sig, void *info, void *uc) {
    (void)sig;
    (void)uc;
    unsigned char *addr = *(unsigned char **)((char *)info + 16);
    if (faults < 8) {
        fault_off[faults] = addr - fault_base;
        // A store that crosses into the protected page may or may not have written its
        // first part (the architecture leaves it open, and engines differ): skip the bytes
        // such a store can reach.
        uint64_t h = 0;
        for (size_t i = 0; i < watch_len; i++) {
            if (i >= 2 * PAGE - 64 && i < 2 * PAGE) {
                continue;
            }
            h = (h ^ watch[i]) * 0x100000001b3ull;
        }
        fault_view[faults] = h;
    }
    faults++;
    protect((void *)((uintptr_t)addr & ~(uintptr_t)(PAGE - 1)), PAGE, fault_prot);
}

static void report_faults(const char *what) {
    printf("%s faults=%ld", what, faults);
    for (long i = 0; i < faults && i < 8; i++) {
        printf(" @%ld:%016llx", fault_off[i], (unsigned long long)fault_view[i]);
    }
    printf("\n");
    faults = 0;
}

static unsigned char *arena;  // 6 pages, the last PROT_NONE
#define ARENA (5 * PAGE)

static void copies(void) {
    for (int round = 0; round < 1500; round++) {
        size_t n = length(2 * PAGE);
        size_t src = below(ARENA - n + 1);
        size_t dst = round % 3 == 0 ? (size_t)((long)src + (long)below(80) - 40) : below(ARENA - n + 1);
        if ((long)dst < 0) dst = 0;
        if (dst > ARENA - n) dst = ARENA - n;
        fill(arena, ARENA, 255);
        int overlap = n && dst < src + n && src < dst + n;
        unsigned char *r = overlap ? p_memmove(arena + dst, arena + src, n)
                                   : p_memcpy(arena + dst, arena + src, n);
        mix((uint64_t)(r - arena));
        mix_bytes(arena, ARENA);
    }
    line("copy");
    for (int round = 0; round < 1000; round++) {
        size_t n = length(2 * PAGE);
        size_t dst = below(ARENA - n + 1);
        fill(arena, ARENA, 255);
        unsigned char *r = p_memset(arena + dst, (int)next(), n);
        mix((uint64_t)(r - arena));
        mix_bytes(arena, ARENA);
    }
    line("set");
}

static void scans(void) {
    for (int round = 0; round < 6000; round++) {
        size_t len = length(PAGE + 100);
        size_t start = round % 2 ? ARENA - len - 1 : below(ARENA - len);
        fill(arena + start, len + 64 < ARENA - start ? len + 64 : ARENA - start, round % 5 ? 255 : 3);
        arena[start + len] = 0;
        char *s = (char *)arena + start;
        int c = below(4) ? (int)(arena[below(ARENA)] | (next() << 8)) : 0;
        mix(p_strlen(s));
        char *r = p_strchr(s, c);
        mix(r ? (uint64_t)(r - s) : 0xffff);
        mix((uint64_t)(p_strchrnul(s, c) - s));
        size_t n = round % 3 ? below(ARENA - start + 1) : ARENA - start;
        unsigned char *m = p_memchr(s, c, n);
        mix(m ? (uint64_t)(m - (unsigned char *)s) : 0xffff);
    }
    line("scan");
}

static void compares(void) {
    unsigned char *b = map(3 * PAGE);
    protect(b + 2 * PAGE, PAGE, PROT_NONE);
    for (int round = 0; round < 6000; round++) {
        size_t len = length(PAGE + 50);
        size_t as = round % 2 ? ARENA - len - 1 : below(ARENA - len);
        size_t bs = round % 3 ? 2 * PAGE - len - 1 : below(2 * PAGE - len);
        fill(arena + as, len, 255);
        memcpy(b + bs, arena + as, len);
        arena[as + len] = 0;
        b[bs + len] = 0;
        switch (below(4)) {
        case 0: if (len) b[bs + below(len)] = (unsigned char)next(); break;
        case 1: if (len) arena[as + below(len)] = 0; break;
        default: break;
        }
        mix((uint64_t)(int64_t)p_strcmp((char *)arena + as, (char *)b + bs));
        size_t n = below(len + 2);
        mix((uint64_t)(int64_t)p_memcmp(arena + as, b + bs, n));
        // The raw x0 too: the upper half of the int result is part of the contract.
        uint64_t raw;
        __asm__ volatile("mov x0, %1\nmov x1, %2\nmov x2, %3\nblr %4\nmov %0, x0"
                         : "=r"(raw)
                         : "r"(arena + as), "r"(b + bs), "r"(n), "r"(p_memcmp)
                         : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10",
                           "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x30", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19",
                           "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
                           "v30", "v31", "cc", "memory");
        mix(raw);
        __asm__ volatile("mov x0, %1\nmov x1, %2\nblr %3\nmov %0, x0"
                         : "=r"(raw)
                         : "r"(arena + as), "r"(b + bs), "r"(p_strcmp)
                         : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10",
                           "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x30", "v0", "v1",
                           "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19",
                           "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
                           "v30", "v31", "cc", "memory");
        mix(raw);
    }
    line("compare");
}

// Calls that fault into a protected page, resumed by the handler.
static void faulting(void) {
    unsigned char *p = map(4 * PAGE);
    unsigned char *src = map(4 * PAGE);
    struct ksigaction sa = {on_segv, 0x4 /* SA_SIGINFO */ | 0x40000000 /* SA_NODEFER */, 0, 0};
    sys6(134, 11, (long)&sa, 0, 8, 0, 0);
    fault_base = p;
    for (int round = 0; round < 60; round++) {
        size_t n = 1 + length(2 * PAGE);
        // Destination crossing from a writable page into a read-only one.
        size_t dst = 2 * PAGE - 1 - below(n < PAGE ? n : PAGE);
        if (dst + n > 4 * PAGE) n = 4 * PAGE - dst;
        protect(p, 4 * PAGE, PROT_RW);
        fill(p, 4 * PAGE, 255);
        fill(src, 4 * PAGE, 255);
        protect(p + 2 * PAGE, 2 * PAGE, PROT_R);
        watch = p;
        watch_len = 4 * PAGE;
        fault_prot = PROT_RW;
        mix((uint64_t)((unsigned char *)p_memcpy(p + dst, src + below(PAGE), n) - p));
        report_faults("fault memcpy");
        mix_bytes(p, 4 * PAGE);

        protect(p + 2 * PAGE, 2 * PAGE, PROT_R);
        mix((uint64_t)((unsigned char *)p_memmove(p + dst, p + dst - below(64), n) - p));
        report_faults("fault memmove");
        mix_bytes(p, 4 * PAGE);

        protect(p + 2 * PAGE, 2 * PAGE, PROT_NONE);
        watch_len = 2 * PAGE;
        mix((uint64_t)((unsigned char *)p_memset(p + dst, (int)next(), n) - p));
        report_faults("fault memset");
        mix_bytes(p, 4 * PAGE);

        // Reads running into a PROT_NONE page: a string that continues there.
        protect(p, 4 * PAGE, PROT_RW);
        fill(p, 4 * PAGE, round % 4 ? 255 : 2);
        p[3 * PAGE + below(PAGE)] = 0;
        memcpy(src, p, 4 * PAGE);
        size_t s = 2 * PAGE - 1 - below(200);
        int c = (int)p[2 * PAGE + below(PAGE)];
        fault_prot = PROT_R;
        protect(p + 2 * PAGE, 2 * PAGE, PROT_NONE);
        mix(p_strlen((char *)p + s));
        report_faults("fault strlen");
        protect(p + 2 * PAGE, 2 * PAGE, PROT_NONE);
        char *r = p_strchr((char *)p + s, c);
        mix(r ? (uint64_t)((unsigned char *)r - p) : 0);
        report_faults("fault strchr");
        protect(p + 2 * PAGE, 2 * PAGE, PROT_NONE);
        unsigned char *m = p_memchr(p + s, c, 2 * PAGE);
        mix(m ? (uint64_t)(m - p) : 0);
        report_faults("fault memchr");
        protect(p + 2 * PAGE, 2 * PAGE, PROT_NONE);
        mix((uint64_t)(int64_t)p_strcmp((char *)p + s, (char *)src + s));
        report_faults("fault strcmp");
        protect(p + 2 * PAGE, 2 * PAGE, PROT_NONE);
        mix((uint64_t)(int64_t)p_memcmp(p + s, src + s, 2 * PAGE));
        report_faults("fault memcmp");
    }
    line("fault");
}


// musl's strlen, position independent: copied into a fresh executable page it is recognised
// and runs natively; after a word in its second half changes (and the line is invalidated),
// the changed code must run.
static const uint32_t musl_strlen[22] = {
    0xaa0003e1, 0x14000002, 0x91000421, 0xf240083f, 0x540000a0, 0x39400022,
    0x35ffff82, 0xcb000020, 0xd65f03c0, 0xb207dbe4, 0xf29fdfe4, 0xf9400022,
    0x8b040043, 0x8a220062, 0xf201c05f, 0x54000061, 0x91002021, 0x17fffffa,
    0x39400022, 0x34fffe82, 0x91000421, 0x17fffffd,
};

static void sync_icache(void *p) {
    __asm__ volatile("dc cvau, %0\n dsb ish\n ic ivau, %0\n dsb ish\n isb" : : "r"(p) : "memory");
}

static void smc(void) {
    uint32_t *code = (uint32_t *)map(PAGE);
    memcpy(code, musl_strlen, sizeof musl_strlen);
    protect(code, PAGE, 5);
    sync_icache(code);
    sync_icache(code + 16);
    size_t (*volatile f)(const char *) = (size_t(*)(const char *))code;
    static const char text[] = "the quick brown fox jumps over the lazy dog";
    size_t before = 0, after = 0;
    for (int i = 0; i < 2000; i++) {
        before += f(text + i % 40);
    }
    protect(code, PAGE, PROT_RW);
    code[7] = 0xd2800540;  // sub x0, x1, x0 -> mov x0, #42
    protect(code, PAGE, 5);
    sync_icache(code + 7);
    for (int i = 0; i < 2000; i++) {
        after += f(text + i % 40);
    }
    printf("smc %zu %zu\n", before, after);
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    arena = map(ARENA + PAGE);
    protect(arena + ARENA, PAGE, PROT_NONE);
    copies();
    scans();
    compares();
    faulting();
    smc();
    return 0;
}
