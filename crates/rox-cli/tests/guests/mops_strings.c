// FEAT_MOPS sequences, SVE predicated byte loads/stores and the libc string routines, with
// faults at page boundaries. Built by rox-cli's mops_strings test; every engine must print
// what the interpreter prints (and what qemu-aarch64 -cpu max prints).
//
//   mops_strings [vl16]
//
// `vl16` switches the SVE vector length to 128 bits first (PR_SVE_SET_VL), which is the
// length the translated fast paths run over the V register file.
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <ucontext.h>
#include <unistd.h>

#define PAGE 4096UL
#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22)
#endif
#ifndef HWCAP2_MOPS
#define HWCAP2_MOPS (1UL << 43)
#endif

static uint64_t hash;
static void mix(uint64_t v) {
    for (int i = 0; i < 8; i++) {
        hash ^= (v >> (8 * i)) & 0xff;
        hash *= 0x100000001b3ULL;
    }
}
static void mix_bytes(const void *bytes, size_t n) {
    const uint8_t *p = bytes;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t word;
        __builtin_memcpy(&word, p + i, 8);
        hash = (hash ^ word) * 0x100000001b3ULL;
        hash ^= hash >> 29;
    }
    for (; i < n; i++) {
        hash ^= p[i];
        hash *= 0x100000001b3ULL;
    }
}
static void begin(void) { hash = 0xcbf29ce484222325ULL; }

static uint32_t seed = 12345;
static uint8_t rnd(void) {
    seed = seed * 1103515245u + 12345u;
    return (uint8_t)(seed >> 16);
}
static void fill(uint8_t *p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        seed = seed * 1103515245u + 12345u;
        uint64_t word = seed * 0x9E3779B97F4A7C15ULL;
        __builtin_memcpy(p + i, &word, 8);
    }
    for (; i < n; i++) p[i] = rnd();
}

// ------------------------------------------------------------------ fault bookkeeping

static uint8_t *arena;  // 8 RW pages, then one guard page, then 8 RW pages, then a guard page
static uint8_t *guard1, *guard2;
static volatile int faults;
static volatile long fault_off, fault_x1, fault_x2, fault_x3;
static volatile uintptr_t base_x1, base_x2;

static void on_segv(int signo, siginfo_t *info, void *context) {
    (void)signo;
    ucontext_t *uc = context;
    uintptr_t addr = (uintptr_t)info->si_addr;
    uint8_t *page = (uint8_t *)(addr & ~(PAGE - 1));
    faults++;
    fault_off = (long)(addr - (uintptr_t)page);
    fault_x1 = (long)(uc->uc_mcontext.regs[1] - base_x1);
    fault_x2 = (long)(uc->uc_mcontext.regs[2] - base_x2);
    fault_x3 = (long)uc->uc_mcontext.regs[3];
    if (page != guard1 && page != guard2) _exit(77);
    mprotect(page, PAGE, PROT_READ | PROT_WRITE);
}
static void protect_guards(void) {
    mprotect(guard1, PAGE, PROT_NONE);
    mprotect(guard2, PAGE, PROT_NONE);
}

// ------------------------------------------------------------------ MOPS

struct regs {
    uint64_t d, s, n, nzcv;
};

__asm__(".arch armv8.8-a+mops+sve");

__attribute__((noinline)) static struct regs mops_cpyf(uint8_t *d, const uint8_t *s, size_t n) {
    register uint64_t x1 __asm__("x1") = (uint64_t)d;
    register uint64_t x2 __asm__("x2") = (uint64_t)s;
    register uint64_t x3 __asm__("x3") = n;
    uint64_t flags;
    __asm__ volatile("cpyfp [x1]!, [x2]!, x3!\n"
                     "cpyfm [x1]!, [x2]!, x3!\n"
                     "cpyfe [x1]!, [x2]!, x3!\n"
                     "mrs %0, nzcv\n"
                     : "=&r"(flags), "+r"(x1), "+r"(x2), "+r"(x3)
                     :
                     : "memory", "cc");
    return (struct regs){x1, x2, x3, flags};
}

__attribute__((noinline)) static struct regs mops_cpy(uint8_t *d, const uint8_t *s, size_t n) {
    register uint64_t x1 __asm__("x1") = (uint64_t)d;
    register uint64_t x2 __asm__("x2") = (uint64_t)s;
    register uint64_t x3 __asm__("x3") = n;
    uint64_t flags;
    __asm__ volatile("cpyp [x1]!, [x2]!, x3!\n"
                     "cpym [x1]!, [x2]!, x3!\n"
                     "cpye [x1]!, [x2]!, x3!\n"
                     "mrs %0, nzcv\n"
                     : "=&r"(flags), "+r"(x1), "+r"(x2), "+r"(x3)
                     :
                     : "memory", "cc");
    return (struct regs){x1, x2, x3, flags};
}

__attribute__((noinline)) static struct regs mops_set(uint8_t *d, uint8_t value, size_t n) {
    register uint64_t x1 __asm__("x1") = (uint64_t)d;
    register uint64_t x2 __asm__("x2") = value | 0xabcdef00ULL;
    register uint64_t x3 __asm__("x3") = n;
    uint64_t flags;
    __asm__ volatile("setp [x1]!, x3!, x2\n"
                     "setm [x1]!, x3!, x2\n"
                     "sete [x1]!, x3!, x2\n"
                     "mrs %0, nzcv\n"
                     : "=&r"(flags), "+r"(x1), "+r"(x3)
                     : "r"(x2)
                     : "memory", "cc");
    return (struct regs){x1, 0, x3, flags};
}

// Only the prologue: its register results are the option A intermediate form.
__attribute__((noinline)) static struct regs mops_cpyp_only(uint8_t *d, const uint8_t *s,
                                                            size_t n) {
    register uint64_t x1 __asm__("x1") = (uint64_t)d;
    register uint64_t x2 __asm__("x2") = (uint64_t)s;
    register uint64_t x3 __asm__("x3") = n;
    uint64_t flags;
    __asm__ volatile("cmp x1, x1\n"
                     "cpyp [x1]!, [x2]!, x3!\n"
                     "mrs %0, nzcv\n"
                     : "=&r"(flags), "+r"(x1), "+r"(x2), "+r"(x3)
                     :
                     : "memory", "cc");
    return (struct regs){x1, x2, x3, flags};
}

static void mix_regs(struct regs r, const uint8_t *d, const uint8_t *s) {
    mix(r.d - (uint64_t)d);
    mix(r.s ? r.s - (uint64_t)s : 0);
    mix(r.n);
    mix(r.nzcv);
}

static const size_t SIZES[] = {0,   1,   2,   3,   4,   5,   7,    8,    9,    15,   16,  17,
                               24,  31,  32,  33,  47,  48,  63,   64,   65,   96,   127, 128,
                               129, 200, 255, 256, 257, 511, 1000, 4095, 4096, 4097, 9000};
#define NSIZES (sizeof SIZES / sizeof *SIZES)

static void mops_tests(void) {
    static uint8_t src[16384], dst[16384], ref[16384];
    // Disjoint copies and sets at every small alignment.
    begin();
    for (int rep = 0; rep < 2; rep++)
        for (size_t i = 0; i < NSIZES; i++)
            for (int da = 0; da < 3; da++)
                for (int sa = 0; sa < 2; sa++) {
                    size_t n = SIZES[i];
                    fill(src, n + 64);
                    memset(dst, 0x5a, n + 64);
                    struct regs r = (rep & 1) ? mops_cpy(dst + 7 * da + 1, src + 5 * sa, n)
                                              : mops_cpyf(dst + 7 * da + 1, src + 5 * sa, n);
                    mix_regs(r, dst + 7 * da + 1, src + 5 * sa);
                    mix_bytes(dst, n + 64);
                    r = mops_set(dst + 3 * da, (uint8_t)(i + rep), n);
                    mix_regs(r, dst + 3 * da, 0);
                    mix_bytes(dst, n + 64);
                }
    printf("mops disjoint %016llx\n", (unsigned long long)hash);

    // Overlapping moves, both directions, against a byte-loop reference.
    begin();
    static const int DIST[] = {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 100, 4096};
    int bad = 0;
    for (size_t i = 0; i < NSIZES; i++)
        for (size_t k = 0; k < sizeof DIST / sizeof *DIST; k++)
            for (int dir = 0; dir < 2; dir++) {
                size_t n = SIZES[i];
                size_t dist = (size_t)DIST[k];
                fill(src, n + dist + 16);
                memcpy(ref, src, n + dist + 16);
                uint8_t *from = dir ? src : src + dist;
                uint8_t *to = dir ? src + dist : src;
                volatile uint8_t *rf = dir ? ref : ref + dist;
                volatile uint8_t *rt = dir ? ref + dist : ref;
                if (dir)
                    for (size_t j = n; j-- > 0;) rt[j] = rf[j];
                else
                    for (size_t j = 0; j < n; j++) rt[j] = rf[j];
                struct regs r = mops_cpy(to, from, n);
                mix_regs(r, to, from);
                mix_bytes(src, n + dist + 16);
                bad += memcmp(src, ref, n + dist + 16) != 0;
            }
    printf("mops overlap %016llx bad=%d\n", (unsigned long long)hash, bad);

    // The prologue alone: its register results and how much it has copied are the
    // implementation's choice (rox: everything, option A registers), so this line is only
    // compared between rox's own engines.
    begin();
    for (size_t i = 0; i < NSIZES; i++)
        for (size_t k = 0; k < sizeof DIST / sizeof *DIST; k++)
            for (int dir = 0; dir < 3; dir++) {
                size_t n = SIZES[i];
                size_t dist = dir == 2 ? n + 9 : (size_t)DIST[k];
                fill(src, n + dist + 16);
                uint8_t *from = dir ? src : src + dist;
                uint8_t *to = dir ? src + dist : src;
                struct regs r = mops_cpyp_only(to, from, n);
                mix_regs(r, to, from);
                mix_bytes(src, n + dist + 16);
            }
    printf("mops prologue %016llx\n", (unsigned long long)hash);

    // Faults: the operation runs into a PROT_NONE page; the handler records where, and the
    // registers the faulting instruction left, then opens the page so the sequence finishes.
    static const size_t FSIZES[] = {1, 5, 20, 32, 33, 70, 300, 5000};
    for (int kind = 0; kind < 5; kind++) {
        begin();
        int total = 0;
        for (size_t i = 0; i < sizeof FSIZES / sizeof *FSIZES; i++)
            for (int before = 0; before < 3; before++) {
                size_t n = FSIZES[i];
                // `room` bytes fit in front of the guard page.
                size_t room = before == 0 ? 0 : before == 1 ? n / 2 : n - 1;
                if (room >= n) continue;
                // The backward move starts at its last byte, which must be inside the guard.
                if (kind == 4 && n - room > PAGE) continue;
                fill(guard1 - 2 * PAGE, 2 * PAGE);
                fill(guard1 + PAGE, 2 * PAGE);
                fill(guard2 - 2 * PAGE, 2 * PAGE);
                protect_guards();
                uint8_t *d, *s;
                faults = 0;
                struct regs r;
                switch (kind) {
                case 0:  // the destination runs into the guard
                    d = guard1 - room, s = guard1 + PAGE + 100;
                    base_x1 = (uintptr_t)d, base_x2 = (uintptr_t)s;
                    r = mops_cpyf(d, s, n);
                    break;
                case 1:  // the source runs into the guard
                    d = guard2 - 2 * PAGE + 200, s = guard1 - room;
                    base_x1 = (uintptr_t)d, base_x2 = (uintptr_t)s;
                    r = mops_cpy(d, s, n);
                    break;
                case 2:  // a set runs into the guard
                    d = guard1 - room, s = 0;
                    base_x1 = (uintptr_t)d, base_x2 = 0xabcdef00ULL | 0x77;
                    r = mops_set(d, 0x77, n);
                    break;
                case 3:  // overlapping forward move (destination below), source into the guard
                    s = guard1 - room, d = s - 3;
                    base_x1 = (uintptr_t)d, base_x2 = (uintptr_t)s;
                    r = mops_cpy(d, s, n);
                    break;
                default:  // overlapping backward move: the last bytes are in the second guard
                    d = guard2 - room, s = d - 5;
                    base_x1 = (uintptr_t)d, base_x2 = (uintptr_t)s;
                    r = mops_cpy(d, s, n);
                    break;
                }
                total += faults;
                mix(faults);
                mix(fault_off);
                mix(fault_x1);
                mix(fault_x2);
                mix(fault_x3);
                mix_regs(r, d, s);
                mprotect(guard1, PAGE, PROT_READ | PROT_WRITE);
                mprotect(guard2, PAGE, PROT_READ | PROT_WRITE);
                mix_bytes(guard1 - 2 * PAGE, 5 * PAGE);
                mix_bytes(guard2 - 2 * PAGE, 3 * PAGE);
            }
        printf("mops fault[%d] %016llx faults=%d\n", kind, (unsigned long long)hash, total);
    }
}

// ------------------------------------------------------------------ SVE byte loads/stores

// Copy `n` bytes with WHILELO-governed LD1B/ST1B, the shape of glibc's SVE memcpy tail.
__attribute__((noinline)) static void sve_copy(uint8_t *d, const uint8_t *s, size_t n) {
    register uint64_t x1 __asm__("x1") = (uint64_t)d;
    register uint64_t x2 __asm__("x2") = (uint64_t)s;
    register uint64_t x3 __asm__("x3") = n;
    __asm__ volatile("mov x9, #0\n"
                     "whilelo p0.b, x9, x3\n"
                     "1:\n"
                     "ld1b {z0.b}, p0/z, [x2, x9]\n"
                     "st1b {z0.b}, p0, [x1, x9]\n"
                     "incb x9\n"
                     "whilelo p0.b, x9, x3\n"
                     "b.first 1b\n"
                     :
                     : "r"(x1), "r"(x2), "r"(x3)
                     : "x9", "p0", "z0", "memory", "cc");
}

// The two-vector form glibc uses up to 2 * VL, with the MUL VL addressing mode; returns the
// loaded bytes folded (inactive lanes must read as zero).
__attribute__((noinline)) static uint64_t sve_copy2(uint8_t *d, const uint8_t *s, size_t n) {
    register uint64_t x1 __asm__("x1") = (uint64_t)d;
    register uint64_t x2 __asm__("x2") = (uint64_t)s;
    register uint64_t x3 __asm__("x3") = n;
    uint64_t sum;
    __asm__ volatile("cntb x9\n"
                     "whilelo p0.b, xzr, x3\n"
                     "whilelo p1.b, x9, x3\n"
                     "ld1b {z0.b}, p0/z, [x2]\n"
                     "ld1b {z1.b}, p1/z, [x2, #1, mul vl]\n"
                     "st1b {z0.b}, p0, [x1]\n"
                     "st1b {z1.b}, p1, [x1, #1, mul vl]\n"
                     "ptrue p2.b\n"
                     "add z0.b, z0.b, z1.b\n"
                     "uaddv d2, p2, z0.b\n"
                     "fmov %0, d2\n"
                     : "=&r"(sum)
                     : "r"(x1), "r"(x2), "r"(x3)
                     : "x9", "p0", "p1", "p2", "z0", "z1", "z2", "memory", "cc");
    return sum;
}

// strlen with first-fault loads, the shape of the Arm optimized-routines SVE strlen.
__attribute__((noinline)) static size_t sve_strlen(const char *s) {
    size_t len;
    __asm__ volatile("mov x9, #0\n"
                     "ptrue p0.b\n"
                     "1:\n"
                     "setffr\n"
                     "ldff1b {z0.b}, p0/z, [%1, x9]\n"
                     "rdffrs p1.b, p0/z\n"
                     "b.nlast 2f\n"
                     "cmpeq p2.b, p0/z, z0.b, #0\n"
                     "b.any 3f\n"
                     "incb x9\n"
                     "b 1b\n"
                     "2:\n"
                     "cmpeq p2.b, p1/z, z0.b, #0\n"
                     "b.any 3f\n"
                     "incp x9, p1.b\n"
                     "b 1b\n"
                     "3:\n"
                     "brkb p2.b, p0/z, p2.b\n"
                     "incp x9, p2.b\n"
                     "mov %0, x9\n"
                     : "=&r"(len)
                     : "r"(s)
                     : "x9", "p0", "p1", "p2", "z0", "memory", "cc");
    return len;
}

// A NEON write followed by an SVE read of the same register, and back: the V/Z alias.
__attribute__((noinline)) static uint64_t alias_mix(uint64_t a, uint64_t b) {
    uint64_t out;
    __asm__ volatile("ptrue p0.b\n"
                     "dup z3.d, %1\n"      // SVE write of z3 (every lane)
                     "fmov d3, %2\n"       // NEON write: zeroes z3 above bit 63
                     "dup v4.2d, %1\n"     // NEON write of v4
                     "add z4.d, z4.d, z3.d\n"  // SVE reads both
                     "mov v5.16b, v4.16b\n"    // NEON reads the SVE result
                     "add z5.d, z5.d, z5.d\n"
                     "uaddv d6, p0, z5.d\n"
                     "uaddv d7, p0, z3.d\n"
                     "fmov %0, d6\n"
                     "fmov x9, d7\n"
                     "eor %0, %0, x9, ror #17\n"
                     : "=&r"(out)
                     : "r"(a), "r"(b)
                     : "x9", "p0", "z3", "z4", "z5", "z6", "z7", "cc");
    return out;
}

static void sve_tests(void) {
    begin();
    for (int rep = 0; rep < 40; rep++) mix(alias_mix(0x0102030405060708ULL * (rep + 1), rep));
    printf("sve alias %016llx\n", (unsigned long long)hash);

    // Every length up to a few vectors, ending exactly at a PROT_NONE page: the inactive
    // lanes of the last vector lie in the guard page and must neither fault nor be written.
    begin();
    fill(arena, 8 * PAGE);
    fill(guard1 + PAGE, 8 * PAGE);
    protect_guards();
    faults = 0;
    for (int rep = 0; rep < 4; rep++)
        for (size_t n = 0; n <= 150; n++) {
            uint8_t *s = guard1 - n;
            uint8_t *d = guard2 - n;
            sve_copy(d, s, n);
            mix_bytes(guard2 - 160, 160);
            if (n <= 128) {
                // Clear the bytes in front so a stray store shows.
                memset(guard2 - 300, rep, 300 - n);
                mix(sve_copy2(d - 3, s, n > 3 ? n - 3 : 0));
                mix_bytes(guard2 - 300, 300);
            }
            // Away from the page end too.
            sve_copy(arena + 100 + rep, arena + 2000 + n, n);
            mix_bytes(arena + 90, 180);
        }
    printf("sve edge %016llx faults=%d\n", (unsigned long long)hash, faults);

    // An active lane in the guard page faults there, and the copy resumes once it is opened.
    for (int store = 0; store < 2; store++) {
        begin();
        int total = 0;
        for (size_t n = 1; n <= 70; n += 3)
            for (size_t over = 1; over <= n; over += (n > 8 ? n / 4 : 1)) {
                fill(guard1 - PAGE, PAGE);
                fill(guard1 + PAGE, PAGE);
                protect_guards();
                faults = 0;
                base_x1 = base_x2 = 0;
                uint8_t *edge = guard1 - (n - over);  // `over` bytes land in the guard page
                if (store)
                    sve_copy(edge, guard1 + PAGE + 64, n);
                else
                    sve_copy(guard1 + PAGE + 64, edge, n);
                total += faults;
                mix(faults);
                mix(fault_off);
                mprotect(guard1, PAGE, PROT_READ | PROT_WRITE);
                mix_bytes(guard1 - 128, 256);
                mix_bytes(guard1 + PAGE, 256);
            }
        printf("sve fault[%s] %016llx faults=%d\n", store ? "st1b" : "ld1b",
               (unsigned long long)hash, total);
    }

    // First-fault loads: a string that ends just before the guard page.
    begin();
    fill(arena, 8 * PAGE);
    protect_guards();
    faults = 0;
    for (int rep = 0; rep < 3; rep++)
        for (size_t n = 0; n <= 200; n++) {
            char *s = (char *)guard1 - n - 1;
            for (size_t j = 0; j < n; j++) s[j] = (char)(1 + (j * 7 + rep) % 250);
            s[n] = 0;
            mix(sve_strlen(s));
            mix(sve_strlen(s + n / 2));
        }
    printf("sve ldff1b %016llx faults=%d\n", (unsigned long long)hash, faults);
}

// ------------------------------------------------------------------ libc

static void *(*volatile p_memcpy)(void *, const void *, size_t) = memcpy;
static void *(*volatile p_memmove)(void *, const void *, size_t) = memmove;
static void *(*volatile p_memset)(void *, int, size_t) = memset;
static size_t (*volatile p_strlen)(const char *) = strlen;
static char *(*volatile p_strchr)(const char *, int) = strchr;
static void *(*volatile p_memchr)(const void *, int, size_t) = memchr;
static int (*volatile p_memcmp)(const void *, const void *, size_t) = memcmp;
static int (*volatile p_strcmp)(const char *, const char *) = strcmp;
static char *(*volatile p_strcpy)(char *, const char *) = strcpy;
static size_t (*volatile p_strnlen)(const char *, size_t) = strnlen;
static char *(*volatile p_strrchr)(const char *, int) = strrchr;

static int sign(int v) { return (v > 0) - (v < 0); }

static void libc_tests(void) {
    begin();
    mprotect(guard1, PAGE, PROT_READ | PROT_WRITE);
    mprotect(guard2, PAGE, PROT_READ | PROT_WRITE);
    fill(arena, 18 * PAGE);
    protect_guards();
    faults = 0;
    for (int rep = 0; rep < 2; rep++)
        for (size_t i = 0; i < NSIZES; i++) {
            size_t n = SIZES[i];
            for (int a = 0; a < 4; a++) {
                // Buffers that end exactly at the guard pages.
                uint8_t *s = guard1 - n - a * (rep + 1);
                uint8_t *d = guard2 - n;
                for (size_t j = 0; j < n; j++) s[j] = (uint8_t)(1 + (j * 13 + i + a) % 251);
                p_memcpy(d, s, n);
                mix_bytes(d, n);
                mix((uint64_t)p_memcmp(d, s, n) == 0);
                if (n) {
                    d[n - 1] ^= 0x40;
                    mix((uint64_t)sign(p_memcmp(d, s, n)));
                    mix((uint64_t)((uint8_t *)p_memchr(s, s[n - 1], n) - s));
                    mix((uint64_t)(p_memchr(s, 0, n) == 0));
                }
                p_memset(d, (int)(i + a), n);
                mix_bytes(d, n);
                // Overlapping moves inside the first region.
                uint8_t *m = arena + 3 * PAGE + a;
                p_memmove(m + 1 + a, m, n);
                p_memmove(m, m + 5 + a, n);
                mix_bytes(m, n + 16);
                // Strings: the terminator is the last byte before the guard page.
                if (n) {
                    char *str = (char *)guard1 - n;
                    for (size_t j = 0; j + 1 < n; j++) str[j] = (char)(1 + (j * 5 + a) % 120);
                    str[n - 1] = 0;
                    mix(p_strlen(str));
                    mix(p_strnlen(str, n / 2 + 1));
                    mix(p_strlen(str + n / 3));
                    char *hit = p_strchr(str, str[n / 2]);
                    mix((uint64_t)(hit ? hit - str : -1));
                    mix((uint64_t)(p_strchr(str, 0x7f) == 0));
                    hit = p_strrchr(str, str[n / 3]);
                    mix((uint64_t)(hit ? hit - str : -1));
                    char *copy = (char *)guard2 - n;
                    p_strcpy(copy, str);
                    mix_bytes((uint8_t *)copy, n);
                    mix((uint64_t)sign(p_strcmp(copy, str)));
                    if (n > 2) {
                        copy[n - 2] ^= 1;
                        mix((uint64_t)sign(p_strcmp(copy, str)));
                        mix((uint64_t)sign(p_strcmp(str, copy)));
                    }
                }
            }
        }
    printf("libc %016llx faults=%d\n", (unsigned long long)hash, faults);
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IONBF, 0);
    unsigned long hwcap = getauxval(AT_HWCAP), hwcap2 = getauxval(AT_HWCAP2);
    if (argc > 1 && !strcmp(argv[1], "vl16") && (hwcap & HWCAP_SVE)) {
        prctl(PR_SVE_SET_VL, 16);
    }
    arena = mmap(0, 18 * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 2;
    guard1 = arena + 8 * PAGE;
    guard2 = arena + 17 * PAGE;
    struct sigaction sa = {0};
    sa.sa_sigaction = on_segv;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0);
    sigaction(SIGBUS, &sa, 0);

    libc_tests();
    if (hwcap2 & HWCAP2_MOPS) mops_tests();
    if (hwcap & HWCAP_SVE) sve_tests();
    return 0;
}
