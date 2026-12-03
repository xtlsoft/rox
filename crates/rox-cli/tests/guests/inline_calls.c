/* Guest for tests/inline_calls.rs: small leaf functions called from hot code, the shapes the
 * translator inlines at their call sites (ROX_T1_INLINE_CALLS).
 *
 *  - a straight-line leaf, a leaf with an early return behind a branch (its rare path leaves
 *    the inlined code half-way and returns through a second `ret`), and a leaf that returns a
 *    struct in registers, all called from one loop;
 *  - a leaf reached at a call depth far beyond the paired-call limit (recursion);
 *  - a leaf that faults: the handler longjmps out of the inlined code;
 *  - a caller and its leaf in a writable page, the leaf rewritten between two runs.
 *
 * Every line printed must be identical on every engine and on qemu. */
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#define NOINLINE __attribute__((noinline))

static NOINLINE uint64_t mix(uint64_t a, uint64_t b) { return (a ^ (b >> 3)) * 0x9e3779b97f4a7c15ull; }

static uint64_t table[64];

/* The common path returns from the first block; index >= 64 takes the branch. */
static NOINLINE uint64_t pick(uint64_t index) {
    if (index >= 64) {
        return index * 3 + 1;
    }
    return table[index];
}

struct pair {
    uint64_t lo, hi;
};

static NOINLINE struct pair split(uint64_t value) {
    struct pair p = {value & 0xffff, value >> 16};
    return p;
}

static NOINLINE uint64_t clamp(uint64_t value, uint64_t limit) {
    return value > limit ? limit : value;
}

static NOINLINE uint64_t deep(unsigned depth, uint64_t acc) {
    volatile uint64_t keep = acc;
    if (depth == 0) {
        return pick(acc & 127);
    }
    acc = mix(acc, depth) + pick((acc >> 7) & 127);
    return deep(depth - 1, acc) + clamp(keep, 1000);
}

static sigjmp_buf escape;
static volatile int faults;

static void on_segv(int sig) {
    (void)sig;
    faults++;
    siglongjmp(escape, 1);
}

static NOINLINE uint64_t load(const uint64_t *pointer) { return *pointer + 1; }

typedef uint64_t (*fn_t)(uint64_t);

int main(void) {
    for (unsigned i = 0; i < 64; i++) {
        table[i] = i * i + 7;
    }
    uint64_t acc = 1;
    for (uint64_t i = 0; i < 400000; i++) {
        acc = mix(acc, i);
        acc += pick(acc % 80);
        struct pair p = split(acc);
        acc ^= clamp(p.lo + p.hi, 100000 + (i & 15));
    }
    printf("loop=%016llx\n", (unsigned long long)acc);

    uint64_t sum = 0;
    for (unsigned round = 0; round < 200; round++) {
        sum += deep(300, round);
    }
    printf("deep=%016llx\n", (unsigned long long)sum);

    signal(SIGSEGV, on_segv);
    uint64_t good = 41;
    volatile uint64_t seen = 0;
    for (int i = 0; i < 20000; i++) {
        /* Every 4096th call dereferences a null pointer inside the leaf. */
        const uint64_t *pointer = (i & 4095) == 4095 ? (const uint64_t *)0 : &good;
        if (sigsetjmp(escape, 1) == 0) {
            seen += load(pointer);
        } else {
            seen += 1000000;
        }
    }
    printf("fault=%llu faults=%d\n", (unsigned long long)seen, faults);

    /* f: stp x29,x30,[sp,#-16]! ; mov x29,sp ; bl leaf ; add x0,x0,#1 ; ldp x29,x30,[sp],#16 ;
     *    ret ; nop ; nop ; leaf: add x0,x0,x0 ; ret */
    unsigned int code[10] = {0xa9bf7bfd, 0x910003fd, 0x94000006, 0x91000400, 0xa8c17bfd,
                             0xd65f03c0, 0xd503201f, 0xd503201f, 0x8b000000, 0xd65f03c0};
    unsigned int *page = mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memcpy(page, code, sizeof code);
    __builtin___clear_cache((char *)page, (char *)page + sizeof code);
    fn_t f = (fn_t)page;
    uint64_t first = 0;
    for (uint64_t i = 0; i < 100000; i++) {
        first += f(i);
    }
    printf("first=%llu\n", (unsigned long long)first);
    page[8] = 0x91001c00; /* leaf: add x0,x0,#7 */
    __builtin___clear_cache((char *)page, (char *)page + sizeof code);
    uint64_t second = 0;
    for (uint64_t i = 0; i < 100000; i++) {
        second += f(i);
    }
    printf("second=%llu\n", (unsigned long long)second);
    return 0;
}
