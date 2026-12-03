// Worker threads run a hot loop that calls a generated function while another thread keeps
// rewriting that function (M6 of docs/design/PARALLEL-THREADS.md: regions in parallel mode).
//
// The generated function is itself a hot multi-block loop, so it and the workers' loops tier
// up to regions; every rewrite invalidates code that other threads hold handles for and whose
// callers are regions those threads may be inside. The rewrite protocol keeps the guest
// race-free: the writer raises `pause`, waits until no worker is inside the function, writes
// the new code, flushes the instruction cache and publishes the new version.
//
// Usage: smc_regions [workers] [rounds]. Prints only scheduling-independent values.
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef uint64_t (*fn_t)(uint64_t n, uint64_t seed);

static uint32_t *code;
static atomic_int pause_flag;
static atomic_int inside[16];
static atomic_uint version;
static atomic_int stop;
static atomic_ullong calls;
static atomic_int bad;

// f(n, seed): acc = seed; for i = n..1: if (i & 1) acc += K else acc ^= i; return acc.
static void emit(uint32_t k) {
    uint32_t *p = code;
    *p++ = 0xd2800002u | ((k & 0xffff) << 5); // mov  x2, #k
    *p++ = 0xb4000120u;                       // cbz  x0, done (+9 words)
    // loop:
    *p++ = 0x36000060u;                       // tbz  w0, #0, even (+3 words)
    *p++ = 0x8b020021u;                       // add  x1, x1, x2
    *p++ = 0x14000002u;                       // b    next (+2 words)
    // even:
    *p++ = 0xca000021u;                       // eor  x1, x1, x0
    // next:
    *p++ = 0xf1000400u;                       // subs x0, x0, #1
    *p++ = 0x54ffff61u;                       // b.ne loop (-5 words)
    *p++ = 0xd503201fu;                       // nop
    *p++ = 0xd503201fu;                       // nop
    // done:
    *p++ = 0xaa0103e0u;                       // mov  x0, x1
    *p++ = 0xd65f03c0u;                       // ret
    __builtin___clear_cache((char *)code, (char *)p);
}

static uint64_t model(uint64_t n, uint64_t seed, uint64_t k) {
    uint64_t acc = seed;
    for (uint64_t i = n; i != 0; i--) {
        if (i & 1) acc += k; else acc ^= i;
    }
    return acc;
}

static void *worker(void *arg) {
    int me = (int)(intptr_t)arg;
    uint64_t seed = 0x9e3779b97f4a7c15ull * (uint64_t)(me + 1);
    uint64_t mine = 0;
    while (!atomic_load(&stop)) {
        atomic_store(&inside[me], 1);
        if (atomic_load(&pause_flag)) {
            atomic_store(&inside[me], 0);
            while (atomic_load(&pause_flag) && !atomic_load(&stop)) {
                __asm__ volatile("yield");
            }
            continue;
        }
        unsigned v = atomic_load(&version);
        uint64_t n = 64 + (mine & 63);
        uint64_t got = ((fn_t)code)(n, seed);
        atomic_store(&inside[me], 0);
        if (got != model(n, seed, v)) {
            atomic_store(&bad, 1);
        }
        seed = seed * 6364136223846793005ull + got;
        mine++;
    }
    atomic_fetch_add(&calls, mine);
    return NULL;
}

int main(int argc, char **argv) {
    int workers = argc > 1 ? atoi(argv[1]) : 3;
    unsigned rounds = argc > 2 ? (unsigned)atoi(argv[2]) : 200;
    if (workers < 1 || workers > 16) return 2;
    code = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (code == MAP_FAILED) return 3;
    atomic_store(&version, 1);
    emit(1);
    pthread_t t[16];
    for (int i = 0; i < workers; i++) pthread_create(&t[i], NULL, worker, (void *)(intptr_t)i);
    uint64_t own = 0;
    for (unsigned round = 2; round <= rounds; round++) {
        // Let the workers (and this thread) run the current version hot.
        for (int i = 0; i < 20; i++) own += ((fn_t)code)(2000, round) == model(2000, round, round - 1);
        atomic_store(&pause_flag, 1);
        for (int i = 0; i < workers; i++) {
            while (atomic_load(&inside[i])) __asm__ volatile("yield");
        }
        emit(round);
        atomic_store(&version, round);
        atomic_store(&pause_flag, 0);
    }
    atomic_store(&stop, 1);
    for (int i = 0; i < workers; i++) pthread_join(t[i], NULL);
    printf("rounds=%u own=%llu bad=%d busy=%d\n", rounds, (unsigned long long)own, atomic_load(&bad),
           atomic_load(&calls) > 0);
    return atomic_load(&bad);
}
