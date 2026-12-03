// Code-cache exhaustion with several threads running.
//
// 512 distinct functions are reached through a table by four threads at once, each in its own
// order, with recursion that spans table calls. Run with a tiny `ROX_CODE_CACHE_SIZE` the
// cache fills up again and again; every flush has to stop every thread outside generated
// code, and a thread that went on in stale code would compute a wrong sum or crash. The sums
// are compared with a single-threaded pass over the same sequence.
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>

typedef unsigned long u64;

#define F(i)                                                                \
    __attribute__((noinline)) static u64 f##i(u64 x) {                      \
        for (int j = 0; j < 2 + (0##i) % 3; j++) {                          \
            if (x & (1ul << ((0##i) % 13)))                                 \
                x = x * (31 + 2 * (0##i)) + (0##i);                         \
            else                                                            \
                x = (x >> 3) ^ (0x9e37ul * ((0##i) + 1));                   \
        }                                                                   \
        return x ^ (x >> (7 + (0##i) % 11));                                \
    }
#define L1(M, p) M(p##0) M(p##1) M(p##2) M(p##3) M(p##4) M(p##5) M(p##6) M(p##7)
#define L2(M, p)                                                            \
    L1(M, p##0) L1(M, p##1) L1(M, p##2) L1(M, p##3) L1(M, p##4) L1(M, p##5) \
    L1(M, p##6) L1(M, p##7)
#define L3(M) L2(M, 0) L2(M, 1) L2(M, 2) L2(M, 3) L2(M, 4) L2(M, 5) L2(M, 6) L2(M, 7)
L3(F)
#define ENTRY(i) f##i,
static u64 (*const table[])(u64) = {L3(ENTRY)};
#define N 512
#define THREADS 4
#define ROUNDS 24

__attribute__((noinline)) static u64 descend(u64 x, int depth, unsigned at, unsigned stride) {
    x = table[at % N](x);
    if (depth > 0) {
        x = descend(x, depth - 1, at + stride, stride) + (u64)depth;
    }
    return table[(at + 7) % N](x);
}

static u64 work(long id) {
    unsigned stride = 1 + 2 * (unsigned)id;
    u64 sum = 0x1234 + (u64)id;
    for (int round = 0; round < ROUNDS; round++) {
        unsigned at = (unsigned)(id * 131 + round * 17);
        for (int i = 0; i < N; i++) {
            sum = table[(at + (unsigned)i * stride) % N](sum + (u64)i);
        }
        sum ^= descend(sum, 40, at, stride);
    }
    return sum;
}

static u64 results[THREADS];
static atomic_int go;

static void *thread(void *arg) {
    long id = (long)arg;
    while (!atomic_load(&go)) {
    }
    results[id] = work(id);
    return NULL;
}

int main(void) {
    pthread_t threads[THREADS];
    for (long i = 0; i < THREADS; i++) {
        pthread_create(&threads[i], NULL, thread, (void *)i);
    }
    atomic_store(&go, 1);
    for (int i = 0; i < THREADS; i++) {
        pthread_join(threads[i], NULL);
    }
    int same = 0;
    for (long i = 0; i < THREADS; i++) {
        same += results[i] == work(i);
        printf("thread %ld: %016lx\n", i, results[i]);
    }
    printf("%d of %d match the single-threaded pass\n", same, THREADS);
    return same == THREADS ? 0 : 1;
}
