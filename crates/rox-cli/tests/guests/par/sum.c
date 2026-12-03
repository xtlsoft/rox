#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#define N (1<<22)
static uint32_t *data;
struct job { int id; int nthreads; int rounds; uint64_t sum; };
static void *work(void *arg) {
    struct job *j = arg;
    size_t lo = (size_t)N * j->id / j->nthreads, hi = (size_t)N * (j->id + 1) / j->nthreads;
    uint64_t s = 0;
    for (int r = 0; r < j->rounds; r++)
        for (size_t i = lo; i < hi; i++)
            s += data[i] * (uint64_t)(r + 1) ^ (s >> 7);
    j->sum = s;
    return NULL;
}
int main(int argc, char **argv) {
    int nthreads = argc > 1 ? atoi(argv[1]) : 4;
    int rounds = argc > 2 ? atoi(argv[2]) : 200;
    data = malloc(N * sizeof *data);
    for (size_t i = 0; i < N; i++) data[i] = (uint32_t)(i * 2654435761u);
    pthread_t t[64]; struct job j[64];
    for (int i = 0; i < nthreads; i++) { j[i] = (struct job){i, nthreads, rounds, 0}; pthread_create(&t[i], NULL, work, &j[i]); }
    uint64_t total = 0;
    for (int i = 0; i < nthreads; i++) { pthread_join(t[i], NULL); total ^= j[i].sum; }
    printf("threads=%d total=%llx\n", nthreads, (unsigned long long)total);
    return 0;
}
