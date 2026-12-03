// Create and join 1000 threads, eight at a time; each returns a value through its exit.
#include <pthread.h>
#include <stdio.h>
#define TOTAL 1000
#define BATCH 8
static __thread int tls_value;
static void *work(void *arg) {
    long n = (long)arg;
    tls_value = (int)n;
    volatile long x = 0;
    for (int i = 0; i < 200; i++) x += tls_value + i;
    return (void *)(n * 2 + (x > 0));
}
int main(void) {
    long sum = 0;
    for (long base = 0; base < TOTAL; base += BATCH) {
        pthread_t t[BATCH];
        for (long i = 0; i < BATCH; i++)
            if (pthread_create(&t[i], NULL, work, (void *)(base + i + 1))) { puts("create failed"); return 1; }
        for (int i = 0; i < BATCH; i++) { void *ret; pthread_join(t[i], &ret); sum += (long)ret; }
    }
    printf("sum=%ld\n", sum);
    return 0;
}
