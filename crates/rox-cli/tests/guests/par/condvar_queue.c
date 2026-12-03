// A bounded queue: three producers, three consumers, condition variables with signal,
// broadcast and a timed wait. The checksum is order-independent.
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#define CAP 8
#define PRODUCERS 3
#define CONSUMERS 3
#define ITEMS 20000
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t not_empty = PTHREAD_COND_INITIALIZER, not_full = PTHREAD_COND_INITIALIZER;
static int queue[CAP], head, count, done;
static unsigned long long sums[CONSUMERS];
static long timeouts;
static void *produce(void *arg) {
    int id = (int)(long)arg;
    for (int i = 0; i < ITEMS; i++) {
        pthread_mutex_lock(&lock);
        while (count == CAP) pthread_cond_wait(&not_full, &lock);
        queue[(head + count++) % CAP] = id * ITEMS + i + 1;
        pthread_cond_signal(&not_empty);
        pthread_mutex_unlock(&lock);
    }
    return NULL;
}
static void *consume(void *arg) {
    int id = (int)(long)arg;
    for (;;) {
        pthread_mutex_lock(&lock);
        while (count == 0 && !done) {
            struct timespec until;
            clock_gettime(CLOCK_REALTIME, &until);
            until.tv_nsec += 2000000;
            if (until.tv_nsec >= 1000000000) { until.tv_sec++; until.tv_nsec -= 1000000000; }
            if (pthread_cond_timedwait(&not_empty, &lock, &until) == ETIMEDOUT) timeouts++;
        }
        if (count == 0) { pthread_mutex_unlock(&lock); return NULL; }
        int item = queue[head];
        head = (head + 1) % CAP;
        count--;
        pthread_cond_broadcast(&not_full);
        pthread_mutex_unlock(&lock);
        sums[id] += (unsigned long long)item * item;
    }
}
int main(void) {
    pthread_t p[PRODUCERS], c[CONSUMERS];
    for (long i = 0; i < CONSUMERS; i++) pthread_create(&c[i], NULL, consume, (void *)i);
    for (long i = 0; i < PRODUCERS; i++) pthread_create(&p[i], NULL, produce, (void *)i);
    for (int i = 0; i < PRODUCERS; i++) pthread_join(p[i], NULL);
    pthread_mutex_lock(&lock);
    done = 1;
    pthread_cond_broadcast(&not_empty);
    pthread_mutex_unlock(&lock);
    unsigned long long total = 0;
    for (int i = 0; i < CONSUMERS; i++) { pthread_join(c[i], NULL); total += sums[i]; }
    printf("total=%llu\n", total);
    return 0;
}
