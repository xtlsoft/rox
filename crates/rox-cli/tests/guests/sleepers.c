/* Threads that only sleep for very short, overlapping intervals: every wake-up deadline is
 * about to expire while the scheduler decides what to run next. The interpreter engine must
 * never conclude that nothing can run when a sleeper's deadline has just passed. */
#include <pthread.h>
#include <stdio.h>
#include <time.h>

#define THREADS 6
#define ROUNDS 400

static void *sleeper(void *arg) {
    long id = (long)arg;
    long total = 0;
    for (int i = 0; i < ROUNDS; i++) {
        struct timespec ts = {0, 20000 + (id * 7919 + i * 104729) % 90000};
        nanosleep(&ts, NULL);
        total++;
    }
    return (void *)total;
}

int main(void) {
    pthread_t t[THREADS];
    for (long i = 0; i < THREADS; i++) pthread_create(&t[i], NULL, sleeper, (void *)i);
    long sum = 0;
    for (int i = 0; i < THREADS; i++) {
        void *r;
        pthread_join(t[i], &r);
        sum += (long)r;
    }
    printf("slept=%ld\n", sum);
    return 0;
}
