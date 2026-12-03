// Eight threads increment one counter under a mutex and a second one with an atomic add.
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#define THREADS 8
#define ROUNDS 100000
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static long counter;
static atomic_long atomic_counter;
static pthread_barrier_t start;
static void *work(void *arg) {
    (void)arg;
    pthread_barrier_wait(&start);
    for (int i = 0; i < ROUNDS; i++) {
        pthread_mutex_lock(&lock);
        counter++;
        pthread_mutex_unlock(&lock);
        atomic_fetch_add(&atomic_counter, 3);
    }
    return NULL;
}
int main(void) {
    pthread_t t[THREADS];
    pthread_barrier_init(&start, NULL, THREADS);
    for (int i = 0; i < THREADS; i++) pthread_create(&t[i], NULL, work, NULL);
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], NULL);
    printf("counter=%ld atomic=%ld\n", counter, atomic_load(&atomic_counter));
    return counter == (long)THREADS * ROUNDS ? 0 : 1;
}
