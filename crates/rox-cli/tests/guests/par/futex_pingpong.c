// Two threads hand a token back and forth with raw futex waits and wakes.
#define _GNU_SOURCE
#include <linux/futex.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>
#define ROUNDS 20000
static atomic_int turn;
static long handoffs[2];
static long futex(atomic_int *addr, int op, int value) {
    return syscall(SYS_futex, addr, op, value, NULL, NULL, 0);
}
static void *player(void *arg) {
    int me = (int)(long)arg;
    for (int i = 0; i < ROUNDS; i++) {
        while (atomic_load(&turn) != me) futex(&turn, FUTEX_WAIT_PRIVATE, 1 - me);
        handoffs[me]++;
        atomic_store(&turn, 1 - me);
        futex(&turn, FUTEX_WAKE_PRIVATE, 1);
    }
    return NULL;
}
int main(void) {
    pthread_t t[2];
    for (long i = 0; i < 2; i++) pthread_create(&t[i], NULL, player, (void *)i);
    for (int i = 0; i < 2; i++) pthread_join(t[i], NULL);
    printf("handoffs=%ld,%ld\n", handoffs[0], handoffs[1]);
    return 0;
}
