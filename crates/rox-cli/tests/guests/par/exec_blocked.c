// execve from the main thread while siblings are blocked in the kernel and one computes.
//
// One thread waits on a futex that nobody wakes, one reads an empty pipe, one sleeps and one
// spins; the main thread then executes this program again. The new image must start as a
// single-threaded process (the blocked calls are ended, not left to write into the new
// address space) and run threads of its own.
#define _GNU_SOURCE
#include <linux/futex.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int word;
static int pipefd[2];
static atomic_int started;
static atomic_long counter;

static void *in_futex(void *arg) {
    (void)arg;
    atomic_fetch_add(&started, 1);
    syscall(SYS_futex, &word, FUTEX_WAIT, 0, NULL, NULL, 0);
    return NULL;
}

static void *in_read(void *arg) {
    (void)arg;
    char byte;
    atomic_fetch_add(&started, 1);
    return (void *)(long)read(pipefd[0], &byte, 1);
}

static void *in_sleep(void *arg) {
    (void)arg;
    struct timespec ts = {3600, 0};
    atomic_fetch_add(&started, 1);
    nanosleep(&ts, NULL);
    return NULL;
}

static void *spinning(void *arg) {
    (void)arg;
    atomic_fetch_add(&started, 1);
    for (;;) {
        atomic_fetch_add(&counter, 1);
    }
    return NULL;
}

static void *adder(void *arg) {
    atomic_fetch_add(&counter, (long)arg);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "again") == 0) {
        pthread_t threads[4];
        for (long i = 0; i < 4; i++) {
            pthread_create(&threads[i], NULL, adder, (void *)(i + 1));
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(threads[i], NULL);
        }
        printf("after exec: pid==tid %d sum=%ld\n", getpid() == (int)syscall(SYS_gettid),
               atomic_load(&counter));
        return 0;
    }
    if (pipe(pipefd) != 0) {
        return 1;
    }
    pthread_t thread;
    pthread_create(&thread, NULL, in_futex, NULL);
    pthread_create(&thread, NULL, in_read, NULL);
    pthread_create(&thread, NULL, in_sleep, NULL);
    pthread_create(&thread, NULL, spinning, NULL);
    while (atomic_load(&started) < 4) {
        sched_yield();
    }
    struct timespec ts = {0, 50000000};
    nanosleep(&ts, NULL);
    printf("before exec\n");
    fflush(stdout);
    char *args[] = {argv[0], "again", NULL};
    execv(argv[0], args);
    perror("execv");
    return 1;
}
