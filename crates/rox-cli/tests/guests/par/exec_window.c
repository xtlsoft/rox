// execve from a thread that is not the leader while its siblings wait for the translator.
//
// Six threads call through a table of small functions, so they keep entering blocks that the
// tier-up's profile window counts; when the window's budget is spent they all go for the
// translator at once, and all but one wait for it. A seventh thread makes execve calls that
// fail (each one stops the world like a real one) until one takes long, which is what a stop
// looks like that had to wait for the thread working in the translator; then it execs the
// program again, argv[1] times in a chain. A sibling that the exec ended while it waited
// must leave when it gets the lock: it must not go on to run a block it remembers, whose
// code went with the old image's cache (a host SIGSEGV at a code-cache address). The last
// image prints one line.
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define SPINNERS 6

#define F(n)                                                                                 \
    static __attribute__((noinline)) unsigned long f##n(unsigned long x) {                   \
        for (int i = 0; i < 3; i++) {                                                        \
            x = x * 6364136223846793005ul + n;                                               \
            x ^= x >> (7 + n % 13);                                                          \
        }                                                                                    \
        return x;                                                                            \
    }
#define F8(n) F(n##0) F(n##1) F(n##2) F(n##3) F(n##4) F(n##5) F(n##6) F(n##7)
F8(1) F8(2) F8(3) F8(4) F8(5) F8(6) F8(7) F8(8)
#define R(n) f##n,
#define R8(n) R(n##0) R(n##1) R(n##2) R(n##3) R(n##4) R(n##5) R(n##6) R(n##7)
static unsigned long (*const table[])(unsigned long) = {R8(1) R8(2) R8(3) R8(4)
                                                        R8(5) R8(6) R8(7) R8(8)};

static char *self;
static int rounds;
static atomic_int started;
static atomic_ulong sink;

static void *spinner(void *arg) {
    unsigned long x = (unsigned long)arg;
    atomic_fetch_add(&started, 1);
    for (unsigned long i = 0;; i++) {
        x = table[(x >> 20) % 64](x + i);
        if (i % 4096 == 0) {
            atomic_store(&sink, x);
        }
    }
    return NULL;
}

static void *execer(void *arg) {
    (void)arg;
    while (atomic_load(&started) < SPINNERS) {
        sched_yield();
    }
    // An exec that fails stops the world like one that succeeds. A stop that took long had
    // to wait for a sibling that was busy in the translator, with the others queued behind
    // it: that is the moment for the real exec.
    char *none[] = {"none", NULL};
    for (int i = 0; i < 20000; i++) {
        struct timespec before, after;
        clock_gettime(CLOCK_MONOTONIC, &before);
        execv("/nonexistent/exec_window", none);
        clock_gettime(CLOCK_MONOTONIC, &after);
        long ns = (after.tv_sec - before.tv_sec) * 1000000000L + after.tv_nsec - before.tv_nsec;
        if (ns > 400000 && i > 8) {
            break;
        }
    }
    char left[32];
    snprintf(left, sizeof left, "%d", rounds - 1);
    char *args[] = {self, left, NULL};
    execv(self, args);
    perror("execv");
    _exit(1);
}

int main(int argc, char **argv) {
    self = argv[0];
    rounds = argc > 1 ? atoi(argv[1]) : 40;
    if (rounds <= 0) {
        printf("every exec left a working image, pid is tid %d\n", getpid() == gettid());
        return 0;
    }
    pthread_t thread;
    for (long i = 0; i < SPINNERS; i++) {
        pthread_create(&thread, NULL, spinner, (void *)(i + 1));
    }
    pthread_create(&thread, NULL, execer, NULL);
    for (;;) {
        pause();
    }
}
