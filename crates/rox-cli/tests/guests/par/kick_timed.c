// A timed wait that is kicked without a signal for its thread keeps its deadline.
//
// The worker blocks SIGUSR1 and then waits 300 ms, once in a relative FUTEX_WAIT and once in
// nanosleep. Meanwhile the main thread sends it SIGUSR1 every 10 ms for well over the 300 ms:
// each one reaches the worker's host thread, finds the signal blocked, and the wait goes on.
// The wait must still end by its own timeout, after about 300 ms: a wait that started over
// with the full timeout at every kick would not end while the kicks last (900 ms).
#define _GNU_SOURCE
#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static long long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static atomic_int handled;
static atomic_int phase; // 1: waiting, 2: done, 3: the main thread sends no more signals
static int kind;
static long result;
static int result_errno;
static long long waited;
static int word;

static void on_usr1(int signo) {
    (void)signo;
    atomic_fetch_add(&handled, 1);
}

static void *worker(void *arg) {
    (void)arg;
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGUSR1);
    pthread_sigmask(SIG_BLOCK, &set, NULL);
    struct timespec ts = {0, 300000000L};
    atomic_store(&phase, 1);
    long long started = now_ns();
    errno = 0;
    if (kind == 0) {
        result = syscall(SYS_futex, &word, FUTEX_WAIT, 0, &ts, NULL, 0);
    } else {
        result = nanosleep(&ts, NULL);
    }
    result_errno = errno;
    waited = now_ns() - started;
    atomic_store(&phase, 2);
    // The main thread may be between its look at `phase` and its next pthread_kill: a signal
    // sent after the unblock below would run the handler a second time.
    while (atomic_load(&phase) != 3) {
        sched_yield();
    }
    // Take the pending signal now, so the count below shows it was really queued.
    pthread_sigmask(SIG_UNBLOCK, &set, NULL);
    return NULL;
}

int main(void) {
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_handler = on_usr1;
    sigaction(SIGUSR1, &action, NULL);
    for (kind = 0; kind < 2; kind++) {
        atomic_store(&phase, 0);
        atomic_store(&handled, 0);
        pthread_t thread;
        pthread_create(&thread, NULL, worker, NULL);
        while (atomic_load(&phase) == 0) {
            sched_yield();
        }
        for (int i = 0; i < 90 && atomic_load(&phase) != 2; i++) {
            pthread_kill(thread, SIGUSR1);
            struct timespec ts = {0, 10000000L};
            nanosleep(&ts, NULL);
        }
        while (atomic_load(&phase) != 2) {
            sched_yield();
        }
        atomic_store(&phase, 3);
        pthread_join(thread, NULL);
        int expected = kind == 0 ? (result == -1 && result_errno == ETIMEDOUT) : result == 0;
        printf("%s result=%s full=%d bounded=%d pending=%d\n", kind == 0 ? "futex" : "nanosleep",
               expected ? "ok" : "BAD", waited >= 299000000LL, waited < 700000000LL,
               atomic_load(&handled) == 1);
    }
    return 0;
}
