// ITIMER_PROF and ITIMER_VIRTUAL: interval timers on the process's CPU time.
//
// With two threads spinning and a 5 ms ITIMER_PROF, SIGPROF arrives many times in 300 ms of
// wall time (the process burns CPU on two threads) and getitimer reports the interval. With
// every thread asleep the process uses no CPU and the timer stands still. A one-shot
// ITIMER_VIRTUAL fires once.
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static atomic_int prof, vtalrm, spin, quit;

static void on_prof(int signo) { (void)signo; atomic_fetch_add(&prof, 1); }
static void on_vtalrm(int signo) { (void)signo; atomic_fetch_add(&vtalrm, 1); }

static void *worker(void *arg) {
    (void)arg;
    while (!atomic_load(&quit)) {
        if (!atomic_load(&spin)) {
            struct timespec ts = {0, 1000000};
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

static void wall_sleep(long ms) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    end.tv_nsec += ms * 1000000;
    end.tv_sec += end.tv_nsec / 1000000000;
    end.tv_nsec %= 1000000000;
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &end, NULL) != 0) {
    }
}

int main(void) {
    struct sigaction action = {0};
    action.sa_flags = SA_RESTART;
    action.sa_handler = on_prof;
    sigaction(SIGPROF, &action, NULL);
    action.sa_handler = on_vtalrm;
    sigaction(SIGVTALRM, &action, NULL);
    pthread_t threads[2];
    for (int i = 0; i < 2; i++) {
        pthread_create(&threads[i], NULL, worker, NULL);
    }
    struct itimerval every = {{0, 5000}, {0, 5000}}, off = {{0, 0}, {0, 0}}, cur;
    atomic_store(&spin, 1);
    setitimer(ITIMER_PROF, &every, NULL);
    getitimer(ITIMER_PROF, &cur);
    int interval = cur.it_interval.tv_usec == 5000 && (cur.it_value.tv_sec || cur.it_value.tv_usec);
    wall_sleep(300);
    int busy = atomic_load(&prof);
    atomic_store(&spin, 0);
    wall_sleep(50);
    int settled = atomic_load(&prof);
    wall_sleep(300);
    int idle = atomic_load(&prof) - settled;
    setitimer(ITIMER_PROF, &off, &cur);
    int was_armed = cur.it_interval.tv_usec == 5000;
    getitimer(ITIMER_PROF, &cur);
    int disarmed = !cur.it_value.tv_sec && !cur.it_value.tv_usec;
    int after_off = atomic_load(&prof);
    struct itimerval once = {{0, 0}, {0, 20000}};
    atomic_store(&spin, 1);
    setitimer(ITIMER_VIRTUAL, &once, NULL);
    wall_sleep(300);
    atomic_store(&quit, 1);
    for (int i = 0; i < 2; i++) {
        pthread_join(threads[i], NULL);
    }
    printf("prof while busy %d, getitimer %d, quiet while idle %d, old value %d, disarmed %d, "
           "none after %d, vtalrm once %d\n",
           busy >= 20, interval, idle <= 10, was_armed, disarmed, atomic_load(&prof) == after_off,
           atomic_load(&vtalrm) == 1);
    return 0;
}
