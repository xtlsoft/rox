// Signal routing and timers with compute-bound threads (M4d).
//
// 1. An interval timer (setitimer) fires while every thread spins without a syscall.
// 2. pthread_kill reaches the named thread while it spins.
// 3. A process-directed kill is taken by the one thread that does not block the signal.
// 4. A timer_create(SIGEV_THREAD_ID) timer signals the named thread.
// 5. CLOCK_THREAD_CPUTIME_ID counts the calling thread only, and pthread_getcpuclockid reads
//    another thread's CPU time.
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static atomic_int fired;
static atomic_int fired_tid;
static atomic_int stop;
static atomic_int worker_tid;
static atomic_int worker_ready;
static atomic_int block_usr2;

static void on_signal(int signo) {
    (void)signo;
    atomic_store(&fired_tid, (int)syscall(SYS_gettid));
    atomic_fetch_add(&fired, 1);
}

// Spin without a system call until told to stop.
static void *spinner(void *arg) {
    (void)arg;
    atomic_store(&worker_tid, (int)syscall(SYS_gettid));
    atomic_store(&worker_ready, 1);
    volatile unsigned long count = 0;
    while (!atomic_load(&stop)) {
        count++;
    }
    return NULL;
}

// Spin, without any system call, until a handler ran; gives up after a few billion turns.
static int spin_until_fired(void) {
    for (int round = 0; round < 3000; round++) {
        for (volatile int i = 0; i < 1000000; i++) {
            if (atomic_load(&fired)) {
                return 1;
            }
        }
    }
    return atomic_load(&fired) != 0;
}

static long long cpu_ns(clockid_t clock) {
    struct timespec ts;
    if (clock_gettime(clock, &ts) != 0) {
        return -1;
    }
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int main(void) {
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_handler = on_signal;
    sigaction(SIGALRM, &action, NULL);
    sigaction(SIGUSR1, &action, NULL);
    sigaction(SIGUSR2, &action, NULL);
    sigaction(SIGRTMIN + 1, &action, NULL);

    pthread_t thread;
    pthread_create(&thread, NULL, spinner, NULL);
    while (!atomic_load(&worker_ready)) {
    }
    int me = (int)syscall(SYS_gettid);
    int worker = atomic_load(&worker_tid);

    // 1. setitimer while everything spins.
    struct itimerval timer = {{0, 0}, {0, 50000}};
    setitimer(ITIMER_REAL, &timer, NULL);
    printf("itimer fired=%d\n", spin_until_fired());

    // 2. pthread_kill to the spinning worker.
    atomic_store(&fired, 0);
    pthread_kill(thread, SIGUSR1);
    int got = spin_until_fired();
    printf("pthread_kill fired=%d on_worker=%d\n", got, atomic_load(&fired_tid) == worker);

    // 3. Process-directed, blocked in the main thread: the worker takes it.
    atomic_store(&fired, 0);
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGUSR2);
    pthread_sigmask(SIG_BLOCK, &set, NULL);
    kill(getpid(), SIGUSR2);
    got = spin_until_fired();
    printf("kill fired=%d on_worker=%d\n", got, atomic_load(&fired_tid) == worker);
    pthread_sigmask(SIG_UNBLOCK, &set, NULL);

    // 4. SIGEV_THREAD_ID, once at the worker and once at the main thread.
    for (int round = 0; round < 2; round++) {
        int target = round == 0 ? worker : me;
        atomic_store(&fired, 0);
        struct sigevent event;
        memset(&event, 0, sizeof event);
        event.sigev_notify = SIGEV_THREAD_ID;
        event.sigev_signo = SIGRTMIN + 1;
        event._sigev_un._tid = target;
        timer_t id;
        int created = timer_create(CLOCK_MONOTONIC, &event, &id);
        struct itimerspec spec = {{0, 0}, {0, 30000000}};
        timer_settime(id, 0, &spec, NULL);
        got = spin_until_fired();
        printf("thread_id created=%d fired=%d on_target=%d\n", created == 0, got,
               atomic_load(&fired_tid) == target);
        timer_delete(id);
    }

    // 5. CPU-time clocks: the worker has been spinning all along, a new thread that only
    // sleeps has used next to nothing, and each thread's own clock says so.
    clockid_t worker_clock;
    int have = pthread_getcpuclockid(thread, &worker_clock);
    long long before = cpu_ns(worker_clock);
    long long mine_before = cpu_ns(CLOCK_THREAD_CPUTIME_ID);
    struct timespec nap = {0, 200000000};
    nanosleep(&nap, NULL);
    long long worker_used = cpu_ns(worker_clock) - before;
    long long mine_used = cpu_ns(CLOCK_THREAD_CPUTIME_ID) - mine_before;
    printf("cpuclock have=%d worker_ran=%d sleeper_idle=%d\n", have == 0 && before >= 0,
           worker_used > 20000000LL, mine_used < 10000000LL);

    atomic_store(&stop, 1);
    pthread_join(thread, NULL);
    return 0;
}
