// execve from a thread that is not the thread-group leader.
//
// Linux gives the exec'ing thread the leader's tid: in the new image getpid() and gettid()
// both equal the old process id, and every other thread (the old leader included) is gone.
// The program runs the case twice: in a forked child, whose parent checks the pid it reaps,
// and then in the top-level process itself. The old leader is blocked in pause() the first
// time and has called pthread_exit() the second time; siblings spin and sleep.
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static char *self;
static const char *stage;
static atomic_int started;
static atomic_long counter;

static void *spinning(void *arg) {
    (void)arg;
    atomic_fetch_add(&started, 1);
    for (;;) {
        atomic_fetch_add(&counter, 1);
    }
    return NULL;
}

static void *sleeping(void *arg) {
    (void)arg;
    struct timespec ts = {3600, 0};
    atomic_fetch_add(&started, 1);
    nanosleep(&ts, NULL);
    return NULL;
}

static void *execer(void *arg) {
    (void)arg;
    while (atomic_load(&started) < 2) {
        sched_yield();
    }
    struct timespec ts = {0, 20000000};
    nanosleep(&ts, NULL);
    char pid[32], tid[32];
    snprintf(pid, sizeof pid, "%d", getpid());
    snprintf(tid, sizeof tid, "%d", (int)syscall(SYS_gettid));
    char *args[] = {self, "after", (char *)stage, pid, tid, NULL};
    execv(self, args);
    perror("execv");
    _exit(1);
}

static void *adder(void *arg) {
    atomic_fetch_add(&counter, (long)arg);
    return NULL;
}

// A contended priority-inheritance mutex: the kernel checks the owner tid in the futex word
// against the thread that unlocks, so this only works when the thread's tid is what
// gettid() says it is.
static pthread_mutex_t pi_lock;
static atomic_int pi_waiting;

static void *pi_waiter(void *arg) {
    (void)arg;
    atomic_store(&pi_waiting, 1);
    long failed = pthread_mutex_lock(&pi_lock);
    failed |= pthread_mutex_unlock(&pi_lock);
    return (void *)failed;
}

static int pi_works(void) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(&pi_lock, &attr);
    int failed = pthread_mutex_lock(&pi_lock);
    pthread_t thread;
    pthread_create(&thread, NULL, pi_waiter, NULL);
    while (!atomic_load(&pi_waiting)) {
        sched_yield();
    }
    struct timespec ts = {0, 20000000};
    nanosleep(&ts, NULL);
    failed |= pthread_mutex_unlock(&pi_lock);
    void *result = NULL;
    pthread_join(thread, &result);
    return !failed && result == NULL;
}

static void threaded_exec(int leader_exits) {
    pthread_t thread;
    pthread_create(&thread, NULL, spinning, NULL);
    pthread_create(&thread, NULL, sleeping, NULL);
    pthread_create(&thread, NULL, execer, NULL);
    if (leader_exits) {
        pthread_exit(NULL);
    }
    for (;;) {
        pause();
    }
}

int main(int argc, char **argv) {
    self = argv[0];
    if (argc > 4 && strcmp(argv[1], "after") == 0) {
        int old_pid = atoi(argv[3]), old_tid = atoi(argv[4]);
        int pid = getpid(), tid = (int)syscall(SYS_gettid);
        // The new image is an ordinary process: it runs threads of its own.
        pthread_t threads[4];
        for (long i = 0; i < 4; i++) {
            pthread_create(&threads[i], NULL, adder, (void *)(i + 1));
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(threads[i], NULL);
        }
        printf("%s: pid kept %d, tid is the leader's %d, execer was not the leader %d, sum %ld, "
               "pi mutex %d\n",
               argv[2], pid == old_pid, tid == old_pid, old_tid != old_pid,
               atomic_load(&counter), pi_works());
        fflush(stdout);
        if (strcmp(argv[2], "child") == 0) {
            return 7;
        }
        return 0;
    }
    pid_t pid = fork();
    if (pid == 0) {
        stage = "child";
        threaded_exec(0);
    }
    int status = 0;
    pid_t reaped = waitpid(pid, &status, 0);
    printf("parent: reaped the child's pid %d, status %d\n", reaped == pid,
           WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    fflush(stdout);
    stage = "top";
    threaded_exec(1);
    return 1;
}
