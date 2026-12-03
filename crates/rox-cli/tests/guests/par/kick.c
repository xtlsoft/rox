// A thread blocked in the kernel takes a signal from a sibling promptly.
//
// For each blocking call (read on an empty pipe, a futex wait, nanosleep, epoll_wait) and each
// handler flavour (with and without SA_RESTART), a worker blocks, the main thread sends it
// SIGUSR1 with pthread_kill, and the handler records when it ran. The handler must run within
// 50 ms of the kill (the best of three rounds: the host may be busy), and the call must end the
// way Linux ends it: EINTR without SA_RESTART; with it, read and an untimed futex wait are
// restarted (and end when the main thread feeds them), nanosleep and epoll_wait still EINTR.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static long long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static atomic_llong handled_at;
static atomic_int handled;
static atomic_int entering; // the worker is about to block
static atomic_int done;
static int pipefd[2];
static int epfd;
static atomic_int word;
static int kind;
static long result;
static int result_errno;

static void on_usr1(int signo) {
    (void)signo;
    atomic_store(&handled_at, now_ns());
    atomic_fetch_add(&handled, 1);
}

static void *worker(void *arg) {
    (void)arg;
    atomic_store(&entering, 1);
    errno = 0;
    switch (kind) {
    case 0: {
        char byte;
        result = read(pipefd[0], &byte, 1);
        break;
    }
    case 1:
        result = syscall(SYS_futex, &word, FUTEX_WAIT, 0, NULL, NULL, 0);
        break;
    case 2: {
        struct timespec ts = {10, 0};
        result = nanosleep(&ts, NULL);
        break;
    }
    default: {
        struct epoll_event event;
        result = epoll_wait(epfd, &event, 1, -1);
        break;
    }
    }
    result_errno = errno;
    atomic_store(&done, 1);
    return NULL;
}

static void pause_ms(int ms) {
    struct timespec ts = {ms / 1000, (ms % 1000) * 1000000L};
    while (nanosleep(&ts, &ts) != 0) {
    }
}

int main(void) {
    static const char *names[] = {"read", "futex", "nanosleep", "epoll"};
    if (pipe(pipefd) != 0) {
        return 1;
    }
    epfd = epoll_create1(0);
    struct epoll_event event = {.events = EPOLLIN, .data.fd = pipefd[0]};
    epoll_ctl(epfd, EPOLL_CTL_ADD, pipefd[0], &event);
    for (int restart = 0; restart < 2; restart++) {
        struct sigaction action;
        memset(&action, 0, sizeof action);
        action.sa_handler = on_usr1;
        action.sa_flags = restart ? SA_RESTART : 0;
        sigaction(SIGUSR1, &action, NULL);
        for (kind = 0; kind < 4; kind++) {
            long long best = -1;
            int ok = 1;
            for (int round = 0; round < 3; round++) {
                atomic_store(&handled, 0);
                atomic_store(&entering, 0);
                atomic_store(&done, 0);
                atomic_store(&word, 0);
                pthread_t thread;
                pthread_create(&thread, NULL, worker, NULL);
                while (!atomic_load(&entering)) {
                    sched_yield();
                }
                pause_ms(60); // let it block
                long long sent = now_ns();
                pthread_kill(thread, SIGUSR1);
                for (int spin = 0; spin < 2000 && !atomic_load(&handled); spin++) {
                    pause_ms(1);
                }
                long long latency = atomic_load(&handled) ? atomic_load(&handled_at) - sent : -1;
                int restarted = restart && kind < 2;
                if (restarted) {
                    // The call was restarted: it is still blocked until it is fed.
                    pause_ms(30);
                    if (atomic_load(&done)) {
                        ok = 0;
                    }
                    if (kind == 0) {
                        if (write(pipefd[1], "x", 1) != 1) {
                            ok = 0;
                        }
                    } else {
                        atomic_store(&word, 1);
                        syscall(SYS_futex, &word, FUTEX_WAKE, 1, NULL, NULL, 0);
                    }
                }
                pthread_join(thread, NULL);
                if (restarted) {
                    if (kind == 0 ? result != 1 : result != 0) {
                        ok = 0;
                    }
                } else if (result != -1 || result_errno != EINTR) {
                    ok = 0;
                }
                if (atomic_load(&handled) != 1) {
                    ok = 0;
                }
                if (latency >= 0 && (best < 0 || latency < best)) {
                    best = latency;
                }
                if (ok && best >= 0 && best < 50000000LL) {
                    break;
                }
            }
            printf("%s restart=%d prompt=%d outcome=%s\n", names[kind], restart,
                   best >= 0 && best < 50000000LL, ok ? "ok" : "BAD");
            fprintf(stderr, "%s restart=%d latency_us=%lld\n", names[kind], restart, best / 1000);
        }
    }
    return 0;
}
