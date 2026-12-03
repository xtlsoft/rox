// A SIGCHLD handler runs promptly while every thread sits in a futex wait.
//
// The main thread and two siblings block on semaphores; a forked child exits after 50 ms.
// Nothing in the process makes a syscall that would notice the exit, so the handler only
// runs if the child's exit itself wakes a thread. The handler posts the semaphore the main
// thread waits on. Three rounds; each must see the handler within a second of the exit.
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static sem_t done, never;
static volatile sig_atomic_t handled;

static void on_child(int signo) {
    (void)signo;
    handled++;
    sem_post(&done);
}

static void *sleeper(void *arg) {
    (void)arg;
    while (sem_wait(&never) != 0) {
    }
    return NULL;
}

static long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

int main(void) {
    sem_init(&done, 0, 0);
    sem_init(&never, 0, 0);
    struct sigaction action = {0};
    action.sa_handler = on_child;
    action.sa_flags = SA_RESTART;
    sigaction(SIGCHLD, &action, NULL);
    pthread_t thread;
    pthread_create(&thread, NULL, sleeper, NULL);
    pthread_create(&thread, NULL, sleeper, NULL);
    int prompt = 0, reaped = 0;
    for (int round = 0; round < 3; round++) {
        long start = now_ms();
        pid_t pid = fork();
        if (pid == 0) {
            struct timespec ts = {0, 50000000};
            nanosleep(&ts, NULL);
            _exit(round + 1);
        }
        while (sem_wait(&done) != 0 && errno == EINTR) {
        }
        long took = now_ms() - start;
        prompt += took >= 40 && took < 1050;
        int status = 0;
        reaped += waitpid(pid, &status, WNOHANG) == pid && WEXITSTATUS(status) == round + 1;
    }
    printf("handler ran %d times, promptly %d, reaped %d\n", (int)handled, prompt, reaped);
    return 0;
}
