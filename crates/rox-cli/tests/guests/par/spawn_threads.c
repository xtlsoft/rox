// posix_spawn and vfork from a threaded process.
//
// Three threads each start a child of this program sixteen times (posix_spawn, which glibc
// implements with clone(CLONE_VM | CLONE_VFORK), and a plain vfork + exec on every fourth
// round) and reap it, while two more threads compute without a pause. A vfork suspends only
// the thread that called it: the computing threads must keep making progress while a child
// that delays its exit is alive.
#define _GNU_SOURCE
#include <pthread.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define SPAWNERS 3
#define ROUNDS 16

extern char **environ;
static char *self;
static atomic_int stop;
static atomic_long spins;
static atomic_int good;
static atomic_int progressed;

static void *spinning(void *arg) {
    (void)arg;
    while (!atomic_load(&stop)) {
        atomic_fetch_add(&spins, 1);
    }
    return NULL;
}

static void *spawner(void *arg) {
    long id = (long)arg;
    for (int round = 0; round < ROUNDS; round++) {
        char code[16];
        snprintf(code, sizeof code, "%ld", 10 + id * ROUNDS + round);
        char *args[] = {self, "child", code, NULL};
        pid_t pid;
        if (round % 4 == 3) {
            pid = vfork();
            if (pid == 0) {
                execv(self, args);
                _exit(127);
            }
        } else if (posix_spawn(&pid, self, NULL, NULL, args, environ) != 0) {
            pid = -1;
        }
        if (pid < 0) {
            continue;
        }
        int status = 0;
        if (waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
            WEXITSTATUS(status) == 10 + id * ROUNDS + round) {
            atomic_fetch_add(&good, 1);
        }
    }
    return NULL;
}

// A vfork child that sleeps before it exits: the thread that called vfork may be suspended for
// that long, the others are not.
static void *slow_vfork(void *arg) {
    (void)arg;
    long before = atomic_load(&spins);
    pid_t pid = vfork();
    if (pid == 0) {
        struct timespec ts = {0, 200000000};
        nanosleep(&ts, NULL);
        _exit(5);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    long after = atomic_load(&spins);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 5 && after - before > 1000) {
        atomic_store(&progressed, 1);
    }
    return NULL;
}

int main(int argc, char **argv) {
    self = argv[0];
    if (argc > 2 && strcmp(argv[1], "child") == 0) {
        char *block = malloc(1000);
        memset(block, 1, 1000);
        free(block);
        return atoi(argv[2]);
    }
    pthread_t spin[2], spawn[SPAWNERS], slow;
    for (int i = 0; i < 2; i++) {
        pthread_create(&spin[i], NULL, spinning, NULL);
    }
    for (long i = 0; i < SPAWNERS; i++) {
        pthread_create(&spawn[i], NULL, spawner, (void *)i);
    }
    for (int i = 0; i < SPAWNERS; i++) {
        pthread_join(spawn[i], NULL);
    }
    pthread_create(&slow, NULL, slow_vfork, NULL);
    pthread_join(slow, NULL);
    atomic_store(&stop, 1);
    for (int i = 0; i < 2; i++) {
        pthread_join(spin[i], NULL);
    }
    printf("%d of %d children returned their code, siblings ran during a vfork %d\n",
           atomic_load(&good), SPAWNERS * ROUNDS, atomic_load(&progressed));
    return 0;
}
