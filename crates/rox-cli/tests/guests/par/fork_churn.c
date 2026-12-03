// fork while sibling threads start and end.
//
// Three threads create and join short-lived threads without a pause, so at any moment some
// host thread of the emulator is being set up or torn down, while the main thread forks
// argv[1] children (60 by default). A child must be able to do everything a process does on
// its way out although the threads that were starting or ending at the fork do not exist in
// it: every fourth child starts and joins a thread of its own, every child exits with its
// own code. (A child that inherited a lock held by a starting or ending thread never exits,
// and the parent's waitpid never returns.)
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHURNERS 3

static atomic_int stop;
static atomic_long churned;

static void *brief(void *arg) { return arg; }

static void *churner(void *arg) {
    (void)arg;
    while (!atomic_load(&stop)) {
        pthread_t thread;
        if (pthread_create(&thread, NULL, brief, NULL) == 0) {
            pthread_join(thread, NULL);
            atomic_fetch_add(&churned, 1);
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    int forks = argc > 1 ? atoi(argv[1]) : 60;
    pthread_t churners[CHURNERS];
    for (int i = 0; i < CHURNERS; i++) {
        pthread_create(&churners[i], NULL, churner, NULL);
    }
    int good = 0, threads_in_children = 0;
    for (int i = 0; i < forks; i++) {
        pid_t pid = fork();
        if (pid == 0) {
            int code = i % 100;
            if (i % 4 == 0) {
                pthread_t thread;
                void *result = NULL;
                if (pthread_create(&thread, NULL, brief, &code) != 0 ||
                    pthread_join(thread, &result) != 0 || result != &code) {
                    _exit(120);
                }
                code += 100;
            }
            _exit(code);
        }
        int status = 0;
        if (pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status)) {
            int want = i % 100 + (i % 4 == 0 ? 100 : 0);
            good += WEXITSTATUS(status) == want;
            threads_in_children += i % 4 == 0 && WEXITSTATUS(status) == want;
        }
    }
    atomic_store(&stop, 1);
    for (int i = 0; i < CHURNERS; i++) {
        pthread_join(churners[i], NULL);
    }
    printf("%d of %d children exited with their code, %d ran a thread, churn %d\n", good, forks,
           threads_in_children, atomic_load(&churned) > 0);
    return 0;
}
