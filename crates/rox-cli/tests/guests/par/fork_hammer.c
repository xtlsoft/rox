// fork from a thread while siblings hammer a mutex and malloc.
//
// Four threads take and release one mutex and allocate and free blocks of varying size
// without a pause; the main thread forks fifty times. Each child holds only the forking
// thread: it allocates, prints (stdio's and malloc's locks must be usable, whatever a sibling
// held at the fork), takes the mutex and exits 0. The parent reaps each child before the next
// fork, so the output order is fixed.
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define HAMMERS 4
#define FORKS 50

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static long guarded;
static atomic_int stop;
static atomic_int started;

static void *hammer(void *arg) {
    unsigned seed = (unsigned)(long)arg * 2654435761u + 1;
    atomic_fetch_add(&started, 1);
    while (!atomic_load(&stop)) {
        seed = seed * 1103515245u + 12345u;
        size_t size = 16 + (seed >> 16) % 4000;
        char *block = malloc(size);
        memset(block, (int)seed, size);
        pthread_mutex_lock(&lock);
        guarded++;
        pthread_mutex_unlock(&lock);
        free(block);
    }
    return NULL;
}

// The mutex in the child is the copy of one a sibling may have held: glibc gives no promise
// about it, so the child (like any careful program) re-creates it in an atfork handler.
static void child_reinit(void) { pthread_mutex_init(&lock, NULL); }

int main(void) {
    pthread_t threads[HAMMERS];
    pthread_atfork(NULL, NULL, child_reinit);
    for (long i = 0; i < HAMMERS; i++) {
        pthread_create(&threads[i], NULL, hammer, (void *)i);
    }
    while (atomic_load(&started) < HAMMERS) {
        sched_yield();
    }
    int good = 0;
    for (int i = 0; i < FORKS; i++) {
        fflush(stdout);
        pid_t pid = fork();
        if (pid < 0) {
            perror("fork");
            return 1;
        }
        if (pid == 0) {
            size_t total = 0;
            for (int n = 0; n < 200; n++) {
                size_t size = 24 + (size_t)n * 37;
                char *block = malloc(size);
                if (!block) {
                    _exit(3);
                }
                memset(block, n, size);
                total += size;
                if (n % 3) {
                    free(block);
                }
            }
            pthread_mutex_lock(&lock);
            pthread_mutex_unlock(&lock);
            printf("child %d allocated %zu tid==pid %d\n", i, total, getpid() == gettid());
            exit(0);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) != pid) {
            perror("waitpid");
            return 1;
        }
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            good++;
        } else {
            printf("child %d: status %#x\n", i, status);
        }
    }
    atomic_store(&stop, 1);
    for (int i = 0; i < HAMMERS; i++) {
        pthread_join(threads[i], NULL);
    }
    printf("%d of %d children exited 0, hammers ran %d\n", good, FORKS, guarded > 0);
    return good == FORKS ? 0 : 1;
}
