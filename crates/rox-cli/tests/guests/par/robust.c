// A thread dies holding a robust mutex; the next locker sees EOWNERDEAD and repairs it.
// Then the same across a fork with a process-shared robust mutex.
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
static pthread_mutex_t lock;
static void *die_holding(void *arg) {
    (void)arg;
    pthread_mutex_lock(&lock);
    return NULL;
}
static void *wait_for_it(void *arg) {
    int r = pthread_mutex_lock(&lock);
    *(int *)arg = r;
    if (r == EOWNERDEAD) pthread_mutex_consistent(&lock);
    pthread_mutex_unlock(&lock);
    return NULL;
}
int main(void) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
    pthread_mutex_init(&lock, &attr);
    // A waiter is already blocked when the owner dies.
    pthread_mutex_lock(&lock);
    pthread_t waiter, owner;
    int waiter_result = -1;
    pthread_create(&waiter, NULL, wait_for_it, &waiter_result);
    usleep(20000);
    pthread_mutex_unlock(&lock);
    pthread_join(waiter, NULL);
    printf("uncontended waiter: %d\n", waiter_result);
    pthread_create(&owner, NULL, die_holding, NULL);
    pthread_join(owner, NULL);
    int r = pthread_mutex_lock(&lock);
    printf("after owner death: %s\n", r == EOWNERDEAD ? "EOWNERDEAD" : r == 0 ? "0" : "other");
    if (r == EOWNERDEAD) pthread_mutex_consistent(&lock);
    pthread_mutex_unlock(&lock);
    printf("relock: %d\n", pthread_mutex_lock(&lock));
    pthread_mutex_unlock(&lock);

    pthread_mutex_t *shared = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
    pthread_mutex_init(shared, &attr);
    pid_t child = fork();
    if (child == 0) {
        pthread_mutex_lock(shared);
        _exit(0);
    }
    int status;
    waitpid(child, &status, 0);
    r = pthread_mutex_lock(shared);
    printf("after child death: %s\n", r == EOWNERDEAD ? "EOWNERDEAD" : r == 0 ? "0" : "other");
    return 0;
}
