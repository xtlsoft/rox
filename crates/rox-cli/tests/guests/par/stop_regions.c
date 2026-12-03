// Threads inside hot loops (regions on T2) must still reach a safe point: a fork stops the
// world, a guest fault inside the loop finds its recovery stub, and the process can exit
// while they spin (M6 of docs/design/PARALLEL-THREADS.md: polls on every backward region
// edge).
//
// Usage: stop_regions [workers] [forks] [leave]. Prints only scheduling-independent values.
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static atomic_int stop;
static atomic_int started;
static atomic_int faults;
static atomic_int bad;
static uint32_t *page;

static void on_segv(int sig, siginfo_t *info, void *context) {
    (void)sig;
    (void)context;
    if ((uintptr_t)info->si_addr >> 12 != (uintptr_t)page >> 12) _exit(40);
    atomic_fetch_add(&faults, 1);
    mprotect(page, 4096, PROT_READ);
}

// A loop with a data-dependent branch, so it is several blocks and a region candidate.
__attribute__((noinline)) static uint64_t churn(uint64_t x, const uint32_t *table, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t v = table[i & 1023];
        if (v & 1) x = x * 6364136223846793005ull + v;
        else x ^= x >> 29;
    }
    return x;
}

static void *spinner(void *arg) {
    uint64_t x = (uint64_t)(intptr_t)arg;
    atomic_fetch_add(&started, 1);
    while (!atomic_load_explicit(&stop, memory_order_relaxed)) x = churn(x, page, 4096);
    return (void *)(uintptr_t)(x | 1);
}

int main(int argc, char **argv) {
    int workers = argc > 1 ? atoi(argv[1]) : 3;
    int forks = argc > 2 ? atoi(argv[2]) : 20;
    int leave = argc > 3;
    if (workers < 1 || workers > 16) return 2;
    page = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) return 3;
    for (int i = 0; i < 1024; i++) page[i] = (uint32_t)i * 2654435761u;
    mprotect(page, 4096, PROT_READ);
    struct sigaction sa = {0};
    sa.sa_sigaction = on_segv;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    pthread_t t[16];
    for (int i = 0; i < workers; i++) pthread_create(&t[i], NULL, spinner, (void *)(intptr_t)(i + 1));
    while (atomic_load(&started) < workers) sched_yield();
    // Let the loops get hot before anything interrupts them.
    uint64_t own = churn(7, page, 3000000);
    int reaped = 0;
    for (int i = 0; i < forks; i++) {
        pid_t pid = fork();
        if (pid == 0) {
            // The child has one thread; its copy of the loop is as hot as the parent's.
            uint64_t x = churn(i, page, 200000);
            _exit((int)(x % 50) + 1);
        }
        int status = 0;
        if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) atomic_store(&bad, 1);
        else if (WEXITSTATUS(status) != (int)(churn(i, page, 200000) % 50) + 1) atomic_store(&bad, 1);
        else reaped++;
        // Take the table away from the spinning loops: each time one of them faults in the
        // middle of its loop, and its handler gives the page back.
        // (A handler that was already running gives it back early, so it is taken away
        // again until a new fault is counted.)
        int before = atomic_load(&faults);
        while (atomic_load(&faults) == before) {
            mprotect(page, 4096, PROT_NONE);
            sched_yield();
        }
    }
    printf("forks=%d faulted=%d own=%016llx bad=%d\n", reaped, atomic_load(&faults) >= forks,
           (unsigned long long)own, atomic_load(&bad));
    fflush(stdout);
    if (leave) {
        // The spinners never stop: the process ends under them.
        _exit(atomic_load(&bad));
    }
    atomic_store(&stop, 1);
    for (int i = 0; i < workers; i++) {
        void *ret;
        pthread_join(t[i], &ret);
        if (!ret) atomic_store(&bad, 1);
    }
    return atomic_load(&bad);
}
