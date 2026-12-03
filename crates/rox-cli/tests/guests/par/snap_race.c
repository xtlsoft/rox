// One thread changes a function (rewrites it, or unmaps it) while another thread's first call
// of it is being translated. `ROX_TEST_SNAP_DELAY=566660000:<ms>` holds the translation
// between its compile and the check of what it read, and the change lands in that window.
//
// The changer runs its whole routine once on a scratch page first, so nothing it executes
// during the race needs the translator (which the caller's translation holds).
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CODE ((uint32_t *)0x566660000UL)
#define WARM ((uint32_t *)0x566680000UL)

static atomic_int go, done;
static int unmap;
static sigjmp_buf env;

__attribute__((noinline)) static void emit(uint32_t *page, unsigned value) {
    page[0] = 0x52800000u | (value << 5); // mov w0, #value
    page[1] = 0xd65f03c0u;                // ret
    __builtin___clear_cache((char *)page, (char *)(page + 2));
}

__attribute__((noinline)) static void *map(uint32_t *page) {
    return mmap(page, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
}

static void on_segv(int signo) {
    (void)signo;
    siglongjmp(env, 1);
}

__attribute__((noinline)) static int call(uint32_t *page) {
    if (sigsetjmp(env, 1)) return -1;
    return ((int (*)(void))page)();
}

static void *changer(void *arg) {
    (void)arg;
    for (int round = 1; round <= 2; round++) {
        uint32_t *page = round == 1 ? WARM : CODE;
        while (atomic_load(&go) < round) usleep(200);
        usleep(60000);
        if (unmap)
            munmap(page, 4096);
        else
            emit(page, 2);
        atomic_store(&done, round);
    }
    return 0;
}

int main(int argc, char **argv) {
    unmap = argc > 1 && !strcmp(argv[1], "unmap");
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_segv;
    sigaction(SIGSEGV, &sa, 0);
    if (map(CODE) == MAP_FAILED || map(WARM) == MAP_FAILED) return 2;
    emit(CODE, 1);
    emit(WARM, 1);
    pthread_t thread;
    pthread_create(&thread, 0, changer, 0);
    // Warm-up round: the same race on the scratch page, without the delay.
    atomic_store(&go, 1);
    int warm = call(WARM);
    while (atomic_load(&done) < 1) usleep(200);
    int warm_after = call(WARM);
    // The race: this first call of CODE is translated while the changer changes it.
    atomic_store(&go, 2);
    int first = call(CODE);
    while (atomic_load(&done) < 2) usleep(200);
    int second = call(CODE);
    pthread_join(thread, 0);
    int third = 0;
    if (unmap) {
        // New code at the same address.
        if (map(CODE) == MAP_FAILED) return 3;
        emit(CODE, 3);
        third = call(CODE);
    }
    int changed = unmap ? -1 : 2;
    printf("warm=%s,%d first=%s second=%d third=%d\n",
           warm == 1 || warm == changed ? "ok" : "bad", warm_after,
           first == 1 || first == changed ? "ok" : "bad", second, third);
    return 0;
}
