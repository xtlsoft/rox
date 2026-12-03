// Syscalls that do not change the memory map (file and pipe I/O, clock reads, descriptor
// churn) run on several threads while others map, protect and unmap memory and one thread
// keeps executing fresh code. Every thread checks what it reads; the output is a fixed line.
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define ROUNDS 3000
static atomic_int bad;
static char path[64];

static void *file_io(void *arg) {
    long id = (long)arg;
    int fd = open(path, O_RDONLY);
    char buf[4096];
    for (int i = 0; i < ROUNDS; i++) {
        off_t at = ((i * 7 + id) % 64) * 4096;
        ssize_t n = (i & 1) ? pread(fd, buf, sizeof buf, at)
                            : (lseek(fd, at, SEEK_SET), read(fd, buf, sizeof buf));
        if (n != (ssize_t)sizeof buf) atomic_fetch_add(&bad, 1);
        for (int k = 0; k < 4096; k += 512)
            if (buf[k] != (char)('a' + (at / 4096) % 26)) atomic_fetch_add(&bad, 1);
    }
    close(fd);
    return 0;
}

static void *pipe_io(void *arg) {
    (void)arg;
    int fds[2];
    if (pipe(fds)) return 0;
    uint64_t sum = 0, want = 0;
    for (int i = 0; i < ROUNDS; i++) {
        uint64_t value = (uint64_t)i * 0x9e3779b97f4a7c15ull, back = 0;
        if (write(fds[1], &value, 8) != 8 || read(fds[0], &back, 8) != 8) atomic_fetch_add(&bad, 1);
        sum += back;
        want += value;
        struct timespec ts;
        if (clock_gettime(CLOCK_MONOTONIC, &ts) || ts.tv_nsec < 0 || ts.tv_nsec >= 1000000000)
            atomic_fetch_add(&bad, 1);
    }
    if (sum != want) atomic_fetch_add(&bad, 1);
    close(fds[0]);
    close(fds[1]);
    return 0;
}

static void *fd_churn(void *arg) {
    (void)arg;
    for (int i = 0; i < ROUNDS; i++) {
        int fd = open(path, O_RDONLY);
        int copy = dup(fd);
        char c = 0;
        if (pread(copy, &c, 1, 4096) != 1 || c != 'b') atomic_fetch_add(&bad, 1);
        close(fd);
        close(copy);
    }
    return 0;
}

static void *mapper(void *arg) {
    long id = (long)arg;
    for (int i = 0; i < ROUNDS; i++) {
        size_t len = 4096 * (1 + (i + id) % 8);
        unsigned char *p = mmap(0, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            atomic_fetch_add(&bad, 1);
            continue;
        }
        memset(p, i, len);
        mprotect(p, 4096, PROT_READ);
        if (p[len - 1] != (unsigned char)i || p[0] != (unsigned char)i) atomic_fetch_add(&bad, 1);
        madvise(p + len - 4096, 4096, MADV_DONTNEED);
        if (p[len - 1] != 0) atomic_fetch_add(&bad, 1);
        munmap(p, len);
    }
    return 0;
}

// Fresh code on every round: a new translation each time, next to the mapping calls.
static void *coder(void *arg) {
    (void)arg;
    for (int i = 0; i < ROUNDS / 4; i++) {
        uint32_t *p = mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            atomic_fetch_add(&bad, 1);
            continue;
        }
        unsigned value = i & 0xffff;
        p[0] = 0x52800000u | (value << 5);
        p[1] = 0xd65f03c0u;
        __builtin___clear_cache((char *)p, (char *)(p + 2));
        if (((unsigned (*)(void))p)() != value) atomic_fetch_add(&bad, 1);
        munmap(p, 4096);
    }
    return 0;
}

int main(void) {
    snprintf(path, sizeof path, "/tmp/rox-map-io-%d", (int)getpid());
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    char block[4096];
    for (int i = 0; i < 64; i++) {
        memset(block, 'a' + i % 26, sizeof block);
        if (write(fd, block, sizeof block) != (ssize_t)sizeof block) return 2;
    }
    close(fd);
    pthread_t threads[8];
    void *(*bodies[8])(void *) = {file_io, file_io, pipe_io, fd_churn, mapper, mapper, coder, pipe_io};
    for (long i = 0; i < 8; i++) pthread_create(&threads[i], 0, bodies[i], (void *)i);
    for (int i = 0; i < 8; i++) pthread_join(threads[i], 0);
    unlink(path);
    printf("bad=%d\n", atomic_load(&bad));
    return 0;
}
