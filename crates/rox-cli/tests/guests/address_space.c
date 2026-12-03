/* Guest address-space layout checks (crates/rox-cli/tests/address_space.rs).
 *
 * Each check prints "<name> ok" or "<name> FAIL ..." and the program exits with the number
 * of failures, so rox (every engine) and qemu-aarch64 must print the same lines.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/shm.h>
#include <unistd.h>

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

static int failures;

static void check(const char *name, int ok, const char *detail) {
    if (ok) {
        printf("%s ok\n", name);
    } else {
        printf("%s FAIL %s\n", name, detail ? detail : "");
        failures++;
    }
}

/* Go's arm64 runtime: reserve PROT_NONE arenas at hint addresses, keep a hint only when the
 * kernel honours it exactly, then commit a piece with MAP_FIXED. */
static void go_reservation(void) {
    int honoured = 0;
    void *first = 0;
    for (int i = 0x7f; i >= 0; i--) {
        uintptr_t hint = ((uintptr_t)i << 40) | ((uintptr_t)0x0040 << 32);
        void *p = mmap((void *)hint, 64 << 20, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) continue;
        if ((uintptr_t)p != hint) {
            munmap(p, 64 << 20);
            continue;
        }
        honoured = 1;
        first = p;
        break;
    }
    check("go-hint-honoured", honoured, "no hint honoured");
    if (!first) return;
    /* A low hint (0xc000000000 is Go's legacy arm64 arena start) must be honoured too. */
    void *low = mmap((void *)0xc000000000ul, 4 << 20, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS,
                     -1, 0);
    check("go-low-hint", low == (void *)0xc000000000ul, "low hint moved");
    if (low != MAP_FAILED) munmap(low, 4 << 20);
    void *commit = mmap(first, 4 << 20, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    int ok = commit == first;
    if (ok) {
        memset(commit, 0x5a, 4 << 20);
        ok = ((unsigned char *)commit)[(4 << 20) - 1] == 0x5a;
    }
    check("go-commit", ok, "commit failed");
    munmap(first, 64 << 20);
}

/* HotSpot: a 12 GiB PROT_NONE NORESERVE heap reservation, committed piecewise. */
static void java_reservation(void) {
    size_t size = 12ul << 30;
    char *heap = mmap(0, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    check("java-reserve-12g", heap != MAP_FAILED, strerror(errno));
    if (heap == MAP_FAILED) return;
    char *top = heap + size - (2 << 20);
    int ok = mmap(heap, 8 << 20, PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == heap &&
             mprotect(top, 2 << 20, PROT_READ | PROT_WRITE) == 0;
    if (ok) {
        heap[0] = 1;
        heap[(8 << 20) - 1] = 2;
        top[0] = 3;
        top[(2 << 20) - 1] = 4;
        ok = heap[0] == 1 && heap[(8 << 20) - 1] == 2 && top[0] == 3 && top[(2 << 20) - 1] == 4 &&
             heap[4096] == 0;
    }
    check("java-commit", ok, strerror(errno));
    /* CDS maps its archive at a requested base inside free space. */
    void *cds = mmap((void *)0x800000000ul, 16 << 20, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    check("java-cds-base", cds == (void *)0x800000000ul || cds == MAP_FAILED, "moved");
    if (cds != MAP_FAILED) munmap(cds, 16 << 20);
    munmap(heap, size);
}

static void high_fixed(void) {
    void *want = (void *)0x7e0000000000ul;
    void *p = mmap(want, 1 << 20, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    int ok = p == want;
    if (ok) {
        ((volatile char *)p)[123] = 7;
        ok = ((volatile char *)p)[123] == 7;
    }
    check("fixed-0x7e0000000000", ok, strerror(errno));
    if (p != MAP_FAILED) munmap(p, 1 << 20);
    /* Remapping the same place after an unmap must work again. */
    p = mmap(want, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    check("noreplace-after-unmap", p == want, strerror(errno));
    if (p != MAP_FAILED) munmap(p, 4096);
    /* A hint in free high space is honoured. */
    void *hint = (void *)0x600000000000ul;
    p = mmap(hint, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check("hint-0x600000000000", p == hint, "moved");
    if (p != MAP_FAILED) munmap(p, 1 << 20);
}

static void dontneed(void) {
    size_t len = 4 * 4096;
    unsigned char *p = mmap(0, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        check("madv-dontneed-zeroes", 0, "mmap");
        return;
    }
    memset(p, 0xab, len);
    int rc = madvise(p + 4096, 2 * 4096, MADV_DONTNEED);
    int ok = rc == 0 && p[0] == 0xab && p[4096] == 0 && p[3 * 4096 - 1] == 0 &&
             p[3 * 4096] == 0xab;
    check("madv-dontneed-zeroes", ok, "contents survived");
    p[4096] = 9;
    check("madv-dontneed-writable", p[4096] == 9, "write lost");
    /* MADV_FREE may keep or drop the contents, but the pages stay usable. */
    rc = madvise(p, len, MADV_FREE);
    p[0] = 5;
    check("madv-free", rc == 0 && p[0] == 5, strerror(errno));
    /* A MAP_SHARED anonymous mapping keeps its contents across MADV_DONTNEED. */
    unsigned char *s = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    s[0] = 0x77;
    rc = madvise(s, 4096, MADV_DONTNEED);
    check("madv-dontneed-shared-keeps", rc == 0 && s[0] == 0x77, "shared page zeroed");
    /* mincore reports the range as mapped; a hole is ENOMEM. */
    unsigned char vec[4];
    check("mincore", mincore(p, len, vec) == 0, strerror(errno));
    munmap(p + 4096, 4096);
    errno = 0;
    check("mincore-hole", mincore(p, len, vec) == -1 && errno == ENOMEM, "no ENOMEM");
    check("msync", msync(p, 4096, MS_SYNC) == 0, strerror(errno));
    munmap(p, len);
    munmap(s, 4096);
}

static void high_shmat(void) {
    int id = shmget(IPC_PRIVATE, 1 << 20, IPC_CREAT | 0600);
    if (id < 0) {
        check("shmat-high-fixed", 0, strerror(errno));
        return;
    }
    void *want = (void *)0x7e1000000000ul;
    char *p = shmat(id, want, 0);
    int ok = p == want;
    if (ok) {
        p[10] = 42;
        ok = p[10] == 42;
        shmdt(p);
    }
    check("shmat-high-fixed", ok, strerror(errno));
    shmctl(id, IPC_RMID, 0);
}

static void mremap_grow(void) {
    char *p = mmap(0, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    p[0] = 1;
    p[(1 << 20) - 1] = 2;
    char *q = mremap(p, 1 << 20, 64 << 20, MREMAP_MAYMOVE);
    int ok = q != MAP_FAILED && q[0] == 1 && q[(1 << 20) - 1] == 2 && q[(64 << 20) - 1] == 0;
    check("mremap-grow", ok, strerror(errno));
    if (q != MAP_FAILED) munmap(q, 64 << 20);
}

int main(void) {
    go_reservation();
    java_reservation();
    high_fixed();
    dontneed();
    high_shmat();
    mremap_grow();
    return failures;
}
