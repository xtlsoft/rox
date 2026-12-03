/* System V shared memory: attach, alias, PostgreSQL-style fork sharing, fixed attaches. */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <sys/wait.h>
#include <unistd.h>

#define SZ (1024 * 1024 + 100)

int main(void) {
    int id = shmget(IPC_PRIVATE, SZ, IPC_CREAT | 0600);
    printf("shmget=%d\n", id >= 0);
    if (id < 0) return 1;
    struct shmid_ds ds;
    int st0 = shmctl(id, IPC_STAT, &ds) == 0;
    printf("stat=%d segsz=%zu\n", st0, (size_t)ds.shm_segsz);
    unsigned char *p = shmat(id, NULL, 0);
    printf("shmat=%d aligned=%d\n", p != (void *)-1, ((unsigned long)p & 4095) == 0);
    if (p == (void *)-1) return 1;
    printf("zero=%d\n", p[0] == 0 && p[SZ - 1] == 0);
    memset(p, 0x11, 4096);
    /* A second attach of the same segment aliases the first. */
    unsigned char *q = shmat(id, NULL, 0);
    printf("second=%d distinct=%d\n", q != (void *)-1, q != p);
    q[8] = 0x77;
    printf("alias=%d back=%d\n", p[8] == 0x77, q[0] == 0x11);
    shmctl(id, IPC_STAT, &ds);
    printf("nattch2=%d\n", ds.shm_nattch >= 1);
    printf("shmdt_q=%d\n", shmdt(q) == 0);
    printf("shmdt_bad=%d\n", shmdt(p + 4096) == -1 && errno == EINVAL);

    /* PostgreSQL-style: fork, the child writes, the parent reads. */
    volatile int *counter = (volatile int *)(p + 4096);
    *counter = 0;
    for (int k = 0; k < 3; k++) {
        pid_t pid = fork();
        if (pid == 0) {
            for (int i = 0; i < 1000; i++) p[8192 + k * 1000 + i] = (unsigned char)(k + 1);
            __atomic_fetch_add(counter, 1, __ATOMIC_SEQ_CST);
            p[SZ - 1] = 0x5a;
            _exit(0);
        }
        int st;
        waitpid(pid, &st, 0);
        printf("child%d exit=%d\n", k, WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }
    int ok = 1;
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < 1000; i++) ok &= p[8192 + k * 1000 + i] == k + 1;
    printf("child_writes=%d counter=%d tail=%d\n", ok, *counter, p[SZ - 1] == 0x5a);

    /* The child attaches after the fork too (a backend attaching by id). */
    pid_t pid = fork();
    if (pid == 0) {
        unsigned char *c = shmat(id, NULL, 0);
        if (c == (void *)-1) _exit(2);
        c[100] = 0xab;
        shmdt(c);
        _exit(0);
    }
    int st;
    waitpid(pid, &st, 0);
    printf("child_attach exit=%d seen=%d\n", WIFEXITED(st) && WEXITSTATUS(st) == 0, p[100] == 0xab);

    /* Fixed address, SHM_RND and SHM_RDONLY. */
    unsigned char *fixed = (unsigned char *)0x1c0000000UL;
    unsigned char *r = shmat(id, fixed + 123, SHM_RND | SHM_RDONLY);
    printf("rnd=%d rd=%d\n", r == fixed, r != (void *)-1 && r[100] == 0xab);
    if (r != (void *)-1) shmdt(r);
    printf("unaligned=%d\n", shmat(id, fixed + 123, 0) == (void *)-1 && errno == EINVAL);
    printf("badid=%d\n", shmat(-1, NULL, 0) == (void *)-1 && errno == EINVAL);

    struct shm_info info;
    printf("shm_info=%d\n", shmctl(0, SHM_INFO, (struct shmid_ds *)&info) >= 0);
    printf("shmdt=%d\n", shmdt(p) == 0);
    printf("rmid=%d\n", shmctl(id, IPC_RMID, NULL) == 0);
    printf("gone=%d\n", shmctl(id, IPC_STAT, &ds) == -1);
    return 0;
}
