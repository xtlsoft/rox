/* System V message queues and semaphores, including blocking calls a child satisfies. */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/msg.h>
#include <sys/sem.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

struct msg { long type; char text[64]; };
union semun { int val; struct semid_ds *buf; unsigned short *array; struct seminfo *info; };

int main(void) {
    int q = msgget(IPC_PRIVATE, IPC_CREAT | 0600);
    printf("msgget=%d\n", q >= 0);
    struct msg m = {.type = 2};
    strcpy(m.text, "hello");
    printf("msgsnd=%d\n", msgsnd(q, &m, sizeof m.text, 0) == 0);
    struct msqid_ds qs;
    { int ok = msgctl(q, IPC_STAT, &qs) == 0; printf("qstat=%d qnum=%lu\n", ok, (unsigned long)qs.msg_qnum); }
    struct msg r;
    printf("nomsg=%d\n", msgrcv(q, &r, sizeof r.text, 5, IPC_NOWAIT) == -1 && errno == ENOMSG);
    { ssize_t n = msgrcv(q, &r, sizeof r.text, 0, 0); printf("msgrcv=%zd text=%s type=%ld\n", n, r.text, r.type); }
    msgsnd(q, &m, 64, 0);
    { int ok = msgrcv(q, &r, 2, 0, 0) == -1 && errno == E2BIG; printf("e2big=%d\n", ok); }
    printf("noerror=%zd\n", msgrcv(q, &r, 2, 0, MSG_NOERROR));
    /* Blocking receive in the parent while a child sends later. */
    pid_t pid = fork();
    if (pid == 0) {
        usleep(20000);
        struct msg c = {.type = 7};
        strcpy(c.text, "from child");
        msgsnd(q, &c, sizeof c.text, 0);
        _exit(0);
    }
    { ssize_t n = msgrcv(q, &r, sizeof r.text, 7, 0); printf("blocking=%zd text=%s\n", n, r.text); }
    waitpid(pid, NULL, 0);
    struct msginfo mi;
    { int ok = msgctl(0, IPC_INFO, (struct msqid_ds *)&mi) >= 0; printf("msginfo=%d\n", ok && mi.msgmax > 0); }
    { int ok = msgctl(q, IPC_RMID, NULL) == 0; printf("rmid=%d gone=%d\n", ok, msgsnd(q, &m, 4, 0) == -1); }

    int s = semget(IPC_PRIVATE, 3, IPC_CREAT | 0600);
    printf("semget=%d\n", s >= 0);
    struct semid_ds sd;
    union semun a = {.buf = &sd};
    { int ok = semctl(s, 0, IPC_STAT, a) == 0; printf("semstat=%d nsems=%lu mode=%o\n", ok, (unsigned long)sd.sem_nsems, sd.sem_perm.mode & 0777); }
    sd.sem_perm.mode = 0640;
    printf("semset=%d\n", semctl(s, 0, IPC_SET, a) == 0);
    semctl(s, 0, IPC_STAT, a);
    printf("mode2=%o nsems2=%lu ctime=%d\n", sd.sem_perm.mode & 0777, (unsigned long)sd.sem_nsems, sd.sem_ctime > 0);
    a.val = 5;
    { int ok = semctl(s, 1, SETVAL, a) == 0; printf("setval=%d getval=%d\n", ok, semctl(s, 1, GETVAL)); }
    unsigned short vals[3] = {1, 2, 3};
    a.array = vals;
    printf("setall=%d\n", semctl(s, 0, SETALL, a) == 0);
    unsigned short got[3] = {0};
    a.array = got;
    { int ok = semctl(s, 0, GETALL, a) == 0; printf("getall=%d %d %d %d\n", ok, got[0], got[1], got[2]); }
    struct sembuf op = {.sem_num = 0, .sem_op = -1, .sem_flg = 0};
    { int ok = semop(s, &op, 1) == 0; printf("semop=%d val0=%d\n", ok, semctl(s, 0, GETVAL)); }
    op.sem_flg = IPC_NOWAIT;
    printf("eagain=%d\n", semop(s, &op, 1) == -1 && errno == EAGAIN);
    struct timespec ts = {0, 1000000};
    op.sem_flg = 0;
    printf("timedout=%d\n", semtimedop(s, &op, 1, &ts) == -1 && errno == EAGAIN);
    /* Parent blocks on the semaphore; the child posts it. */
    pid = fork();
    if (pid == 0) {
        usleep(20000);
        struct sembuf v = {.sem_num = 0, .sem_op = 1};
        semop(s, &v, 1);
        _exit(0);
    }
    printf("blocking_semop=%d\n", semop(s, &op, 1) == 0);
    waitpid(pid, NULL, 0);
    struct seminfo si;
    a.info = &si;
    { int ok = semctl(0, 0, IPC_INFO, a) >= 0; printf("seminfo=%d semmsl=%d\n", ok, si.semmsl > 0); }
    printf("semrm=%d\n", semctl(s, 0, IPC_RMID) == 0);
    return 0;
}
