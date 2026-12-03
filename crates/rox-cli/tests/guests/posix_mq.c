/* POSIX message queues, including a blocking receive a child satisfies. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <mqueue.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int main(void) {
    char name[64];
    snprintf(name, sizeof name, "/rox-mq-%d", getpid());
    struct mq_attr attr = {.mq_maxmsg = 4, .mq_msgsize = 64};
    mqd_t q = mq_open(name, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600, &attr);
    printf("open=%d\n", q != (mqd_t)-1);
    if (q == (mqd_t)-1) { printf("errno=%d\n", errno); return 1; }
    printf("exists=%d\n", mq_open(name, O_CREAT | O_EXCL | O_RDWR, 0600, &attr) == (mqd_t)-1 && errno == EEXIST);
    printf("send=%d\n", mq_send(q, "low", 4, 1) == 0);
    printf("send2=%d\n", mq_send(q, "high", 5, 9) == 0);
    struct mq_attr cur;
    { int ok = mq_getattr(q, &cur) == 0; printf("getattr=%d maxmsg=%ld msgsize=%ld cur=%ld\n", ok, cur.mq_maxmsg, cur.mq_msgsize, cur.mq_curmsgs); }
    char buf[64];
    unsigned prio = 0;
    ssize_t n = mq_receive(q, buf, sizeof buf, &prio);
    printf("recv=%zd %s prio=%u\n", n, buf, prio);
    n = mq_receive(q, buf, sizeof buf, &prio);
    printf("recv=%zd %s prio=%u\n", n, buf, prio);
    printf("msgsize=%d\n", mq_receive(q, buf, 10, &prio) == -1 && errno == EMSGSIZE);
    struct timespec past = {1, 0};
    printf("timedout=%d\n", mq_timedreceive(q, buf, sizeof buf, &prio, &past) == -1 && errno == ETIMEDOUT);
    struct timespec bad = {0, 2000000000};
    printf("einval=%d\n", mq_timedreceive(q, buf, sizeof buf, &prio, &bad) == -1 && errno == EINVAL);
    struct mq_attr nb = {.mq_flags = O_NONBLOCK};
    printf("setattr=%d\n", mq_setattr(q, &nb, NULL) == 0);
    printf("eagain=%d\n", mq_receive(q, buf, sizeof buf, &prio) == -1 && errno == EAGAIN);
    nb.mq_flags = 0;
    mq_setattr(q, &nb, NULL);
    struct sigevent sev = {.sigev_notify = SIGEV_NONE};
    printf("notify=%d\n", mq_notify(q, &sev) == 0);
    printf("busy=%d\n", mq_notify(q, &sev) == -1 && errno == EBUSY);
    printf("unnotify=%d\n", mq_notify(q, NULL) == 0);
    pid_t pid = fork();
    if (pid == 0) {
        usleep(20000);
        mqd_t c = mq_open(name, O_WRONLY);
        mq_send(c, "child", 6, 3);
        _exit(0);
    }
    n = mq_receive(q, buf, sizeof buf, &prio);
    printf("blocking=%zd %s prio=%u\n", n, buf, prio);
    waitpid(pid, NULL, 0);
    { int c = mq_close(q) == 0; int u = mq_unlink(name) == 0; int g = mq_open(name, O_RDONLY) == (mqd_t)-1 && errno == ENOENT; printf("close=%d unlink=%d gone=%d\n", c, u, g); }
    return 0;
}
