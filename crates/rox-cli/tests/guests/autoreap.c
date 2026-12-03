/* SIGCHLD ignored or SA_NOCLDWAIT: exited children leave no zombie and waits report ECHILD. */
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* Fork a child that execs this program (which exits 3) and wait for its pipe to close. */
static pid_t spawn(char *self) {
    int p[2];
    if (pipe(p)) return -1;
    pid_t c = fork();
    if (c == 0) {
        close(p[0]);
        char *a[] = {self, "child", 0};
        execv(self, a);
        _exit(9);
    }
    close(p[1]);
    char b;
    while (read(p[0], &b, 1) > 0) {}
    close(p[0]);
    return c;
}

static const char *nohang(pid_t c) {
    for (int i = 0; i < 2000; i++) {
        int st;
        pid_t r = waitpid(c, &st, WNOHANG);
        if (r == c) return "status";
        if (r < 0) return errno == ECHILD ? "ECHILD" : "error";
        struct timespec ts = {0, 1000000};
        nanosleep(&ts, 0);
    }
    return "stuck";
}

int main(int argc, char **argv) {
    if (argc > 1) return 3;
    pid_t c = spawn(argv[0]);
    printf("default_nohang=%s\n", nohang(c));

    signal(SIGCHLD, SIG_IGN);
    c = spawn(argv[0]);
    printf("ign_nohang=%s\n", nohang(c));
    c = fork();
    if (c == 0) { usleep(20000); _exit(1); }
    int st;
    errno = 0;
    pid_t r = waitpid(-1, &st, 0);
    printf("ign_blocking=%s\n", r < 0 && errno == ECHILD ? "ECHILD" : r == c ? "status" : "error");

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = SIG_DFL;
    sa.sa_flags = SA_NOCLDWAIT;
    sigaction(SIGCHLD, &sa, 0);
    c = spawn(argv[0]);
    printf("nocldwait_nohang=%s\n", nohang(c));

    signal(SIGCHLD, SIG_DFL);
    c = spawn(argv[0]);
    printf("restored_nohang=%s\n", nohang(c));
    return 0;
}
