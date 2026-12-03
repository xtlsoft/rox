/*
 * Three-stage fork/exec pipeline for the e2e sweep: the parent forks three children, each
 * re-execs this image as one stage, and the parent writes one line into the first pipe and
 * waits for every stage. The output is deterministic, so qemu-user, T0, T1 and T2 must agree.
 */
#define _GNU_SOURCE
#include <unistd.h>
#include <sys/wait.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int stage(int which) {
    char buf[256];
    ssize_t n;
    while ((n = read(0, buf, sizeof buf)) > 0) {
        if (which == 1) {
            for (ssize_t i = 0; i < n; i++)
                if (buf[i] >= 'a' && buf[i] <= 'z') buf[i] -= 32;
        }
        if (write(1, buf, (size_t)n) != n) return 4;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1) return stage(atoi(argv[1]));
    int p0[2], p1[2], p2[2];
    if (pipe(p0) || pipe(p1) || pipe(p2)) return 10;
    pid_t c1 = fork();
    if (c1 == 0) {
        dup2(p0[0], 0); dup2(p1[1], 1);
        close(p0[0]); close(p0[1]); close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);
        execl(argv[0], argv[0], "1", (char *)0); _exit(11);
    }
    pid_t c2 = fork();
    if (c2 == 0) {
        dup2(p1[0], 0); dup2(p2[1], 1);
        close(p0[0]); close(p0[1]); close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);
        execl(argv[0], argv[0], "2", (char *)0); _exit(12);
    }
    pid_t c3 = fork();
    if (c3 == 0) {
        dup2(p2[0], 0);
        close(p0[0]); close(p0[1]); close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);
        execl(argv[0], argv[0], "3", (char *)0); _exit(13);
    }
    close(p0[0]); close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);
    const char *msg = "hello pipeline\n";
    if (write(p0[1], msg, strlen(msg)) != (ssize_t)strlen(msg)) return 14;
    close(p0[1]);
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        int status = 0;
        pid_t w = wait(&status);
        if (w < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) ok = 0;
    }
    printf("pipeline %s\n", ok ? "ok" : "fail");
    return ok ? 0 : 1;
}
