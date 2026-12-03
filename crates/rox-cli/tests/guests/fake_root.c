/* Fake root (ROX_FAKE_ROOT=1): apt-style privilege drop with the kernel's permission rules. */
#define _GNU_SOURCE
#include <errno.h>
#include <grp.h>
#include <stdio.h>
#include <sys/fsuid.h>
#include <sys/wait.h>
#include <unistd.h>

static void ids(const char *label) {
    uid_t r, e, s;
    gid_t gr, ge, gs;
    getresuid(&r, &e, &s);
    getresgid(&gr, &ge, &gs);
    gid_t groups[8];
    int n = getgroups(8, groups);
    printf("%s uid=%u,%u,%u gid=%u,%u,%u groups=%d:%u\n", label, r, e, s, gr, ge, gs, n,
           n > 0 ? groups[0] : 0);
}

int main(void) {
    ids("start");
    printf("getuid=%u geteuid=%u\n", getuid(), geteuid());
    gid_t apt[1] = {65534};
    printf("setgroups=%d\n", setgroups(1, apt));
    printf("setresgid=%d\n", setresgid(65534, 65534, 65534));
    printf("setresuid=%d\n", setresuid(42, 42, 42));
    ids("dropped");
    printf("setfsuid_old=%d\n", setfsuid(-1));
    errno = 0;
    printf("regain=%d eperm=%d\n", setuid(0), errno == EPERM);
    errno = 0;
    printf("setgroups_again=%d eperm=%d\n", setgroups(1, apt), errno == EPERM);
    printf("setuid_self=%d\n", setuid(42));
    fflush(stdout);
    pid_t c = fork();
    if (c == 0) {
        ids("child");
        fflush(stdout);
        _exit(0);
    }
    waitpid(c, 0, 0);
    return 0;
}
