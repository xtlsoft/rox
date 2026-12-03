/* Credentials are per process: a forked child that drops privileges leaves its parent (and a
 * sibling) untouched, and its capability sets and /proc/self/status follow its own ids. Only
 * meaningful as root; as an unprivileged user it checks that the same calls fail identically. */
#define _GNU_SOURCE
#include <errno.h>
#include <grp.h>
#include <linux/capability.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static unsigned long long cap_eff(void) {
    struct __user_cap_header_struct hdr = {_LINUX_CAPABILITY_VERSION_3, 0};
    struct __user_cap_data_struct data[2];
    if (syscall(SYS_capget, &hdr, data) != 0) return ~0ull;
    return (unsigned long long)data[1].effective << 32 | data[0].effective;
}

static int status_has(const char *line) {
    FILE *f = fopen("/proc/self/status", "r");
    char buf[512];
    int found = 0;
    while (f && fgets(buf, sizeof buf, f))
        if (strcmp(buf, line) == 0) found = 1;
    if (f) fclose(f);
    return found;
}

static int uids_are(uid_t r, uid_t e, uid_t s) {
    uid_t gr, ge, gs;
    getresuid(&gr, &ge, &gs);
    return gr == r && ge == e && gs == s;
}

/* Run `fn` in a forked child; its exit status is the result. */
static int in_child(int (*fn)(void)) {
    pid_t pid = fork();
    if (pid == 0) _exit(fn());
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 99;
}

static int drop_privileges(void) {
    int ok = 1;
    ok &= setgroups(0, NULL) == 0;
    ok &= setresgid(1234, 1234, 1234) == 0;
    ok &= setresuid(4321, 4321, 4321) == 0;
    ok &= uids_are(4321, 4321, 4321);
    ok &= cap_eff() == 0;
    char want[64];
    snprintf(want, sizeof want, "Uid:\t4321\t4321\t4321\t4321\n");
    ok &= status_has(want);
    errno = 0;
    ok &= setuid(0) == -1 && errno == EPERM;
    ok &= getgroups(0, NULL) == 0;
    return ok ? 0 : 1;
}

static int keep_saved_root(void) {
    /* Drop only the effective id: the saved id stays 0, so the child can come back. */
    int ok = 1;
    ok &= setresuid(-1, 7, -1) == 0;
    ok &= geteuid() == 7 && cap_eff() == 0;
    ok &= setresuid(-1, 0, -1) == 0;
    ok &= geteuid() == 0 && cap_eff() != 0;
    return ok ? 0 : 1;
}

static int drop_one_cap(void) {
    struct __user_cap_header_struct hdr = {_LINUX_CAPABILITY_VERSION_3, 0};
    struct __user_cap_data_struct data[2];
    if (syscall(SYS_capget, &hdr, data) != 0) return 1;
    data[0].effective = data[0].permitted = data[0].inheritable = 0;
    data[1].effective = data[1].permitted = data[1].inheritable = 0;
    if (syscall(SYS_capset, &hdr, data) != 0) return 1;
    return cap_eff() == 0 ? 0 : 1;
}

int main(void) {
    int root = geteuid() == 0;
    printf("root=%d\n", root);
    uid_t r, e, s;
    getresuid(&r, &e, &s);
    unsigned long long caps = cap_eff();
    if (!root) {
        printf("child_drop=%d\n", in_child(drop_privileges) != 0);
        printf("parent_ids_kept=%d\n", uids_are(r, e, s));
        return 0;
    }
    printf("child_drop=%d\n", in_child(drop_privileges));
    printf("parent_ids_kept=%d\n", uids_are(r, e, s));
    printf("parent_caps_kept=%d\n", cap_eff() == caps && caps != 0);
    printf("child_saved_root=%d\n", in_child(keep_saved_root));
    printf("child_drop_caps=%d\n", in_child(drop_one_cap));
    printf("parent_caps_after=%d\n", cap_eff() == caps);
    /* A grandchild inherits its parent's reduced credentials, not the root's. */
    pid_t pid = fork();
    if (pid == 0) {
        if (setresuid(4000, 4000, 4000) != 0) _exit(1);
        _exit(in_child(drop_privileges) == 1 && uids_are(4000, 4000, 4000) ? 0 : 2);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    printf("grandchild=%d\n", WIFEXITED(st) ? WEXITSTATUS(st) : 99);
    printf("parent_final=%d\n", uids_are(r, e, s) && setuid(0) == 0);
    return 0;
}
