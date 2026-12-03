/* Real credentials: set*id, setgroups and capset reach the host; /proc/self/status agrees. */
#define _GNU_SOURCE
#include <errno.h>
#include <grp.h>
#include <linux/capability.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/fsuid.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static void status_line(const char *key, char *out, size_t len) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[512];
    out[0] = 0;
    while (f && fgets(line, sizeof line, f))
        if (strncmp(line, key, strlen(key)) == 0) { snprintf(out, len, "%s", line); break; }
    if (f) fclose(f);
}

int main(void) {
    uid_t r, e, s;
    gid_t gr, ge, gs;
    getresuid(&r, &e, &s);
    getresgid(&gr, &ge, &gs);
    printf("ids_consistent=%d\n", r == getuid() && e == geteuid() && gr == getgid() && ge == getegid());
    int root = geteuid() == 0;
    printf("root=%d\n", root);
    printf("setuid_self=%d\n", setuid(getuid()) == 0);
    printf("setgid_self=%d\n", setgid(getgid()) == 0);
    printf("setresuid_keep=%d\n", setresuid(-1, -1, -1) == 0);
    printf("setreuid_keep=%d\n", setreuid(-1, -1) == 0);
    errno = 0;
    int rc = setuid(root ? getuid() : 0);
    printf("setuid_other=%s\n", rc == 0 ? "ok" : errno == EPERM ? "EPERM" : "other");
    errno = 0;
    rc = setresgid(root ? getgid() : 0, -1, -1);
    printf("setresgid_other=%s\n", rc == 0 ? "ok" : errno == EPERM ? "EPERM" : "other");
    printf("setuid_einval=%d\n", syscall(SYS_setuid, -1) == -1 && errno == EINVAL);
    printf("setfsuid_query=%d\n", setfsuid(-1) == (int)geteuid());
    printf("setfsgid_query=%d\n", setfsgid(-1) == (int)getegid());
    gid_t g[1] = {getgid()};
    errno = 0;
    rc = setgroups(1, g);
    printf("setgroups=%s\n", rc == 0 ? "ok" : errno == EPERM ? "EPERM" : "other");
    struct __user_cap_header_struct hdr = {_LINUX_CAPABILITY_VERSION_3, 0};
    struct __user_cap_data_struct data[2];
    printf("capget=%d\n", syscall(SYS_capget, &hdr, data) == 0);
    printf("capset_same=%d\n", syscall(SYS_capset, &hdr, data) == 0);
    data[0].effective |= data[0].permitted ^ 0xffffffffu;
    errno = 0;
    rc = syscall(SYS_capset, &hdr, data);
    printf("capset_raise=%s\n", rc == 0 ? "ok" : errno == EPERM ? "EPERM" : "other");
    umask(027);
    char line[512], want[512];
    status_line("Umask:", line, sizeof line);
    printf("status_umask=%s", line);
    status_line("Uid:", line, sizeof line);
    snprintf(want, sizeof want, "Uid:\t%u\t%u\t%u\t%u\n", r, e, s, setfsuid(-1));
    printf("status_uid=%d\n", strcmp(line, want) == 0);
    status_line("Gid:", line, sizeof line);
    snprintf(want, sizeof want, "Gid:\t%u\t%u\t%u\t%u\n", gr, ge, gs, setfsgid(-1));
    printf("status_gid=%d\n", strcmp(line, want) == 0);
    status_line("CapEff:", line, sizeof line);
    unsigned long long eff = strtoull(line + 7, NULL, 16);
    printf("status_capeff=%d\n", eff == ((unsigned long long)data[1].effective << 32 | (data[0].effective & data[0].permitted)) || eff == 0);
    int n = getgroups(0, NULL);
    status_line("Groups:", line, sizeof line);
    int count = 0;
    for (char *p = line + 7; *p; p++) if (*p >= '0' && *p <= '9' && (p[-1] == ' ' || p[-1] == '\t')) count++;
    printf("status_groups=%d\n", count == n);
    return 0;
}
