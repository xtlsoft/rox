/* Pseudo-terminal master ioctls: unlockpt, ptsname, TIOCGPTPEER, window size, queue sizes. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

int main(void) {
    int m = posix_openpt(O_RDWR | O_NOCTTY);
    printf("openpt=%d\n", m >= 0);
    if (m < 0) return 1;
    int locked = -1;
    { int ok = ioctl(m, TIOCGPTLCK, &locked) == 0; printf("getlock=%d locked=%d\n", ok, locked); }
    printf("grantpt=%d unlockpt=%d\n", grantpt(m) == 0, unlockpt(m) == 0);
    ioctl(m, TIOCGPTLCK, &locked);
    printf("unlocked=%d\n", locked == 0);
    char *name = ptsname(m);
    printf("ptsname=%d\n", name && strncmp(name, "/dev/pts/", 9) == 0);
    unsigned n = 999;
    { int ok = ioctl(m, TIOCGPTN, &n) == 0; printf("ptn=%d match=%d\n", ok, name && (unsigned)atoi(name + 9) == n); }
    int s = open(name, O_RDWR | O_NOCTTY);
    printf("open_slave=%d\n", s >= 0);
    struct termios t;
    tcgetattr(s, &t);
    cfmakeraw(&t);
    tcsetattr(s, TCSANOW, &t);
    write(m, "hello", 5);
    usleep(10000);
    int avail = -1;
    { int ok = ioctl(s, FIONREAD, &avail) == 0; printf("fionread=%d avail=%d\n", ok, avail); }
    char buf[16] = {0};
    printf("read=%zd\n", read(s, buf, sizeof buf));
    struct winsize ws = {.ws_row = 33, .ws_col = 101};
    struct winsize got = {0};
    printf("setwinsz=%d\n", ioctl(m, TIOCSWINSZ, &ws) == 0);
    { int ok = ioctl(s, TIOCGWINSZ, &got) == 0; printf("getwinsz=%d rows=%d cols=%d\n", ok, got.ws_row, got.ws_col); }
    int peer = ioctl(m, TIOCGPTPEER, O_RDWR | O_NOCTTY | O_CLOEXEC);
    printf("peer=%d cloexec=%d\n", peer >= 0, peer >= 0 && (fcntl(peer, F_GETFD) & FD_CLOEXEC) != 0);
    int pkt = 1;
    printf("pkt=%d\n", ioctl(m, TIOCPKT, &pkt) == 0);
    int g = 0;
    { int ok = ioctl(m, TIOCGPKT, &g) == 0; printf("getpkt=%d on=%d\n", ok, g); }
    printf("flush=%d\n", tcflush(s, TCIOFLUSH) == 0);
    printf("lock_again=%d\n", ioctl(m, TIOCSPTLCK, &(int){1}) == 0);
    printf("open_locked=%d\n", open(name, O_RDWR | O_NOCTTY) == -1 && errno == EIO);
    return 0;
}
