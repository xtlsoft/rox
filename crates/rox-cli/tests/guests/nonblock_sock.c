/* A non-blocking socket reports EAGAIN to the guest even while another guest process is
 * runnable (the interpreter engine then schedules cooperatively, and must not turn the guest's
 * EAGAIN into a scheduler wait). */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *name(int rc) { return rc >= 0 ? "ok" : errno == EAGAIN ? "EAGAIN" : "other"; }

int main(void) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return 1;
    pid_t spinner = fork();
    if (spinner == 0) {
        for (;;) { volatile int x = 0; for (int i = 0; i < 1000; i++) x += i; }
    }
    fcntl(sv[0], F_SETFL, fcntl(sv[0], F_GETFL) | O_NONBLOCK);
    char buf[64];
    errno = 0;
    printf("recv=%s\n", name((int)recv(sv[0], buf, sizeof buf, 0)));
    errno = 0;
    printf("recvfrom=%s\n", name((int)recvfrom(sv[0], buf, sizeof buf, 0, NULL, NULL)));
    struct iovec iov = {buf, sizeof buf};
    struct msghdr msg = {0};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    errno = 0;
    printf("recvmsg=%s\n", name((int)recvmsg(sv[0], &msg, 0)));
    errno = 0;
    printf("read=%s\n", name((int)read(sv[0], buf, sizeof buf)));
    /* Fill the send buffer; the next send must fail with EAGAIN instead of waiting. */
    char chunk[4096];
    memset(chunk, 'x', sizeof chunk);
    int filled = 0;
    for (int i = 0; i < 100000; i++) {
        if (send(sv[0], chunk, sizeof chunk, 0) < 0) { filled = errno == EAGAIN; break; }
    }
    printf("send_full=%d\n", filled);
    errno = 0;
    printf("sendto=%s\n", name((int)sendto(sv[0], chunk, sizeof chunk, 0, NULL, 0)));
    iov.iov_base = chunk;
    iov.iov_len = sizeof chunk;
    errno = 0;
    printf("sendmsg=%s\n", name((int)sendmsg(sv[0], &msg, 0)));
    kill(spinner, SIGKILL);
    waitpid(spinner, NULL, 0);
    return 0;
}
