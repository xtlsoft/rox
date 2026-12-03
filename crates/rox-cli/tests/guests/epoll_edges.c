/* Edge-triggered epoll after the program itself saw the source empty (or full).
 *
 * The kernel raises an EPOLLET edge on every arrival. An emulated epoll that compares
 * readiness between two epoll_wait calls misses an edge when the source empties and refills
 * in between. nginx hit that: it reads a request line with recv(), gets less than it asked
 * for, goes back to epoll_wait, and the rest of the header had arrived meanwhile; the
 * connection then sat until the header timeout and was reset. Every step here is ordered by
 * the program, so the output does not depend on timing. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

static int ep;

/* The events of one non-blocking epoll_wait, or 0. */
static unsigned wait_now(void) {
    struct epoll_event ev;
    return epoll_wait(ep, &ev, 1, 0) == 1 ? ev.events : 0;
}

static int in(void) { return (wait_now() & EPOLLIN) != 0; }
static int out(void) { return (wait_now() & EPOLLOUT) != 0; }

int main(void) {
    char buf[4096];
    int sv[2];
    long n;
    memset(buf, 'x', sizeof buf);
    ep = epoll_create1(0);
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sv) != 0) return 1;
    struct epoll_event ev = {.events = EPOLLIN | EPOLLOUT | EPOLLRDHUP | EPOLLET};
    if (epoll_ctl(ep, EPOLL_CTL_ADD, sv[0], &ev) != 0) return 1;
    /* One call per statement: the order of evaluation of arguments is unspecified. */
    int first = out(), again = wait_now() != 0;
    printf("start out=%d again=%d\n", first, again);

    /* recv(): short, then more data before the next epoll_wait. */
    write(sv[1], buf, 16);
    printf("first in=%d\n", in());
    printf("recv=%d\n", (int)recv(sv[0], buf, 1024, 0));
    write(sv[1], buf, 2);
    first = in(), again = wait_now() != 0;
    printf("after short recv in=%d again=%d\n", first, again);
    /* A read that leaves bytes behind is no edge. */
    n = recv(sv[0], buf, 1, 0);
    printf("recv=%ld partial in=%d\n", n, in());
    /* EAGAIN, then data. */
    printf("recv=%d", (int)recv(sv[0], buf, 1, 0));
    printf(" eagain=%d\n", recv(sv[0], buf, 1, 0) < 0 && errno == EAGAIN);
    write(sv[1], buf, 3);
    printf("after eagain in=%d\n", in());

    /* The same through read(), readv() and recvmsg(). */
    printf("read=%d\n", (int)read(sv[0], buf, 1024));
    write(sv[1], buf, 5);
    printf("after short read in=%d\n", in());
    struct iovec iov[2] = {{buf, 8}, {buf + 8, 8}};
    printf("readv=%d\n", (int)readv(sv[0], iov, 2));
    write(sv[1], buf, 6);
    printf("after short readv in=%d\n", in());
    struct msghdr msg = {.msg_iov = iov, .msg_iovlen = 2};
    printf("recvmsg=%d\n", (int)recvmsg(sv[0], &msg, 0));
    write(sv[1], buf, 7);
    printf("after short recvmsg in=%d\n", in());
    /* A receive that fills its buffer and empties the queue. */
    printf("recv=%d\n", (int)recv(sv[0], buf, 7, 0));
    write(sv[1], buf, 1);
    printf("after exact recv in=%d\n", in());
    /* MSG_PEEK consumes nothing: no edge without an arrival. */
    n = recv(sv[0], buf, 1024, MSG_PEEK);
    printf("peek=%ld in=%d\n", n, in());
    printf("recv=%d\n", (int)recv(sv[0], buf, 1024, 0));

    /* Writing: fill the socket until EAGAIN, let the peer drain it. */
    long sent = 0;
    while ((n = send(sv[0], buf, sizeof buf, 0)) > 0) sent += n;
    first = errno == EAGAIN;
    printf("full eagain=%d out=%d\n", first, out());
    while (sent > 0 && (n = read(sv[1], buf, sizeof buf)) > 0) sent -= n;
    first = out(), again = wait_now() != 0;
    printf("drained left=%ld out=%d again=%d\n", sent, first, again);

    /* A listening socket: each connection is an edge, also right after an accept. */
    int ls = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    struct sockaddr_in addr = {.sin_family = AF_INET};
    socklen_t len = sizeof addr;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(ls, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(ls, 8) != 0) return 1;
    getsockname(ls, (struct sockaddr *)&addr, &len);
    ev.events = EPOLLIN | EPOLLET;
    if (epoll_ctl(ep, EPOLL_CTL_ADD, ls, &ev) != 0) return 1;
    int c1 = socket(AF_INET, SOCK_STREAM, 0), c2 = socket(AF_INET, SOCK_STREAM, 0);
    printf("connect=%d", connect(c1, (struct sockaddr *)&addr, sizeof addr));
    printf(" in=%d\n", in());
    int a1 = accept(ls, NULL, NULL);
    printf("accept=%d\n", a1 >= 0);
    printf("connect=%d", connect(c2, (struct sockaddr *)&addr, sizeof addr));
    printf(" in=%d\n", in());
    int a2 = accept(ls, NULL, NULL);
    first = accept(ls, NULL, NULL) < 0 && errno == EAGAIN;
    printf("accept=%d eagain=%d in=%d\n", a2 >= 0, first, in());

    /* The nginx shape on TCP: request line, short recv, the blank line, edge. */
    ev.events = EPOLLIN | EPOLLRDHUP | EPOLLET;
    if (epoll_ctl(ep, EPOLL_CTL_ADD, a1, &ev) != 0) return 1;
    write(c1, "GET / HTTP/1.0\r\n", 16);
    first = in();
    printf("request in=%d recv=%d\n", first, (int)recv(a1, buf, 1024, MSG_DONTWAIT));
    write(c1, "\r\n", 2);
    first = in();
    printf("blank line in=%d recv=%d\n", first, (int)recv(a1, buf, 1024, MSG_DONTWAIT));
    return 0;
}
