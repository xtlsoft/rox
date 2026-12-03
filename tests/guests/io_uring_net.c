// Freestanding io_uring networking fixture: one source for qemu-aarch64 and rox.
//
// The blocking UDP/TCP echo is the reference. When io_uring_setup succeeds the guest runs the
// same exchanges through io_uring (CONNECT, ACCEPT/ACCEPT_MULTISHOT, SEND/RECV/SENDMSG/RECVMSG,
// MSG_WAITALL, POLL_ADD, TIMEOUT, TIMEOUT_REMOVE, ASYNC_CANCEL, LINK_TIMEOUT and
// REGISTER_BUFFERS) and requires every result to match. qemu-user reports ENOSYS for
// io_uring_setup, so there the io_uring checks are vacuously skipped and both runners print the
// same four booleans.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long u64;
typedef long i64;
typedef int i32;
typedef short i16;

#define AF_INET 2
#define SOCK_STREAM 1
#define SOCK_DGRAM 2
#define SOCK_NONBLOCK 0x800
#define SOCK_CLOEXEC 0x80000
#define SOL_SOCKET 1
#define SO_REUSEADDR 2
#define MSG_WAITALL 0x100
#define MSG_DONTWAIT 0x40
#define EPOLLIN 0x1

#define SYS_CLOSE 57
#define SYS_READ 63
#define SYS_WRITE 64
#define SYS_GETPID 172
#define SYS_SOCKET 198
#define SYS_BIND 200
#define SYS_LISTEN 201
#define SYS_CONNECT 203
#define SYS_GETSOCKNAME 204
#define SYS_SENDTO 206
#define SYS_RECVFROM 207
#define SYS_SETSOCKOPT 208
#define SYS_SENDMSG 211
#define SYS_RECVMSG 212
#define SYS_ACCEPT4 242
#define SYS_MMAP 222
#define SYS_IO_URING_SETUP 425
#define SYS_IO_URING_ENTER 426
#define SYS_IO_URING_REGISTER 427

#define IORING_OFF_SQ_RING 0ULL
#define IORING_OFF_CQ_RING 0x8000000ULL
#define IORING_OFF_SQES 0x10000000ULL
#define MAP_FIXED_NOREPLACE 0x100000
// Far from both the static image and the guest stack, so stack growth cannot overwrite a ring.
#define SQ_MAP 0x20000000ULL
#define CQ_MAP 0x21000000ULL
#define SQES_MAP 0x22000000ULL
#define IORING_ENTER_GETEVENTS 1
#define IORING_REGISTER_BUFFERS 0
#define IORING_UNREGISTER_BUFFERS 1
#define IORING_ACCEPT_MULTISHOT 1
#define IORING_CQE_F_MORE 2
#define IOSQE_IO_LINK 4

#define OP_TIMEOUT 11
#define OP_TIMEOUT_REMOVE 12
#define OP_ACCEPT 13
#define OP_ASYNC_CANCEL 14
#define OP_LINK_TIMEOUT 15
#define OP_CONNECT 16
#define OP_SENDMSG 19
#define OP_RECVMSG 20
#define OP_SEND 26
#define OP_RECV 27

struct iovec {
    void *base;
    u64 len;
};
struct msghdr {
    void *name;
    u32 namelen;
    u32 pad;
    void *iov;
    u64 iovlen;
    void *control;
    u64 controllen;
    u32 flags;
    u32 pad2;
};
struct sockaddr_in {
    u16 family;
    u16 port;
    u32 addr;
    u8 zero[8];
};
struct timespec64 {
    i64 sec;
    i64 nsec;
};
struct io_sqring_offsets {
    u32 head, tail, ring_mask, ring_entries, flags, dropped, array, resv1;
    u64 user_addr;
};
struct io_cqring_offsets {
    u32 head, tail, ring_mask, ring_entries, overflow, cqes, flags, resv1;
    u64 user_addr;
};
struct io_uring_params {
    u32 sq_entries, cq_entries, flags, sq_thread_cpu, sq_thread_idle, features, wq_fd;
    u32 resv[3];
    struct io_sqring_offsets sq_off;
    struct io_cqring_offsets cq_off;
};
struct io_uring_sqe {
    u8 opcode;
    u8 flags;
    u16 ioprio;
    i32 fd;
    u64 off;
    u64 addr;
    u32 len;
    u32 op_flags;
    u64 user_data;
    u16 buf_index;
    u16 personality;
    i32 splice_fd_in;
    u64 addr3;
    u64 pad2;
};
struct io_uring_cqe {
    u64 user_data;
    i32 res;
    u32 flags;
};

struct ring {
    int fd;
    struct io_uring_params p;
    u8 *sq;
    u8 *cq;
    struct io_uring_sqe *sqes;
    u32 sq_tail;
    u32 cq_head;
};

static i64 sys6(i64 nr, i64 a, i64 b, i64 c, i64 d, i64 e, i64 f) {
    register i64 x8 __asm__("x8") = nr;
    register i64 x0 __asm__("x0") = a;
    register i64 x1 __asm__("x1") = b;
    register i64 x2 __asm__("x2") = c;
    register i64 x3 __asm__("x3") = d;
    register i64 x4 __asm__("x4") = e;
    register i64 x5 __asm__("x5") = f;
    // Every argument register is declared read-write and the scratch registers are clobbered:
    // qemu-user does not preserve all of them across a forwarded syscall (x9 is one example),
    // and a caller that keeps a local there would otherwise read a corrupted value.
    __asm__ volatile("svc #0"
                     : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3), "+r"(x4), "+r"(x5), "+r"(x8)
                     :
                     : "memory", "x6", "x7", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
                       "x16", "x17");
    return x0;
}
static i64 sys_call(i64 nr, i64 a, i64 b, i64 c, i64 d, i64 e) {
    return sys6(nr, a, b, c, d, e, 0);
}
static void sys_exit(i64 code) {
    register i64 x8 __asm__("x8") = 93;
    register i64 x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
    __builtin_unreachable();
}
static void memzero(void *dst, u64 n) {
    u8 *p = dst;
    while (n--) *p++ = 0;
}
static u64 strlen(const char *s) {
    u64 n = 0;
    while (s[n]) n++;
    return n;
}
static void puts(const char *s) { sys_call(SYS_WRITE, 1, (i64)s, (i64)strlen(s), 0, 0); }
static void put_bool(const char *key, int ok) {
    puts(key);
    puts(ok ? "=1\n" : "=0\n");
}
static u16 htons(u16 value) { return (u16)((value >> 8) | (value << 8)); }

static int socket_create(int type) {
    return (int)sys_call(SYS_SOCKET, AF_INET, type, 0, 0, 0);
}
static void sockaddr_init(struct sockaddr_in *addr, u16 port) {
    memzero(addr, sizeof *addr);
    addr->family = AF_INET;
    addr->port = htons(port);
    addr->addr = 0x0100007f; // 127.0.0.1
}
static int close_fd(int fd) { return (int)sys_call(SYS_CLOSE, fd, 0, 0, 0, 0); }
// Pick a per-run port block, so two sequential or concurrent runs cannot collide.
static u16 base_port(void) {
    i64 pid = sys_call(SYS_GETPID, 0, 0, 0, 0, 0);
    return (u16)(20000 + (u16)(pid % 20000));
}
// Bind 127.0.0.1 starting at \`start\`, returning the port that succeeded.
static int bind_from(int fd, struct sockaddr_in *addr, u16 start, u16 *out) {
    for (int i = 0; i < 64; i++) {
        u16 port = (u16)(start + i);
        sockaddr_init(addr, port);
        if (sys_call(SYS_BIND, fd, (i64)addr, 16, 0, 0) == 0) {
            *out = port;
            return 1;
        }
    }
    return 0;
}

// ---------------------------------------------------------------- blocking reference

static int udp_echo_blocking(void) {
    struct sockaddr_in server;
    struct sockaddr_in peer;
    int srv = socket_create(SOCK_DGRAM);
    if (srv < 0) return 0;
    u16 port = 0;
    if (!bind_from(srv, &server, base_port(), &port)) return 0;
    int cli = socket_create(SOCK_DGRAM);
    if (cli < 0) return 0;
    sockaddr_init(&peer, port);
    int ok = 1;
    if (sys_call(SYS_CONNECT, cli, (i64)&peer, 16, 0, 0) != 0) ok = 0;
    const char *payload = "udp-blocking";
    if (ok && sys6(SYS_SENDTO, cli, (i64)payload, 12, 0, 0, 0) != 12) ok = 0;
    char buf[32];
    memzero(buf, sizeof buf);
    if (ok && sys6(SYS_RECVFROM, srv, (i64)buf, sizeof buf, 0, 0, 0) != 12) ok = 0;
    for (int i = 0; ok && i < 12; i++)
        if (buf[i] != payload[i]) ok = 0;
    close_fd(cli);
    close_fd(srv);
    return ok;
}

static int tcp_echo_blocking(void) {
    struct sockaddr_in server;
    struct sockaddr_in peer;
    int listener = socket_create(SOCK_STREAM);
    if (listener < 0) return 0;
    int one = 1;
    sys_call(SYS_SETSOCKOPT, listener, SOL_SOCKET, SO_REUSEADDR, (i64)&one, 4);
    u16 port = 0;
    if (!bind_from(listener, &server, (u16)(base_port() + 1), &port)) return 0;
    if (sys_call(SYS_LISTEN, listener, 8, 0, 0, 0) != 0) return 0;
    int cli = socket_create(SOCK_STREAM);
    if (cli < 0) return 0;
    sockaddr_init(&peer, port);
    int ok = 1;
    if (sys_call(SYS_CONNECT, cli, (i64)&peer, 16, 0, 0) != 0) ok = 0;
    int acc = ok ? (int)sys_call(SYS_ACCEPT4, listener, 0, 0, 0, 0) : -1;
    if (acc < 0) ok = 0;
    const char *payload = "tcp-blocking";
    if (ok && sys_call(SYS_WRITE, cli, (i64)payload, 12, 0, 0) != 12) ok = 0;
    char buf[32];
    memzero(buf, sizeof buf);
    if (ok && sys_call(SYS_READ, acc, (i64)buf, sizeof buf, 0, 0) != 12) ok = 0;
    for (int i = 0; ok && i < 12; i++)
        if (buf[i] != payload[i]) ok = 0;
    if (acc >= 0) close_fd(acc);
    close_fd(cli);
    close_fd(listener);
    return ok;
}

// ---------------------------------------------------------------- ring plumbing

static u32 *sq_tailp(struct ring *r) { return (u32 *)(r->sq + r->p.sq_off.tail); }
static u32 *sq_mask(struct ring *r) { return (u32 *)(r->sq + r->p.sq_off.ring_mask); }
static u32 *sq_array(struct ring *r) { return (u32 *)(r->sq + r->p.sq_off.array); }
static u32 *cq_headp(struct ring *r) { return (u32 *)(r->cq + r->p.cq_off.head); }
static u32 *cq_tailp(struct ring *r) { return (u32 *)(r->cq + r->p.cq_off.tail); }
static u32 *cq_maskp(struct ring *r) { return (u32 *)(r->cq + r->p.cq_off.ring_mask); }
static struct io_uring_cqe *cqe_array(struct ring *r) {
    return (struct io_uring_cqe *)(r->cq + r->p.cq_off.cqes);
}

static int ring_init(struct ring *r) {
    memzero(r, sizeof *r);
    r->fd = (int)sys_call(SYS_IO_URING_SETUP, 8, (i64)&r->p, 0, 0, 0);
    if (r->fd < 0) return 0;
    u64 sq_size = r->p.sq_off.array + (u64)r->p.sq_entries * 4;
    u64 cq_size = r->p.cq_off.cqes + (u64)r->p.cq_entries * 16;
    u64 sqes_size = (u64)r->p.sq_entries * 64;
    u64 map_flags = 0x8001 | MAP_FIXED_NOREPLACE;
    r->sq = (u8 *)sys6(SYS_MMAP, SQ_MAP, (i64)sq_size, 3, (i64)map_flags, r->fd,
                       IORING_OFF_SQ_RING);
    if ((i64)r->sq < 0) return 0;
    r->cq = (u8 *)sys6(SYS_MMAP, CQ_MAP, (i64)cq_size, 3, (i64)map_flags, r->fd,
                       IORING_OFF_CQ_RING);
    if ((i64)r->cq < 0) return 0;
    r->sqes = (struct io_uring_sqe *)sys6(SYS_MMAP, SQES_MAP, (i64)sqes_size, 3,
                                          (i64)map_flags, r->fd, IORING_OFF_SQES);
    if ((i64)r->sqes < 0) return 0;
    return 1;
}

static struct io_uring_sqe *next_sqe(struct ring *r) {
    u32 idx = r->sq_tail & *sq_mask(r);
    struct io_uring_sqe *sqe = &r->sqes[idx];
    memzero(sqe, sizeof *sqe);
    sq_array(r)[idx] = idx;
    r->sq_tail++;
    *sq_tailp(r) = r->sq_tail;
    return sqe;
}

static int enter(struct ring *r, u32 submit, u32 min_complete, u32 flags) {
    return (int)sys6(SYS_IO_URING_ENTER, r->fd, submit, min_complete, flags, 0, 0);
}
static int submit(struct ring *r, u32 count) { return enter(r, count, 0, 0); }

static int pop(struct ring *r, struct io_uring_cqe *out) {
    if (*cq_headp(r) == *cq_tailp(r)) return 0;
    *out = cqe_array(r)[*cq_headp(r) & *cq_maskp(r)];
    *cq_headp(r) = *cq_headp(r) + 1;
    return 1;
}

// Wait for one completion, bounded: a wrong ring must not spin forever.
static int wait_one(struct ring *r, struct io_uring_cqe *out) {
    if (pop(r, out)) return 1;
    for (int i = 0; i < 100000; i++) {
        if (enter(r, 0, 1, IORING_ENTER_GETEVENTS) < 0 && i > 0) return 0;
        if (pop(r, out)) return 1;
    }
    return 0;
}

// ---------------------------------------------------------------- io_uring exchanges

static int uring_udp(struct ring *r) {
    struct sockaddr_in server;
    struct sockaddr_in peer;
    struct io_uring_cqe cqe;
    int srv = socket_create(SOCK_DGRAM);
    if (srv < 0) return 0;
    u16 port = 0;
    if (!bind_from(srv, &server, (u16)(base_port() + 2), &port)) return 0;
    int cli = socket_create(SOCK_DGRAM);
    if (cli < 0) return 0;
    sockaddr_init(&peer, port);
    int ok = 1;

    struct io_uring_sqe *sqe = next_sqe(r);
    sqe->opcode = OP_CONNECT;
    sqe->fd = cli;
    sqe->addr = (u64)&peer;
    sqe->off = 16;
    sqe->user_data = 0x101;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 0 || cqe.user_data != 0x101) ok = 0;

    // SENDMSG with one iovec on the connected socket.
    static const char sendmsg_body[] = "udp-uring";
    struct iovec iov;
    iov.base = (void *)sendmsg_body;
    iov.len = 9;
    struct msghdr msg;
    memzero(&msg, sizeof msg);
    msg.iov = &iov;
    msg.iovlen = 1;
    sqe = next_sqe(r);
    sqe->opcode = OP_SENDMSG;
    sqe->fd = cli;
    sqe->addr = (u64)&msg;
    sqe->user_data = 0x102;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 9 || cqe.user_data != 0x102) ok = 0;

    // RECVMSG into a single buffer, reporting the source address.
    char rbuf[32];
    memzero(rbuf, sizeof rbuf);
    struct sockaddr_in source;
    memzero(&source, sizeof source);
    struct iovec riov;
    riov.base = rbuf;
    riov.len = sizeof rbuf;
    struct msghdr rmsg;
    memzero(&rmsg, sizeof rmsg);
    rmsg.name = &source;
    rmsg.namelen = sizeof source;
    rmsg.iov = &riov;
    rmsg.iovlen = 1;
    sqe = next_sqe(r);
    sqe->opcode = OP_RECVMSG;
    sqe->fd = srv;
    sqe->addr = (u64)&rmsg;
    sqe->user_data = 0x103;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 9 || cqe.user_data != 0x103) ok = 0;
    for (int i = 0; ok && i < 9; i++)
        if (rbuf[i] != sendmsg_body[i]) ok = 0;
    if (rmsg.namelen != 16 || source.family != AF_INET) ok = 0;

    // SEND/RECV on the same connected pair.
    static const char plain[] = "udp-plain";
    sqe = next_sqe(r);
    sqe->opcode = OP_SEND;
    sqe->fd = cli;
    sqe->addr = (u64)plain;
    sqe->len = 9;
    sqe->user_data = 0x104;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 9 || cqe.user_data != 0x104) ok = 0;
    char pbuf[32];
    memzero(pbuf, sizeof pbuf);
    sqe = next_sqe(r);
    sqe->opcode = OP_RECV;
    sqe->fd = srv;
    sqe->addr = (u64)pbuf;
    sqe->len = sizeof pbuf;
    sqe->user_data = 0x105;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 9 || cqe.user_data != 0x105) ok = 0;
    for (int i = 0; ok && i < 9; i++)
        if (pbuf[i] != plain[i]) ok = 0;

    // POLL_ADD sees the next datagram before it is received.
    static const char polled[] = "udp-poll";
    sqe = next_sqe(r);
    sqe->opcode = OP_SEND;
    sqe->fd = cli;
    sqe->addr = (u64)polled;
    sqe->len = 8;
    sqe->user_data = 0x106;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 8) ok = 0;
    sqe = next_sqe(r);
    sqe->opcode = 6; // IORING_OP_POLL_ADD
    sqe->fd = srv;
    sqe->op_flags = EPOLLIN;
    sqe->user_data = 0x107;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || (cqe.res & EPOLLIN) == 0) ok = 0;

    close_fd(cli);
    close_fd(srv);
    return ok;
}

static int uring_tcp(struct ring *r) {
    struct sockaddr_in server;
    struct sockaddr_in peer;
    struct io_uring_cqe cqe;
    int listener = socket_create(SOCK_STREAM);
    if (listener < 0) return 0;
    int one = 1;
    sys_call(SYS_SETSOCKOPT, listener, SOL_SOCKET, SO_REUSEADDR, (i64)&one, 4);
    u16 port = 0;
    if (!bind_from(listener, &server, (u16)(base_port() + 3), &port)) return 0;
    if (sys_call(SYS_LISTEN, listener, 8, 0, 0, 0) != 0) return 0;
    int cli = socket_create(SOCK_STREAM);
    if (cli < 0) return 0;
    sockaddr_init(&peer, port);
    int ok = 1;

    struct io_uring_sqe *sqe = next_sqe(r);
    sqe->opcode = OP_CONNECT;
    sqe->fd = cli;
    sqe->addr = (u64)&peer;
    sqe->off = 16;
    sqe->user_data = 0x201;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 0 || cqe.user_data != 0x201) ok = 0;

    struct sockaddr_in peer_name;
    memzero(&peer_name, sizeof peer_name);
    u32 peer_len = 16;
    sqe = next_sqe(r);
    sqe->opcode = OP_ACCEPT;
    sqe->fd = listener;
    sqe->addr = (u64)&peer_name;
    sqe->off = (u64)&peer_len;
    sqe->user_data = 0x202;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res < 0 || cqe.user_data != 0x202) ok = 0;
    int accepted = cqe.res;
    if (peer_len != 16 || peer_name.family != AF_INET) ok = 0;

    static const char payload[] = "tcp-uring";
    sqe = next_sqe(r);
    sqe->opcode = OP_SEND;
    sqe->fd = cli;
    sqe->addr = (u64)payload;
    sqe->len = 9;
    sqe->user_data = 0x203;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 9 || cqe.user_data != 0x203) ok = 0;
    char buf[32];
    memzero(buf, sizeof buf);
    sqe = next_sqe(r);
    sqe->opcode = OP_RECV;
    sqe->fd = accepted;
    sqe->addr = (u64)buf;
    sqe->len = sizeof buf;
    sqe->user_data = 0x204;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 9 || cqe.user_data != 0x204) ok = 0;
    for (int i = 0; ok && i < 9; i++)
        if (buf[i] != payload[i]) ok = 0;

    // MSG_WAITALL must not complete on the first four bytes.
    if (sys_call(SYS_WRITE, cli, (i64)"half", 4, 0, 0) != 4) ok = 0;
    memzero(buf, sizeof buf);
    sqe = next_sqe(r);
    sqe->opcode = OP_RECV;
    sqe->fd = accepted;
    sqe->addr = (u64)buf;
    sqe->len = 8;
    sqe->op_flags = MSG_WAITALL;
    sqe->user_data = 0x205;
    if (submit(r, 1) != 1) ok = 0;
    struct io_uring_cqe early;
    if (pop(r, &early)) ok = 0; // a short read must stay queued
    if (sys_call(SYS_WRITE, cli, (i64)"more", 4, 0, 0) != 4) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != 8 || cqe.user_data != 0x205) ok = 0;
    for (int i = 0; ok && i < 8; i++)
        if (buf[i] != "halfmore"[i]) ok = 0;

    // Multishot ACCEPT posts a MORE completion for a later connection, then cancels cleanly.
    sqe = next_sqe(r);
    sqe->opcode = OP_ACCEPT;
    sqe->fd = listener;
    sqe->op_flags = IORING_ACCEPT_MULTISHOT;
    sqe->user_data = 0x206;
    if (submit(r, 1) != 1) ok = 0;
    int cli2 = socket_create(SOCK_STREAM);
    if (cli2 < 0) ok = 0;
    if (ok && sys_call(SYS_CONNECT, cli2, (i64)&peer, 16, 0, 0) != 0) ok = 0;
    if (!wait_one(r, &cqe) || cqe.user_data != 0x206 || cqe.res < 0) ok = 0;
    if ((cqe.flags & IORING_CQE_F_MORE) == 0) ok = 0;
    int accepted2 = cqe.res;
    sqe = next_sqe(r);
    sqe->opcode = OP_ASYNC_CANCEL;
    sqe->addr = 0x206;
    sqe->user_data = 0x207;
    if (submit(r, 1) != 1) ok = 0;
    int saw_cancel = 0;
    int saw_accept_cancel = 0;
    for (int i = 0; i < 4 && !(saw_cancel && saw_accept_cancel); i++) {
        if (!wait_one(r, &cqe)) break;
        if (cqe.user_data == 0x207 && cqe.res == 1) saw_cancel = 1;
        if (cqe.user_data == 0x206 && cqe.res == -125) saw_accept_cancel = 1;
    }
    if (!saw_cancel || !saw_accept_cancel) ok = 0;

    if (accepted2 >= 0) close_fd(accepted2);
    if (cli2 >= 0) close_fd(cli2);
    close_fd(accepted);
    close_fd(cli);
    close_fd(listener);
    return ok;
}

static int uring_timeouts(struct ring *r) {
    struct io_uring_cqe cqe;
    int ok = 1;
    struct timespec64 short_ts = {0, 1000000}; // 1 ms
    struct timespec64 long_ts = {100, 0};

    // Standalone timeout: the bounded wait must report ETIME.
    struct io_uring_sqe *sqe = next_sqe(r);
    sqe->opcode = OP_TIMEOUT;
    sqe->addr = (u64)&short_ts;
    sqe->len = 0;
    sqe->user_data = 0x301;
    if (submit(r, 1) != 1) ok = 0;
    if (!wait_one(r, &cqe) || cqe.res != -62 || cqe.user_data != 0x301) ok = 0;

    // TIMEOUT_REMOVE cancels the target and reports zero.
    sqe = next_sqe(r);
    sqe->opcode = OP_TIMEOUT;
    sqe->addr = (u64)&long_ts;
    sqe->user_data = 0x302;
    if (submit(r, 1) != 1) ok = 0;
    sqe = next_sqe(r);
    sqe->opcode = OP_TIMEOUT_REMOVE;
    sqe->addr = 0x302;
    sqe->user_data = 0x303;
    if (submit(r, 1) != 1) ok = 0;
    int saw_timeout = 0;
    int saw_remove = 0;
    for (int i = 0; i < 4 && !(saw_timeout && saw_remove); i++) {
        if (!wait_one(r, &cqe)) break;
        if (cqe.user_data == 0x302 && cqe.res == -125) saw_timeout = 1;
        if (cqe.user_data == 0x303 && cqe.res == 0) saw_remove = 1;
    }
    if (!saw_timeout || !saw_remove) ok = 0;

    // LINK_TIMEOUT around a receive that never becomes ready.
    struct sockaddr_in server;
    int srv = socket_create(SOCK_DGRAM);
    sockaddr_init(&server, 0);
    if (srv < 0 || sys_call(SYS_BIND, srv, (i64)&server, 16, 0, 0) != 0) ok = 0;
    char buf[8];
    sqe = next_sqe(r);
    sqe->opcode = OP_LINK_TIMEOUT;
    sqe->flags = IOSQE_IO_LINK;
    sqe->addr = (u64)&short_ts;
    sqe->user_data = 0x304;
    sqe = next_sqe(r);
    sqe->opcode = OP_RECV;
    sqe->fd = srv;
    sqe->addr = (u64)buf;
    sqe->len = sizeof buf;
    sqe->user_data = 0x305;
    // Both entries must be published together: a link timeout consumed without its target is
    // rejected, exactly as the kernel rejects a dangling link.
    if (submit(r, 2) != 2) ok = 0;
    int saw_target = 0;
    int saw_link = 0;
    for (int i = 0; i < 8 && !(saw_target && saw_link); i++) {
        if (!wait_one(r, &cqe)) break;
        if (cqe.user_data == 0x305 && cqe.res == -125) saw_target = 1;
        if (cqe.user_data == 0x304 && cqe.res == -62) saw_link = 1;
    }
    if (!saw_target || !saw_link) ok = 0;
    if (srv >= 0) close_fd(srv);

    // REGISTER_BUFFERS / UNREGISTER_BUFFERS round-trip.
    static char fixed[64];
    struct iovec reg;
    reg.base = fixed;
    reg.len = sizeof fixed;
    if (sys_call(SYS_IO_URING_REGISTER, r->fd, IORING_REGISTER_BUFFERS, (i64)&reg, 1, 0) != 0)
        ok = 0;
    if (sys_call(SYS_IO_URING_REGISTER, r->fd, IORING_UNREGISTER_BUFFERS, 0, 0, 0) != 0)
        ok = 0;
    return ok;
}

int main(void) {
    int udp_ok = udp_echo_blocking();
    int tcp_ok = tcp_echo_blocking();
    int timeout_ok = 1;
    struct ring r;
    if (ring_init(&r)) {
        if (udp_ok) udp_ok = uring_udp(&r);
        if (tcp_ok) tcp_ok = uring_tcp(&r);
        timeout_ok = uring_timeouts(&r);
        close_fd(r.fd);
    }
    put_bool("udp", udp_ok);
    put_bool("tcp", tcp_ok);
    put_bool("timeout", timeout_ok);
    return (udp_ok && tcp_ok && timeout_ok) ? 0 : 1;
}

void _start(void) { sys_exit(main()); }