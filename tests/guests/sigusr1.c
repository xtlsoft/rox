// SIGUSR1 fixture: a guest-installed handler must run for a self-raise and for a signal sent
// by a forked child, and execution must continue after rt_sigreturn.
//
// Every round prints nothing; the single result line carries the handler count, so a tier that
// loses the signal or dies on the host default action produces different output (or no output).
typedef long i64;
typedef unsigned long u64;

static i64 sys4(i64 nr, i64 a, i64 b, i64 c, i64 d) {
    register i64 x8 __asm__("x8") = nr;
    register i64 x0 __asm__("x0") = a;
    register i64 x1 __asm__("x1") = b;
    register i64 x2 __asm__("x2") = c;
    register i64 x3 __asm__("x3") = d;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3) : "memory");
    return x0;
}

static i64 sys6(i64 nr, i64 a, i64 b, i64 c, i64 d, i64 e) {
    register i64 x8 __asm__("x8") = nr;
    register i64 x0 __asm__("x0") = a;
    register i64 x1 __asm__("x1") = b;
    register i64 x2 __asm__("x2") = c;
    register i64 x3 __asm__("x3") = d;
    register i64 x4 __asm__("x4") = e;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4) : "memory");
    return x0;
}

static void sys_exit(i64 code) {
    register i64 x8 __asm__("x8") = 93;
    register i64 x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
    __builtin_unreachable();
}

static void put_str(const char *s, u64 n) {
    sys4(64, 1, (i64)s, (i64)n, 0);
}

static void put_u64(u64 v) {
    char buf[21];
    int i = 20;
    buf[i] = '\n';
    do {
        buf[--i] = (char)('0' + (v % 10));
        v /= 10;
    } while (v != 0);
    sys4(64, 1, (i64)&buf[i], (i64)(21 - i), 0);
}

#define NR_KILL 129
#define NR_RT_SIGACTION 134
#define NR_GETPID 172
#define NR_GETPPID 173
#define NR_CLONE 220
#define NR_WAIT4 260
#define NR_NANOSLEEP 101

#define SIGUSR1 10
#define SIG_DFL 0
#define SIG_IGN 1
#define SA_RESTART 0x10000000
#define CLONE_SIGCHLD 17
#define EINTR 4

struct sigact {
    u64 handler;
    u64 flags;
    u64 restorer;
    u64 mask;
};

static volatile u64 hits;
static volatile i64 child_delay_ms;

static void on_usr1(int signo) {
    (void)signo;
    hits++;
}

static void install(int flags) {
    struct sigact act;
    act.handler = (u64)on_usr1;
    act.flags = (u64)flags;
    act.restorer = 0;
    act.mask = 0;
    if (sys4(NR_RT_SIGACTION, SIGUSR1, (i64)&act, 0, 8) != 0) {
        put_str("sigaction failed\n", 17);
        sys_exit(2);
    }
}

// Fork a child that sends SIGUSR1 to this process, optionally sleeping first so the parent is
// already blocked in wait4 when the signal arrives.
static i64 spawn_sender(i64 delay_ms) {
    child_delay_ms = delay_ms;
    i64 pid = sys6(NR_CLONE, CLONE_SIGCHLD, 0, 0, 0, 0);
    if (pid == 0) {
        if (child_delay_ms != 0) {
            struct { i64 sec; i64 nsec; } ts;
            ts.sec = child_delay_ms / 1000;
            ts.nsec = (child_delay_ms % 1000) * 1000000;
            sys4(NR_NANOSLEEP, (i64)&ts, 0, 0, 0);
        }
        sys4(NR_KILL, (i64)sys4(NR_GETPPID, 0, 0, 0, 0), SIGUSR1, 0, 0);
        sys_exit(0);
    }
    return pid;
}

// Wait for pid, retrying the raw syscall on EINTR. Returns the exit status, or -1 on failure.
static i64 wait_child(i64 pid, i64 *eintrs) {
    int status = 0;
    for (;;) {
        i64 r = sys4(NR_WAIT4, pid, (i64)&status, 0, 0);
        if (r == -EINTR) {
            (*eintrs)++;
            continue;
        }
        return r == pid ? (i64)status : -1;
    }
}

void _start(void) {
    // Round 1: a self-raise goes through the emulated syscall path.
    install(0);
    sys4(NR_KILL, sys4(NR_GETPID, 0, 0, 0, 0), SIGUSR1, 0, 0);
    u64 self = hits;

    // Round 2: a forked child signals this process while wait4 is blocked. Without SA_RESTART
    // the kernel reports EINTR, so the wait is retried; the handler must have run either way.
    i64 eintrs = 0;
    i64 pid = spawn_sender(0);
    i64 status = wait_child(pid, &eintrs);
    u64 cross = hits;

    // Round 3: SA_RESTART keeps wait4 blocked across the handler, so the wait returns the child
    // without a retry. This is the LTP heartbeat shape: signal(), not sigaction(flags = 0).
    install(SA_RESTART);
    i64 restarts = 0;
    pid = spawn_sender(30);
    status += wait_child(pid, &restarts);
    u64 restart = hits;

    // Round 4: SIG_IGN drops a cross-process signal and the process keeps running.
    struct sigact ignore;
    ignore.handler = SIG_IGN;
    ignore.flags = 0;
    ignore.restorer = 0;
    ignore.mask = 0;
    sys4(NR_RT_SIGACTION, SIGUSR1, (i64)&ignore, 0, 8);
    pid = spawn_sender(0);
    status += wait_child(pid, &eintrs);
    u64 ignored = hits;

    // The EINTR count is kernel-visible only for the flags = 0 round (qemu reports one and
    // T0 reports none), so it is not printed; the handler counts are tier-invariant.
    put_str("sigusr1 self=", 13);
    put_u64(self);
    put_str("cross=", 6);
    put_u64(cross);
    put_str("restart=", 8);
    put_u64(restart);
    put_str("ignored=", 8);
    put_u64(ignored);
    put_str("restarts=", 9);
    put_u64((u64)restarts);

    // The child statuses must all be zero exits, and the handler counts must be exact.
    sys_exit(status == 0 && self == 1 && cross == 2 && restart == 3 && ignored == 3 &&
                     restarts == 0
                 ? 0
                 : 1);
}
