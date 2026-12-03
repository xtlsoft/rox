//! qemu-differential guests for the socket syscall family.
//!
//! Every case compiles a small aarch64 C guest, runs it under qemu-aarch64 as the reference and
//! under rox's T0 runner, then compares stdout and the exit status. The guests print only values
//! that are logically identical on both implementations: descriptor numbers, pids and paths stay
//! out of the output. Each guest arms alarm(2) so a stuck reference run cannot hang the suite,
//! and the rox run is itself bounded by a watchdog thread.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
/// Wall-clock bound for one rox run; a guest that deadlocks is a test failure, not a hang.
const ROX_TIMEOUT: Duration = Duration::from_secs(60);

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping socket guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping socket guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping socket guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-sockets-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const COMMON_CFLAGS: &[&str] = &[
    "-O2",
    "-Wall",
    "-Wno-unused-variable",
    "-Wno-unused-function",
    "-Wno-unused-result",
];

fn compile(dir: &Path, name: &str, source: &str) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .arg("-static")
        .args(COMMON_CFLAGS)
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

fn status_code(status: &std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    match status.code() {
        Some(code) => code,
        None => 128 + status.signal().unwrap_or(0),
    }
}

fn qemu(image: &Path) -> (Vec<u8>, i32) {
    // Bound the reference run the same way the rox run is bounded: a guest bug must fail the
    // test instead of hanging the harness. The guest carries no timer of its own, because a
    // guest alarm would be a legal timer that a scheduler may deliver while threads park.
    let output = Command::new("timeout")
        .arg("30")
        .arg("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .arg(image)
        .output()
        .expect("run qemu-aarch64");
    (output.stdout, status_code(&output.status))
}

fn rox(image: &Path, budget: u64) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: budget,
        trace: std::env::var_os("ROX_TRACE").is_some(),
        sysroot: Some(PathBuf::from(SYSROOT)),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path = image.to_string_lossy().into_owned();
    let argv = vec![path.clone()];
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let status = run_static_with(&path, &argv, &[], options)
            .unwrap_or_else(|error| panic!("rox failed to run {path}: {error}"));
        let bytes = std::fs::read(&out_path).unwrap_or_default();
        let _ = std::fs::remove_file(&out_path);
        let _ = tx.send((bytes, status.code));
    });
    match rx.recv_timeout(ROX_TIMEOUT) {
        Ok(result) => result,
        Err(_) => panic!(
            "rox run of {} did not finish within {:?}; a blocking socket call is stuck",
            image.display(),
            ROX_TIMEOUT
        ),
    }
}

fn compare(label: &str, source: &str, budget: u64) -> PathBuf {
    let Some(()) = toolchain() else {
        return PathBuf::new();
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source);
    let (want_out, want_code) = qemu(&image);
    let (got_out, got_code) = rox(&image, budget);
    assert_eq!(
        got_out,
        want_out,
        "{label}: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(
        got_code,
        want_code,
        "{label}: exit status differs\n  qemu out: {}\n  rox out:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    image
}

const SOCKETPAIR_SHUTDOWN: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    signal(SIGPIPE, SIG_IGN);

    int sv[2];
    int made = socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    printf("socketpair=%d\n", made == 0);
    int flags = fcntl(sv[0], F_GETFL);
    printf("nonblock=%d\n", (flags & O_NONBLOCK) != 0);

    struct sockaddr_un name;
    socklen_t name_len = sizeof name;
    memset(&name, 0, sizeof name);
    int named = getsockname(sv[0], (struct sockaddr *)&name, &name_len);
    printf("getsockname=%d family=%d len=%u\n", named, name.sun_family, (unsigned)name_len);
    memset(&name, 0, sizeof name);
    name_len = sizeof name;
    int peered = getpeername(sv[1], (struct sockaddr *)&name, &name_len);
    printf("getpeername=%d family=%d\n", peered, name.sun_family);

    ssize_t w = write(sv[0], "hello", 5);
    char buf[32];
    memset(buf, 0, sizeof buf);
    ssize_t n = read(sv[1], buf, sizeof buf);
    printf("send=%zd recv=%zd data=%s\n", w, n, buf);

    int sh = shutdown(sv[1], SHUT_WR);
    printf("shutdown=%d\n", sh);
    n = read(sv[0], buf, sizeof buf);
    printf("eof=%zd\n", n);

    errno = 0;
    n = send(sv[1], "x", 1, MSG_NOSIGNAL);
    printf("epipe=%zd errno=%d\n", n, errno);

    errno = 0;
    n = sendto(sv[1], "y", 1, MSG_NOSIGNAL, NULL, 0);
    printf("sendto_epipe=%zd errno=%d\n", n, errno);

    printf("shutdown_bad=%d\n", shutdown(sv[0], 7));
    close(sv[0]);
    close(sv[1]);
    return 0;
}
"##;

const ABSTRACT_NAMES: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

static socklen_t abstract_name(struct sockaddr_un *addr, const char *tag) {
    memset(addr, 0, sizeof *addr);
    addr->sun_family = AF_UNIX;
    int prefix = snprintf(addr->sun_path + 1, sizeof addr->sun_path - 1, "rox-%s-%d", tag, getpid());
    return (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + prefix);
}

int main(void) {
    setbuf(stdout, NULL);

    struct sockaddr_un rx_addr, tx_addr;
    socklen_t rx_len = abstract_name(&rx_addr, "dgram-rx");
    socklen_t tx_len = abstract_name(&tx_addr, "dgram-tx");
    int rx = socket(AF_UNIX, SOCK_DGRAM, 0);
    int tx = socket(AF_UNIX, SOCK_DGRAM, 0);
    printf("dgram_sockets=%d%d\n", rx >= 0, tx >= 0);
    printf("dgram_bind=%d\n", bind(rx, (struct sockaddr *)&rx_addr, rx_len));
    printf("dgram_bind_tx=%d\n", bind(tx, (struct sockaddr *)&tx_addr, tx_len));

    ssize_t sent = sendto(tx, "ping", 4, 0, (struct sockaddr *)&rx_addr, rx_len);
    struct sockaddr_un from;
    socklen_t from_len = sizeof from;
    char buf[32] = {0};
    ssize_t got = recvfrom(rx, buf, sizeof buf, 0, (struct sockaddr *)&from, &from_len);
    printf("dgram_send=%zd recv=%zd data=%s from_family=%d\n", sent, got, buf, from.sun_family);

    struct sockaddr_un srv_addr, cli_addr;
    socklen_t srv_len = abstract_name(&srv_addr, "stream-srv");
    socklen_t cli_len = abstract_name(&cli_addr, "stream-cli");
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    int cli = socket(AF_UNIX, SOCK_STREAM, 0);
    printf("stream_bind=%d\n", bind(srv, (struct sockaddr *)&srv_addr, srv_len));
    printf("stream_listen=%d\n", listen(srv, 4));
    printf("stream_bind_cli=%d\n", bind(cli, (struct sockaddr *)&cli_addr, cli_len));
    printf("stream_connect=%d\n", connect(cli, (struct sockaddr *)&srv_addr, srv_len));
    int conn = accept(srv, NULL, NULL);
    printf("stream_accept=%d\n", conn >= 0);
    if (conn >= 0) {
        write(cli, "echo", 4);
        memset(buf, 0, sizeof buf);
        ssize_t n = read(conn, buf, sizeof buf);
        printf("stream_read=%zd data=%s\n", n, buf);
        struct sockaddr_un peer;
        socklen_t peer_len = sizeof peer;
        int ok = getpeername(conn, (struct sockaddr *)&peer, &peer_len);
        printf("stream_peer=%d family=%d abstract=%d\n", ok, peer.sun_family,
               peer.sun_path[0] == 0);
        close(conn);
    }
    close(cli);
    close(srv);
    close(tx);
    close(rx);

    struct sockaddr_un path_addr;
    memset(&path_addr, 0, sizeof path_addr);
    path_addr.sun_family = AF_UNIX;
    int path_prefix = snprintf(path_addr.sun_path, sizeof path_addr.sun_path,
                               "/tmp/rox-sock-%d", getpid());
    socklen_t path_len =
        (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_prefix + 1);
    int path_srv = socket(AF_UNIX, SOCK_STREAM, 0);
    int path_ok = bind(path_srv, (struct sockaddr *)&path_addr, path_len);
    printf("path_bind=%d\n", path_ok);
    if (path_ok == 0) {
        struct sockaddr_un readback;
        socklen_t readback_len = sizeof readback;
        int ok = getsockname(path_srv, (struct sockaddr *)&readback, &readback_len);
        printf("path_getsockname=%d match=%d\n", ok,
               ok == 0 && strcmp(readback.sun_path, path_addr.sun_path) == 0);
        unlink(path_addr.sun_path);
    }
    close(path_srv);
    return 0;
}
"##;

const SCM_RIGHTS_GUEST: &str = r##"#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    int sv[2];
    printf("socketpair=%d\n", socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    int pipefd[2];
    printf("pipe=%d\n", pipe(pipefd) == 0);
    printf("pipe_write=%zd\n", write(pipefd[1], "fd-data", 7));

    char control[CMSG_SPACE(sizeof(int))];
    memset(control, 0, sizeof control);
    struct iovec iov[2] = {{(void *)"ab", 2}, {(void *)"cd", 2}};
    struct msghdr msg;
    memset(&msg, 0, sizeof msg);
    msg.msg_iov = iov;
    msg.msg_iovlen = 2;
    msg.msg_control = control;
    msg.msg_controllen = sizeof control;
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cmsg), &pipefd[0], sizeof(int));
    ssize_t sent = sendmsg(sv[0], &msg, 0);
    printf("sendmsg=%zd\n", sent);
    close(pipefd[0]);

    char rcontrol[CMSG_SPACE(sizeof(int) * 4)];
    memset(rcontrol, 0, sizeof rcontrol);
    char data[16];
    memset(data, 0, sizeof data);
    struct iovec riov = {data, sizeof data};
    struct msghdr rmsg;
    memset(&rmsg, 0, sizeof rmsg);
    rmsg.msg_iov = &riov;
    rmsg.msg_iovlen = 1;
    rmsg.msg_control = rcontrol;
    rmsg.msg_controllen = sizeof rcontrol;
    ssize_t got = recvmsg(sv[1], &rmsg, MSG_CMSG_CLOEXEC);
    printf("recvmsg=%zd data=%s\n", got, data);
    int received = -1;
    int is_rights = 0;
    for (struct cmsghdr *c = CMSG_FIRSTHDR(&rmsg); c; c = CMSG_NXTHDR(&rmsg, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS &&
            c->cmsg_len == CMSG_LEN(sizeof(int))) {
            is_rights = 1;
            memcpy(&received, CMSG_DATA(c), sizeof(int));
        }
    }
    printf("rights=%d\n", is_rights);
    int cloexec = received >= 0 && (fcntl(received, F_GETFD) & FD_CLOEXEC) != 0;
    printf("cloexec=%d\n", cloexec);
    char payload[16] = {0};
    ssize_t n = received >= 0 ? read(received, payload, sizeof payload) : -1;
    printf("fd_read=%zd data=%s\n", n, payload);
    if (received >= 0) close(received);

    // Ancillary data that does not fit the control buffer is truncated (and its descriptors
    // closed by the kernel) rather than overrunning the guest buffer.
    char control2[CMSG_SPACE(sizeof(int))];
    memset(control2, 0, sizeof control2);
    struct iovec iov2 = {(void *)"x", 1};
    struct msghdr msg2;
    memset(&msg2, 0, sizeof msg2);
    msg2.msg_iov = &iov2;
    msg2.msg_iovlen = 1;
    msg2.msg_control = control2;
    msg2.msg_controllen = sizeof control2;
    struct cmsghdr *cmsg2 = CMSG_FIRSTHDR(&msg2);
    cmsg2->cmsg_level = SOL_SOCKET;
    cmsg2->cmsg_type = SCM_RIGHTS;
    cmsg2->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cmsg2), &pipefd[1], sizeof(int));
    printf("sendmsg2=%zd\n", sendmsg(sv[0], &msg2, 0));
    char tiny[1];
    struct iovec tiov = {tiny, sizeof tiny};
    struct msghdr tmsg;
    memset(&tmsg, 0, sizeof tmsg);
    tmsg.msg_iov = &tiov;
    tmsg.msg_iovlen = 1;
    tmsg.msg_control = rcontrol;
    tmsg.msg_controllen = sizeof(struct cmsghdr);
    got = recvmsg(sv[1], &tmsg, 0);
    printf("tiny_recv=%zd\n", got);

    close(sv[0]);
    close(sv[1]);
    close(pipefd[1]);
    return 0;
}
"##;

const SCM_CREDENTIALS_GUEST: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    int sv[2];
    printf("socketpair=%d\n", socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    int one = 1;
    printf("passcred=%d\n", setsockopt(sv[1], SOL_SOCKET, SO_PASSCRED, &one, sizeof one));
    int enabled = 0;
    socklen_t enabled_len = sizeof enabled;
    printf("get_passcred=%d value=%d\n",
           getsockopt(sv[1], SOL_SOCKET, SO_PASSCRED, &enabled, &enabled_len), enabled);

    struct ucred cred = {.pid = getpid(), .uid = getuid(), .gid = getgid()};
    char control[CMSG_SPACE(sizeof(struct ucred))];
    memset(control, 0, sizeof control);
    struct iovec iov = {(void *)"cred", 4};
    struct msghdr msg;
    memset(&msg, 0, sizeof msg);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof control;
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_CREDENTIALS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(struct ucred));
    memcpy(CMSG_DATA(cmsg), &cred, sizeof cred);
    printf("sendmsg=%zd\n", sendmsg(sv[0], &msg, 0));

    char rcontrol[CMSG_SPACE(sizeof(struct ucred))];
    char data[16];
    memset(data, 0, sizeof data);
    memset(rcontrol, 0, sizeof rcontrol);
    struct iovec riov = {data, sizeof data};
    struct msghdr rmsg;
    memset(&rmsg, 0, sizeof rmsg);
    rmsg.msg_iov = &riov;
    rmsg.msg_iovlen = 1;
    rmsg.msg_control = rcontrol;
    rmsg.msg_controllen = sizeof rcontrol;
    ssize_t n = recvmsg(sv[1], &rmsg, 0);
    printf("recvmsg=%zd data=%s\n", n, data);
    struct ucred got = {0, 0, 0};
    int is_cred = 0;
    for (struct cmsghdr *c = CMSG_FIRSTHDR(&rmsg); c; c = CMSG_NXTHDR(&rmsg, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_CREDENTIALS &&
            c->cmsg_len == CMSG_LEN(sizeof(struct ucred))) {
            is_cred = 1;
            memcpy(&got, CMSG_DATA(c), sizeof got);
        }
    }
    printf("credentials=%d uid_ok=%d gid_ok=%d pid_ok=%d\n", is_cred, got.uid == getuid(),
           got.gid == getgid(), got.pid == getpid());

    struct ucred peer = {0, 0, 0};
    socklen_t peer_len = sizeof peer;
    int peer_ok = getsockopt(sv[0], SOL_SOCKET, SO_PEERCRED, &peer, &peer_len);
    printf("peercred=%d len=%u uid_ok=%d gid_ok=%d pid_ok=%d\n", peer_ok, (unsigned)peer_len,
           peer.uid == getuid(), peer.gid == getgid(), peer.pid == getpid());

    // A credential the sender does not own is refused without sending anything.
    struct ucred bad = {.pid = getpid(), .uid = getuid() + 1, .gid = getgid()};
    memcpy(CMSG_DATA(cmsg), &bad, sizeof bad);
    printf("bad_cred=%zd\n", sendmsg(sv[0], &msg, 0));

    close(sv[0]);
    close(sv[1]);
    return 0;
}
"##;

const INET_ECHO: &str = r##"#define _GNU_SOURCE
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

static unsigned checksum(const unsigned char *data, size_t len) {
    unsigned sum = 0;
    for (size_t i = 0; i < len; i++) sum = sum * 131u + data[i];
    return sum & 0xffffffffu;
}

int main(void) {
    setbuf(stdout, NULL);

    int listener = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    printf("tcp_bind=%d\n", bind(listener, (struct sockaddr *)&addr, sizeof addr));
    socklen_t addr_len = sizeof addr;
    printf("tcp_getsockname=%d family=%d loopback=%d port_ok=%d\n",
           getsockname(listener, (struct sockaddr *)&addr, &addr_len), addr.sin_family,
           addr.sin_addr.s_addr == htonl(INADDR_LOOPBACK), ntohs(addr.sin_port) != 0);
    printf("tcp_listen=%d\n", listen(listener, 8));

    // Establish the connection before forking, so the child's accept has a queued connection
    // regardless of which process the scheduler runs first.
    int client = socket(AF_INET, SOCK_STREAM, 0);
    printf("tcp_connect=%d\n", connect(client, (struct sockaddr *)&addr, sizeof addr));
    printf("tcp_peer=%d\n", getpeername(client, (struct sockaddr *)&addr, &addr_len));

    pid_t child = fork();
    if (child == 0) {
        int conn = accept(listener, NULL, NULL);
        if (conn < 0) _exit(1);
        unsigned char buffer[4096];
        for (;;) {
            ssize_t n = read(conn, buffer, sizeof buffer);
            if (n <= 0) break;
            if (write(conn, buffer, (size_t)n) != n) _exit(2);
        }
        close(conn);
        _exit(0);
    }
    printf("forked=%d\n", child > 0);

    unsigned char out[8192];
    for (size_t i = 0; i < sizeof out; i++) out[i] = (unsigned char)(i * 7u + 3u);
    size_t sent = 0;
    while (sent < sizeof out) {
        ssize_t n = write(client, out + sent, sizeof out - sent);
        if (n <= 0) break;
        sent += (size_t)n;
    }
    unsigned char in[8192];
    size_t got = 0;
    while (got < sent) {
        ssize_t n = read(client, in + got, sent - got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    printf("echo_sent=%zu echo_got=%zu match=%d\n", sent, got,
           got == sent && memcmp(in, out, sent) == 0);
    int shutdown_ok = shutdown(client, SHUT_WR) == 0;
    printf("tcp_shutdown=%d eof=%zd\n", shutdown_ok, read(client, in, sizeof in));
    close(client);
    int status = 0;
    printf("wait=%d exited=%d code=%d\n", waitpid(child, &status, 0) == child,
           WIFEXITED(status), WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    close(listener);

    int a = socket(AF_INET, SOCK_DGRAM, 0);
    int b = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in aa, ba;
    memset(&aa, 0, sizeof aa);
    memset(&ba, 0, sizeof ba);
    aa.sin_family = AF_INET;
    aa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ba.sin_family = AF_INET;
    ba.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t l = sizeof aa;
    bind(a, (struct sockaddr *)&aa, sizeof aa);
    getsockname(a, (struct sockaddr *)&aa, &l);
    l = sizeof ba;
    bind(b, (struct sockaddr *)&ba, sizeof ba);
    getsockname(b, (struct sockaddr *)&ba, &l);
    printf("udp_send=%zd\n", sendto(a, "udp", 3, 0, (struct sockaddr *)&ba, sizeof ba));
    char ubuf[8] = {0};
    struct sockaddr_in from;
    socklen_t from_len = sizeof from;
    ssize_t un = recvfrom(b, ubuf, sizeof ubuf, 0, (struct sockaddr *)&from, &from_len);
    printf("udp_recv=%zd data=%s family=%d\n", un, ubuf, from.sin_family);
    close(a);
    close(b);
    return 0;
}
"##;

const NONBLOCK_EPOLLET: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>

#define WANT (EPOLLIN | EPOLLOUT | EPOLLERR | EPOLLHUP | EPOLLRDHUP)

int main(void) {
    setbuf(stdout, NULL);

    int sv[2];
    printf("socketpair=%d\n",
           socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sv) == 0);
    int ep = epoll_create1(0);
    printf("epoll=%d\n", ep >= 0);

    struct epoll_event event;
    memset(&event, 0, sizeof event);
    event.events = EPOLLIN | EPOLLET;
    event.data.u64 = 0x1122334455667788ull;
    printf("add=%d\n", epoll_ctl(ep, EPOLL_CTL_ADD, sv[0], &event));

    printf("write=%zd\n", write(sv[1], "aaaa", 4));
    struct epoll_event out;
    memset(&out, 0, sizeof out);
    int n = epoll_wait(ep, &out, 1, 1000);
    printf("first=%d events=%x data_ok=%d\n", n, n > 0 ? out.events & WANT : 0,
           n > 0 && out.data.u64 == 0x1122334455667788ull);

    char buf[8];
    printf("read=%zd\n", read(sv[0], buf, sizeof buf));
    memset(&out, 0, sizeof out);
    n = epoll_wait(ep, &out, 1, 50);
    printf("quiet=%d\n", n);

    printf("write2=%zd\n", write(sv[1], "bbbb", 4));
    memset(&out, 0, sizeof out);
    n = epoll_wait(ep, &out, 1, 1000);
    printf("second=%d events=%x\n", n, n > 0 ? out.events & WANT : 0);

    errno = 0;
    ssize_t empty = read(sv[0], buf, sizeof buf);
    printf("drain=%zd eof_errno=%d\n", empty, errno);

    memset(&event, 0, sizeof event);
    event.events = EPOLLOUT | EPOLLET;
    event.data.u32 = 7;
    printf("add_out=%d\n", epoll_ctl(ep, EPOLL_CTL_ADD, sv[1], &event));
    memset(&out, 0, sizeof out);
    n = epoll_wait(ep, &out, 1, 1000);
    printf("writable=%d events=%x\n", n, n > 0 ? out.events & WANT : 0);

    close(sv[0]);
    close(sv[1]);
    close(ep);
    return 0;
}
"##;

const SOCKOPTS_AND_STAT: &str = r##"#define _GNU_SOURCE
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    int s = socket(AF_INET, SOCK_STREAM, 0);
    printf("socket=%d\n", s >= 0);
    int one = 1;
    printf("reuseaddr_set=%d\n", setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one));
    int value = 0;
    socklen_t len = sizeof value;
    printf("reuseaddr_get=%d value=%d\n",
           getsockopt(s, SOL_SOCKET, SO_REUSEADDR, &value, &len), value);

    int rcv = 0;
    len = sizeof rcv;
    int ok = getsockopt(s, SOL_SOCKET, SO_RCVBUF, &rcv, &len);
    printf("rcvbuf_get=%d nonzero=%d\n", ok, rcv > 0);
    int wanted = 65536;
    printf("rcvbuf_set=%d\n", setsockopt(s, SOL_SOCKET, SO_RCVBUF, &wanted, sizeof wanted));
    len = sizeof rcv;
    getsockopt(s, SOL_SOCKET, SO_RCVBUF, &rcv, &len);
    printf("rcvbuf_after=%d\n", rcv >= 65536);
    int snd = 0;
    len = sizeof snd;
    getsockopt(s, SOL_SOCKET, SO_SNDBUF, &snd, &len);
    printf("sndbuf_nonzero=%d\n", snd > 0);
    printf("sndbuf_set=%d\n", setsockopt(s, SOL_SOCKET, SO_SNDBUF, &wanted, sizeof wanted));

    printf("nodelay_set=%d\n",
           setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one));
    len = sizeof value;
    value = 0;
    printf("nodelay_get=%d value=%d\n",
           getsockopt(s, IPPROTO_TCP, TCP_NODELAY, &value, &len), value);

    len = sizeof value;
    value = -1;
    printf("so_error_get=%d value=%d\n",
           getsockopt(s, SOL_SOCKET, SO_ERROR, &value, &len), value);
    len = sizeof value;
    value = 0;
    printf("so_type=%d value=%d\n",
           getsockopt(s, SOL_SOCKET, SO_TYPE, &value, &len), value);
    len = sizeof value;
    value = 0;
    printf("so_domain=%d value=%d\n",
           getsockopt(s, SOL_SOCKET, SO_DOMAIN, &value, &len), value);
    len = sizeof value;
    value = 0;
    printf("acceptconn=%d value=%d\n",
           getsockopt(s, SOL_SOCKET, SO_ACCEPTCONN, &value, &len), value);

    struct stat st;
    printf("fstat=%d socket=%d\n", fstat(s, &st), S_ISSOCK(st.st_mode));

    printf("bad_level=%d\n", setsockopt(s, 0x1234, 1, &one, sizeof one));
    printf("bad_opt=%d\n", getsockopt(s, SOL_SOCKET, 0x1234, &value, &len));
    close(s);
    return 0;
}
"##;

const PROC_NET: &str = r##"#define _GNU_SOURCE
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static int contains_inode(const char *path, unsigned long long inode) {
    FILE *file = fopen(path, "r");
    if (!file) return -1;
    char needle[32];
    snprintf(needle, sizeof needle, "%llu", inode);
    char line[512];
    int found = 0;
    long long total = 0;
    while (fgets(line, sizeof line, file)) {
        total += (long long)strlen(line);
        if (total > 4 * 1024 * 1024) break;
        if (strstr(line, needle)) found = 1;
    }
    fclose(file);
    return found;
}

int main(void) {
    setbuf(stdout, NULL);

    int tcp = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(tcp, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(tcp, (struct sockaddr *)&addr, sizeof addr);
    listen(tcp, 4);
    int udp = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in uaddr;
    memset(&uaddr, 0, sizeof uaddr);
    uaddr.sin_family = AF_INET;
    uaddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(udp, (struct sockaddr *)&uaddr, sizeof uaddr);
    struct sockaddr_un unix_addr;
    memset(&unix_addr, 0, sizeof unix_addr);
    unix_addr.sun_family = AF_UNIX;
    int prefix = snprintf(unix_addr.sun_path + 1, sizeof unix_addr.sun_path - 1,
                          "rox-proc-%d", getpid());
    socklen_t unix_len =
        (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + prefix);
    int unix_sock = socket(AF_UNIX, SOCK_STREAM, 0);
    bind(unix_sock, (struct sockaddr *)&unix_addr, unix_len);

    struct stat st;
    unsigned long long tcp_inode = 0, udp_inode = 0, unix_inode = 0;
    if (fstat(tcp, &st) == 0) tcp_inode = (unsigned long long)st.st_ino;
    if (fstat(udp, &st) == 0) udp_inode = (unsigned long long)st.st_ino;
    if (fstat(unix_sock, &st) == 0) unix_inode = (unsigned long long)st.st_ino;

    printf("tcp_socket=%d udp_socket=%d unix_socket=%d\n", tcp_inode != 0, udp_inode != 0,
           unix_inode != 0);
    int tcp_found = contains_inode("/proc/net/tcp", tcp_inode);
    int udp_found = contains_inode("/proc/net/udp", udp_inode);
    int unix_found = contains_inode("/proc/net/unix", unix_inode);
    printf("tcp_listed=%d udp_listed=%d unix_listed=%d\n", tcp_found, udp_found, unix_found);
    printf("tables_readable=%d\n",
           tcp_found >= 0 && udp_found >= 0 && unix_found >= 0);

    close(tcp);
    close(udp);
    close(unix_sock);
    return 0;
}
"##;

const VIRTUAL_SCM_RIGHTS: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

static int send_fd(int sock, int fd) {
    char control[CMSG_SPACE(sizeof(int))];
    memset(control, 0, sizeof control);
    struct iovec iov = {(void *)"x", 1};
    struct msghdr msg;
    memset(&msg, 0, sizeof msg);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof control;
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cmsg), &fd, sizeof fd);
    return sendmsg(sock, &msg, 0) == 1 ? 0 : -1;
}

static int recv_fd(int sock, int flags) {
    char control[CMSG_SPACE(sizeof(int))];
    memset(control, 0, sizeof control);
    char data[8];
    struct iovec iov = {data, sizeof data};
    struct msghdr msg;
    memset(&msg, 0, sizeof msg);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof control;
    if (recvmsg(sock, &msg, flags) < 0) return -1;
    for (struct cmsghdr *c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS &&
            c->cmsg_len == CMSG_LEN(sizeof(int))) {
            int fd = -1;
            memcpy(&fd, CMSG_DATA(c), sizeof fd);
            return fd;
        }
    }
    return -1;
}

int main(void) {
    setbuf(stdout, NULL);
    signal(SIGPIPE, SIG_IGN);
    int sv[2];
    printf("socketpair=%d\n", socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);

    int pipefd[2];
    pipe(pipefd);
    int ep = epoll_create1(0);
    struct epoll_event event;
    memset(&event, 0, sizeof event);
    event.events = EPOLLIN;
    event.data.u64 = 0x1234;
    printf("epoll_add=%d send=%d\n", epoll_ctl(ep, EPOLL_CTL_ADD, pipefd[0], &event),
           send_fd(sv[0], ep));
    int rep = recv_fd(sv[1], 0);
    printf("epoll_recv=%d still_open=%d\n", rep >= 0, fcntl(ep, F_GETFD) >= 0);
    write(pipefd[1], "x", 1);
    struct epoll_event out;
    memset(&out, 0, sizeof out);
    int n = epoll_wait(rep < 0 ? -1 : rep, &out, 1, 1000);
    printf("epoll_wait=%d data_ok=%d\n", n, n > 0 && out.data.u64 == 0x1234);
    if (rep >= 0) close(rep);
    close(ep);

    // A virtual descriptor survives MSG_PEEK (the queued message is not consumed) and the
    // sender closing its own descriptor before the peer receives it.
    int peek_pipe[2];
    pipe(peek_pipe);
    int peek_ep = epoll_create1(0);
    memset(&event, 0, sizeof event);
    event.events = EPOLLIN;
    event.data.u64 = 0x55;
    epoll_ctl(peek_ep, EPOLL_CTL_ADD, peek_pipe[0], &event);
    printf("virtual_send=%d\n", send_fd(sv[0], peek_ep));
    close(peek_ep);
    int peeked = recv_fd(sv[1], MSG_PEEK);
    printf("virtual_peek=%d\n", peeked >= 0);
    if (peeked >= 0) close(peeked);
    int after_peek = recv_fd(sv[1], 0);
    write(peek_pipe[1], "y", 1);
    memset(&out, 0, sizeof out);
    n = epoll_wait(after_peek < 0 ? -1 : after_peek, &out, 1, 1000);
    printf("virtual_after_peek=%d value_ok=%d\n", after_peek >= 0,
           n > 0 && out.data.u64 == 0x55);
    if (after_peek >= 0) close(after_peek);
    close(peek_pipe[0]);
    close(peek_pipe[1]);

    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGUSR1);
    sigprocmask(SIG_BLOCK, &mask, NULL);
    int sfd = signalfd(-1, &mask, 0);
    printf("signalfd_send=%d\n", sfd >= 0 ? send_fd(sv[0], sfd) : -1);
    int rsfd = recv_fd(sv[1], 0);
    printf("signalfd_recv=%d\n", rsfd >= 0);
    raise(SIGUSR1);
    struct signalfd_siginfo si;
    memset(&si, 0, sizeof si);
    ssize_t sn = rsfd >= 0 ? read(rsfd, &si, sizeof si) : -1;
    printf("signalfd_read=%d signo=%u\n", sn == (ssize_t)sizeof si, sn == (ssize_t)sizeof si ? si.ssi_signo : 0);
    if (rsfd >= 0) close(rsfd);
    close(sfd);
    close(pipefd[0]);
    close(pipefd[1]);

#ifdef SYS_pidfd_open
    int pfd = (int)syscall(SYS_pidfd_open, getpid(), 0);
    if (pfd >= 0) {
        printf("pidfd_send=%d\n", send_fd(sv[0], pfd));
        int rpfd = recv_fd(sv[1], 0);
        printf("pidfd_recv=%d\n", rpfd >= 0);
        errno = 0;
        long sig = rpfd >= 0 ? syscall(SYS_pidfd_send_signal, rpfd, 0, NULL, 0) : -1;
        printf("pidfd_signal=%d errno=%d\n", sig == 0, errno);
        if (rpfd >= 0) close(rpfd);
        close(pfd);
    }
#endif

    int proc = open("/proc/self/status", O_RDONLY);
    printf("proc_send=%d\n", proc >= 0 ? send_fd(sv[0], proc) : -1);
    int rproc = recv_fd(sv[1], 0);
    char payload[16];
    memset(payload, 0, sizeof payload);
    ssize_t pn = rproc >= 0 ? read(rproc, payload, sizeof payload) : -1;
    printf("proc_recv=%d read_ok=%d\n", rproc >= 0, pn > 0);
    if (rproc >= 0) close(rproc);
    close(proc);

    int cloexec_pipe[2];
    pipe(cloexec_pipe);
    printf("cloexec_send=%d\n", send_fd(sv[0], cloexec_pipe[0]));
    int rc = recv_fd(sv[1], MSG_CMSG_CLOEXEC);
    printf("cloexec_recv=%d cloexec=%d\n", rc >= 0,
           rc >= 0 && (fcntl(rc, F_GETFD) & FD_CLOEXEC) != 0);
    if (rc >= 0) close(rc);
    close(cloexec_pipe[0]);
    close(cloexec_pipe[1]);

    close(sv[0]);
    close(sv[1]);
    return 0;
}
"##;

const SOCKET_TIMEOUTS: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

static void set_timeout(int fd, int option, int milliseconds) {
    struct timeval tv;
    tv.tv_sec = milliseconds / 1000;
    tv.tv_usec = (milliseconds % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, option, &tv, sizeof tv);
}

int main(void) {
    setbuf(stdout, NULL);
    signal(SIGPIPE, SIG_IGN);
    int sv[2];
    printf("socketpair=%d\n", socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    set_timeout(sv[0], SO_RCVTIMEO, 100);
    char buf[64];
    errno = 0;
    ssize_t n = read(sv[0], buf, sizeof buf);
    printf("read_timeout=%d errno=%d\n", n == -1, errno);
    errno = 0;
    n = recv(sv[0], buf, sizeof buf, 0);
    printf("recv_timeout=%d errno=%d\n", n == -1, errno);

    // A second guest process makes the socket calls cooperative, so the timeout has to come
    // from the emulated deadline rather than from the (now non-blocking) host descriptor.
    int gate[2];
    pipe(gate);
    pid_t child = fork();
    if (child == 0) {
        close(gate[1]);
        char byte;
        read(gate[0], &byte, 1);
        _exit(0);
    }
    close(gate[0]);
    errno = 0;
    n = read(sv[0], buf, sizeof buf);
    printf("coop_read_timeout=%d errno=%d\n", n == -1, errno);

    int small = 4096;
    setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &small, sizeof small);
    set_timeout(sv[0], SO_SNDTIMEO, 100);
    char block[4096];
    memset(block, 'x', sizeof block);
    int sent = 0;
    errno = 0;
    while (send(sv[0], block, sizeof block, MSG_NOSIGNAL) >= 0) sent++;
    printf("send_timeout=%d errno=%d\n", sent > 0, errno);

    close(gate[1]);
    int status = 0;
    waitpid(child, &status, 0);
    close(sv[0]);
    close(sv[1]);
    return 0;
}
"##;

const SOCKET_FLAGS_AND_EDGES: &str = r##"#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

static socklen_t abstract_name(struct sockaddr_un *addr, const char *tag) {
    memset(addr, 0, sizeof *addr);
    addr->sun_family = AF_UNIX;
    int prefix = snprintf(addr->sun_path + 1, sizeof addr->sun_path - 1, "rox-edge-%s-%d", tag,
                          getpid());
    return (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + prefix);
}

int main(void) {
    setbuf(stdout, NULL);
    char buf[64];

    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    write(sv[1], "hello", 5);
    memset(buf, 0, sizeof buf);
    ssize_t n = recv(sv[0], buf, 8, MSG_PEEK);
    printf("peek=%zd data=%s\n", n, buf);
    memset(buf, 0, sizeof buf);
    n = recv(sv[0], buf, 8, 0);
    printf("unpeek=%zd data=%s\n", n, buf);
    errno = 0;
    n = recv(sv[0], buf, 8, MSG_DONTWAIT);
    printf("dontwait=%d errno=%d\n", n == -1, errno);
    write(sv[1], "abc", 3);
    shutdown(sv[1], SHUT_WR);
    memset(buf, 0, sizeof buf);
    n = recv(sv[0], buf, 8, MSG_WAITALL);
    printf("waitall=%zd data=%s\n", n, buf);

    int dv[2];
    socketpair(AF_UNIX, SOCK_DGRAM, 0, dv);
    send(dv[0], "0123456789", 10, 0);
    memset(buf, 0, sizeof buf);
    n = recv(dv[1], buf, 4, MSG_TRUNC);
    printf("trunc_recv=%zd data=%s\n", n, buf);
    send(dv[0], "0123456789", 10, 0);
    memset(buf, 0, sizeof buf);
    n = recv(dv[1], buf, 4, 0);
    printf("normal_recv=%zd data=%s\n", n, buf);

    send(dv[0], "abcdefghij", 10, 0);
    char data[4] = {0};
    char control[64];
    memset(control, 0, sizeof control);
    struct iovec iov = {data, sizeof data};
    struct msghdr msg;
    memset(&msg, 0, sizeof msg);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof control;
    n = recvmsg(dv[1], &msg, MSG_TRUNC);
    printf("trunc_msg=%zd flag=%d data=%.4s\n", n, (msg.msg_flags & MSG_TRUNC) != 0, data);
    close(dv[0]);
    close(dv[1]);
    close(sv[0]);
    close(sv[1]);

    int unconnected = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un name;
    socklen_t name_len = sizeof name;
    memset(&name, 0, sizeof name);
    errno = 0;
    int peer = getpeername(unconnected, (struct sockaddr *)&name, &name_len);
    printf("unconnected_peer=%d errno=%d\n", peer, errno);
    name_len = sizeof name;
    memset(&name, 0, sizeof name);
    int self = getsockname(unconnected, (struct sockaddr *)&name, &name_len);
    printf("unbound_name=%d family=%d len=%u\n", self, name.sun_family, (unsigned)name_len);
    close(unconnected);

    struct sockaddr_un first_addr, second_addr;
    socklen_t first_len = abstract_name(&first_addr, "use");
    socklen_t second_len = abstract_name(&second_addr, "use");
    int first = socket(AF_UNIX, SOCK_STREAM, 0);
    int second = socket(AF_UNIX, SOCK_STREAM, 0);
    int bound = bind(first, (struct sockaddr *)&first_addr, first_len);
    errno = 0;
    int again = bind(second, (struct sockaddr *)&second_addr, second_len);
    printf("addr_in_use=%d errno=%d\n", again, errno);
    (void)bound;
    close(first);
    close(second);

    int inet = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in remote;
    memset(&remote, 0, sizeof remote);
    remote.sin_family = AF_INET;
    remote.sin_port = htons(23456);
    inet_pton(AF_INET, "192.0.2.1", &remote.sin_addr);
    errno = 0;
    int bind_remote = bind(inet, (struct sockaddr *)&remote, sizeof remote);
    printf("addr_not_avail=%d errno=%d\n", bind_remote, errno);
    close(inet);

    int listener = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in local;
    memset(&local, 0, sizeof local);
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(listener, (struct sockaddr *)&local, sizeof local);
    socklen_t local_len = sizeof local;
    getsockname(listener, (struct sockaddr *)&local, &local_len);
    int clash = socket(AF_INET, SOCK_STREAM, 0);
    errno = 0;
    int in_use = bind(clash, (struct sockaddr *)&local, sizeof local);
    printf("inet_in_use=%d errno=%d\n", in_use, errno);
    close(clash);
    close(listener);
    return 0;
}
"##;

const WAITALL_COOPERATIVE: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

static void child_write(int fd) {
    write(fd, "ab", 2);
    usleep(20000);
    write(fd, "cdef", 4);
    _exit(0);
}

int main(void) {
    setbuf(stdout, NULL);
    signal(SIGPIPE, SIG_IGN);

    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    pid_t child = fork();
    if (child == 0) {
        close(sv[0]);
        child_write(sv[1]);
    }
    close(sv[1]);
    char buf[8] = {0};
    ssize_t n = recv(sv[0], buf, 8, MSG_WAITALL);
    printf("recv_waitall=%zd data=%s\n", n, buf);
    int status = 0;
    waitpid(child, &status, 0);
    close(sv[0]);

    int mv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, mv);
    child = fork();
    if (child == 0) {
        close(mv[0]);
        child_write(mv[1]);
    }
    close(mv[1]);
    char first[3] = {0};
    char second[5] = {0};
    struct iovec iov[2] = {{first, 2}, {second, 4}};
    struct msghdr msg;
    memset(&msg, 0, sizeof msg);
    msg.msg_iov = iov;
    msg.msg_iovlen = 2;
    n = recvmsg(mv[0], &msg, MSG_WAITALL);
    printf("recvmsg_waitall=%zd first=%s second=%s\n", n, first, second);
    waitpid(child, &status, 0);
    close(mv[0]);

    int tv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, tv);
    child = fork();
    if (child == 0) {
        close(tv[0]);
        write(tv[1], "wxyz", 4);
        usleep(200000);
        _exit(0);
    }
    close(tv[1]);
    struct timeval timeout = {0, 50000};
    setsockopt(tv[0], SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
    char partial[9] = {0};
    errno = 0;
    n = recv(tv[0], partial, 8, MSG_WAITALL);
    printf("waitall_timeout=%zd errno=%d data=%s\n", n, errno, partial);
    waitpid(child, &status, 0);
    close(tv[0]);

    // Ancillary data ends a MSG_WAITALL stream read at the segment that carried it, exactly as
    // the kernel does; the descriptor must still be installed by the resumed receive.
    int cv[2], cp[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, cv);
    pipe(cp);
    write(cp[1], "Z", 1);
    child = fork();
    if (child == 0) {
        close(cv[0]);
        char control[CMSG_SPACE(sizeof(int))];
        memset(control, 0, sizeof control);
        struct iovec iov = {(void *)"ab", 2};
        struct msghdr msg;
        memset(&msg, 0, sizeof msg);
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control;
        msg.msg_controllen = sizeof control;
        struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cmsg), &cp[0], sizeof(int));
        sendmsg(cv[1], &msg, 0);
        usleep(20000);
        write(cv[1], "cdef", 4);
        _exit(0);
    }
    close(cv[1]);
    close(cp[0]);
    close(cp[1]);
    char first2[3] = {0};
    char rest[5] = {0};
    struct iovec right_iov[2] = {{first2, 2}, {rest, 4}};
    char right_control[CMSG_SPACE(sizeof(int))];
    memset(right_control, 0, sizeof right_control);
    struct msghdr right_msg;
    memset(&right_msg, 0, sizeof right_msg);
    right_msg.msg_iov = right_iov;
    right_msg.msg_iovlen = 2;
    right_msg.msg_control = right_control;
    right_msg.msg_controllen = sizeof right_control;
    n = recvmsg(cv[0], &right_msg, MSG_WAITALL);
    int received = -1;
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&right_msg); cmsg;
         cmsg = CMSG_NXTHDR(&right_msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
            cmsg->cmsg_len == CMSG_LEN(sizeof(int)))
            memcpy(&received, CMSG_DATA(cmsg), sizeof received);
    }
    char marker = 0;
    ssize_t marker_read = received >= 0 ? read(received, &marker, 1) : -1;
    printf("recvmsg_rights=%zd first=%s fd_ok=%d read_ok=%d\n", n, first2, received >= 0,
           marker_read == 1 && marker == 'Z');
    if (received >= 0) close(received);
    waitpid(child, &status, 0);
    close(cv[0]);
    return 0;
}
"##;

#[test]
fn socketpair_and_shutdown_match_qemu() {
    compare("socketpair_shutdown", SOCKETPAIR_SHUTDOWN, 50_000_000);
}

#[test]
fn af_unix_abstract_and_path_names_match_qemu() {
    compare("abstract_names", ABSTRACT_NAMES, 50_000_000);
}

#[test]
fn scm_rights_fd_passing_matches_qemu() {
    compare("scm_rights", SCM_RIGHTS_GUEST, 50_000_000);
}

#[test]
fn scm_credentials_match_qemu() {
    compare("scm_credentials", SCM_CREDENTIALS_GUEST, 50_000_000);
}

#[test]
fn af_inet_loopback_stream_and_dgram_echo_match_qemu() {
    compare("inet_echo", INET_ECHO, 120_000_000);
}

#[test]
fn nonblocking_socket_epollet_matches_qemu() {
    compare("nonblock_epollet", NONBLOCK_EPOLLET, 50_000_000);
}

#[test]
fn socket_options_and_stat_match_qemu() {
    compare("sockopts_stat", SOCKOPTS_AND_STAT, 50_000_000);
}

#[test]
fn proc_net_tables_list_the_guest_sockets() {
    compare("proc_net", PROC_NET, 80_000_000);
}

#[test]
fn scm_rights_passes_virtual_descriptors_match_qemu() {
    compare("virtual_scm_rights", VIRTUAL_SCM_RIGHTS, 80_000_000);
}

#[test]
fn socket_timeouts_match_qemu() {
    compare("socket_timeouts", SOCKET_TIMEOUTS, 80_000_000);
}

#[test]
fn recvmsg_flags_and_address_edges_match_qemu() {
    compare("socket_flags_edges", SOCKET_FLAGS_AND_EDGES, 80_000_000);
}

#[test]
fn cooperative_waitall_matches_qemu() {
    compare("waitall_cooperative", WAITALL_COOPERATIVE, 100_000_000);
}
