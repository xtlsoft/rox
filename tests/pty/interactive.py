#!/usr/bin/env python3
"""Drive interactive shells under rox through a real pty (WS-F job-control harness).

    tests/pty/interactive.py --rox target/release/rox [--engines interp,t1,t2]
                             [--alpine DIR] [--ubuntu DIR] [--case NAME[,NAME]] [-v]

Each case starts `rox --engine E --rootfs ROOT <shell>` as the session leader of a fresh pty
(so the pty is its controlling terminal, exactly like a terminal emulator does) and then
types at it like a user: commands, Ctrl-Z, Ctrl-C, a window resize. The checks:

  prompt      the prompt appears and a command's output comes back
  ctrlz       `sleep 10` + Ctrl-Z prints "Stopped", `jobs` lists it, `fg` resumes it and
              Ctrl-C then interrupts it (the shell survives and prints a new prompt)
  bg          `sleep 1` + Ctrl-Z, `bg`, `wait` returns
  ctrlc       `sleep 10` + Ctrl-C returns to the prompt quickly
  winsz       TIOCSWINSZ on the master changes `stty size`; the foreground job gets SIGWINCH
  vi / less   busybox vi and less open full screen and quit (Alpine only)
  shell       `rox shell <ubuntu>` gives an interactive login bash (Ubuntu only)

The Alpine root holds busybox sh; the Ubuntu root (tools/rootfs/fetch-ubuntu.sh DEST) holds
bash. A missing root skips its cases. Exit status is the number of failed cases.
"""

import argparse
import fcntl
import os
import pty
import re
import select
import signal
import struct
import sys
import termios
import time

DEFAULT_ALPINE = "/home/ubuntu/repos/rox/target/apps/root-aarch64"
DEFAULT_UBUNTU = os.path.expanduser("~/.cache/rox-rootfs/ubuntu")
PROMPT = "ROXPS1> "
VERBOSE = False
# CSI/OSC escape sequences (bash's bracketed-paste toggles, ash's cursor query, titles).
ANSI = re.compile(rb"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
ANSI_GAP = r"(?:\x1b\[[0-9;?]*[A-Za-z])*"


class Fail(Exception):
    pass


class Session:
    """One rox process on a pty, with expect-style helpers."""

    def __init__(self, argv, env, rows=24, cols=80):
        self.buf = b""
        self.log = b""
        pid, fd = pty.fork()
        if pid == 0:
            try:
                os.execvpe(argv[0], argv, env)
            finally:
                os._exit(127)
        self.pid, self.fd = pid, fd
        self.resize(rows, cols)

    def resize(self, rows, cols):
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def send(self, data):
        if isinstance(data, str):
            data = data.encode()
        if VERBOSE:
            sys.stderr.write(f"  >> {data!r}\n")
        os.write(self.fd, data)

    def line(self, text):
        self.send(text + "\r")

    def _read(self, timeout):
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return False
        try:
            data = os.read(self.fd, 65536)
        except OSError:
            data = b""
        if not data:
            raise Fail("pty closed (rox exited)\n" + self.tail())
        if VERBOSE:
            sys.stderr.write(f"  << {data!r}\n")
        self.buf += data
        self.log += data
        return True

    def expect(self, pattern, timeout=20.0):
        """Wait for a regex (str) in the output; consume through the match."""
        rx = re.compile(pattern.encode() if isinstance(pattern, str) else pattern)
        deadline = time.monotonic() + timeout
        while True:
            m = rx.search(self.buf)
            if m:
                self.buf = self.buf[m.end():]
                return m
            left = deadline - time.monotonic()
            if left <= 0:
                raise Fail(f"timeout waiting for {pattern!r}\n" + self.tail())
            self._read(min(left, 0.5))

    def quiet(self, duration):
        """Collect output for `duration` seconds without expecting anything."""
        deadline = time.monotonic() + duration
        while (left := deadline - time.monotonic()) > 0:
            try:
                self._read(left)
            except Fail:
                return

    def prompt(self, timeout=20.0):
        self.expect(re.escape(PROMPT), timeout)

    def run(self, cmd, timeout=20.0):
        """Type a command, return its output (between the echo and the next prompt)."""
        self.line(cmd)
        # A SIGWINCH that lands after the shell armed its handler but before it blocked in
        # the read (a window natively too, only wider under emulation) makes busybox redraw
        # the line after the first key: "s" + prompt + "s" ESC[J "tty size". Let the echo
        # carry escape sequences between its characters, as a terminal would render it.
        echo = ANSI_GAP.join(re.escape(c) for c in cmd)
        self.expect(echo + r"\r?\n", timeout)
        m = self.expect(r"(?s)(.*?)" + re.escape(PROMPT), timeout)
        text = ANSI.sub(b"", m.group(1)).decode(errors="replace")
        return text.replace("\r\n", "\n").replace("\r", "")

    def tail(self):
        text = self.log[-1500:].decode(errors="replace")
        return "---- last output ----\n" + text + "\n---------------------"

    def close(self):
        for sig, wait in ((signal.SIGHUP, 1.0), (signal.SIGKILL, 2.0)):
            try:
                os.kill(self.pid, sig)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                pid, _ = os.waitpid(self.pid, os.WNOHANG)
                if pid:
                    os.close(self.fd)
                    return
                time.sleep(0.05)
        os.close(self.fd)


def shell_argv(args, engine, root, shell):
    base = [args.rox, "--engine", engine] + args.extra + ["--rootfs", root]
    if shell == "bash":
        return base + ["/bin/bash", "--norc", "--noprofile", "-i"]
    return base + ["/bin/sh", "-i"]


def env_for():
    env = {"TERM": "xterm", "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
           "HOME": "/root", "PS1": PROMPT, "LANG": "C"}
    tmp = os.environ.get("TMPDIR")
    if tmp:
        env["TMPDIR"] = tmp
    return env


def start(args, engine, root, shell):
    s = Session(shell_argv(args, engine, root, shell), env_for())
    # bash ignores PS1 from the environment only with a rc; set it explicitly anyway.
    s.prompt(60)
    return s


# ---- cases -------------------------------------------------------------------------------

def case_prompt(s):
    out = s.run("echo hello-$((6*7))")
    if "hello-42" not in out:
        raise Fail(f"echo output wrong: {out!r}")


def case_ctrlz(s):
    s.line("sleep 10")
    s.expect(r"sleep 10\r?\n")
    s.quiet(1.0)
    t0 = time.monotonic()
    s.send(b"\x1a")
    s.expect(r"(?i)stopped", 5)
    s.prompt(5)
    out = s.run("jobs")
    if not re.search(r"(?i)stopped.*sleep 10", out):
        raise Fail(f"jobs does not list the stopped sleep: {out!r}")
    s.line("fg")
    s.expect(r"sleep 10", 5)
    s.quiet(1.0)
    # Still running: SIGCONT resumed the sleep (Linux restarts it) rather than ending it.
    if PROMPT.encode() in s.buf:
        raise Fail("the job ended right after fg instead of resuming\n" + s.tail())
    # Ctrl-C interrupts it
    s.send(b"\x03")
    s.prompt(5)
    if time.monotonic() - t0 > 8:
        raise Fail("fg/Ctrl-C took too long: the job ran to completion instead")
    out = s.run("jobs")
    if out.strip():
        raise Fail(f"jobs not empty after Ctrl-C: {out!r}")
    out = s.run("echo alive")
    if "alive" not in out:
        raise Fail("shell did not survive")


def case_bg(s):
    s.line("sleep 2")
    s.expect(r"sleep 2\r?\n")
    s.quiet(0.5)
    s.send(b"\x1a")
    s.expect(r"(?i)stopped", 5)
    s.prompt(5)
    s.line("bg")
    s.prompt(5)
    t0 = time.monotonic()
    s.line("wait; echo waited-$?")
    s.expect(r"waited-0", 10)
    s.prompt(5)
    if time.monotonic() - t0 > 6:
        raise Fail("bg job did not run in the background")


def case_ctrlc(s):
    s.line("sleep 10")
    s.expect(r"sleep 10\r?\n")
    s.quiet(1.0)
    t0 = time.monotonic()
    s.send(b"\x03")
    s.prompt(5)
    if time.monotonic() - t0 > 4:
        raise Fail("Ctrl-C did not interrupt sleep")
    out = s.run("echo alive")
    if "alive" not in out:
        raise Fail("shell did not survive Ctrl-C")


def case_winsz(s):
    out = s.run("stty size")
    if out.strip() != "24 80":
        raise Fail(f"initial stty size: {out!r}")
    s.resize(40, 132)
    out = s.run("stty size")
    if out.strip() != "40 132":
        raise Fail(f"stty size after resize: {out!r}")
    # SIGWINCH reaches the foreground job (a child of the shell).
    s.line("trap 'echo got-winch; exit 0' WINCH; sh -c 'trap \"echo child-winch; exit 0\" WINCH;"
           " echo armed; while :; do sleep 0.1; done'; trap - WINCH")
    s.expect(r"armed", 10)
    s.quiet(0.5)
    s.resize(30, 100)
    s.expect(r"child-winch", 10)
    s.prompt(10)
    out = s.run("stty size")
    if out.strip() != "30 100":
        raise Fail(f"stty size after second resize: {out!r}")


def case_vi(s):
    s.line("vi /tmp/rox-pty-vi.txt")
    # vi switches to full screen: it clears the screen and draws "~" lines.
    s.expect(r"~", 15)
    s.quiet(0.5)
    s.send(b"ihello from vi\x1b")
    s.quiet(0.3)
    s.send(b":wq\r")
    s.prompt(10)
    out = s.run("cat /tmp/rox-pty-vi.txt; rm -f /tmp/rox-pty-vi.txt")
    if "hello from vi" not in out:
        raise Fail(f"vi did not write the file: {out!r}")


def case_less(s):
    s.line("seq 1 200 | less")
    s.expect(r"(?<![0-9])23\r", 15)
    s.quiet(0.5)
    s.send(b" ")
    s.expect(r"(?<![0-9])4[0-9]\r", 10)
    s.send(b"q")
    s.prompt(10)
    out = s.run("echo after-less")
    if "after-less" not in out:
        raise Fail("shell broken after less")


def case_shell(args, engine, ubuntu):
    """`rox shell <ubuntu>`: a login bash, interactive."""
    env = env_for()
    env.pop("PS1", None)
    s = Session([args.rox, "--engine", engine, "shell", ubuntu], env)
    try:
        s.expect(r"[#$] ", 60)
        # Split the literal so the echoed command line cannot be mistaken for the prompt.
        s.line(f"PS1='{PROMPT[:3]}''{PROMPT[3:]}'")
        s.prompt(10)
        out = s.run("echo $((6*7)) $0")
        if "42" not in out:
            raise Fail(f"rox shell: echo wrong: {out!r}")
        case_ctrlz(s)
        s.line("exit")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            pid, _ = os.waitpid(s.pid, os.WNOHANG)
            if pid:
                return
            s.quiet(0.2)
        raise Fail("rox shell did not exit after `exit`")
    finally:
        try:
            s.close()
        except (OSError, ChildProcessError):
            pass


def case_hostshell(args, engine, alpine):
    """rox started by a job-control host shell, as from a user's terminal.

    rox is then not a session leader: the host bash owns the terminal and puts rox in a
    foreground group of its own. Ctrl-Z on a guest program run directly must stop rox as the
    host shell sees it (and `fg` resume it); a guest shell started from the host shell must
    still do its own job control.
    """
    host_prompt = "HOSTPS1$ "
    env = env_for()
    env["PS1"] = host_prompt
    s = Session(["/bin/bash", "--norc", "--noprofile", "-i"], env)
    try:
        s.expect(re.escape(host_prompt), 20)
        rox = f"{args.rox} --engine {engine} {' '.join(args.extra)} --rootfs {alpine}"
        s.line(f"{rox} /bin/sleep 10")
        s.quiet(2.0)
        t0 = time.monotonic()
        s.send(b"\x1a")
        s.expect(r"(?i)stopped", 5)
        s.expect(re.escape(host_prompt), 5)
        s.line("fg")
        s.quiet(1.0)
        s.send(b"\x03")
        s.expect(re.escape(host_prompt), 5)
        if time.monotonic() - t0 > 8:
            raise Fail("host fg/Ctrl-C of a rox program took too long")
        # A guest that stops itself (as vim's Ctrl-Z does) stops rox for the host shell.
        s.line(f"{rox} /bin/sh -c 'echo self-stop; kill -TSTP $$; echo resumed-ok'")
        s.expect(r"self-stop", 20)
        s.expect(r"(?i)stopped", 10)
        s.expect(re.escape(host_prompt), 5)
        s.line("fg")
        s.expect(r"resumed-ok", 10)
        s.expect(re.escape(host_prompt), 10)
        s.line(f"env PS1='{PROMPT[:3]}''{PROMPT[3:]}' {rox} /bin/sh -i")
        s.prompt(30)
        case_ctrlz(s)
        case_ctrlc(s)
        s.line("exit")
        s.expect(re.escape(host_prompt), 10)
    finally:
        s.close()


SHELL_CASES = {
    "prompt": case_prompt,
    "ctrlz": case_ctrlz,
    "bg": case_bg,
    "ctrlc": case_ctrlc,
    "winsz": case_winsz,
}
ALPINE_ONLY = {"vi": case_vi, "less": case_less}


def main():
    global VERBOSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--rox", default="target/release/rox")
    ap.add_argument("--engines", default="interp,t1,t2")
    ap.add_argument("--alpine", default=DEFAULT_ALPINE)
    ap.add_argument("--ubuntu", default=DEFAULT_UBUNTU)
    ap.add_argument("--case", default="")
    ap.add_argument("--root", default="alpine,ubuntu")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--extra", default="", help="extra rox options, e.g. --strace-file=F")
    args = ap.parse_args()
    VERBOSE = args.verbose
    args.extra = args.extra.split()
    args.rox = os.path.abspath(args.rox)
    wanted = set(filter(None, args.case.split(",")))
    roots = []
    for name in args.root.split(","):
        path = args.alpine if name == "alpine" else args.ubuntu
        if os.path.isfile(os.path.join(path, "bin/sh")) or os.path.islink(os.path.join(path, "bin/sh")):
            roots.append((name, path, "sh" if name == "alpine" else "bash"))
        else:
            print(f"SKIP {name}: no root at {path}")
    results = []
    for engine in args.engines.split(","):
        for name, root, shell in roots:
            cases = dict(SHELL_CASES)
            if name == "alpine":
                cases.update(ALPINE_ONLY)
            for cname, fn in cases.items():
                if wanted and cname not in wanted:
                    continue
                label = f"{engine:6} {name:6} {cname}"
                t0 = time.monotonic()
                s = None
                try:
                    s = start(args, engine, root, shell)
                    fn(s)
                    results.append((label, None))
                    print(f"PASS {label} ({time.monotonic() - t0:.1f}s)", flush=True)
                except Fail as e:
                    results.append((label, str(e)))
                    print(f"FAIL {label}: {e}", flush=True)
                finally:
                    if s:
                        s.close()
            if name == "alpine" and (not wanted or "hostshell" in wanted):
                label = f"{engine:6} {name:6} hostshell"
                try:
                    case_hostshell(args, engine, root)
                    results.append((label, None))
                    print(f"PASS {label}", flush=True)
                except Fail as e:
                    results.append((label, str(e)))
                    print(f"FAIL {label}: {e}", flush=True)
            if name == "ubuntu" and (not wanted or "shell" in wanted):
                label = f"{engine:6} {name:6} shell"
                try:
                    case_shell(args, engine, root)
                    results.append((label, None))
                    print(f"PASS {label}", flush=True)
                except Fail as e:
                    results.append((label, str(e)))
                    print(f"FAIL {label}: {e}", flush=True)
    failed = [r for r in results if r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    return len(failed)


if __name__ == "__main__":
    sys.exit(main())
