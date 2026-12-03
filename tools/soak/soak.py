#!/usr/bin/env python3
"""Soak driver for the thread modes (docs/design/PARALLEL-THREADS.md §20). See soak.sh.

Every run is one JSON line in OUT/runs.jsonl:
  {"ts", "round", "phase", "case", "mode", "ok", "verdict", "rc", "secs", "detail"}
phase is quiet (one group at a time) or stress (everything at once); mode is coop or parallel.
`soak.py --summary FILE...` prints the table for existing logs.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, shutil, stat, statistics
import subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
COMPAT = os.path.join(ROOT, "tools", "compat")
STORE = os.environ.get("ROX_COMPAT_STORE", os.path.expanduser("~/.cache/rox-compat"))
MODES = {"coop": "t2+coop", "parallel": "t2"}          # compat engine spelling per mode
COMPAT_CASES = ("go-run go-build-run java-hello java-xint node-workers-http py-threads-asyncio "
                "py-multiprocessing make-j2-multifile nginx-localhost redis-roundtrip "
                "postgres-initdb-query cargo-build apt-get-update git-local bash-fork-exec").split()
# cargo integration-test binaries looped whole: (test target, modes). `threads` follows
# ROX_THREADS; the other two pick their own modes (parallel, plus coop where it must agree).
TEST_BINS = [("threads", ("coop", "parallel")), ("parallel_threads", ("parallel",)),
             ("parallel_regions", ("parallel",))]
LUA = "lua-5.4.7"
LUA_SHA256 = "9fbf5e28ef86c69858f6d3d34eccc32e911c1a28b4120ff3e84aaa70cfbf1e30"
TESTBIN_LIMIT = 900

class DevNullBroken(Exception):
    pass

class Soak:
    def __init__(self, a):
        self.a = a
        self.out = a.out = os.path.abspath(a.out)
        os.makedirs(self.out, exist_ok=True)
        self.log = open(os.path.join(self.out, "runs.jsonl"), "a")
        self.lock = threading.Lock()
        self.round = 0
        self.deadline = time.time() + a.budget
        self.abort = threading.Event()
        self.records = []
        self.shuffles = 0

    # ---- bookkeeping
    def record(self, phase, case, mode, ok, secs, verdict="", rc=None, detail=""):
        rec = {"ts": round(time.time(), 1), "round": self.round, "phase": phase, "case": case,
               "mode": mode, "ok": bool(ok), "verdict": verdict or ("pass" if ok else "FAIL"),
               "rc": rc, "secs": round(secs, 2)}
        if detail:
            rec["detail"] = detail[-1500:]
        with self.lock:
            self.records.append(rec)
            self.log.write(json.dumps(rec) + "\n"); self.log.flush()
        if not ok:
            sys.stderr.write("[soak] FAIL r%d %s %s %s rc=%s %.1fs %s\n" % (
                self.round, phase, case, mode, rc, secs, detail.strip().splitlines()[-1][:160] if detail.strip() else ""))

    def check_devnull(self):
        """The host /dev/null must stay a 0666 character device (1,3) after every sudo run."""
        st = os.stat("/dev/null")
        if not (stat.S_ISCHR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o666 and st.st_rdev == os.makedev(1, 3)):
            self.abort.set()
            raise DevNullBroken("host /dev/null is %s (want crw-rw-rw- 1,3): soak aborted; "
                                "restore it with `sudo chmod 666 /dev/null`" % stat.filemode(st.st_mode))

    def left(self):
        return self.deadline - time.time()

    # ---- compat cases (tools/compat/run.sh)
    def compat(self, phase, jobs):
        flt = "^(%s) " % "|".join(self.a.cases)
        cmd = [os.path.join(COMPAT, "run.sh"), "--filter", flt, "--engine", ",".join(MODES[m] for m in self.a.modes),
               "-j", str(jobs), "--no-doc", "--rox", self.a.rox]
        res = os.path.join(ROOT, "target", "compat", "results-partial.json")
        if os.path.exists(res):
            try:
                os.remove(res)
            except PermissionError:
                # run.sh runs under sudo, so an earlier round leaves the file owned by root.
                subprocess.run(["sudo", "-n", "rm", "-f", res], check=False)
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        self.check_devnull()
        if not os.path.exists(res):
            self.record(phase, "compat-harness", "-", False, time.time() - t, rc=p.returncode, detail=p.stderr)
            return
        for r in json.load(open(res))["results"]:
            if not r["qemu_ok"]:
                self.record(phase, r["id"], "qemu", False, r["qemu"]["secs"], rc=r["qemu"]["rc"], detail="qemu reference failed")
                continue
            for m in self.a.modes:
                e = r[MODES[m]]
                # "stderr": stdout and exit code match qemu, only stderr differs: counted as a pass
                self.record(phase, r["id"], m, e["verdict"] in ("pass", "stderr"), e["secs"], e["verdict"], e["rc"],
                            "" if e["verdict"] == "pass" else "%s | %s | %s" % (e.get("area", ""), e.get("divergence", ""), e.get("stderr_tail", "")))

    # ---- thread guests, run directly (no root)
    def guests(self, phase, reps, jobs=1):
        runs = [(g, m) for _ in range(reps) for g in self.a.guest_table for m in self.a.modes
                if g["modes"] == "both" or g["modes"] == m]
        def one(gm):
            g, m = gm
            if self.abort.is_set():
                return
            argv = [self.a.rox, "--engine", "t2", "--threads=" + m, g["exe"]] + g["args"]
            env = {k: v for k, v in os.environ.items() if not k.startswith("ROX_")}
            env["ROX_FAULT_DIAG"] = "1"     # a crash of rox itself leaves a line on stderr
            seed = None
            if self.a.shuffle is not None:
                with self.lock:
                    self.shuffles += 1
                    seed = self.a.shuffle + self.shuffles
                env["ROX_THREADS_SHUFFLE"] = "1"; env["ROX_THREADS_SHUFFLE_SEED"] = str(seed)
            t = time.time()
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                 text=True, errors="replace", env=env, start_new_session=True)
            try:
                so, se = p.communicate(timeout=self.a.guest_limit)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                where = self.hang_report(p.pid, "%s-%s" % (g["name"], m))
                try:
                    os.killpg(p.pid, 9)
                except ProcessLookupError:
                    pass
                so, se = p.communicate()
                rc, se = 124, "hang: no exit after %ds, stacks in %s\n%s" % (self.a.guest_limit, where, se)
            ok = rc == 0 and so == g["expected"]
            self.record(phase, "guest:" + g["name"], m, ok, time.time() - t, rc=rc,
                        detail="" if ok else "%sstdout %r stderr %s" % ("" if seed is None else "shuffle seed %d " % seed, so[-400:], se[-600:]))
        with cf.ThreadPoolExecutor(jobs) as ex:
            list(ex.map(one, runs))

    def hang_report(self, pid, label):
        """Host stacks of a hung guest's whole process group, before it is killed (sudo gdb: yama
        lets only an ancestor attach)."""
        d = os.path.join(self.out, "hangs"); os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "%s-%d.txt" % (label, int(time.time())))
        pids = subprocess.run(["pgrep", "-g", str(pid)], capture_output=True, text=True).stdout.split()
        with open(path, "w") as f:
            f.write(subprocess.run(["ps", "-o", "pid,ppid,stat,etimes,nlwp,cmd", "-g", str(pid)], capture_output=True, text=True).stdout)
            for q in pids:
                f.write("\n===== pid %s\n" % q)
                try:
                    f.write(subprocess.run(["sudo", "-n", "gdb", "-p", q, "-batch", "-ex", "thread apply all bt 25"], capture_output=True,
                                           text=True, errors="replace", timeout=120).stdout)
                except Exception as e:      # no gdb, or it hung: the report is best effort
                    f.write("gdb: %s\n" % e)
        return path

    # ---- whole cargo test binaries
    def testbins(self, phase):
        for name, modes in TEST_BINS:
            exe = self.a.test_bins.get(name)
            if not exe:
                continue
            for m in modes:
                if m not in self.a.modes or self.abort.is_set():
                    continue
                env = dict(os.environ, ROX_THREADS=m, TMPDIR=self.a.tmp)
                t = time.time()
                try:
                    p = subprocess.run([exe, "--test-threads", "4"], capture_output=True, text=True, errors="replace",
                                       timeout=TESTBIN_LIMIT, env=env, cwd=os.path.join(ROOT, "crates", "rox-cli"))
                    rc, so = p.returncode, p.stdout + p.stderr
                except subprocess.TimeoutExpired as e:
                    rc, so = 124, "hang: no exit after %ds\n%s" % (TESTBIN_LIMIT, (e.stdout or b"").decode(errors="replace"))
                bad = [l for l in so.splitlines() if "FAILED" in l or "panicked" in l]
                self.record(phase, "test:" + name, m, rc == 0, time.time() - t, rc=rc,
                            detail="" if rc == 0 else "\n".join(bad[:12]) + "\n" + so[-700:])

    # ---- `make -jN` of Lua inside the golang rootfs (gcc, make), through the compat machinery
    def make_ref(self):
        sys.path.insert(0, COMPAT)
        import runner
        self.runner = runner
        tag = "soak-" + hashlib.sha1(open(self.a.rox, "rb").read()).hexdigest()[:10]
        self.hostdir = runner.prepare_hostdir(self.a.rox, tag)
        tb = os.path.join(self.hostdir, LUA + ".tar.gz")
        if not os.path.exists(tb):
            shutil.copy2(self.a.lua_tarball, tb)
        os.makedirs(os.path.join(STORE, "work"), exist_ok=True)
        self.make_case = {"id": "make-jN-lua", "image": "golang", "cmd":
            "cd /tmp && tar xzf /opt/compat-host/%s.tar.gz && cd %s && make -j%d linux >/tmp/build.log 2>&1; echo make=$?; "
            "ls src/*.o | wc -l; src/lua -e 'local t={} for i=1,200000 do t[i]=i*i end print(_VERSION, #t, t[777], string.rep(\"ab\",3), 2^53)'; "
            "src/luac -l -p src/../Makefile 2>&1 | head -1 | cut -c1-12" % (LUA, LUA, self.a.make_jobs)}
        ref_path = os.path.join(self.out, "make-ref.json")
        if os.path.exists(ref_path):
            self.make_reference = json.load(open(ref_path))
        else:
            self.make_reference = runner.run_one(self.make_case, "qemu", "-", None, self.hostdir, 900)
            self.check_devnull()
            json.dump(self.make_reference, open(ref_path, "w"))
        r = self.make_reference
        if r["rc"] != 0 or "make=0" not in r["stdout"]:
            sys.exit("soak: the qemu reference build of %s failed: rc=%s\n%s\n%s" % (LUA, r["rc"], r["stdout"], r["stderr"][-800:]))
        sys.stderr.write("[soak] make reference (qemu): %.1fs\n" % r["secs"])

    def make(self, phase):
        for m in self.a.modes:
            if self.abort.is_set():
                return
            r = self.runner.run_one(self.make_case, "rox", MODES[m], None, self.hostdir, self.a.make_timeout)
            self.check_devnull()
            v = self.runner.verdict(self.make_reference, r)
            self.record(phase, "make-j%d-lua" % self.a.make_jobs, m, v in ("pass", "stderr"), r["secs"], v, r["rc"],
                        "" if v == "pass" else "%s | stdout %r | %s" % (self.runner.first_div(self.make_reference, r), r["stdout"][-300:], r["stderr"][-600:]))

    # ---- phases
    def quiet(self):
        steps = {"compat": lambda: self.compat("quiet", self.a.jobs), "guests": lambda: self.guests("quiet", self.a.guest_reps, self.a.guest_jobs),
                 "tests": lambda: self.testbins("quiet"), "make": lambda: self.make("quiet")}
        for name in ("guests", "tests", "make", "compat"):
            if name in self.a.phases and self.left() > 0:
                t = time.time(); steps[name]()
                sys.stderr.write("[soak] round %d quiet %s: %.0fs\n" % (self.round, name, time.time() - t))

    def stress(self):
        """Everything at once: the compat cases at -j STRESS_JOBS, the guests on 4 workers and the
        Lua build, all concurrently, so each runs under the others' host load."""
        t = time.time()
        errs = []
        def guard(f):
            def g():
                try:
                    f()
                except DevNullBroken as e:
                    errs.append(e)
            return g
        done = threading.Event()
        def guest_loop():
            while not done.is_set() and not self.abort.is_set():
                self.guests("stress", 1, jobs=4)
        def make_loop():
            if "make" in self.a.phases:
                self.make("stress")
        ths = [threading.Thread(target=guard(guest_loop)), threading.Thread(target=guard(make_loop))]
        for th in ths: th.start()
        try:
            self.compat("stress", self.a.stress_jobs)
        finally:
            done.set()
            for th in ths: th.join()
        if errs:
            raise errs[0]
        sys.stderr.write("[soak] round %d stress: %.0fs\n" % (self.round, time.time() - t))

    def run(self):
        if "make" in self.a.phases:
            self.make_ref()
        for n in range(1, self.a.rounds + 1):
            if self.left() <= 0:
                sys.stderr.write("[soak] time budget used up after %d rounds\n" % self.round)
                break
            self.round = n
            sys.stderr.write("[soak] round %d/%d, %.0f min of budget left, load %.1f\n" % (n, self.a.rounds, self.left() / 60, os.getloadavg()[0]))
            self.quiet()
            if "stress" in self.a.phases and self.left() > 0:
                self.stress()

def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]

def summary(records, out=sys.stdout):
    cells = {}
    for r in records:
        if r["mode"] not in ("coop", "parallel"):
            continue
        cells.setdefault((r["phase"], r["case"]), {}).setdefault(r["mode"], []).append(r)
    def cell(rs):
        if not rs:
            return "%9s %7s %7s" % ("-", "-", "-")
        ok = [r["secs"] for r in rs if r["ok"]]
        n = sum(r["ok"] for r in rs)
        f = lambda x: ("%.2f" if x < 10 else "%.1f") % x
        return "%9s %7s %7s" % ("%d/%d" % (n, len(rs)), f(statistics.median(ok)) if ok else "-", f(pct(ok, 0.9)) if ok else "-")
    out.write("%-7s %-26s | %-25s | %-25s\n" % ("phase", "case", "coop: pass  med s   p90 s", "parallel: pass med s  p90 s"))
    tot = {}
    for (phase, case) in sorted(cells, key=lambda k: (k[0], k[1].startswith("guest:"), k[1].startswith("test:"), k[1])):
        c = cells[(phase, case)]
        out.write("%-7s %-26s | %s | %s\n" % (phase, case, cell(c.get("coop")), cell(c.get("parallel"))))
        for m in ("coop", "parallel"):
            t = tot.setdefault((phase, m), [0, 0])
            t[0] += sum(r["ok"] for r in c.get(m, [])); t[1] += len(c.get(m, []))
    for (phase, m), (n, k) in sorted(tot.items()):
        out.write("total %-7s %-8s %d/%d (%.2f%%)\n" % (phase, m, n, k, 100.0 * n / max(k, 1)))
    fails = [r for r in records if not r["ok"]]
    if fails:
        out.write("failures:\n")
        for r in fails:
            d = (r.get("detail", "").strip().splitlines() or [""])
            out.write("  r%-2d %-6s %-24s %-8s rc=%s %.1fs %s\n" % (r["round"], r["phase"], r["case"], r["mode"], r["rc"], r["secs"], d[0][:150]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget", type=float, default=3600, help="seconds; no new phase starts after it")
    ap.add_argument("--rox", default=os.path.join(ROOT, "target", "release", "rox"))
    ap.add_argument("--out", default=os.path.join(ROOT, "target", "soak"))
    ap.add_argument("--phases", default="compat,guests,tests,make,stress")
    ap.add_argument("--modes", default="coop,parallel")
    ap.add_argument("--cases", default=",".join(COMPAT_CASES), help="compat case ids")
    ap.add_argument("-j", "--jobs", type=int, default=2, help="compat cases at once in the quiet phase")
    ap.add_argument("--stress-jobs", type=int, default=4)
    ap.add_argument("--guest-reps", type=int, default=10)
    ap.add_argument("--guest-limit", type=int, default=120, help="seconds; a guest run past this is a hang")
    ap.add_argument("--guest-jobs", type=int, default=1, help="guests at once in the quiet phase")
    ap.add_argument("--make-jobs", type=int, default=os.cpu_count())
    ap.add_argument("--make-timeout", type=int, default=900)
    ap.add_argument("--guest-dir"); ap.add_argument("--test-bin", action="append", default=[])
    ap.add_argument("--lua-tarball")
    ap.add_argument("--shuffle", type=int, nargs="?", const=1, default=None, metavar="SEED",
                    help="run rox with ROX_THREADS_SHUFFLE=1 in every phase; a guest run's seed is SEED plus its "
                         "ordinal (reported with a failure), the other phases use SEED")
    ap.add_argument("--summary", nargs="+", metavar="JSONL")
    a = ap.parse_args()
    if a.summary:
        summary([json.loads(l) for f in a.summary for l in open(f) if l.strip()])
        return
    a.phases = a.phases.split(","); a.modes = a.modes.split(","); a.cases = a.cases.split(",")
    if a.shuffle is not None:
        # The test binaries inherit the environment, and tools/compat/runner.py passes these two on.
        os.environ["ROX_THREADS_SHUFFLE"] = "1"; os.environ["ROX_THREADS_SHUFFLE_SEED"] = str(a.shuffle)
        sys.stderr.write("[soak] shuffle on, seed %d\n" % a.shuffle)
    a.rox = os.path.abspath(a.rox); a.out = os.path.abspath(a.out)
    a.tmp = os.path.join(a.out, "tmp"); os.makedirs(a.tmp, exist_ok=True)
    a.test_bins = dict(tb.split("=", 1) for tb in a.test_bin)
    a.guest_table = []
    if a.guest_dir:
        for l in open(os.path.join(HERE, "guests.tsv")):
            if l.startswith("#") or not l.strip():
                continue
            name, src, args, modes, exp = l.rstrip("\n").split("\t")
            if exp == "@fork_hammer":
                exp = "".join("child %d allocated 741100 tid==pid 1\n" % i for i in range(50)) + "50 of 50 children exited 0, hammers ran 1\n"
            else:
                exp = exp.replace("\\n", "\n")
            a.guest_table.append({"name": name, "exe": os.path.join(a.guest_dir, os.path.splitext(src)[0]), "args": args.split(), "modes": modes, "expected": exp})
    if "make" in a.phases and not (a.lua_tarball and os.path.exists(a.lua_tarball)):
        sys.stderr.write("[soak] no Lua tarball: skipping the make phase\n"); a.phases.remove("make")
    s = Soak(a)
    s.check_devnull()
    t = time.time()
    try:
        s.run()
    except DevNullBroken as e:
        sys.stderr.write("[soak] ABORT: %s\n" % e)
        summary(s.records); sys.exit(3)
    sys.stderr.write("[soak] %d rounds, %.0f min\n" % (s.round, (time.time() - t) / 60))
    summary(s.records)
    sys.exit(0 if all(r["ok"] for r in s.records) else 1)

if __name__ == "__main__":
    main()
