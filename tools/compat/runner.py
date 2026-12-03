#!/usr/bin/env python3
"""rox real-world compatibility matrix runner (see tools/compat/README in run.sh header).

Runs every case from cases.py in an overlay+chroot of a docker-derived arm64 rootfs under
qemu-aarch64 (reference) and rox (t2 / interp), compares stdout, normalized stderr and exit code,
and writes target/compat/results.json and docs/COMPAT.md.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "target", "compat")        # results.json
# Heavy, many-file state (rootfs trees, overlay work dirs, qemu cache) lives outside the view so
# that file-watching tools (cobuild sync) do not run out of inotify watches on it.
STORE = os.environ.get("ROX_COMPAT_STORE", os.path.expanduser("~/.cache/rox-compat"))
sys.path.insert(0, HERE)
from cases import CASES  # noqa: E402

def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace", **kw)

def prepare_hostdir(rox, tag):
    """Directory bind-mounted at /opt/compat-host: rox + any host libs it needs + qemu."""
    d = os.path.join(STORE, "host", tag)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, ".ready")):
        return d
    shutil.copy2(rox, os.path.join(d, "rox"))
    ldd = sh(["ldd", rox]).stdout
    for line in ldd.splitlines():
        m = re.search(r"=> (/\S+)", line) or re.match(r"\s*(/\S+) \(", line)
        if m and os.path.exists(m.group(1)):
            real = os.path.realpath(m.group(1))
            name = "ld.so" if "ld-linux" in m.group(1) else os.path.basename(m.group(1))
            shutil.copy2(real, os.path.join(d, name))
    shutil.copy2(shutil.which("qemu-aarch64"), os.path.join(d, "qemu-aarch64"))
    open(os.path.join(d, ".ready"), "w").close()
    return d

NORM = [
    (re.compile(r"0x[0-9a-fA-F]{4,}"), "0xADDR"),
    (re.compile(r"\b\d{4}[-/]\d\d[-/]\d\d[ T]\d\d:\d\d:\d\d(\.\d+)?( ?[A-Z]{3}|Z|[+-]\d\d:?\d\d)?"), "TS"),
    (re.compile(r"\b(pid|PID|tid)[ =:]+\d+"), r"\1 N"),
    (re.compile(r"\b\d+#\d+:"), "N#N:"),   # nginx error_log "pid#tid:"
    (re.compile(r"/tmp/[A-Za-z0-9._-]{6,}"), "/tmp/X"),
]
def norm_err(s):
    out = []
    for l in s.splitlines():
        for rx, rep in NORM:
            l = rx.sub(rep, l)
        out.append(l.rstrip())
    return "\n".join(out).strip()

def run_one(case, mode, engine, args, hostdir, tmo):
    rootfs = os.path.join(STORE, "rootfs", case["image"])
    work = tempfile.mkdtemp(prefix="run-", dir=os.path.join(STORE, "work"))
    # The thread-shuffle debug knob (tools/soak/soak.sh --shuffle) reaches rox through sudo and guest-run.sh.
    knobs = ["%s=%s" % kv for kv in sorted(os.environ.items()) if kv[0].startswith("ROX_THREADS_SHUFFLE")]
    unshare = ["sudo", "-n"] + knobs + ["unshare", "-m", "-p", "-f", "--kill-child"]
    if not case.get("net"):
        unshare.append("-n")
    argv = unshare + [os.path.join(HERE, "guest-run.sh"), rootfs, work, hostdir,
                      case.get("user", "root"), "1" if case.get("net") else "0", mode, engine, str(tmo), "--", case["cmd"]]
    t = time.time()
    try:
        p = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=tmo + 40)
        rc, so, se = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = 124, (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "runner: hard timeout"
    wall = time.time() - t
    secs = wall
    try:
        a, b = open(os.path.join(work, "time")).read().split()
        secs = float(b) - float(a)
    except Exception:
        pass
    subprocess.run(["sudo", "-n", "rm", "-rf", work], capture_output=True)
    return {"rc": rc, "stdout": so, "stderr": se, "secs": round(secs, 2)}

def classify(res, ref):
    """Probable failure area from the rox result."""
    se = res["stderr"]
    if re.search(r"code cache out of space", se):
        return "code cache exhaustion (rox-cache sizing)"
    if re.search(r"every guest thread is blocked", se):
        return "threads (futex deadlock)"
    if re.search(r"Could not reserve enough space|Cannot allocate memory|ENOMEM|out of memory", se + res["stdout"]):
        return "mmap/address-space reservation"
    if res["rc"] in (124, 137) and ref["rc"] not in (124, 137):
        return "perf/hang (timeout)"
    if res["rc"] in (135, 7) or re.search(r"Bus error", se):
        return "crash (SIGBUS)"
    m = re.search(r"(?:unknown|unimplemented|unsupported) syscall[^0-9\n]*(\d+)", se, re.I) or re.search(r"syscall[ (]*(\d+)[^\n]*ENOSYS", se, re.I)
    if m:
        return "syscall ENOSYS (%s)" % m.group(1)
    if re.search(r"undefined instruction|SIGILL|undecoded|illegal instruction", se, re.I) or res["rc"] in (132, 4):
        w = re.search(r"(?:insn|instruction|word)[^0-9a-fA-Fx\n]*(0x[0-9a-fA-F]{8})", se)
        return "undecoded instruction" + (" " + w.group(1) if w else "")
    if res["rc"] in (139, 11) or re.search(r"SIGSEGV|segmentation|Segmentation", se):
        return "crash (SIGSEGV)"
    if re.search(r"/dev/fd/|/proc/self/fd", se):
        return "procfs (/dev/fd, /proc/self/fd)"
    if re.search(r"Child died with signal 6|Aborted|SIGABRT", se) or res["rc"] in (134, 6):
        return "abort (SIGABRT) in guest"
    if re.search(r"[Nn]o such file|ENOENT|cannot execute|not found", se):
        return "paths/exec (ENOENT)"
    if re.search(r"[Tt]hread|futex|pthread", se):
        return "threads"
    return "?"

def first_div(ref, res):
    if res["rc"] != ref["rc"]:
        tail = norm_err(res["stderr"]).splitlines()[-1:] or [""]
        return "exit %s vs %s; %s" % (res["rc"], ref["rc"], tail[0][:140])
    if res["stdout"] != ref["stdout"]:
        a, b = ref["stdout"].splitlines(), res["stdout"].splitlines()
        for i in range(max(len(a), len(b))):
            x = a[i] if i < len(a) else "<EOF>"; y = b[i] if i < len(b) else "<EOF>"
            if x != y:
                return "stdout line %d: want %r got %r" % (i + 1, x[:70], y[:70])
    ea, eb = norm_err(ref["stderr"]), norm_err(res["stderr"])
    if ea != eb:
        a, b = ea.splitlines(), eb.splitlines()
        for i in range(max(len(a), len(b))):
            x = a[i] if i < len(a) else "<none>"; y = b[i] if i < len(b) else "<none>"
            if x != y:
                return "stderr line %d: want %r got %r" % (i + 1, x[:70], y[:70])
    return ""

def verdict(ref, res):
    if res["rc"] != ref["rc"] or res["stdout"] != ref["stdout"]:
        return "FAIL"
    if norm_err(res["stderr"]) != norm_err(ref["stderr"]):
        return "stderr"   # stdout+exit code match, only stderr differs
    return "pass"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", action="append", default=[], help="regex on case id or image (repeatable)")
    ap.add_argument("--engine", default="t2,interp", help="comma list of rox engines (t2,t1,interp)")
    ap.add_argument("--rox", default=os.path.join(ROOT, "target", "release", "rox"))
    ap.add_argument("--rootfs-flag", action="store_true", help="use `rox --rootfs` instead of chroot (needs WS-C)")
    ap.add_argument("-j", "--jobs", type=int, default=5)
    ap.add_argument("--no-cache", action="store_true", help="ignore the cached qemu reference results")
    ap.add_argument("--timeout", type=int, default=0, help="override per-case timeout (s)")
    ap.add_argument("--no-doc", action="store_true", help="do not rewrite docs/COMPAT.md (partial runs)")
    ap.add_argument("--diagnose", action="store_true", help="rerun t2 FAILs with --strace and record unknown syscalls / undecoded instructions")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--adhoc", nargs=2, metavar=("IMAGE", "CMD"), help="run one ad-hoc command under qemu and rox and print raw outputs")
    a = ap.parse_args()
    engines = a.engine.split(",")
    if a.adhoc:
        hd = prepare_hostdir(a.rox, hashlib.sha1(open(a.rox, "rb").read()).hexdigest()[:10])
        os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.join(STORE, "work"), exist_ok=True)
        c = {"id": "adhoc", "image": a.adhoc[0], "cmd": a.adhoc[1], "net": bool(os.environ.get("ADHOC_NET"))}
        for mode, e in [("qemu", "-")] + [("rox", x) for x in engines]:
            r = run_one(c, mode, e, a, hd, a.timeout or 120)
            print("=== %s %s rc=%s %.1fs\n--- stdout\n%s--- stderr\n%s" % (mode, e, r["rc"], r["secs"], r["stdout"], r["stderr"][-3000:]))
        return
    cases = [c for c in CASES if not a.filter or any(re.search(f, c["id"] + " " + c["image"]) for f in a.filter)]
    if a.list:
        for c in cases: print(c["id"], c["image"])
        return
    missing = sorted({c["image"] for c in cases if not os.path.isdir(os.path.join(STORE, "rootfs", c["image"]))})
    if missing:
        sys.exit("missing rootfs images %s: run tools/compat/fetch.sh" % missing)
    os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.join(STORE, "work"), exist_ok=True)
    os.makedirs(os.path.join(STORE, "qcache"), exist_ok=True)
    hostdir = prepare_hostdir(a.rox, hashlib.sha1(open(a.rox, "rb").read()).hexdigest()[:10])
    qv = sh(["qemu-aarch64", "--version"]).stdout.splitlines()[0]
    rox_ver = (sh([a.rox, "--version"]).stdout.strip().splitlines() or [""])[0]
    rmode = "rox-rootfs" if a.rootfs_flag else "rox"
    sh(["sudo", "-n", "true"])

    def do_case(c):
        tmo = a.timeout or c.get("timeout", 90)   # reference (qemu) timeout
        digest = open(os.path.join(STORE, "rootfs", c["image"], ".compat-digest")).read().strip() if os.path.exists(os.path.join(STORE, "rootfs", c["image"], ".compat-digest")) else ""
        ef = os.path.join(STORE, "rootfs", c["image"], ".compat-env")
        envh = open(ef).read() if os.path.exists(ef) else ""
        key = hashlib.sha1(json.dumps([c, digest, qv, tmo, envh, open(os.path.join(HERE, "guest-run.sh")).read()], sort_keys=True).encode()).hexdigest()
        cp = os.path.join(STORE, "qcache", key + ".json")
        if not a.no_cache and os.path.exists(cp):
            ref = json.load(open(cp)); ref["cached"] = True
        else:
            ref = run_one(c, "qemu", "-", a, hostdir, tmo)
            json.dump(ref, open(cp, "w"))
        rec = {"id": c["id"], "image": c["image"], "area": c.get("area", ""), "qemu": {k: ref[k] for k in ("rc", "secs")},
               "qemu_ok": ref["rc"] == 0}
        rec["qemu"]["stdout_head"] = ref["stdout"][:300]; rec["qemu"]["stderr_head"] = norm_err(ref["stderr"])[:300]
        for e in engines:
            # rox gets a budget relative to qemu's time so hangs do not dominate the run
            rt = min(tmo, 120 if e == "interp" else 300, max(60 if e == "interp" else 30, int(ref["secs"] * (30 if e == "interp" else 8) + 30))) if not a.timeout else a.timeout
            r = run_one(c, rmode, e, a, hostdir, rt)
            r["budget"] = rt
            v = verdict(ref, r)
            ent = {"verdict": v, "rc": r["rc"], "secs": r["secs"], "budget": r["budget"]}
            if v == "FAIL" and a.diagnose and e == "t2":
                d = run_one(c, rmode, "strace", a, hostdir, min(tmo, 240))
                ent["diag"] = d["stderr"].strip()[-800:]
            if v != "pass":
                ent["divergence"] = first_div(ref, r)
                ent["area"] = classify(r, ref) if v == "FAIL" else "stderr only"
                ent["stderr_tail"] = norm_err(r["stderr"])[-600:]
                ent["stdout_head"] = r["stdout"][:300]
            rec[e] = ent
        sys.stderr.write("[compat] %-28s qemu rc=%-3s %s\n" % (c["id"], ref["rc"], " ".join("%s=%s" % (e, rec[e]["verdict"]) for e in engines)))
        return rec

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(do_case, cases))
    meta = {"qemu": qv, "rox": rox_ver, "rox_sha": hashlib.sha1(open(a.rox, "rb").read()).hexdigest()[:10],
            "engines": engines, "mode": rmode, "date": time.strftime("%Y-%m-%d"), "elapsed_s": round(time.time() - t0),
            "images": {n: open(os.path.join(STORE, "rootfs", n, ".compat-digest")).read().strip()
                       for n in sorted({c["image"] for c in cases}) if os.path.exists(os.path.join(STORE, "rootfs", n, ".compat-digest"))}}
    if not a.filter:
        json.dump({"meta": meta, "results": results}, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    else:
        json.dump({"meta": meta, "results": results}, open(os.path.join(OUT, "results-partial.json"), "w"), indent=1)
    if not a.no_doc and not a.filter:
        import render
        render.render(meta, results, os.path.join(ROOT, "docs", "COMPAT.md"))
    n = len(results)
    print("cases=%d qemu-ok=%d elapsed=%ds" % (n, sum(r["qemu_ok"] for r in results), meta["elapsed_s"]))
    for e in engines:
        ok = [r for r in results if r["qemu_ok"]]
        print("%s: pass %d/%d (qemu-passing cases)  stderr-only %d" % (e, sum(r[e]["verdict"] == "pass" for r in ok), len(ok), sum(r[e]["verdict"] == "stderr" for r in ok)))

if __name__ == "__main__":
    main()
