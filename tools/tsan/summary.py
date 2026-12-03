#!/usr/bin/env python3
"""Group ThreadSanitizer reports by the first rox frames of their stacks (tools/tsan/tsan.sh)."""
import collections, glob, os, re, sys

def frames(block):
    """The stacks of one report: lists of 'function file:line'."""
    stacks, cur = [], None
    for line in block.splitlines():
        m = re.match(r"\s+#\d+ (.+?) (/\S+|\S+:\?|<null>)", line)
        if m:
            if cur is not None:
                cur.append("%s %s" % (m.group(1), m.group(2).replace(os.getcwd() + "/", "")))
        elif line.strip().endswith(":"):
            cur = []
            stacks.append((line.strip(), cur))
    return stacks

def own(stack, n=3):
    keep = [f for f in stack if "/rustc/" not in f and "/rustlib/" not in f and "??:?" not in f]
    return keep[:n] or stack[:n]

def main():
    logdir = sys.argv[1]
    groups = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(logdir, "*"))):
        if not re.search(r"\.\d+$", path):
            continue
        text = open(path, errors="replace").read()
        for block in text.split("==================\n"):
            if "WARNING: ThreadSanitizer" not in block:
                continue
            kind = re.search(r"WARNING: ThreadSanitizer: (.+?) \(pid", block).group(1)
            stacks = [(h, own(s)) for h, s in frames(block) if not h.startswith("Thread T") and "created by" not in h][:2]
            key = (kind, tuple(tuple(s) for _, s in stacks))
            groups[key].append((os.path.basename(path), [h for h, _ in stacks]))
    for (kind, stacks), hits in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print("%d x %s   [%s]" % (len(hits), kind, ", ".join(sorted({h[0].rsplit('.', 1)[0] for h in hits}))[:150]))
        for head, stack in zip(hits[0][1], stacks):
            print("   " + re.sub(r" at 0x[0-9a-f]+", "", head))
            for f in stack:
                print("      " + f)
    print("%d report(s), %d distinct" % (sum(len(v) for v in groups.values()), len(groups)))

main()
