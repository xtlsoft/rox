#!/usr/bin/env bash
# Check that relative Markdown links in README.md and docs/**/*.md resolve.
#
# External URLs, mailto: links and pure anchors are ignored. Fenced code blocks are skipped so
# command examples do not look like links. The check is intentionally cheap: it verifies that
# the target path exists, not that a heading anchor exists.
#
# Exit codes: 0 = all links resolve, 1 = broken links, 2 = python3 is unavailable (skip).
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

if ! command -v python3 >/dev/null 2>&1; then
    echo "docs-link-check: python3 is missing; cannot check links" >&2
    exit 2
fi

python3 - "$root" <<'PY'
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1]).resolve()
files = [root / "README.md"]
docs = root / "docs"
if docs.is_dir():
    files.extend(sorted(docs.rglob("*.md")))

link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
fence = None
checked = 0
broken = []

for path in files:
    if not path.is_file():
        continue
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("\x60\x60\x60") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if fence is None:
                fence = marker
            elif stripped.startswith(fence):
                fence = None
            continue
        if fence is not None:
            continue
        for raw in link_re.findall(line):
            target = raw.strip()
            if target.startswith("<") and ">" in target:
                target = target[1 : target.index(">")]
            else:
                target = target.split()[0] if target else target
            target = target.strip(chr(34) + chr(39))
            if not target:
                continue
            if re.match(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|#)", target):
                continue
            target = target.split("#", 1)[0].split("?", 1)[0]
            if not target:
                continue
            checked += 1
            resolved = (path.parent / target).resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                broken.append((path.relative_to(root), lineno, target, "outside repo"))
                continue
            if not resolved.exists():
                broken.append((path.relative_to(root), lineno, target, "missing"))

for path, lineno, target, reason in broken:
    print(str(path) + ":" + str(lineno) + ": " + reason + ": " + target)
print("docs-link-check: " + str(checked) + " relative link(s) checked, " + str(len(broken)) + " broken")
sys.exit(1 if broken else 0)
PY
