#!/usr/bin/env bash
# Soak of the two thread modes, coop and parallel (docs/design/PARALLEL-THREADS.md §20).
#   tools/soak/soak.sh [--rounds N] [--budget SECONDS] [--rox PATH] [--out DIR] [-j N]
#                      [--phases compat,guests,tests,make,stress] [--modes coop,parallel]
#                      [--cases id,id,...] [--guest-reps N] [--guest-jobs N] [--stress-jobs N]
#                      [--make-jobs N]
#                      [--shuffle [SEED]]   ROX_THREADS_SHUFFLE=1 everywhere (PARALLEL-THREADS.md §24)
#   tools/soak/soak.sh --summary target/soak/runs.jsonl...
# Each round runs, in both modes on t2:
#   guests  the pthread guests of crates/rox-cli/tests/guests/par (tools/soak/guests.tsv),
#           --guest-reps times each, straight through the rox binary;
#   tests   the rox-cli test binaries threads, parallel_threads and parallel_regions, whole;
#   make    `make -jN linux` of Lua 5.4.7 with the golang rootfs's gcc, compared with qemu;
#   compat  fifteen tools/compat cases with threads, forks and servers (--engine t2,t2+parallel);
#   stress  compat at -j 4 with the guests (4 at a time) and the Lua build running beside it.
# One JSON line per run goes to OUT/runs.jsonl (appended), and a table of pass rate, median and
# p90 seconds per case and mode is printed at the end. No new phase starts after --budget.
# Needs what tools/compat/run.sh needs (docker images fetched, passwordless sudo, qemu-aarch64),
# aarch64-linux-gnu-gcc and a release build. The host /dev/null is checked after every
# privileged step; the soak aborts (exit 3) if it is no longer crw-rw-rw-.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
case " $* " in *" --summary "*) exec python3 "$here/soak.py" "$@" ;; esac
out="$root/target/soak"; rox="$root/target/release/rox"
args=("$@")
while [ $# -gt 0 ]; do
  case $1 in --out) out=$2; shift ;; --rox) rox=$2; shift ;; esac
  shift
done
[ -x "$rox" ] || { echo "soak: $rox is missing (cargo build --release)" >&2; exit 2; }
mkdir -p "$out/guests" "$out/tmp"
export TMPDIR="$out/tmp"

# The thread guests, static.
if command -v aarch64-linux-gnu-gcc >/dev/null 2>&1; then
  for src in "$root"/crates/rox-cli/tests/guests/par/*.c; do
    exe="$out/guests/$(basename "$src" .c)"
    [ "$exe" -nt "$src" ] || aarch64-linux-gnu-gcc "$src" -o "$exe" -O2 -pthread -static -w
  done
  extra=(--guest-dir "$out/guests")
else
  echo "soak: aarch64-linux-gnu-gcc is missing: no guest loops" >&2; extra=()
fi

# The test binaries (they run the rox next to them: target/release/rox).
if [ "$rox" -ef "$root/target/release/rox" ]; then
  while IFS='=' read -r name path; do extra+=(--test-bin "$name=$path"); done < <(
    cd "$root" && cargo test --release --offline -p rox-cli --test threads --test parallel_threads \
      --test parallel_regions --no-run --message-format=json 2>/dev/null | python3 -c '
import json, sys
for l in sys.stdin:
    try: m = json.loads(l)
    except ValueError: continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") and "test" in m["target"]["kind"]:
        print("%s=%s" % (m["target"]["name"], m["executable"]))')
else
  echo "soak: --rox is not target/release/rox: skipping the cargo test binaries" >&2
fi

# Lua for the make phase (kept outside the tree, next to the compat store).
store="${ROX_COMPAT_STORE:-$HOME/.cache/rox-compat}/soak"; mkdir -p "$store"
lua="$store/lua-5.4.7.tar.gz"
if [ ! -f "$lua" ]; then
  curl -fsSL -o "$lua.part" https://www.lua.org/ftp/lua-5.4.7.tar.gz && mv "$lua.part" "$lua" || true
fi
if [ -f "$lua" ] && echo "9fbf5e28ef86c69858f6d3d34eccc32e911c1a28b4120ff3e84aaa70cfbf1e30  $lua" | sha256sum -c --status; then
  extra+=(--lua-tarball "$lua")
else
  echo "soak: no verified lua-5.4.7.tar.gz" >&2
fi
exec python3 "$here/soak.py" "${args[@]}" "${extra[@]}"
