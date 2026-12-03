#!/usr/bin/env bash
# Run cpuscore under every execution mode and print one comparison table.
#
#   native        the x86-64 build on the host
#   qemu          qemu-aarch64 (user mode)
#   rox-interp    rox --engine interp      (runs with $INTERP_ARGS, default --tiny)
#   rox-t1        rox --engine t1
#   rox-t2        rox --engine t2 (rox's default)
#   rox-system    rox system: Alpine kernel + initramfs with cpuscore (system-initrd.sh)
#   qemu-system   qemu-system-aarch64 -M virt (TCG) with the same kernel + initramfs
#
# usage: run-modes.sh [--modes LIST] [--args "ARGS"] [--interp-args "ARGS"] [--sys-args "ARGS"]
#                     [--keep DIR]
# env:   ROX (default: the view's target/release/rox), ARGS, INTERP_ARGS, SYS_ARGS, MODES
#
# Guest-side scores of the system modes depend on the guest clock (rox system's counter only
# moves at periodic wall-clock syncs), so for rox-system and qemu-system compare the "wall s"
# column: host wall seconds of the whole fixed-work run, boot included. The x-qemu column of
# the system rows is the qemu-system/rox-system wall ratio.
#
# Default ARGS is "--best-of 3" (default work, fastest of 3 timings per kernel). The
# "% native" and "x qemu" columns compare final scores (each mode against native and
# against qemu-aarch64 for user modes, qemu-system-aarch64 for system modes).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
ROX="${ROX:-$root/target/release/rox}"
ARGS="${ARGS:---best-of 3}"
INTERP_ARGS="${INTERP_ARGS:---tiny}"
SYS_ARGS="${SYS_ARGS:---quick}"
MODES="${MODES:-native,qemu,rox-interp,rox-t1,rox-t2,rox-system,qemu-system}"
keep=""
while [ $# -gt 0 ]; do
    case "$1" in
        --modes) MODES="$2"; shift 2 ;;
        --args) ARGS="$2"; shift 2 ;;
        --interp-args) INTERP_ARGS="$2"; shift 2 ;;
        --sys-args) SYS_ARGS="$2"; shift 2 ;;
        --keep) keep="$2"; shift 2 ;;
        -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
        *) echo "run-modes.sh: unknown option $1" >&2; exit 2 ;;
    esac
done

"$here/build.sh" >/dev/null || exit 1
bin_x86="$root/target/cpuscore/cpuscore-x86_64"
bin_a64="$root/target/cpuscore/cpuscore-aarch64"
logs="${keep:-$(mktemp -d "${TMPDIR:-/tmp}/cpuscore-modes.XXXXXX")}"
mkdir -p "$logs"
[ -n "$keep" ] || trap 'rm -rf "$logs"' EXIT

alpine="$(ls -d "$HOME"/.cache/rox/system/alpine-* 2>/dev/null | sort -V | tail -1)"
initrd=""
cmdline="earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps panic=-1 quiet rdinit=/cpuscore-run"
need_initrd() {
    [ -n "$initrd" ] && return 0
    [ -f "$alpine/Image" ] || { echo "no Alpine Image (run 'rox system --alpine' once)"; return 1; }
    initrd="$(ARGS="$SYS_ARGS" BIN="$bin_a64" "$here/system-initrd.sh" "$logs/initramfs-cpuscore")" || return 1
}

run_mode() { # $1 = mode; writes $logs/$1.log
    local m="$1" log="$logs/$1.log"
    case "$m" in
        native) "$bin_x86" $ARGS ;;
        qemu) qemu-aarch64 "$bin_a64" $ARGS ;;
        rox-interp) "$ROX" --engine interp "$bin_a64" $INTERP_ARGS ;;
        rox-t1) "$ROX" --engine t1 "$bin_a64" $ARGS ;;
        rox-t2) "$ROX" --engine t2 "$bin_a64" $ARGS ;;
        rox-system)
            need_initrd || return 1
            "$ROX" system -v -k "$alpine/Image" -i "$initrd" -a "$cmdline" --timeout 3000 </dev/null ;;
        qemu-system)
            need_initrd || return 1
            command -v qemu-system-aarch64 >/dev/null || { echo "no qemu-system-aarch64"; return 1; }
            timeout 3000 qemu-system-aarch64 -M virt,gic-version=3 -cpu max -m 1G -nographic \
                -no-reboot -kernel "$alpine/Image" -initrd "$initrd" \
                -append "${cmdline/earlycon=pl011,0x09000000 /}" </dev/null ;;
        *) echo "unknown mode $m"; return 1 ;;
    esac >"$log" 2>&1
}

IFS=, read -r -a modes <<<"$MODES"
for m in "${modes[@]}"; do
    printf 'run-modes: %-12s ... ' "$m" >&2
    t0=$(date +%s.%N)
    run_mode "$m"
    rc=$?
    echo "$(date +%s.%N) - $t0" | bc >"$logs/$m.wall"
    tr -d '\r' <"$logs/$m.log" | grep -a '^CPUSCORE v1' | tail -1 >"$logs/$m.line"
    printf 'exit %s, %ss\n' "$rc" "$(cat "$logs/$m.wall")" >&2
    grep -a -B1 'checksum .*expected' "$logs/$m.log" | tr -d '\r' | sed 's/^/    /' >&2
done

python3 -I - "$logs" "${modes[@]}" <<'PY'
import os, sys
logs, modes = sys.argv[1], sys.argv[2:]
cats = ["logic", "int", "fp", "vector", "matrix", "memory"]
rows = {}
for m in modes:
    try:
        line = open(os.path.join(logs, m + ".line")).read().split()
    except OSError:
        line = []
    rows[m] = dict(kv.split("=", 1) for kv in line if "=" in kv)

def num(m, k):
    try:
        return float(rows[m][k])
    except (KeyError, ValueError):
        return None

notes = ["* system rows: compare 'wall s' (host seconds of the whole run, boot included); "
         "their x-qemu is the qemu-system/rox-system wall ratio"]
wall = {}
for m in modes:
    try:
        wall[m] = float(open(os.path.join(logs, m + ".wall")).read())
    except (OSError, ValueError):
        pass
native = num("native", "final")
hdr = f"{'mode':<12} {'work':<8}" + "".join(f"{c:>8}" for c in cats) + f"{'FINAL':>8}{'%native':>9}{'x qemu':>8}{'wall s':>8}  check"
print(hdr)
print("-" * len(hdr))
for m in modes:
    r = rows[m]
    if not r:
        print(f"{m:<12} {'-':<8}" + "".join(f"{'-':>8}" for _ in cats) + f"{'-':>8}{'':>9}{'':>8}  NO RESULT")
        continue
    ref = "qemu-system" if m.endswith("system") else "qemu"
    f, q = num(m, "final"), num(ref, "final")
    pct = f"{100 * f / native:.1f}%" if f and native else "-"
    xq = f"{f / q:.2f}x" if f and q and m != ref else "-"
    if m.endswith("system") and m != ref and wall.get(m) and wall.get(ref):
        xq = f"{wall[ref] / wall[m]:.2f}x"
    ws = f"{wall[m]:.1f}" if m in wall else "-"
    print(f"{m:<12} {r.get('mode', '?'):<8}" + "".join(f"{r.get(c, '-'):>8}" for c in cats)
          + f"{r.get('final', '-'):>8}{pct:>9}{xq:>8}{ws:>8}  {'PASS' if r.get('valid') == '1' else 'FAIL'}")
for n in notes:
    print(n)
PY
