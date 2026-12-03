#!/usr/bin/env bash
# Compare busybox applets under qemu-aarch64 and rox using the Alpine minirootfs.
# Fetch the rootfs with: cargo xtask rootfs
set -uo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
[ -x target/debug/rox ] || cargo build -q -p rox-cli || exit 1
b=testdata/rootfs/bin/busybox
[ -x "$b" ] || { echo "missing $b; run cargo xtask rootfs" >&2; exit 1; }
export ROX_SYSROOT="$root/testdata/rootfs"
pass=0; fail=0
run_case() {
    local label="$1"; shift
    local expected actual ec rc
    expected="$(qemu-aarch64 -L "$ROX_SYSROOT" "$b" "$@" 2>&1)"; ec=$?
    actual="$(timeout 30 target/debug/rox run --engine interp "$b" "$@" 2>&1)"; rc=$?
    if [ "$ec" = "$rc" ] && [ "$expected" = "$actual" ]; then
        echo "PASS $label"; pass=$((pass+1))
    else
        echo "FAIL $label (exit $ec/$rc)"; diff <(printf '%s\n' "$expected") <(printf '%s\n' "$actual") | head -10 | sed 's/^/  /'
        fail=$((fail+1))
    fi
}
run_case echo echo hi
run_case sh-loop sh -c 'for i in 1 2 3; do echo sh $i $((i*i)); done'
run_case ls ls /
run_case grep grep -c bin /etc/passwd
run_case awk awk 'BEGIN{print 6*7; print (2==0); print 10/2}'
run_case date date -d @1600000000 +%s
run_case sed sed -n '1p' /etc/passwd
run_case wc wc -l /etc/passwd
# Fractional sleep reaches the scalar fixed-point conversions (scvtf d0, w0, #2); integer
# sleep only needs the plain conversion path. Both must run under T0 without a trap.
run_case sleep sleep 0.1
run_case sleep-1 sleep 1
echo "busybox e2e: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
