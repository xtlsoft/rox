#!/usr/bin/env bash
# Guest-JIT smoke gate: run an aarch64 Node/V8 under T0, T1 and T2.
#
# Set ROX_NODE to an aarch64 node binary (for example an extracted
# node-v20.18.0-linux-arm64/bin/node). The gate is skipped when ROX_NODE is
# unset or not executable, so CI does not need the 25 MiB download.
#
# Node is given a regular-file stdout: its stdio initialisation currently
# takes a different path when stdout is a pipe (open ENOTTY), which is tracked
# separately from V8 execution.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

node_bin="${ROX_NODE:-}"
if [ -z "$node_bin" ] || [ ! -x "$node_bin" ]; then
    echo "SKIP: guest-JIT gate (set ROX_NODE to an aarch64 node binary)" >&2
    exit 2
fi

rox="$root/target/debug/rox"
if [ ! -x "$rox" ]; then
    cargo build -q -p rox-cli || exit 1
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/rox-node.XXXXXX")" || exit 1
trap 'rm -rf "$tmp"' EXIT INT TERM

program='let s=0;for(let i=0;i<1000000;i++)s+=i;console.log(s)'
expected=499999500000
fib='function f(n){return n<2?n:f(n-1)+f(n-2)};console.log(f(24))'
fib_expected=46368

status=0
"$rox" run "$node_bin" --version >"$tmp/version" 2>"$tmp/version.err" || status=1
grep -q '^v20\.' "$tmp/version" || { echo "node-e2e: unexpected --version: $(cat "$tmp/version")" >&2; status=1; }

for tier in 0 1 2; do
    engine=$(case $tier in 0) echo interp;; 1) echo t1;; *) echo t2;; esac)
    ROX_ENGINE=$engine ROX_STEP_BUDGET=2000000000 "$rox" run "$node_bin" -e "$program" \
        >"$tmp/t$tier.out" 2>"$tmp/t$tier.err"
    code=$?
    got="$(cat "$tmp/t$tier.out")"
    if [ "$code" -ne 0 ] || [ "$got" != "$expected" ]; then
        echo "node-e2e: T$tier loop failed (exit $code, output '$got')" >&2
        tail -5 "$tmp/t$tier.err" >&2
        status=1
    fi
    ROX_ENGINE=$engine ROX_STEP_BUDGET=4000000000 "$rox" run "$node_bin" -e "$fib" \
        >"$tmp/f$tier.out" 2>"$tmp/f$tier.err"
    code=$?
    got="$(cat "$tmp/f$tier.out")"
    if [ "$code" -ne 0 ] || [ "$got" != "$fib_expected" ]; then
        echo "node-e2e: T$tier fib failed (exit $code, output '$got')" >&2
        tail -5 "$tmp/f$tier.err" >&2
        status=1
    else
        echo "node-e2e: T$tier PASS (loop $expected fib $fib_expected)"
    fi
done

if [ "$status" -eq 0 ]; then
    echo "node-e2e: PASS (V8 under T0/T1/T2)"
fi
exit "$status"
