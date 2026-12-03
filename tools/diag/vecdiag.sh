#!/usr/bin/env bash
# Bisect a host-specific cpuscore slowdown (e.g. dot16 far below 1000 on one machine only).
# usage: tools/diag/vecdiag.sh [ROX_BINARY]   (from the repo root; output: target/tmp/vecdiag.txt)
set -u
ROX="${1:-target/release/rox}"
BIN=target/cpuscore/cpuscore-aarch64
NAT=target/cpuscore/cpuscore-x86_64
OUT=target/tmp/vecdiag.txt
mkdir -p target/tmp
export ROX_CODE_CACHE=0
pick() { grep -E "^\s*(vector\s+)?(bytes|dot16|saxpy|shuffle|sqrtdiv)\s" | awk '{printf "%s=%s ", ($1=="vector"||$1=="fp")?$2:$1, $(NF-1)} END{print ""}'; }
run() { # label, then command
    local label="$1"; shift
    printf '%-28s ' "$label"
    timeout 300 "$@" --quick --only fp,vector 2>&1 | pick
}
{
    echo "== host"
    grep -m1 "model name" /proc/cpuinfo
    grep -m1 -E "^flags" /proc/cpuinfo | grep -o -w -E "avx512[a-z]*|avx2|avx_vnni|split_lock_detect|hypervisor" | sort -u | tr '\n' ' '; echo
    uname -r
    "$ROX" --version 2>&1 | grep -E "codegen"
    echo "== split-lock / bus-lock kernel messages"
    (dmesg 2>/dev/null || journalctl -k 2>/dev/null) | grep -i -E "split.?lock|bus.?lock" | tail -n 3
    echo "== runs (score per kernel, 1000 = reference x86 native)"
    [ -x "$NAT" ] && run "native x86-64" "$NAT"
    run "t2 default" "$ROX" "$BIN"
    run "t1" "$ROX" --engine t1 "$BIN"
    run "t2 ROX_FP_TRAP=0" env ROX_FP_TRAP=0 "$ROX" "$BIN"
    run "t2 coop threads" env ROX_THREADS=coop "$ROX" "$BIN"
    run "t2 profile perf" "$ROX" --profile perf "$BIN"
    run "t2 t2_chain=0" env ROX_T2_CHAIN=0 "$ROX" "$BIN"
    run "t2 thunks off" env ROX_THUNKS=0 "$ROX" "$BIN"
    if command -v perf >/dev/null; then
        echo "== perf stat (t2, vector only)"
        for ev in cycles instructions machine_clears.smc machine_clears.count assists.sse_avx_mix other_assists.avx_to_sse other_assists.sse_to_avx; do
            perf stat -x, -e "$ev" "$ROX" "$BIN" --quick --only vector 2>&1 >/dev/null | grep -E ",$ev" | cut -d, -f1,3 | sed "s/^/  /"
        done
    fi
} 2>&1 | tee "$OUT"
echo "wrote $OUT"
