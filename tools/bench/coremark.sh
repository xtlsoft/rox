#!/usr/bin/env bash
# CoreMark "% of native": the vendored CoreMark built for aarch64 and, from the same sources,
# for the host (the port's write/clock_gettime/exit stubs have x86-64 forms), then timed under
# native / qemu-aarch64 / rox T1 / rox T2 (and optionally T0). Every engine's crcfinal must
# equal the native one.
#
#   tools/bench/coremark.sh                        # 2000 iterations, 5 runs, native,qemu,t1,t2
#   tools/bench/coremark.sh --iterations 200 --engines native,t0 --runs 1
#
# % native = native time / engine time; x qemu = qemu time / engine time (wall clock, whole
# process, medians).
set -euo pipefail
# Measure the translator, not the on-disk code cache (on by default): ROX_CODE_CACHE=1 to include it.
export ROX_CODE_CACHE="${ROX_CODE_CACHE:-0}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROX="${ROX:-$ROOT/target/debug/rox}"
iterations=2000
runs=5
engines="native,qemu,t1,t2"
while [ $# -gt 0 ]; do
    case "$1" in
        --iterations) iterations="$2"; shift 2 ;;
        --runs) runs="$2"; shift 2 ;;
        --engines) engines="$2"; shift 2 ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "coremark.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done

(cd "$ROOT" && cargo run -q -p xtask -- coremark --iterations "$iterations" --native) >&2
a64="$ROOT/target/guests/coremark"
x86="$ROOT/target/bench/coremark-native"

run_once() {
    local cmd=() env_args=()
    case "$1" in
        native) cmd=("$x86") ;;
        qemu) cmd=(qemu-aarch64 "$a64") ;;
        t0) cmd=("$ROX" run --engine interp "$a64") ;;
        t1) cmd=("$ROX" run "$a64"); env_args=(ROX_JIT=1) ;;
        t2) cmd=("$ROX" run "$a64"); env_args=(ROX_T2=1) ;;
        *) echo "coremark.sh: unknown engine $1" >&2; exit 2 ;;
    esac
    local start end out
    start=$(date +%s%N)
    out=$(env "${env_args[@]}" "${cmd[@]}" 2>/dev/null)
    end=$(date +%s%N)
    printf '%s %s\n' $(( (end - start) / 1000000 )) \
        "$(printf '%s\n' "$out" | sed -n 's/.*crcfinal *: *\(0x[0-9a-f]*\).*/\1/p')"
}

declare -A MS CRC
IFS=',' read -r -a list <<< "$engines"
status=0
for engine in "${list[@]}"; do
    times=()
    for _ in $(seq "$runs"); do
        read -r ms crc < <(run_once "$engine")
        times+=("$ms")
        CRC[$engine]="$crc"
    done
    MS[$engine]=$(printf '%s\n' "${times[@]}" | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
    printf '  %-6s %8s ms crc %s\n' "$engine" "${MS[$engine]}" "${CRC[$engine]}" >&2
done

reference="${CRC[native]:-${CRC[qemu]:-}}"
printf '\n%-7s %10s %8s %8s %8s\n' engine "ms" "%nat" "x qemu" crc
for engine in "${list[@]}"; do
    nat="-"; xq="-"
    [ -n "${MS[native]:-}" ] && nat=$(awk -v n="${MS[native]}" -v e="${MS[$engine]}" 'BEGIN { printf "%.1f%%", 100 * n / e }')
    [ -n "${MS[qemu]:-}" ] && xq=$(awk -v q="${MS[qemu]}" -v e="${MS[$engine]}" 'BEGIN { printf "%.2fx", q / e }')
    mark="${CRC[$engine]}"
    if [ "${CRC[$engine]}" != "$reference" ]; then
        mark="MISMATCH (${CRC[$engine]:-none})"
        status=1
    fi
    printf '%-7s %10s %8s %8s %8s\n' "$engine" "${MS[$engine]}" "$nat" "$xq" "$mark"
done
exit $status
