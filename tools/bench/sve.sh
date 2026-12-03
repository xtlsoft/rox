#!/usr/bin/env bash
# The SVE workload: benchmarks/sve/kernels.c, auto-vectorised for SVE (guest) and AVX2
# (native), run under native / qemu-aarch64 (-cpu max at the same VL) / rox T1 / rox T2 with
# --persona=sve, with medians and checksum agreement.
#
#   tools/bench/sve.sh                    # 3 runs, 5000 rounds, VL 256
#   tools/bench/sve.sh --runs 5 --rounds 20000 --vl 512 --engines native,qemu,t1
#
# Every engine's checksum must equal the native one; a mismatch, crash or timeout is reported
# and makes the script exit 1.
set -euo pipefail
# Measure the translator, not the on-disk code cache (on by default): ROX_CODE_CACHE=1 to include it.
export ROX_CODE_CACHE="${ROX_CODE_CACHE:-0}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/target/sve"
ROX="${ROX:-$ROOT/target/debug/rox}"
runs=3
rounds=5000
vl=256
engines="native,qemu,t1,t2"
timeout_s=60

while [ $# -gt 0 ]; do
    case "$1" in
        --runs) runs="$2"; shift 2 ;;
        --rounds) rounds="$2"; shift 2 ;;
        --vl) vl="$2"; shift 2 ;;
        --engines) engines="$2"; shift 2 ;;
        --timeout) timeout_s="$2"; shift 2 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "sve.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$OUT"
src="$ROOT/benchmarks/sve/kernels.c"
a64="$OUT/kernels_a64"
x86="$OUT/kernels_x86"
if [ ! -x "$a64" ] || [ "$src" -nt "$a64" ]; then
    aarch64-linux-gnu-gcc -O3 -march=armv8-a+sve -ffp-contract=off -static -o "$a64" "$src"
fi
if [ ! -x "$x86" ] || [ "$src" -nt "$x86" ]; then
    gcc -O3 -march=native -ffp-contract=off -o "$x86" "$src"
fi

run_once() {
    local engine="$1" cmd=() start end out status
    case "$engine" in
        native) cmd=("$x86" "$rounds") ;;
        qemu) cmd=(qemu-aarch64 -cpu "max,sve-default-vector-length=$((vl / 8))" "$a64" "$rounds") ;;
        t1) cmd=(env ROX_JIT=1 "ROX_SVE_VL=$vl" "$ROX" run --persona=sve "$a64" "$rounds") ;;
        t2) cmd=(env ROX_T2=1 "ROX_SVE_VL=$vl" "$ROX" run --persona=sve "$a64" "$rounds") ;;
        t0) cmd=(env "ROX_SVE_VL=$vl" "$ROX" run --engine interp --persona=sve "$a64" "$rounds") ;;
        *) echo "sve.sh: unknown engine $engine" >&2; exit 2 ;;
    esac
    start=$(date +%s%N)
    set +e
    out=$(timeout "$timeout_s" "${cmd[@]}" 2>/dev/null)
    status=$?
    set -e
    end=$(date +%s%N)
    if [ $status -eq 124 ]; then out=TIMEOUT; elif [ $status -ne 0 ]; then out=FAIL; fi
    echo "$(( (end - start) / 1000000 )) ${out##* }"
}

declare -A TIME SUM
fail=0
IFS=',' read -r -a engine_list <<< "$engines"
for engine in "${engine_list[@]}"; do
    times=()
    for _ in $(seq "$runs"); do
        read -r ms sum <<< "$(run_once "$engine")"
        times+=("$ms")
        SUM[$engine]="$sum"
    done
    TIME[$engine]=$(printf '%s\n' "${times[@]}" | sort -n | sed -n "$(( (runs + 1) / 2 ))p")
    printf '  %-7s %8s ms  %s\n' "$engine" "${TIME[$engine]}" "${SUM[$engine]}"
done

reference="${SUM[native]:-${SUM[${engine_list[0]}]}}"
printf '\nsve kernels, %s rounds, VL %s\n%-8s %10s %9s %8s\n' "$rounds" "$vl" engine ms '%native' 'x qemu'
for engine in "${engine_list[@]}"; do
    nat="-"; xq="-"
    [ -n "${TIME[native]:-}" ] && nat=$(awk -v a="${TIME[native]}" -v b="${TIME[$engine]}" 'BEGIN{printf "%.1f%%", 100*a/b}')
    [ -n "${TIME[qemu]:-}" ] && xq=$(awk -v a="${TIME[qemu]}" -v b="${TIME[$engine]}" 'BEGIN{printf "%.2fx", a/b}')
    status=""
    if [ "${SUM[$engine]}" != "$reference" ]; then status=" MISMATCH (${SUM[$engine]})"; fail=1; fi
    printf '%-8s %10s %9s %8s%s\n' "$engine" "${TIME[$engine]}" "$nat" "$xq" "$status"
done
exit $fail
