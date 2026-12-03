#!/usr/bin/env bash
# The rox "% of native" suite: benchmarks/suite/*.c built from one source for the host
# (native x86-64) and the guest (aarch64), run under native / qemu-aarch64 / rox T1 / rox T2
# (and optionally T0), with medians, checksum agreement and a geomean row.
#
#   tools/bench/suite.sh                       # default: native,qemu,t1,t2, 3 runs
#   tools/bench/suite.sh --runs 5 --only lz77,sort
#   tools/bench/suite.sh --engines native,t0 --scale 1   # T0 is slow: shrink the workloads
#   tools/bench/suite.sh --timeout 60          # per-run limit in seconds (default 10)
#
# Every engine's checksum must equal the native one; a mismatch, a crash or a timeout is
# reported in the table (MISMATCH / FAIL / TIMEOUT) and makes the script exit 1. A run slower
# than --slow seconds (default 2) is not repeated, so a pathological case costs one run; such
# medians are marked with '*'. % native = native time / engine time; x qemu = qemu time /
# engine time; the geomean row covers the workloads every listed engine completed.
set -euo pipefail
# Measure the translator, not the on-disk code cache (on by default): ROX_CODE_CACHE=1 to include it.
export ROX_CODE_CACHE="${ROX_CODE_CACHE:-0}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/benchmarks/suite"
OUT="$ROOT/target/suite"
ROX="${ROX:-$ROOT/target/debug/rox}"
CC_GUEST="${CC_GUEST:-aarch64-linux-gnu-gcc}"
CC_HOST="${CC_HOST:-gcc}"
CFLAGS="${SUITE_CFLAGS:--O2 -static -ffp-contract=off -Wall -Wextra}"

runs=3
engines="native,qemu,t1,t2"
only=""
scale=""
timeout_s=10
slow_s=2

while [ $# -gt 0 ]; do
    case "$1" in
        --runs) runs="$2"; shift 2 ;;
        --engines) engines="$2"; shift 2 ;;
        --only) only="$2"; shift 2 ;;
        --scale) scale="$2"; shift 2 ;;
        --timeout) timeout_s="$2"; shift 2 ;;
        --slow) slow_s="$2"; shift 2 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "suite.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done

workloads=()
for file in "$SRC"/*.c; do
    name="$(basename "$file" .c)"
    if [ -n "$only" ] && [[ ",$only," != *",$name,"* ]]; then
        continue
    fi
    workloads+=("$name")
done
[ ${#workloads[@]} -gt 0 ] || { echo "suite.sh: no workloads selected" >&2; exit 2; }
IFS=',' read -r -a engine_list <<< "$engines"

# Build both variants when the source (or the shared header) is newer than the binary, or the
# flags changed since the last build.
mkdir -p "$OUT"
if [ "$(cat "$OUT/.cflags" 2>/dev/null)" != "$CFLAGS" ]; then
    rm -f "$OUT"/*_x86 "$OUT"/*_a64
    printf '%s' "$CFLAGS" > "$OUT/.cflags"
fi
for name in "${workloads[@]}"; do
    for variant in x86 a64; do
        bin="$OUT/${name}_$variant"
        if [ ! -x "$bin" ] || [ "$SRC/$name.c" -nt "$bin" ] || [ "$SRC/bench.h" -nt "$bin" ]; then
            cc="$CC_HOST"
            [ "$variant" = a64 ] && cc="$CC_GUEST"
            # shellcheck disable=SC2086
            "$cc" $CFLAGS -o "$bin" "$SRC/$name.c"
        fi
    done
done
for engine in "${engine_list[@]}"; do
    case "$engine" in
        t0|t1|t2) [ -x "$ROX" ] || { echo "suite.sh: $ROX missing (cargo build -p rox-cli)" >&2; exit 2; } ;;
        qemu) command -v qemu-aarch64 >/dev/null || { echo "suite.sh: qemu-aarch64 not installed" >&2; exit 2; } ;;
        native) ;;
        *) echo "suite.sh: unknown engine $engine" >&2; exit 2 ;;
    esac
done

# One run: prints "<ms> <checksum-or-status>".
run_once() {
    local engine="$1" name="$2" bin cmd=() env_args=() out status start end
    bin="$OUT/${name}_a64"
    case "$engine" in
        native) cmd=("$OUT/${name}_x86") ;;
        qemu) cmd=(qemu-aarch64 "$bin") ;;
        t0) cmd=("$ROX" run --engine interp "$bin") ;;
        t1) cmd=("$ROX" run "$bin"); env_args=(ROX_JIT=1) ;;
        t2) cmd=("$ROX" run "$bin"); env_args=(ROX_T2=1) ;;
    esac
    [ -n "$scale" ] && cmd+=("$scale")
    start=$(date +%s%N)
    set +e
    # Keep stderr so a crash or an unexpected exit can be diagnosed; it is deleted on success.
    local err="$OUT/logs/${name}-${engine}.err"
    mkdir -p "$OUT/logs"
    out=$(env "${env_args[@]}" timeout "$timeout_s" "${cmd[@]}" 2>"$err")
    status=$?
    set -e
    end=$(date +%s%N)
    local ms=$(( (end - start) / 1000000 ))
    if [ $status -eq 124 ]; then
        echo "suite: $name/$engine timed out; stderr kept in $err" >&2
        echo "$ms TIMEOUT"
    elif [ $status -ne 0 ]; then
        cp "$err" "$err.$(date +%s%N)"
        echo "suite: $name/$engine exited $status; stderr kept in $err.*" >&2
        echo "$ms FAIL"
    else
        rm -f "$err"
        local sum
        sum=$(printf '%s\n' "$out" | sed -n 's/.* checksum: \([0-9a-f]*\)$/\1/p' | tail -1)
        echo "$ms ${sum:-FAIL}"
    fi
}

declare -A TIME STATUS
failed=0
for name in "${workloads[@]}"; do
    reference=""
    for engine in "${engine_list[@]}"; do
        times=()
        result=""
        mark=""
        for ((i = 0; i < runs; i++)); do
            read -r ms sum < <(run_once "$engine" "$name")
            if [[ ! "$sum" =~ ^[0-9a-f]+$ ]]; then
                result="$sum"
                times=("$ms")
                break
            fi
            if [ "$engine" = native ] || [ -z "$reference" ]; then
                reference="${reference:-$sum}"
            fi
            if [ "$sum" != "$reference" ]; then
                result="MISMATCH"
                times=("$ms")
                break
            fi
            times+=("$ms")
            if [ "$ms" -gt $((slow_s * 1000)) ]; then
                mark="*"
                break
            fi
        done
        median=$(printf '%s\n' "${times[@]}" | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
        TIME["$name/$engine"]="$median"
        STATUS["$name/$engine"]="${result:-ok}$mark"
        [ -n "$result" ] && failed=1
        printf '  %-8s %-6s %7s ms %s\n' "$name" "$engine" "$median" "${result:-$reference}" >&2
    done
done

# The table.
printf '\n%-9s' workload
for engine in "${engine_list[@]}"; do
    case "$engine" in
        native) printf ' %10s' "native ms" ;;
        qemu) printf ' %10s %7s' "qemu ms" "%nat" ;;
        *) printf ' %10s %7s %7s' "$engine ms" "%nat" "x qemu" ;;
    esac
done
printf '\n'
declare -A LOGSUM
complete=0
for name in "${workloads[@]}"; do
    all_ok=1
    for engine in "${engine_list[@]}"; do
        [[ "${STATUS[$name/$engine]}" == ok* ]] || all_ok=0
    done
    printf '%-9s' "$name"
    native="${TIME[$name/native]:-}"
    qemu="${TIME[$name/qemu]:-}"
    for engine in "${engine_list[@]}"; do
        status="${STATUS[$name/$engine]}"
        t="${TIME[$name/$engine]}"
        mark=""
        [[ "$status" == *'*' ]] && mark="*"
        if [[ "$status" != ok* ]]; then
            case "$engine" in
                native) printf ' %10s' "${status%\*}" ;;
                qemu) printf ' %10s %7s' "${status%\*}" "-" ;;
                *) printf ' %10s %7s %7s' "${status%\*}" "-" "-" ;;
            esac
            continue
        fi
        case "$engine" in
            native) printf ' %10s' "$t" ;;
            qemu)
                printf ' %10s %7s' "$t$mark" "$(awk -v n="$native" -v e="$t" 'BEGIN { if (n == "" || n == 0) print "-"; else printf "%.1f%%", 100 * n / e }')" ;;
            *)
                printf ' %10s %7s %7s' "$t$mark" \
                    "$(awk -v n="$native" -v e="$t" 'BEGIN { if (n == "" || n == 0) print "-"; else printf "%.1f%%", 100 * n / e }')" \
                    "$(awk -v q="$qemu" -v e="$t" 'BEGIN { if (q == "" || q == 0) print "-"; else printf "%.2fx", q / e }')" ;;
        esac
        if [ $all_ok -eq 1 ]; then
            LOGSUM["$engine"]=$(awk -v s="${LOGSUM[$engine]:-0}" -v t="$t" 'BEGIN { printf "%.12f", s + log(t) }')
        fi
    done
    printf '\n'
    [ $all_ok -eq 1 ] && complete=$((complete + 1))
done
printf '%-9s' "geomean"
if [ $complete -gt 0 ]; then
    gm() { awk -v s="${LOGSUM[$1]}" -v n="$complete" 'BEGIN { printf "%.0f", exp(s / n) }'; }
    native_gm=""
    qemu_gm=""
    for engine in "${engine_list[@]}"; do
        [ "$engine" = native ] && native_gm=$(gm native)
        [ "$engine" = qemu ] && qemu_gm=$(gm qemu)
    done
    for engine in "${engine_list[@]}"; do
        g=$(gm "$engine")
        case "$engine" in
            native) printf ' %10s' "$g" ;;
            qemu) printf ' %10s %7s' "$g" "$(awk -v n="$native_gm" -v e="$g" 'BEGIN { if (n == "") print "-"; else printf "%.1f%%", 100 * n / e }')" ;;
            *) printf ' %10s %7s %7s' "$g" \
                "$(awk -v n="$native_gm" -v e="$g" 'BEGIN { if (n == "") print "-"; else printf "%.1f%%", 100 * n / e }')" \
                "$(awk -v q="$qemu_gm" -v e="$g" 'BEGIN { if (q == "") print "-"; else printf "%.2fx", q / e }')" ;;
        esac
    done
    printf '   (%d of %d workloads completed on every engine)\n' "$complete" "${#workloads[@]}"
else
    printf '   (no workload completed on every engine)\n'
fi
exit $failed
