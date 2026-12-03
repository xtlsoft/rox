#!/usr/bin/env bash
# Generate a bounded Berkeley TestFloat corpus and replay it through rox-softfloat.
#
#   ./tools/testfloat.sh                    # 50,000 cases per function and rounding mode
#   ./tools/testfloat.sh --quick            # 8,192 cases per file
#   ./tools/testfloat.sh --cases 46464      # a custom bound
#   ROX_TESTFLOAT_FMA_CASES=20000 ./tools/testfloat.sh
#
# The first run downloads and builds TestFloat/SoftFloat into target/testfloat (pinned commits).
# Vectors, the report and the per-file coverage table are written under target/testfloat.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

cases="${ROX_TESTFLOAT_CASES:-50000}"
fma_cases="${ROX_TESTFLOAT_FMA_CASES:-}"
level="${ROX_TESTFLOAT_LEVEL:-1}"
seed="${ROX_TESTFLOAT_SEED:-1}"
max_report="${ROX_TESTFLOAT_MAX_REPORT:-20}"
dest="${ROX_TESTFLOAT_DIR:-$root/target/testfloat}"
vectors="${ROX_TESTFLOAT_VECTORS:-$dest/vectors}"
report="$dest/report"

while [ $# -gt 0 ]; do
    case "$1" in
        --cases)
            [ $# -ge 2 ] || { echo "testfloat: --cases needs a number" >&2; exit 2; }
            cases="$2"
            shift 2
            ;;
        --fma-cases)
            [ $# -ge 2 ] || { echo "testfloat: --fma-cases needs a number" >&2; exit 2; }
            fma_cases="$2"
            shift 2
            ;;
        --quick)
            cases=8192
            fma_cases=8192
            shift
            ;;
        --help|-h)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "testfloat: unknown argument $1" >&2
            exit 2
            ;;
    esac
done
if [ -z "$fma_cases" ]; then
    fma_cases="$cases"
fi

"$root/tools/fetch-testfloat.sh" || exit 2
gen="$dest/bin/testfloat_gen"
if [ ! -x "$gen" ]; then
    echo "testfloat: $gen is missing" >&2
    exit 2
fi

rm -rf "$vectors"
mkdir -p "$vectors"
{
    echo "source berkeley-softfloat-3 07ebd29db0cfb55723a79fbbffe99103ef38e305"
    echo "source berkeley-testfloat-3 a9c849f1b0eb0264b626d9686ffae167d996e3be"
    echo "generator testfloat_gen sha256 $(sha256sum "$gen" | cut -d' ' -f1)"
    echo "level $level seed $seed cases $cases fma_cases $fma_cases"
    echo "tininess before rounding; FPCR.FZ=0 FPCR.DN=0 for every replay"
    echo "generated $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$vectors/PROVENANCE"

# testfloat_gen rejects -n below the number of level-1 cases for the function (46,464 for f32
# add, 6,133,248 for f32_mulAdd). For those, stream the same bounded prefix through head.
gen_one() {
    local file="$1" count="$2"
    shift 2
    local tmp="$file.tmp" err="$file.err"
    if "$gen" -n "$count" "$@" >"$tmp" 2>"$err"; then
        :
    elif grep -q 'Too few cases' "$err"; then
        rm -f "$tmp"
        # head closes the pipe; disable pipefail so the generator's SIGPIPE is not fatal.
        ( set +o pipefail; "$gen" "$@" 2>/dev/null | head -n "$count" >"$tmp" )
        if [ ! -s "$tmp" ]; then
            echo "testfloat: $file: generator produced no cases" >&2
            cat "$err" >&2
            return 1
        fi
    else
        echo "testfloat: $gen $* failed:" >&2
        cat "$err" >&2
        return 1
    fi
    rm -f "$err"
    mv "$tmp" "$file"
}

modes=(rne rtz rtp rtn)
tf_modes=(rnear_even rminMag rmax rmin)
round_modes=(rne rtz rtp rtn rna)
tf_round_modes=(rnear_even rminMag rmax rmin rnear_maxMag)

arith=(
    f32_add f32_sub f32_mul f32_div f32_sqrt f32_mulAdd
    f64_add f64_sub f64_mul f64_div f64_sqrt f64_mulAdd
)

echo "testfloat: generating F32/F64 arithmetic (cases=$cases, fma=$fma_cases)"
for function in "${arith[@]}"; do
    count="$cases"
    case "$function" in
        *mulAdd) count="$fma_cases" ;;
    esac
    for i in "${!modes[@]}"; do
        tag="${modes[$i]}"
        gen_one "$vectors/$function.$tag.vec" "$count" \
            -level "$level" -seed "$seed" -tininessbefore "-${tf_modes[$i]}" "$function" || exit 2
    done
done

echo "testfloat: generating float/float conversions"
gen_one "$vectors/f32_to_f64.rne.vec" "$cases" \
    -level "$level" -seed "$seed" -tininessbefore -rnear_even f32_to_f64 || exit 2
for i in "${!modes[@]}"; do
    tag="${modes[$i]}"
    gen_one "$vectors/f64_to_f32.$tag.vec" "$cases" \
        -level "$level" -seed "$seed" -tininessbefore "-${tf_modes[$i]}" f64_to_f32 || exit 2
done

echo "testfloat: generating round-to-integral"
for function in f32_roundToInt f64_roundToInt; do
    for i in "${!round_modes[@]}"; do
        tag="${round_modes[$i]}"
        gen_one "$vectors/$function.$tag.vec" "$cases" \
            -level "$level" -seed "$seed" -tininessbefore -notexact \
            "-${tf_round_modes[$i]}" "$function" || exit 2
    done
done

echo "testfloat: generating float-to-integer conversions"
to_int=(
    f32_to_i32 f32_to_i32_r_minMag f32_to_i64 f32_to_i64_r_minMag
    f32_to_ui32 f32_to_ui32_r_minMag f32_to_ui64 f32_to_ui64_r_minMag
    f64_to_i32 f64_to_i32_r_minMag f64_to_i64 f64_to_i64_r_minMag
    f64_to_ui32 f64_to_ui32_r_minMag f64_to_ui64 f64_to_ui64_r_minMag
)
for function in "${to_int[@]}"; do
    # -exact asks TestFloat to expect FPSR.IXC; AArch64 conversions set it when inexact.
    # The _r_minMag table entries are rejected by testfloat_gen's option validation, so generate
    # the same vectors through the rounding-mode-parameterised name instead: f32_to_i32 with
    # -rminMag is exactly the _r_minMag conversion.
    genfunction="$function"
    tag="rne"
    roundopt="-rnear_even"
    case "$function" in
        *_r_minMag)
            genfunction="${function%_r_minMag}"
            tag="rtz"
            roundopt="-rminMag"
            ;;
    esac
    gen_one "$vectors/$function.$tag.vec" "$cases" \
        -level "$level" -seed "$seed" -tininessbefore -exact "$roundopt" "$genfunction" || exit 2
done

echo "testfloat: generating integer-to-float conversions"
from_int=(i32_to_f32 i64_to_f32 ui32_to_f32 ui64_to_f32 i32_to_f64 i64_to_f64 ui32_to_f64 ui64_to_f64)
for function in "${from_int[@]}"; do
    for i in "${!modes[@]}"; do
        tag="${modes[$i]}"
        gen_one "$vectors/$function.$tag.vec" "$cases" \
            -level "$level" -seed "$seed" -tininessbefore "-${tf_modes[$i]}" "$function" || exit 2
    done
done

echo "testfloat: replaying $(find "$vectors" -name '*.vec' | wc -l) vector files through rox-softfloat"
cargo build -q -p rox-difftest --bin rox-testfloat || exit 2
"$root/target/debug/rox-testfloat" --vectors "$vectors" --out "$report" --max-report "$max_report"
code=$?
echo "testfloat: report $report/report.json, coverage $report/coverage.csv"
if [ "$code" -eq 0 ]; then
    echo "testfloat: all cases matched"
else
    echo "testfloat: mismatches reported; see $report/mismatches.txt" >&2
fi
exit "$code"
