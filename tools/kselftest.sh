#!/usr/bin/env bash
# Bounded arm64 kernel selftest (kselftest) subset for rox linux-user T0/T1.
#
# This harness:
#   1. downloads and verifies a pinned Linux source tarball into target/kselftest
#      (the extracted tree is gitignored and never committed),
#   2. installs its arm64 UAPI headers and cross-builds the arm64 abi, fp and
#      signal kselftests as static binaries with aarch64-linux-gnu-gcc,
#   3. runs every selected binary under qemu-aarch64 -cpu max, rox T0
#      (--persona=max) and rox T1 (ROX_JIT=1 --persona=max),
#   4. parses kselftest TAP / "# Totals:" output into PASS/FAIL/SKIP and writes
#      target/kselftest/results.tsv,
#   5. prints per-suite counts and the per-test table.
#
# Usage: ./tools/kselftest.sh [--rebuild] [--suite=signal|fp|abi|all] [--list]
#   --rebuild       remove the extracted tree and build directory first
#   --suite=...     only build/run the named suite (default: all)
#   --list          print the selected tests and exit
#
# Environment:
#   ROX_KSFT_TIMEOUT       per-binary timeout in seconds (default 15)
#   ROX_KSFT_BUILD_TIMEOUT overall build timeout in seconds (default 1200)
#   ROX_KSFT_PERSONA       rox persona used for T0/T1 (default max)
#   ROX_KSFT_STRICT=1      exit nonzero if T0/T1 has FAIL/TIMEOUT/CRASH/ERROR
#   ROX_KSFT_SUITES        comma/space separated subset (default all)
#
# Missing cross tools are reported as SKIP with exit status 0. A build failure
# for one suite marks that suite SKIPPED and continues with the others; if no
# suite builds, the harness exits 1 with the build logs named.

set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

LINUX_VERSION=6.18
LINUX_SHA256=9106a4605da9e31ff17659d958782b815f9591ab308d03b0ee21aad6c7dced4b
LINUX_URL="https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-$LINUX_VERSION.tar.xz"
KS_DIR="target/kselftest"
SRC="$KS_DIR/linux-$LINUX_VERSION"
TARBALL="$KS_DIR/linux-$LINUX_VERSION.tar.xz"
BUILD_DIR="$KS_DIR/build"
LOG_DIR="$KS_DIR/logs"
RUN_DIR="$KS_DIR/run"
ROX="target/debug/rox"
PERSONA=${ROX_KSFT_PERSONA:-max}
TEST_TIMEOUT=${ROX_KSFT_TIMEOUT:-15}
BUILD_TIMEOUT=${ROX_KSFT_BUILD_TIMEOUT:-1200}
STRICT=${ROX_KSFT_STRICT:-0}
JOBS=$(command -v nproc >/dev/null 2>&1 && nproc || echo 4)
DO_REBUILD=0
LIST=0
SUITES=${ROX_KSFT_SUITES:-all}

for arg in "$@"; do
    case "$arg" in
        --rebuild) DO_REBUILD=1 ;;
        --suite=*) SUITES=$(printf '%s' "$arg" | cut -d= -f2-) ;;
        --suite) echo "kselftest: use --suite=<name>" >&2; exit 2 ;;
        --list) LIST=1 ;;
        -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
        *) echo "kselftest: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

case "$SUITES" in
    all|"") SUITES="signal fp abi" ;;
esac
SUITES=$(printf '%s' "$SUITES" | tr ',' ' ')
for suite in $SUITES; do
    case "$suite" in
        abi|fp|signal) ;;
        *) echo "kselftest: unknown suite: $suite (use abi, fp, signal or all)" >&2; exit 2 ;;
    esac
done

# A bounded selection from tools/testing/selftests/arm64. The signal testcases
# are one binary each; the fp selection skips the infinite stress loops
# (fp-stress, fpsimd-stress, sve-stress, ssve-stress, za-stress, zt-test) and
# the benchmark helpers (fp-pidbench, vlset), which do not produce a pass/fail
# result. qemu-aarch64 8.2.2 also SIGILLs on zt-test because it has no ZT0.
SIGNAL_TESTS="
fake_sigreturn_bad_magic
fake_sigreturn_bad_size
fake_sigreturn_bad_size_for_magic0
fake_sigreturn_duplicated_fpsimd
fake_sigreturn_misaligned_sp
fake_sigreturn_missing_fpsimd
fake_sigreturn_sme_change_vl
fake_sigreturn_sve_change_vl
fpmr_siginfo
gcs_exception_fault
gcs_frame
gcs_write_fault
mangle_pstate_invalid_compat_toggle
mangle_pstate_invalid_daif_bits
mangle_pstate_invalid_mode_el1h
mangle_pstate_invalid_mode_el1t
mangle_pstate_invalid_mode_el2h
mangle_pstate_invalid_mode_el2t
mangle_pstate_invalid_mode_el3h
mangle_pstate_invalid_mode_el3t
poe_siginfo
sme_trap_no_sm
sme_trap_non_streaming
sme_trap_za
sme_vl
ssve_regs
ssve_za_regs
sve_regs
sve_vl
tpidr2_restore
tpidr2_siginfo
za_no_regs
za_regs
zt_no_regs
zt_regs
"
FP_TESTS="
fp-ptrace
sve-ptrace
sve-probe-vls
za-ptrace
zt-ptrace
vec-syscfg
rdvl-sve
rdvl-sme
za-fork
"
ABI_TESTS="
hwcap
ptrace
syscall-abi
tpidr2
"

if [ "$LIST" = "1" ]; then
    set -- $SIGNAL_TESTS
    echo "signal $# tests"
    printf '  %s\n' "$@"
    set -- $FP_TESTS
    echo "fp $# tests"
    printf '  %s\n' "$@"
    set -- $ABI_TESTS
    echo "abi $# tests"
    printf '  %s\n' "$@"
    exit 0
fi

die() {
    echo "kselftest: $*" >&2
    exit 1
}

skip() {
    echo "kselftest: SKIP: $*"
    exit 0
}

# --- prerequisites ---------------------------------------------------------
# The harness is optional evidence, like tools/ltp.sh: missing cross tools are
# a clean skip, never a failure of the tree.
missing=""
for tool in sha256sum tar xz make aarch64-linux-gnu-gcc qemu-aarch64 timeout cargo; do
    command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"
done
if [ ! -f "$TARBALL" ]; then
    command -v curl >/dev/null 2>&1 || missing="$missing curl"
fi
[ -z "$missing" ] || skip "missing required tool(s):$missing"

mkdir -p "$KS_DIR" "$LOG_DIR/qemu" "$LOG_DIR/T0" "$LOG_DIR/T1" "$RUN_DIR"

echo "kselftest: pinned Linux $LINUX_VERSION ($LINUX_SHA256)"
echo "kselftest: suites: $SUITES; persona: $PERSONA; timeout: ${TEST_TIMEOUT}s"

# --- fetch -----------------------------------------------------------------
if [ ! -f "$TARBALL" ]; then
    echo "kselftest: downloading $LINUX_URL"
    curl -fL --retry 2 --connect-timeout 20 --max-time 900 -o "$TARBALL.tmp" "$LINUX_URL" \
        || skip "download failed (offline?)"
    mv "$TARBALL.tmp" "$TARBALL"
fi

got_sha=$(sha256sum "$TARBALL" | awk '{print $1}')
[ "$got_sha" = "$LINUX_SHA256" ] || die "tarball sha256 mismatch: $got_sha"

if [ "$DO_REBUILD" = "1" ]; then
    echo "kselftest: --rebuild: removing $SRC and $BUILD_DIR"
    rm -rf "$SRC" "$BUILD_DIR"
fi

if [ ! -d "$SRC" ]; then
    echo "kselftest: extracting $TARBALL"
    tar -xJf "$TARBALL" -C "$KS_DIR" || die "extract failed"
fi

BUILD_DEADLINE=$((SECONDS + BUILD_TIMEOUT))

# --- kernel UAPI headers ----------------------------------------------------
# The selftests use kernel definitions that are newer than the host cross
# libc, so install the pinned tree's arm64 headers in-tree. lib.mk looks for
# them at $(top_srcdir)/usr/include; we also pass the path explicitly because
# some sub-Makefiles (abi, signal) do not add $(KHDR_INCLUDES) themselves.
if [ ! -f "$SRC/usr/include/asm/sigcontext.h" ]; then
    echo "kselftest: installing arm64 UAPI headers"
    remaining=$((BUILD_DEADLINE - SECONDS))
    [ "$remaining" -gt 0 ] || die "build time budget exhausted before headers_install"
    timeout "$remaining" make -C "$SRC" ARCH=arm64 headers_install > "$KS_DIR/headers.log" 2>&1 \
        || die "headers_install failed; see $KS_DIR/headers.log"
fi

# --- build -----------------------------------------------------------------
KHDR_INCLUDES="-isystem $root/$SRC/usr/include"
BUILD_SIG="linux-$LINUX_VERSION cc=aarch64-linux-gnu-gcc-static headers=$LINUX_VERSION suites=$SUITES"
if [ "$(cat "$BUILD_DIR/.signature" 2>/dev/null)" != "$BUILD_SIG" ]; then
    rm -rf "$BUILD_DIR"
    # signal's Makefile writes each testcase binary into the source directory
    # and then copies it to OUTPUT; remove stale binaries so the static link
    # flags are actually applied on a rebuild.
    find "$SRC/tools/testing/selftests/arm64/signal/testcases" -maxdepth 1 -type f \
        ! -name '*.c' ! -name '*.h' ! -name '*.S' -delete 2>/dev/null || true
fi
mkdir -p "$BUILD_DIR"

built="$KS_DIR/built.txt"
: > "$built"
build_ok=1
for suite in $SUITES; do
    case "$suite" in
        abi|fp|signal) ;;
        *) die "unknown suite: $suite (use abi, fp, signal or all)" ;;
    esac
    log="$KS_DIR/build-$suite.log"
    remaining=$((BUILD_DEADLINE - SECONDS))
    if [ "$remaining" -le 0 ]; then
        echo "kselftest: WARNING: overall build timeout reached before $suite" >&2
        build_ok=0
        break
    fi
    echo "kselftest: building arm64 $suite tests"
    if ! timeout "$remaining" make -C "$SRC/tools/testing/selftests/arm64" \
            OUTPUT="$root/$BUILD_DIR" ARCH=arm64 ARM64_SUBTARGETS="$suite" \
            CC="aarch64-linux-gnu-gcc -static" \
            USERCFLAGS="$KHDR_INCLUDES" KHDR_INCLUDES="$KHDR_INCLUDES" \
            -j"$JOBS" > "$log" 2>&1; then
        echo "kselftest: WARNING: $suite build failed; see $log" >&2
        tail -n 5 "$log" >&2
        build_ok=0
        continue
    fi
    printf '%s\n' "$suite" >> "$built"
done

[ -s "$built" ] || die "no kselftest suite built; see $KS_DIR/build-*.log"
[ "$build_ok" = "1" ] && printf '%s\n' "$BUILD_SIG" > "$BUILD_DIR/.signature"

# --- run -------------------------------------------------------------------
classify() {
    local log="$1" rc="$2" clean tp=0 tf=0 ts=0 te=0
    local notok=0 oks=0 okskip=0 totals="" first_bad=""
    clean=$(mktemp)
    sed -e 's/\x1b\[[0-9;]*m//g' -e 's/\r//g' "$log" > "$clean" 2>/dev/null || true
    notok=$(grep -cE '^not ok( |$)' "$clean" 2>/dev/null || true)
    oks=$(grep -cE '^ok( |$)' "$clean" 2>/dev/null || true)
    okskip=$(grep -cE '^ok( |$).*# SKIP' "$clean" 2>/dev/null || true)
    totals=$(grep -E '^# Totals:' "$clean" | tail -1)
    first_bad=$(grep -m1 -E '^not ok( |$)|^Bail out!|FAILED Testcase|^==>> completed\. FAIL' "$clean" | cut -c1-110)
    if [ -n "$totals" ]; then
        tp=$(printf '%s\n' "$totals" | sed -n 's/.* pass:\([0-9]*\).*/\1/p')
        tf=$(printf '%s\n' "$totals" | sed -n 's/.* fail:\([0-9]*\).*/\1/p')
        ts=$(printf '%s\n' "$totals" | sed -n 's/.* skip:\([0-9]*\).*/\1/p')
        te=$(printf '%s\n' "$totals" | sed -n 's/.* error:\([0-9]*\).*/\1/p')
        [ -n "$tp" ] || tp=0
        [ -n "$tf" ] || tf=0
        [ -n "$ts" ] || ts=0
        [ -n "$te" ] || te=0
    fi
    REASON=""
    if [ "$rc" = "124" ] || [ "$rc" = "137" ]; then
        STATUS=TIMEOUT
        REASON="timed out after ${TEST_TIMEOUT}s"
    elif grep -q '==>> completed\. SKIP' "$clean"; then
        STATUS=SKIP
        REASON=$(grep -m1 '==>> completed\. SKIP' "$clean")
    elif grep -q '==>> completed\. PASS' "$clean"; then
        STATUS=PASS
    elif grep -q '==>> completed\. FAIL' "$clean"; then
        STATUS=FAIL
        REASON=$first_bad
        [ -n "$REASON" ] || REASON=$(grep -m1 '==>> completed\. FAIL' "$clean")
    elif grep -q '^Bail out!' "$clean"; then
        STATUS=FAIL
        REASON=$(grep -m1 '^Bail out!' "$clean")
    elif [ -n "$totals" ]; then
        if [ "$tf" -gt 0 ] || [ "$te" -gt 0 ]; then
            STATUS=FAIL
            REASON=$first_bad
            [ -n "$REASON" ] || REASON=$totals
        elif [ "$tp" -gt 0 ]; then
            STATUS=PASS
        elif [ "$ts" -gt 0 ]; then
            STATUS=SKIP
            REASON=$totals
        else
            STATUS=ERROR
            REASON="$totals"
        fi
    elif [ "$rc" -ge 128 ]; then
        STATUS=CRASH
        REASON="process exited on signal $((rc - 128)) with no result"
    elif [ "$notok" -gt 0 ]; then
        STATUS=FAIL
        REASON=$first_bad
        [ -n "$REASON" ] || REASON="$notok not ok line(s)"
    elif [ "$oks" -gt 0 ]; then
        if [ "$okskip" -eq "$oks" ]; then
            STATUS=SKIP
            REASON=$(grep -m1 '# SKIP' "$clean" | cut -c1-110)
        else
            STATUS=PASS
        fi
    elif [ "$rc" -eq 0 ]; then
        STATUS=PASS
    else
        STATUS=ERROR
        REASON="no kselftest result line (exit $rc)"
    fi
    REASON=$(printf '%s' "$REASON" | tr '\t' ' ' | cut -c1-110)
    rm -f "$clean"
}

run_engine() {
    local engine="$1" suite="$2" test="$3" bin="$4" log rc
    log="$LOG_DIR/$engine/$suite-$test.log"
    case "$engine" in
        qemu) timeout "$TEST_TIMEOUT" qemu-aarch64 -cpu max "$bin" > "$log" 2>&1 ;;
        T0)   timeout "$TEST_TIMEOUT" env ROX_JIT=0 ROX_T2=0 "$root/$ROX" run --persona="$PERSONA" "$bin" > "$log" 2>&1 ;;
        T1)   timeout "$TEST_TIMEOUT" env ROX_JIT=1 ROX_T2=0 "$root/$ROX" run --persona="$PERSONA" "$bin" > "$log" 2>&1 ;;
    esac
    rc=$?
    classify "$log" "$rc"
}

# Build the run list from the suites that actually built.
runlist="$KS_DIR/runlist.tsv"
: > "$runlist"
while read -r suite; do
    case "$suite" in
        signal) tests=$SIGNAL_TESTS; sub=signal ;;
        fp)     tests=$FP_TESTS;     sub=fp ;;
        abi)    tests=$ABI_TESTS;    sub=abi ;;
        *) continue ;;
    esac
    for test in $tests; do
        bin="$BUILD_DIR/$sub/$test"
        if [ ! -x "$bin" ]; then
            echo "kselftest: WARNING: missing built binary: $suite/$test" >&2
            continue
        fi
        printf '%s\t%s\t%s\n' "$suite" "$test" "$bin" >> "$runlist"
    done
done < "$built"
[ -s "$runlist" ] || die "no test binaries to run"

if ! cargo build -q -p rox-cli; then
    if [ -x "$ROX" ]; then
        echo "kselftest: WARNING: cargo build -p rox-cli failed; using existing $ROX" >&2
    else
        die "cargo build -p rox-cli failed and no $ROX binary exists"
    fi
fi

results="$KS_DIR/results.tsv"
printf 'suite\ttest\tqemu\tT0\tT1\tnote\n' > "$results"

echo
echo "== arm64 kselftest subset: qemu -cpu max vs rox --persona=$PERSONA T0/T1 =="
printf '%-9s %-44s %-8s %-8s %-8s %s\n' "suite" "test" "qemu" "T0" "T1" "note"
while IFS=$'\t' read -r suite test bin; do
    run_engine qemu "$suite" "$test" "$bin"; s_q=$STATUS; r_q=$REASON
    run_engine T0 "$suite" "$test" "$bin";   s_0=$STATUS; r_0=$REASON
    run_engine T1 "$suite" "$test" "$bin";   s_1=$STATUS; r_1=$REASON

    note=""
    case "$s_0" in FAIL|TIMEOUT|CRASH|ERROR) note="T0: $r_0" ;; esac
    if [ -z "$note" ]; then
        case "$s_1" in FAIL|TIMEOUT|CRASH|ERROR) note="T1: $r_1" ;; esac
    fi
    if [ -z "$note" ]; then
        case "$s_q" in FAIL|TIMEOUT|CRASH|ERROR) note="qemu: $r_q" ;; esac
    fi
    note=$(printf '%s' "$note" | tr '\t' ' ' | cut -c1-100)
    printf '%-9s %-44s %-8s %-8s %-8s %s\n' "$suite" "$test" "$s_q" "$s_0" "$s_1" "$note"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$suite" "$test" "$s_q" "$s_0" "$s_1" "$note" >> "$results"
done < "$runlist"

# --- summary ---------------------------------------------------------------
summary="$KS_DIR/summary.txt"
{
    printf 'suite\tengine\tpass\tfail\tskip\tother\ttotal\n'
    while read -r suite; do
        for engine in qemu T0 T1; do
            awk -F'\t' -v s="$suite" -v e="$engine" '
                NR > 1 && $1 == s {
                    st = (e == "qemu" ? $3 : (e == "T0" ? $4 : $5))
                    if (st == "PASS") p++
                    else if (st == "FAIL") f++
                    else if (st == "SKIP") k++
                    else o++
                }
                END { printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\n", s, e, p, f, k, o, p+f+k+o }
            ' "$results"
        done
    done < "$built"
} > "$summary"

echo
echo "== summary =="
printf '%-9s %-6s %5s %5s %5s %6s %6s\n' "suite" "engine" "pass" "fail" "skip" "other" "total"
awk -F'\t' 'NR > 1 { printf "%-9s %-6s %5s %5s %5s %6s %6s\n", $1, $2, $3, $4, $5, $6, $7 }' "$summary"

echo
echo "kselftest: results: $results"
echo "kselftest: summary: $summary"
echo "kselftest: logs:    $LOG_DIR"

if [ "$STRICT" = "1" ]; then
    if awk -F'\t' 'NR > 1 && ($4 ~ /^(FAIL|TIMEOUT|CRASH|ERROR)$/ || $5 ~ /^(FAIL|TIMEOUT|CRASH|ERROR)$/) { found=1 } END { exit found ? 0 : 1 }' "$results"; then
        echo "kselftest: strict: a rox tier has FAIL/TIMEOUT/CRASH/ERROR" >&2
        exit 1
    fi
fi
exit 0
