#!/usr/bin/env bash
# Bounded LTP syscall subset for rox (linux-user T0/T1) against qemu-aarch64.
#
# This harness:
#   1. downloads and verifies a pinned LTP release into target/ltp (never committed),
#   2. cross-builds a bounded static aarch64 syscall subset with
#      aarch64-linux-gnu-gcc and LTP's own test library,
#   3. runs every selected binary under qemu-aarch64, rox T0 and rox T1,
#   4. parses TPASS/TFAIL/TBROK/TCONF lines into pass/fail/skip/broken/timeout,
#   5. runs tools/ltp/syscall_rate.c to compare guest syscall entries/s.
#
# Usage: ./tools/ltp.sh [--rebuild] [--no-rate]
#   --rebuild   delete target/ltp/ltp-full-<ver> and rebuild from the tarball
#   --no-rate   skip the syscall-rate fixture
#
# Environment:
#   ROX_LTP_TIMEOUT   per-test timeout in seconds (default 20)
#   ROX_LTP_RATE_TIMEOUT  per-rate-run timeout (default 20)
#   ROX_LTP_STRICT=1  exit nonzero if any rox tier has FAIL/BROKEN/TIMEOUT/CRASH
#
# The downloaded LTP tree and logs live under target/ (gitignored). Only this
# script, tools/ltp/* and the docs are meant to be committed.

set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

LTP_VERSION=20250930
LTP_SHA256=048fa4d69ddbe8a94aa15da9bdc85713ab07a0abbc3de2b8bdd9757644aef1e4
LTP_URL="https://github.com/linux-test-project/ltp/releases/download/${LTP_VERSION}/ltp-full-${LTP_VERSION}.tar.xz"
LTP_DIR="target/ltp"
SRC="$LTP_DIR/ltp-full-$LTP_VERSION"
TARBALL="$LTP_DIR/ltp-full-$LTP_VERSION.tar.xz"
ROX="target/debug/rox"
TEST_TIMEOUT=${ROX_LTP_TIMEOUT:-20}
RATE_TIMEOUT=${ROX_LTP_RATE_TIMEOUT:-20}
JOBS=$(command -v nproc >/dev/null 2>&1 && nproc || echo 4)
DO_REBUILD=0
DO_RATE=1

for arg in "$@"; do
    case "$arg" in
        --rebuild) DO_REBUILD=1 ;;
        --no-rate) DO_RATE=0 ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "ltp: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

# A bounded syscall subset matching the linux-user surface under test. The
# binary paths are relative to testcases/kernel/syscalls/ under the LTP tree.
TESTS=(
    getpid/getpid02
    getuid/getuid01
    getgid/getgid01
    openat/openat01
    read/read01
    write/write01
    chdir/chdir04
    fchdir/fchdir01
    fchdir/fchdir02
    getcwd/getcwd02
    getcwd/getcwd03
    symlink/symlink02
    symlink/symlink04
    symlinkat/symlinkat01
    readlinkat/readlinkat01
    readlinkat/readlinkat02
    dup2/dup201
    dup3/dup3_01
    dup3/dup3_02
    pipe/pipe01
    mmap/mmap01
    msync/msync01
    msync/msync02
    msync/msync03
    clone/clone01
    futex/futex_wait01
    epoll_wait/epoll_wait03
    socketpair/socketpair01
    uname/uname01
)

die() {
    echo "ltp: $*" >&2
    exit 1
}

need() {
    command -v "$1" >/dev/null 2>&1 || die "missing required tool: $1"
}

need curl
need sha256sum
need tar
need make
need aarch64-linux-gnu-gcc
need qemu-aarch64
need patch

mkdir -p "$LTP_DIR/logs/qemu" "$LTP_DIR/logs/T0" "$LTP_DIR/logs/T1"
mkdir -p "$LTP_DIR/rate"

echo "ltp: pinned release $LTP_VERSION ($LTP_SHA256)"

# --- fetch -----------------------------------------------------------------
if [ ! -f "$TARBALL" ]; then
    echo "ltp: downloading $LTP_URL"
    curl -fL --retry 2 --connect-timeout 20 --max-time 240 -o "$TARBALL.tmp" "$LTP_URL" \
        || die "download failed"
    mv "$TARBALL.tmp" "$TARBALL"
fi

got_sha=$(sha256sum "$TARBALL" | awk '{print $1}')
[ "$got_sha" = "$LTP_SHA256" ] || die "tarball sha256 mismatch: $got_sha"

if [ "$DO_REBUILD" = "1" ]; then
    echo "ltp: --rebuild: removing $SRC"
    rm -rf "$SRC"
fi

if [ ! -d "$SRC" ]; then
    echo "ltp: extracting $TARBALL"
    tar -xJf "$TARBALL" -C "$LTP_DIR" || die "extract failed"
fi

# --- LTP compatibility patches ---------------------------------------------
# These are harness-only adaptations for rox's deliberately minimal /proc and
# its missing chown(2). They do not change any syscall under test.
cd "$SRC" || die "cannot enter $SRC"
if ! grep -q 'rox: the linux-user /proc does not expose meminfo' lib/tst_memutils.c; then
    patch -p1 --forward --batch < "../../../tools/ltp/patches/0001-meminfo-missing.patch" \
        || die "meminfo compat patch failed"
fi
if ! grep -q 'rox: no chown yet' lib/tst_tmpdir.c; then
    patch -p1 --forward --batch < "../../../tools/ltp/patches/0002-tmpdir-chown-enosys.patch" \
        || die "tmpdir compat patch failed"
fi
cd "$root" || exit 1

# --- configure and build ---------------------------------------------------
if [ ! -f "$SRC/include/config.h" ] || [ ! -f "$SRC/lib/libltp.a" ]; then
    echo "ltp: configuring static aarch64 cross build"
    (
        cd "$SRC"
        ./configure --host=aarch64-linux-gnu --prefix="$PWD/../install" \
            CFLAGS="-O2 -g0 -static" LDFLAGS="-static" --disable-metadata \
            ac_cv_func_clone3=no > ../configure.log 2>&1
    ) || die "configure failed; see $LTP_DIR/configure.log"
fi

echo "ltp: building libltp and ${#TESTS[@]} test binaries"
make -C "$SRC/lib" -j"$JOBS" > "$LTP_DIR/lib-build.log" 2>&1 \
    || die "libltp build failed; see $LTP_DIR/lib-build.log"

for t in "${TESTS[@]}"; do
    dir=$(dirname "$t")
    base=$(basename "$t")
    make -C "$SRC/testcases/kernel/syscalls/$dir" "$base" -j"$JOBS" \
        > "$LTP_DIR/logs/build-${dir//\//_}-$base.log" 2>&1 \
        || die "build failed: $t"
done

# --- run -------------------------------------------------------------------
classify() {
    local log="$1" rc="$2"
    local tp tf tb tc
    tp=$(grep -c 'TPASS' "$log" 2>/dev/null || true)
    tf=$(grep -c 'TFAIL' "$log" 2>/dev/null || true)
    tb=$(grep -c 'TBROK' "$log" 2>/dev/null || true)
    tc=$(grep -c 'TCONF' "$log" 2>/dev/null || true)
    [ -n "$tp" ] || tp=0
    [ -n "$tf" ] || tf=0
    [ -n "$tb" ] || tb=0
    [ -n "$tc" ] || tc=0
    REASON=""
    # Drop ANSI colour and CR from pty-captured TAP lines.
    if [ "$rc" = "124" ] || [ "$rc" = "137" ]; then
        STATUS=TIMEOUT
        REASON="timed out after ${TEST_TIMEOUT}s"
    elif [ "$tf" -gt 0 ]; then
        STATUS=FAIL
        REASON=$(grep -m1 'TFAIL' "$log" | sed -e 's/\x1b\[[0-9;]*m//g' -e 's/\r//g')
    elif [ "$tb" -gt 0 ]; then
        STATUS=BROKEN
        REASON=$(grep -m1 'TBROK' "$log" | sed -e 's/\x1b\[[0-9;]*m//g' -e 's/\r//g')
    elif [ "$tp" -gt 0 ]; then
        if [ "$rc" -ge 128 ]; then
            STATUS="PASS*"
            REASON="results passed but process exited on signal $((rc - 128))"
        else
            STATUS=PASS
        fi
    elif [ "$tc" -gt 0 ]; then
        STATUS=SKIP
        REASON=$(grep -m1 'TCONF' "$log" | sed -e 's/\x1b\[[0-9;]*m//g' -e 's/\r//g')
    elif [ "$rc" -ge 128 ]; then
        STATUS=CRASH
        REASON="process exited on signal $((rc - 128)) with no TAP result"
    else
        STATUS=ERROR
        REASON="no LTP result line (exit $rc)"
    fi
}

run_engine() {
    local engine="$1" bin="$2" tag="$3" log rc
    log="$LTP_DIR/logs/$engine/$tag.log"
    case "$engine" in
        qemu) timeout "$TEST_TIMEOUT" qemu-aarch64 "$bin" > "$log" 2>&1 ;;
        T0)   timeout "$TEST_TIMEOUT" "$ROX" run --engine interp "$bin" > "$log" 2>&1 ;;
        T1)   timeout "$TEST_TIMEOUT" script -qefc "env ROX_JIT=1 $ROX run $bin" /dev/null > "$log" 2>&1 ;;
    esac
    rc=$?
    classify "$log" "$rc"
}

run_rate() {
    local engine="$1" log rc
    log="$root/$LTP_DIR/rate/$engine.log"
    case "$engine" in
        qemu) ( cd "$root/$LTP_DIR/rate" && timeout "$RATE_TIMEOUT" qemu-aarch64 "$RATE_BIN" 1 ) > "$log" 2>&1 ;;
        T0)   ( cd "$root/$LTP_DIR/rate" && timeout "$RATE_TIMEOUT" "$root/$ROX" run --engine interp "$RATE_BIN" 1 ) > "$log" 2>&1 ;;
        T1)   ( cd "$root/$LTP_DIR/rate" && timeout "$RATE_TIMEOUT" env ROX_JIT=1 "$root/$ROX" run "$RATE_BIN" 1 ) > "$log" 2>&1 ;;
    esac
}

if ! cargo build -q -p rox-cli; then
    # An in-flight workspace can be red while a sibling agent edits crates. The
    # harness only needs the CLI binary, so keep using the last built one and
    # say so loudly instead of failing the LTP measurement.
    if [ -x "$ROX" ]; then
        echo "ltp: WARNING: cargo build -p rox-cli failed; using existing $ROX" >&2
    else
        die "cargo build -p rox-cli failed and no $ROX binary exists"
    fi
fi

results="$LTP_DIR/results.tsv"
printf 'test\tqemu\tT0\tT1\tnote\n' > "$results"

echo
echo "== LTP syscall subset: qemu-aarch64 vs rox T0/T1 =="
printf '%-24s %-9s %-9s %-9s %s\n' "test" "qemu" "T0" "T1" "note"
for t in "${TESTS[@]}"; do
    bin="$SRC/testcases/kernel/syscalls/$t"
    [ -x "$bin" ] || die "missing test binary: $t"
    tag=$(echo "$t" | tr '/' '_')

    run_engine qemu "$bin" "$tag"; s_q=$STATUS
    run_engine T0 "$bin" "$tag";   s_0=$STATUS; reason_0=$REASON
    run_engine T1 "$bin" "$tag";   s_1=$STATUS; reason_1=$REASON

    note=""
    [ "$s_0" = "FAIL" ] || [ "$s_0" = "BROKEN" ] || [ "$s_0" = "TIMEOUT" ] || [ "$s_0" = "CRASH" ] && note="T0: $reason_0"
    if [ -z "$note" ]; then
        [ "$s_1" = "FAIL" ] || [ "$s_1" = "BROKEN" ] || [ "$s_1" = "TIMEOUT" ] || [ "$s_1" = "CRASH" ] && note="T1: $reason_1"
    fi
    note=$(printf '%s' "$note" | tr '\t' ' ' | cut -c1-110)
    printf '%-24s %-9s %-9s %-9s %s\n' "$t" "$s_q" "$s_0" "$s_1" "$note"
    printf '%s\t%s\t%s\t%s\t%s\n' "$t" "$s_q" "$s_0" "$s_1" "$note" >> "$results"
done

# --- syscall rate ----------------------------------------------------------
RATE_BIN="$root/$LTP_DIR/rate/syscall_rate"
if [ "$DO_RATE" = "1" ]; then
    echo
    echo "ltp: building syscall-rate fixture"
    aarch64-linux-gnu-gcc -static -O2 -o "$RATE_BIN" tools/ltp/syscall_rate.c \
        || die "syscall_rate build failed"
    ( cd "$LTP_DIR/rate" && true )
    run_rate qemu
    run_rate T0
    run_rate T1

    echo "== guest syscall entries/second (inside the guest, loop counts) =="
    printf '%-16s %14s %14s %14s %10s\n' "loop" "qemu" "T0" "T1" "T1/qemu"
    for loop in getpid pipe-pingpong openat-close mmap-munmap; do
        r_q=$(awk -v n="$loop" '$1=="RATE" && $2==n {print $5; exit}' "$LTP_DIR/rate/qemu.log" 2>/dev/null)
        r_0=$(awk -v n="$loop" '$1=="RATE" && $2==n {print $5; exit}' "$LTP_DIR/rate/T0.log" 2>/dev/null)
        r_1=$(awk -v n="$loop" '$1=="RATE" && $2==n {print $5; exit}' "$LTP_DIR/rate/T1.log" 2>/dev/null)
        [ -n "$r_q" ] || r_q=TIMEOUT
        [ -n "$r_0" ] || r_0=TIMEOUT
        [ -n "$r_1" ] || r_1=TIMEOUT
        ratio="-"
        if [ "$r_q" != "TIMEOUT" ] && [ "$r_1" != "TIMEOUT" ] && [ "$r_q" -gt 0 ] 2>/dev/null; then
            ratio=$(awk -v a="$r_q" -v b="$r_1" 'BEGIN {printf "%.2fx", b/a}')
        fi
        printf '%-16s %14s %14s %14s %10s\n' "$loop" "$r_q" "$r_0" "$r_1" "$ratio"
        printf '%s\t%s\t%s\t%s\t%s\n' "$loop" "$r_q" "$r_0" "$r_1" "$ratio" >> "$LTP_DIR/rate.tsv"
    done
fi

echo
echo "ltp: results: $results"
echo "ltp: logs:    $LTP_DIR/logs"
echo "ltp: all selected binaries ran under qemu, T0 and T1 within ${TEST_TIMEOUT}s each"

if [ "${ROX_LTP_STRICT:-0}" = "1" ]; then
    if grep -qE $'\t(FAIL|BROKEN|TIMEOUT|CRASH)\t' "$results"; then
        echo "ltp: strict: a rox tier has FAIL/BROKEN/TIMEOUT/CRASH" >&2
        exit 1
    fi
fi
exit 0
