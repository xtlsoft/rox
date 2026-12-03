#!/usr/bin/env bash
# OpenSSL speed evidence for rox: static AArch64 OpenSSL under qemu-aarch64 and
# rox T0/T1/T2, with rox/qemu throughput ratios.
#
# The harness downloads a pinned OpenSSL release into target/openssl, cross-builds
# a static aarch64 openssl, applies the three rox compatibility patches under
# tools/openssl/patches/, then runs "openssl speed -evp aes-128-gcm" and
# "-evp sha256" with a bounded number of seconds per block size under
# qemu-aarch64 and rox T0/T1/T2.
#
# The build gates the benchmark: the runs start only after the installed binary
# is verified as an AArch64 static ELF that qemu-aarch64 can execute and that
# reports the pinned OpenSSL version.
#
# Usage: ./tools/openssl.sh [options]
#   --rebuild          remove target/openssl/src and rebuild from the tarball
#   --no-build         use the already installed target/openssl/install/bin/openssl
#   --seconds N        seconds per block size (default 1; env ROX_OPENSSL_SECONDS)
#   --engines LIST     comma-separated qemu,T0,T1,T2 (default all four)
#   --strict           exit 1 if any selected engine has no valid result
#   --ci               turn missing prerequisites into exit 2 (a CI SKIP)
#   -h, --help         show this help
#
# Environment:
#   ROX_OPENSSL_SECONDS   seconds per size (default 1)
#   ROX_OPENSSL_TIMEOUT   wall timeout per engine/algorithm run (default 120)
#   ROX_STEP_BUDGET       rox interpreter budget (default 5,000,000,000 here)
#   ROX_OPENSSL_URL       override the tarball URL (the sha256 is still checked)
#
# Exit status: 0 evidence recorded, 1 build/run failure, 2 CI skip.
#
# The P2 "openssl speed >= 85% of native" criterion cannot be measured on this
# x86-64 host: it needs AArch64 native hardware.  This harness records
# rox/qemu ratios only.

set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

OPENSSL_VERSION=3.5.9
OPENSSL_SHA256=603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a
OPENSSL_DIR="target/openssl"
CACHE="$OPENSSL_DIR/cache/openssl-$OPENSSL_VERSION.tar.gz"
SRC="$OPENSSL_DIR/src/openssl-$OPENSSL_VERSION"
PREFIX="$OPENSSL_DIR/install"
BIN="$PREFIX/bin/openssl"
PATCH_DIR="tools/openssl/patches"
LOG_DIR="$OPENSSL_DIR/logs"
RAW_DIR="$OPENSSL_DIR/raw"
ROX="target/debug/rox"

DURATION=${ROX_OPENSSL_SECONDS:-1}
RUN_TIMEOUT=${ROX_OPENSSL_TIMEOUT:-120}
STEP_BUDGET=${ROX_STEP_BUDGET:-5000000000}
ENGINES="qemu,T0,T1,T2"
DO_BUILD=1
DO_REBUILD=0
STRICT=0
CI_MODE=0
JOBS=$(command -v nproc >/dev/null 2>&1 && nproc || echo 4)

while [ "$#" -gt 0 ]; do
    case "$1" in
        --rebuild) DO_BUILD=1; DO_REBUILD=1 ;;
        --no-build) DO_BUILD=0 ;;
        --seconds)
            [ "$#" -ge 2 ] || { echo "openssl: --seconds needs a value" >&2; exit 2; }
            DURATION="$2"; shift ;;
        --seconds=*) DURATION="${1#*=}" ;;
        --engines)
            [ "$#" -ge 2 ] || { echo "openssl: --engines needs a value" >&2; exit 2; }
            ENGINES="$2"; shift ;;
        --engines=*) ENGINES="${1#*=}" ;;
        --strict) STRICT=1 ;;
        --ci) CI_MODE=1 ;;
        -h|--help) sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "openssl: unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

case "$DURATION" in
    ''|*[!0-9]*) echo "openssl: --seconds must be a positive integer" >&2; exit 2 ;;
esac
[ "$DURATION" -ge 1 ] || { echo "openssl: --seconds must be at least 1" >&2; exit 2; }

die() { echo "openssl: $*" >&2; exit 1; }
skip() { echo "openssl: SKIP: $*" >&2; exit 2; }

need() {
    command -v "$1" >/dev/null 2>&1 || {
        if [ "$CI_MODE" = 1 ]; then skip "missing required tool: $1"; fi
        die "missing required tool: $1"
    }
}

need sha256sum
need tar
need make
need perl
need curl
need patch
need readelf
need aarch64-linux-gnu-gcc
need qemu-aarch64

IFS=',' read -r -a engine_list <<< "$ENGINES"
for engine in "${engine_list[@]}"; do
    case "$engine" in
        qemu|T0|T1|T2) ;;
        *) die "unknown engine '$engine' (use qemu,T0,T1,T2)" ;;
    esac
done

mkdir -p "$OPENSSL_DIR" "$OPENSSL_DIR/cache" "$LOG_DIR" "$RAW_DIR"
rm -f "$RAW_DIR"/*.tsv

# --- fetch -----------------------------------------------------------------
curl_urls=(
    "https://www.openssl.org/source/openssl-$OPENSSL_VERSION.tar.gz"
    "https://github.com/openssl/openssl/releases/download/openssl-$OPENSSL_VERSION/openssl-$OPENSSL_VERSION.tar.gz"
    "https://ghproxy.net/https://github.com/openssl/openssl/releases/download/openssl-$OPENSSL_VERSION/openssl-$OPENSSL_VERSION.tar.gz"
    "https://gh-proxy.com/https://github.com/openssl/openssl/releases/download/openssl-$OPENSSL_VERSION/openssl-$OPENSSL_VERSION.tar.gz"
)
[ -n "${ROX_OPENSSL_URL:-}" ] && curl_urls=("$ROX_OPENSSL_URL" "${curl_urls[@]}")

if [ -f "$CACHE" ] && [ "$(sha256sum "$CACHE" | awk '{print $1}')" = "$OPENSSL_SHA256" ]; then
    echo "openssl: using cached $CACHE"
else
    rm -f "$CACHE" "$CACHE.tmp"
    fetched=0
    for url in "${curl_urls[@]}"; do
        echo "openssl: downloading $url"
        if curl -fL --retry 2 --connect-timeout 20 --max-time 300 -o "$CACHE.tmp" "$url"; then
            got=$(sha256sum "$CACHE.tmp" | awk '{print $1}')
            if [ "$got" = "$OPENSSL_SHA256" ]; then
                mv "$CACHE.tmp" "$CACHE"
                fetched=1
                break
            fi
            echo "openssl: sha256 mismatch from $url: $got" >&2
        fi
        rm -f "$CACHE.tmp"
    done
    if [ "$fetched" != 1 ]; then
        if [ "$CI_MODE" = 1 ]; then skip "could not fetch OpenSSL $OPENSSL_VERSION"; fi
        die "could not fetch OpenSSL $OPENSSL_VERSION"
    fi
fi

# --- build -----------------------------------------------------------------
apply_patch() {
    local file="$1" marker="$2" patch_file="$3"
    if grep -q "$marker" "$SRC/$file"; then
        echo "openssl: $file already carries the rox compatibility patch"
        return 0
    fi
    ( cd "$SRC" && patch -p1 --forward --batch < "$root/$PATCH_DIR/$patch_file" ) \
        || die "failed to apply $patch_file"
}

if [ "$DO_BUILD" = 1 ]; then
    if [ "$DO_REBUILD" = 1 ]; then
        echo "openssl: --rebuild: removing $SRC"
        rm -rf "$SRC"
        rm -f "$BIN" "$OPENSSL_DIR/build-info.txt"
    fi

    if [ ! -d "$SRC" ]; then
        echo "openssl: extracting $CACHE"
        mkdir -p "$OPENSSL_DIR/src"
        tar -xzf "$CACHE" -C "$OPENSSL_DIR/src" || die "extract failed"
    fi

    apply_patch "crypto/hashtable/hashtable.c" \
        "rox: T0 does not decode PRFM" "0001-disable-prefetch.patch"
    apply_patch "apps/lib/apps.c" \
        "rox: the guest has no times(2)" "0002-clock-gettime-timer.patch"
    apply_patch "apps/speed.c" \
        "rox: some rox tiers do not deliver SIGALRM" "0003-speed-deadline.patch"

    if [ ! -f "$SRC/Makefile" ]; then
        echo "openssl: configuring linux-aarch64 static build"
        (
            cd "$SRC" || exit 1
            ./Configure linux-aarch64 \
                --prefix="$root/$PREFIX" \
                --openssldir="$root/$PREFIX/ssl" \
                --libdir=lib \
                no-shared no-tests no-docs no-module \
                CC=aarch64-linux-gnu-gcc \
                AR=aarch64-linux-gnu-ar \
                RANLIB=aarch64-linux-gnu-ranlib \
                NM=aarch64-linux-gnu-nm \
                CFLAGS="-O3" LDFLAGS="-static" \
                > "$root/$LOG_DIR/configure.log" 2>&1
        ) || die "configure failed; see $LOG_DIR/configure.log"
    fi

    echo "openssl: building (make -j$JOBS build_sw)"
    make -C "$SRC" -j"$JOBS" build_sw > "$LOG_DIR/build.log" 2>&1 \
        || die "build failed; see $LOG_DIR/build.log"
    make -C "$SRC" install_sw > "$LOG_DIR/install.log" 2>&1 \
        || die "install failed; see $LOG_DIR/install.log"
fi

# --- build gate ------------------------------------------------------------
[ -x "$BIN" ] || {
    if [ "$CI_MODE" = 1 ] && [ "$DO_BUILD" = 0 ]; then
        skip "no installed openssl at $BIN (run without --no-build first)"
    fi
    die "no installed openssl at $BIN"
}

machine=$(readelf -h "$BIN" 2>/dev/null | awk -F: '/Machine:/ { gsub(/^[ \t]+/, "", $2); print $2 }')
case "$machine" in
    *AArch64*) ;;
    *) die "$BIN is not an AArch64 ELF (Machine: ${machine:-unknown})" ;;
esac

if command -v file >/dev/null 2>&1; then
    file "$BIN" | grep -q 'statically linked' || die "$BIN is not statically linked"
fi

installed_version=$(qemu-aarch64 "$BIN" version 2>/dev/null | head -1)
case "$installed_version" in
    "OpenSSL $OPENSSL_VERSION "*) ;;
    *) die "$BIN does not report OpenSSL $OPENSSL_VERSION (got: ${installed_version:-no output})" ;;
esac

{
    echo "openssl_version=$OPENSSL_VERSION"
    echo "tarball_sha256=$OPENSSL_SHA256"
    echo "source_url=https://www.openssl.org/source/openssl-$OPENSSL_VERSION.tar.gz"
    echo "configure=linux-aarch64 no-shared no-tests no-docs no-module"
    echo "cflags=-O3"
    echo "ldflags=-static"
    echo "cc=$(aarch64-linux-gnu-gcc --version | head -1)"
    echo "qemu=$(qemu-aarch64 --version | head -1)"
    echo "patches=0001-disable-prefetch 0002-clock-gettime-timer 0003-speed-deadline"
    echo "built_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OPENSSL_DIR/build-info.txt"

if [ ! -x "$ROX" ]; then
    echo "openssl: building rox-cli"
    cargo build -q -p rox-cli || {
        if [ "$CI_MODE" = 1 ]; then skip "could not build rox-cli"; fi
        die "could not build rox-cli"
    }
fi
[ -x "$ROX" ] || die "no rox binary at $ROX"

# --- run -------------------------------------------------------------------
status_of_rc() {
    case "$1" in
        0) echo OK ;;
        124|137) echo TIMEOUT ;;
        *) if [ "$1" -ge 128 ]; then echo CRASH; else echo ERROR; fi ;;
    esac
}

declare -A ESTAT
: > "$OPENSSL_DIR/status.tsv"
printf 'engine\talgorithm\tstatus\texit\tlog\n' >> "$OPENSSL_DIR/status.tsv"

run_engine() {
    local engine="$1" alg="$2" log="$3" rc st
    case "$engine" in
        qemu)
            timeout "$RUN_TIMEOUT" qemu-aarch64 "$BIN" speed -mr -elapsed \
                -seconds "$DURATION" -evp "$alg" > "$log" 2>&1 ;;
        T0)
            timeout "$RUN_TIMEOUT" env ROX_ENGINE=interp ROX_STEP_BUDGET="$STEP_BUDGET" \
                "$ROX" run "$BIN" speed -mr -elapsed \
                -seconds "$DURATION" -evp "$alg" > "$log" 2>&1 ;;
        T1)
            timeout "$RUN_TIMEOUT" env ROX_JIT=1 ROX_STEP_BUDGET="$STEP_BUDGET" \
                "$ROX" run "$BIN" speed -mr -elapsed \
                -seconds "$DURATION" -evp "$alg" > "$log" 2>&1 ;;
        T2)
            timeout "$RUN_TIMEOUT" env ROX_T2=1 ROX_STEP_BUDGET="$STEP_BUDGET" \
                "$ROX" run "$BIN" speed -mr -elapsed \
                -seconds "$DURATION" -evp "$alg" > "$log" 2>&1 ;;
    esac
    rc=$?
    st=$(status_of_rc "$rc")
    ESTAT["$engine:$alg"]="$st"
    printf '%s\t%s\t%s\t%s\t%s\n' "$engine" "$alg" "$st" "$rc" "$log" \
        >> "$OPENSSL_DIR/status.tsv"
    printf '  %-7s %-12s %-8s (exit %s)\n' "$engine" "$alg" "$st" "$rc"
}

parse_speed() {
    local log="$1" out="$2"
    awk -F: '
        /^\+H:/ { h = $0; sub(/^\+H:/, "", h); next }
        /^\+F:/ {
            f = $0; sub(/^\+F:[0-9]+:/, "", f)
            n = split(h, hs, ":")
            split(f, fs, ":")
            for (i = 1; i <= n; i++)
                if (hs[i] != "" && fs[i + 1] != "")
                    print hs[i] "\t" fs[i + 1]
        }
    ' "$log" > "$out"
}

algorithms=(aes-128-gcm sha256)
for alg in "${algorithms[@]}"; do
    for engine in "${engine_list[@]}"; do
        log="$LOG_DIR/$engine-$alg.log"
        raw="$RAW_DIR/$engine-$alg.tsv"
        rm -f "$raw"
        run_engine "$engine" "$alg" "$log"
        if [ "${ESTAT["$engine:$alg"]}" = OK ]; then
            parse_speed "$log" "$raw"
            if [ ! -s "$raw" ]; then
                ESTAT["$engine:$alg"]=ERROR
                printf 'openssl: %s %s produced no +F result line; see %s\n' \
                    "$engine" "$alg" "$log" >&2
            fi
        fi
    done
done

# --- summary ---------------------------------------------------------------
lookup() {
    local engine="$1" alg="$2" size="$3"
    awk -v s="$size" '$1 == s { print $2; found = 1; exit } END { if (!found) print "" }' \
        "$RAW_DIR/$engine-$alg.tsv" 2>/dev/null
}

mb() {
    awk -v b="$1" 'BEGIN { if (b == "") printf "-"; else printf "%.2f", b / 1000000 }'
}

ratio() {
    awk -v r="$1" -v q="$2" 'BEGIN {
        if (r == "" || q == "" || q == 0) printf "-"; else printf "%.3f", r / q
    }'
}

selected_engine() {
    case ",$ENGINES," in
        *",$1,"*) return 0 ;;
        *) return 1 ;;
    esac
}

ratios="$OPENSSL_DIR/ratios.tsv"
printf 'algorithm\tsize\tqemu_bytes\tT0_bytes\tT1_bytes\tT2_bytes\tT0/qemu\tT1/qemu\tT2/qemu\n' > "$ratios"

echo
echo "== OpenSSL $OPENSSL_VERSION speed: qemu-aarch64 vs rox (${DURATION}s per size) =="
printf '%-12s %7s' "algorithm" "size(B)"
for engine in qemu T0 T1 T2; do
    printf ' %12s' "$engine MB/s"
done
printf ' %9s %9s %9s\n' "T0/qemu" "T1/qemu" "T2/qemu"

for alg in "${algorithms[@]}"; do
    for size in 16 64 256 1024 8192 16384; do
        q=""; v0=""; v1=""; v2=""
        selected_engine qemu && q=$(lookup qemu "$alg" "$size")
        selected_engine T0 && v0=$(lookup T0 "$alg" "$size")
        selected_engine T1 && v1=$(lookup T1 "$alg" "$size")
        selected_engine T2 && v2=$(lookup T2 "$alg" "$size")
        r0=$(ratio "$v0" "$q")
        r1=$(ratio "$v1" "$q")
        r2=$(ratio "$v2" "$q")
        printf '%-12s %7s' "$alg" "$size"
        for pair in "qemu:$q" "T0:$v0" "T1:$v1" "T2:$v2"; do
            engine=${pair%%:*}
            value=${pair#*:}
            if ! selected_engine "$engine"; then
                printf ' %12s' "SKIP"
            elif [ "${ESTAT["$engine:$alg"]:-MISSING}" != OK ]; then
                printf ' %12s' "${ESTAT["$engine:$alg"]:-MISSING}"
            else
                printf ' %12s' "$(mb "$value")"
            fi
        done
        printf ' %9s %9s %9s\n' "$r0" "$r1" "$r2"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$alg" "$size" "$q" "$v0" "$v1" "$v2" "$r0" "$r1" "$r2" >> "$ratios"
    done
done

echo
echo "openssl: logs:     $LOG_DIR"
echo "openssl: status:   $OPENSSL_DIR/status.tsv"
echo "openssl: ratios:   $ratios"
echo "openssl: build:    $OPENSSL_DIR/build-info.txt"
if [ "${ESTAT["T1:aes-128-gcm"]:-MISSING}" != OK ]; then
    echo "openssl: NOTE: T1 did not produce a result; see $LOG_DIR/T1-aes-128-gcm.log"
    echo "openssl:       T1 ratios are '-' until the rox T1 crash is fixed and this script is re-run."
fi
echo "openssl: NOTE: aarch64-native hardware is unavailable on this x86-64 host,"
echo "openssl:       so the P2 '>=85% of native' criterion cannot be measured here."
echo "openssl:       All ratios above are rox/qemu throughput ratios, not native ratios."

failed=0
for engine in "${engine_list[@]}"; do
    for alg in "${algorithms[@]}"; do
        [ "${ESTAT["$engine:$alg"]:-MISSING}" = OK ] || failed=1
    done
done

if [ "$STRICT" = 1 ] && [ "$failed" = 1 ]; then
    echo "openssl: --strict: a selected engine did not produce a valid result" >&2
    exit 1
fi

# Without --strict a T1 crash is recorded evidence, not a harness failure.  A
# qemu, T0 or T2 failure is always a failure: those are the baseline and the
# working rox tiers, and the ratio table is meaningless without them.
for engine in qemu T0 T2; do
    case ",$ENGINES," in
        *",$engine,"*)
            for alg in "${algorithms[@]}"; do
                [ "${ESTAT["$engine:$alg"]:-MISSING}" = OK ] || {
                    echo "openssl: $engine/$alg did not produce a valid result" >&2
                    exit 1
                }
            done ;;
    esac
done

exit 0
