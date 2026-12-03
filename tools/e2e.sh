#!/usr/bin/env bash
# End-to-end check: run every built guest fixture under qemu-aarch64 and under rox, and compare
# stdout plus exit status. Build the fixtures first with: cargo xtask guest-tests
#
# Set ROX_E2E_STRICT=1 to fail when the rox CLI is not implemented yet (CI uses this once the
# vertical slice lands).
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

if [ ! -f target/guests/MANIFEST ]; then
    echo "e2e: no guest fixtures; run: cargo xtask guest-tests" >&2
    exit 1
fi

if ! command -v qemu-aarch64 >/dev/null; then
    echo "e2e: qemu-aarch64 is missing; cannot establish the reference" >&2
    exit 1
fi

if [ -z "${ROX:-}" ]; then
    cargo build -q -p rox-cli || exit 1
    ROX=target/debug/rox
fi
pass=0
fail=0
skip=0

while IFS= read -r name; do
    [ -n "$name" ] || continue
    exe="target/guests/$name"
    expected_out="$(qemu-aarch64 "$exe" 2>&1)"
    expected_code=$?
    actual_out="$(ROX_ENGINE=interp "$ROX" run "$exe" 2>&1)"
    actual_code=$?
    if [ "$actual_code" = 125 ] && printf '%s' "$actual_out" | grep -q "not implemented"; then
        echo "SKIP $name (rox CLI not implemented yet)"
        skip=$((skip + 1))
        continue
    fi
    if [ "$actual_code" = "$expected_code" ] && [ "$actual_out" = "$expected_out" ]; then
        echo "PASS $name"
        pass=$((pass + 1))
    else
        echo "FAIL $name"
        echo "  expected exit $expected_code, got $actual_code"
        diff <(printf '%s\n' "$expected_out") <(printf '%s\n' "$actual_out") | sed 's/^/  /'
        fail=$((fail + 1))
    fi
done < target/guests/MANIFEST

if [ -f target/guests/PIE_MANIFEST ]; then
    while IFS= read -r name; do
        [ -n "$name" ] || continue
        exe="target/guests/pie_$name"
        expected_out="$(qemu-aarch64 "$exe" 2>&1)"
        expected_code=$?
        actual_out="$(ROX_ENGINE=interp "$ROX" run "$exe" 2>&1)"
        actual_code=$?
        if [ "$actual_code" = "$expected_code" ] && [ "$actual_out" = "$expected_out" ]; then
            echo "PASS static-pie/$name"
            pass=$((pass + 1))
        else
            echo "FAIL static-pie/$name"
            echo "  expected exit $expected_code, got $actual_code"
            diff <(printf '%s\n' "$expected_out") <(printf '%s\n' "$actual_out") | sed 's/^/  /'
            fail=$((fail + 1))
        fi
    done < target/guests/PIE_MANIFEST
fi

if [ -f target/guests/DYNAMIC_MANIFEST ]; then
    sysroot="${ROX_SYSROOT:-/usr/aarch64-linux-gnu}"
    while IFS= read -r name; do
        [ -n "$name" ] || continue
        exe="target/guests/dyn_$name"
        expected_out="$(qemu-aarch64 -L "$sysroot" "$exe" 2>&1)"
        expected_code=$?
        actual_out="$(ROX_ENGINE=interp "$ROX" run "$exe" 2>&1)"
        actual_code=$?
        if [ "$actual_code" = "$expected_code" ] && [ "$actual_out" = "$expected_out" ]; then
            echo "PASS dynamic/$name"
            pass=$((pass + 1))
        else
            echo "FAIL dynamic/$name"
            echo "  expected exit $expected_code, got $actual_code"
            diff <(printf '%s\n' "$expected_out") <(printf '%s\n' "$actual_out") | sed 's/^/  /'
            fail=$((fail + 1))
        fi
    done < target/guests/DYNAMIC_MANIFEST
fi

# T1 sweep: the same fixtures through the template JIT with T0 fallback.
if [ "${ROX_E2E_JIT:-1}" != "0" ]; then
    while IFS= read -r name; do
        [ -n "$name" ] || continue
        exe="target/guests/$name"
        expected_out="$(qemu-aarch64 "$exe" 2>&1)"; expected_code=$?
        actual_out="$(ROX_JIT=1 ROX_T2=0 "$ROX" run "$exe" 2>&1)"; actual_code=$?
        if [ "$actual_code" = "$expected_code" ] && [ "$actual_out" = "$expected_out" ]; then
            echo "PASS jit/$name"; pass=$((pass + 1))
        else
            echo "FAIL jit/$name (exit $expected_code/$actual_code)"; fail=$((fail + 1))
        fi
    done < target/guests/MANIFEST
    if [ -f target/guests/PIE_MANIFEST ]; then
        while IFS= read -r name; do
            [ -n "$name" ] || continue
            exe="target/guests/pie_$name"
            expected_out="$(qemu-aarch64 "$exe" 2>&1)"; expected_code=$?
            actual_out="$(ROX_JIT=1 ROX_T2=0 "$ROX" run "$exe" 2>&1)"; actual_code=$?
            if [ "$actual_code" = "$expected_code" ] && [ "$actual_out" = "$expected_out" ]; then
                echo "PASS jit/static-pie-$name"; pass=$((pass + 1))
            else
                echo "FAIL jit/static-pie-$name"; fail=$((fail + 1))
            fi
        done < target/guests/PIE_MANIFEST
    fi
    if [ -f target/guests/DYNAMIC_MANIFEST ]; then
        sysroot="${ROX_SYSROOT:-/usr/aarch64-linux-gnu}"
        while IFS= read -r name; do
            [ -n "$name" ] || continue
            exe="target/guests/dyn_$name"
            expected_out="$(qemu-aarch64 -L "$sysroot" "$exe" 2>&1)"; expected_code=$?
            actual_out="$(ROX_JIT=1 ROX_T2=0 "$ROX" run "$exe" 2>&1)"; actual_code=$?
            if [ "$actual_code" = "$expected_code" ] && [ "$actual_out" = "$expected_out" ]; then
                echo "PASS jit/dynamic-$name"; pass=$((pass + 1))
            else
                echo "FAIL jit/dynamic-$name"; fail=$((fail + 1))
            fi
        done < target/guests/DYNAMIC_MANIFEST
    fi
fi

# T2 sweep: the same fixtures through the region compiler with conservative T0 fallback.
# Enabled by default once the sweep is green; set ROX_E2E_T2=0 to skip it.
if declare -p ROX_E2E_T2 >/dev/null 2>&1; then
    t2_enabled="$ROX_E2E_T2"
else
    t2_enabled=1
fi
if [ "$t2_enabled" != "0" ]; then
    t2_stats_file="$(mktemp)"
    t2_sysroot="/usr/aarch64-linux-gnu"
    if declare -p ROX_SYSROOT >/dev/null 2>&1; then
        t2_sysroot="$ROX_SYSROOT"
    fi
    run_t2_case() {
        label="$1"
        exe="$2"
        expected_out="$3"
        expected_code="$4"
        err_file="$(mktemp)"
        actual_out="$(ROX_T2=1 ROX_T2_VERBOSE=1 "$ROX" run "$exe" 2>"$err_file")"
        actual_code=$?
        stats_line="$(grep '^rox t2:' "$err_file" | head -1)"
        guest_err="$(grep -v '^rox t2:' "$err_file")"
        rm -f "$err_file"
        if [ -n "$guest_err" ]; then
            actual_out="$actual_out"$'\n'"$guest_err"
        fi
        if [ "$actual_code" = "$expected_code" ] && [ "$actual_out" = "$expected_out" ]; then
            echo "PASS t2/$label"; pass=$((pass + 1))
            if [ -n "$stats_line" ]; then
                echo "T2STATS $label $stats_line" >> "$t2_stats_file"
            fi
        else
            echo "FAIL t2/$label (exit $expected_code/$actual_code)"; fail=$((fail + 1))
            diff <(printf '%s\n' "$expected_out") <(printf '%s\n' "$actual_out") | sed 's/^/  /'
        fi
    }

    while IFS= read -r name; do
        [ -n "$name" ] || continue
        exe="target/guests/$name"
        expected_out="$(qemu-aarch64 "$exe" 2>&1)"; expected_code=$?
        run_t2_case "$name" "$exe" "$expected_out" "$expected_code"
    done < target/guests/MANIFEST
    if [ -f target/guests/PIE_MANIFEST ]; then
        while IFS= read -r name; do
            [ -n "$name" ] || continue
            exe="target/guests/pie_$name"
            expected_out="$(qemu-aarch64 "$exe" 2>&1)"; expected_code=$?
            run_t2_case "static-pie-$name" "$exe" "$expected_out" "$expected_code"
        done < target/guests/PIE_MANIFEST
    fi
    if [ -f target/guests/DYNAMIC_MANIFEST ]; then
        while IFS= read -r name; do
            [ -n "$name" ] || continue
            exe="target/guests/dyn_$name"
            expected_out="$(qemu-aarch64 -L "$t2_sysroot" "$exe" 2>&1)"; expected_code=$?
            run_t2_case "dynamic-$name" "$exe" "$expected_out" "$expected_code"
        done < target/guests/DYNAMIC_MANIFEST
    fi

    if [ -s "$t2_stats_file" ]; then
        echo
        echo "T2 per-fixture stats:"
        sed 's/^T2STATS /  /' "$t2_stats_file"
        echo "T2 top lifter fallback instructions (count word@pc):"
        awk '
        {
            line = $0
            if (match(line, /lift=\[[^]]*\]/)) {
                body = substr(line, RSTART + 6, RLENGTH - 7)
                n = split(body, parts, ",")
                for (i = 1; i <= n; i++) {
                    if (match(parts[i], /x[0-9]+$/)) {
                        count = substr(parts[i], RSTART + 1) + 0
                        key = substr(parts[i], 1, RSTART - 1)
                        totals[key] += count
                    }
                }
            }
        }
        END { for (key in totals) print totals[key], key }
        ' "$t2_stats_file" | sort -rn | head -8 | sed 's/^/  /'
        echo "T2 top lifter fallback families (count family):"
        awk '
        {
            line = $0
            if (match(line, /lift_kind=\[[^]]*\]/)) {
                body = substr(line, RSTART + 11, RLENGTH - 12)
                n = split(body, parts, ",")
                for (i = 1; i <= n; i++) {
                    if (match(parts[i], /x[0-9]+$/)) {
                        count = substr(parts[i], RSTART + 1) + 0
                        key = substr(parts[i], 1, RSTART - 1)
                        totals[key] += count
                    }
                }
            }
        }
        END { for (key in totals) print totals[key], key }
        ' "$t2_stats_file" | sort -rn | head -8 | sed 's/^/  /'
    fi
    rm -f "$t2_stats_file"
fi

# Optional crypto fixture built by rox-interp's crypto_qemu test.
if [ -x target/crypto-fixture/crypto_ops ]; then
    expected_out="$(qemu-aarch64 -cpu max target/crypto-fixture/crypto_ops 2>&1)"; expected_code=$?
    for tier in T0 T1 T2; do
        case "$tier" in
            T0) actual_out="$(timeout 60 env ROX_ENGINE=interp "$ROX" run target/crypto-fixture/crypto_ops 2>&1)";;
            T1) actual_out="$(timeout 60 env ROX_JIT=1 "$ROX" run target/crypto-fixture/crypto_ops 2>&1)";;
            T2) actual_out="$(timeout 60 env ROX_T2=1 "$ROX" run target/crypto-fixture/crypto_ops 2>&1)";;
        esac
        actual_code=$?
        if [ "$actual_code" = "$expected_code" ] && [ "$actual_out" = "$expected_out" ]; then
            echo "PASS crypto/$tier"; pass=$((pass + 1))
        else
            echo "FAIL crypto/$tier (exit $expected_code/$actual_code)"; fail=$((fail + 1))
        fi
    done
fi

echo "e2e: $pass passed, $fail failed, $skip skipped"
if [ "$fail" -ne 0 ]; then
    exit 1
fi
if [ "$skip" -ne 0 ] && [ "${ROX_E2E_STRICT:-0}" = "1" ]; then
    echo "e2e: strict mode and the CLI is still a stub" >&2
    exit 1
fi
