#!/usr/bin/env bash
# Run the same gates as GitHub Actions, locally, and print a summary.
#
#   ./tools/ci.sh                 # every gate, in CI order (the full profile)
#   ./tools/ci.sh fmt clippy      # selected gates
#   ./tools/ci.sh --list          # gate names and commands
#
# The fast profile is ./tools/ci-fast.sh: fmt, the targeted "fast" tests, guest fixtures,
# e2e 54/54 and busybox 10/10, with per-gate timings. Use ./tools/ci.sh for the full profile.
#
# No CI-only environment is required. Gates whose external tools are missing report SKIP instead
# of failing, so a Rust-only checkout still gets fmt/clippy/tests/rustdoc/docs. The system-mode
# boot gate additionally skips when the Alpine images are absent (see
# tools/fetch-system-images.sh for the opt-in download/cache path).
#
# Exit status: 0 when no gate failed (skips are allowed), 1 otherwise.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

ci_log_dir="${ROX_CI_LOG_DIR:-target/ci}"
mkdir -p "$ci_log_dir"

have() { command -v "$1" >/dev/null 2>&1; }

has_qemu=0
has_cross=0
has_sysroot=0
have qemu-aarch64 && has_qemu=1
have aarch64-linux-gnu-gcc && has_cross=1
[ -d /usr/aarch64-linux-gnu ] && has_sysroot=1

skip() { printf 'SKIP: %s\n' "$*" >&2; return 2; }

gate_fmt() {
    cargo fmt --all --check
}

gate_clippy() {
    cargo clippy --workspace --all-targets -- -D warnings
}

# The system-mode boot test is the slowest single test and needs the Alpine images, so it runs
# in its own gate below instead of twice.
gate_test() {
    cargo test --workspace -- --skip real_linux_image_earlycon_boot
}

# The fast profile's targeted tests: the harness itself, the decoder, the encoder and the
# soft-float core. They catch the interfaces the benchmark guests and the e2e fixtures depend on
# without paying for the whole workspace suite.
gate_fast() {
    cargo test -q -p xtask -p rox-a64 -p rox-asm -p rox-softfloat
}

gate_guests() {
    [ "$has_cross" = 1 ] || { skip "aarch64-linux-gnu-gcc is missing"; return 2; }
    cargo xtask guest-tests
}

gate_e2e() {
    [ "$has_cross" = 1 ] || { skip "aarch64-linux-gnu-gcc is missing"; return 2; }
    [ "$has_qemu" = 1 ] || { skip "qemu-aarch64 is missing"; return 2; }
    [ "$has_sysroot" = 1 ] || { skip "guest sysroot /usr/aarch64-linux-gnu is missing (install libc6-dev-arm64-cross)"; return 2; }
    if [ ! -f target/guests/MANIFEST ]; then
        cargo xtask guest-tests || return 1
    fi
    ROX_E2E_STRICT=1 ./tools/e2e.sh
}

gate_busybox() {
    [ "$has_qemu" = 1 ] || { skip "qemu-aarch64 is missing"; return 2; }
    cargo xtask rootfs || return 1
    ./tools/busybox-e2e.sh
}

gate_openssl() {
    [ "$has_cross" = 1 ] || { skip "aarch64-linux-gnu-gcc is missing"; return 2; }
    [ "$has_qemu" = 1 ] || { skip "qemu-aarch64 is missing"; return 2; }
    [ "${ROX_OPENSSL_CI:-0}" = "1" ] \
        || { skip "OpenSSL evidence is opt-in: ROX_OPENSSL_CI=1 ./tools/ci.sh openssl"; return 2; }
    ./tools/openssl.sh --ci --strict
}

gate_coremark() {
    [ "$has_cross" = 1 ] || { skip "aarch64-linux-gnu-gcc is missing"; return 2; }
    [ "$has_qemu" = 1 ] || { skip "qemu-aarch64 is missing"; return 2; }
    cargo build -q -p rox-cli || return 1
    cargo run -q -p xtask -- coremark --iterations 20 --run
}

gate_difftest() {
    [ "$has_cross" = 1 ] || { skip "aarch64-linux-gnu-gcc is missing"; return 2; }
    [ "$has_qemu" = 1 ] || { skip "qemu-aarch64 is missing"; return 2; }
    cargo xtask difftest || return 1
    cargo test -q -p rox-difftest --test sve_differential
}

# Bounded seeded differential fuzz target. The default case count is deliberately small enough
# for CI; a larger campaign is ROX_FUZZ_CASES=... ./tools/fuzz.sh. A mismatch leaves a minimized
# assembly case under target/fuzz/corpus/ and fails this gate.
gate_fuzz() {
    [ "$has_cross" = 1 ] || { skip "aarch64-linux-gnu-gcc is missing"; return 2; }
    [ "$has_qemu" = 1 ] || { skip "qemu-aarch64 is missing"; return 2; }
    ./tools/fuzz.sh
}

gate_system() {
    ./tools/system-boot.sh
}

gate_rustdoc() {
    cargo doc --workspace --no-deps
}

gate_docs() {
    ./tools/docs-link-check.sh
}

all_gates=(fmt clippy test guests e2e busybox openssl coremark difftest fuzz system rustdoc docs)
extra_gates=(fast)

declare -A gate_desc=(
    [fmt]="cargo fmt --all --check"
    [clippy]="cargo clippy --workspace --all-targets -- -D warnings"
    [test]="cargo test --workspace (system boot test excluded; run the system gate)"
    [fast]="targeted fast-profile tests: xtask, rox-a64, rox-asm, rox-softfloat"
    [guests]="cargo xtask guest-tests"
    [e2e]="ROX_E2E_STRICT=1 ./tools/e2e.sh (54/54)"
    [busybox]="cargo xtask rootfs && ./tools/busybox-e2e.sh (10/10)"
    [openssl]="pinned OpenSSL speed evidence (opt-in: ROX_OPENSSL_CI=1)"
    [coremark]="cargo run -p xtask -- coremark --iterations 20 --run (CRC gate)"
    [difftest]="cargo xtask difftest && SVE qemu differential"
    [fuzz]="bounded seeded A64/AdvSIMD/SVE differential fuzz (ROX_FUZZ_CASES, default 40)"
    [system]="Alpine Image + initramfs boot smoke test (skips without images)"
    [rustdoc]="cargo doc --workspace --no-deps"
    [docs]="README/docs relative link check"
)

usage() {
    cat <<EOF
usage: ./tools/ci.sh [gate...]

Run all CI gates, or the named ones. Gate output is streamed and saved under
$ci_log_dir/<gate>.log. Missing qemu/cross tools and missing system images are
reported as SKIP, not failures.

EOF
    for name in "${all_gates[@]}"; do
        printf '  %-9s %s\n' "$name" "${gate_desc[$name]}"
    done
    for name in "${extra_gates[@]}"; do
        printf '  %-9s %s (fast profile)\n' "$name" "${gate_desc[$name]}"
    done
}

list_gates() {
    for name in "${all_gates[@]}"; do
        printf '%-9s %s\n' "$name" "${gate_desc[$name]}"
    done
    for name in "${extra_gates[@]}"; do
        printf '%-9s %s (fast profile)\n' "$name" "${gate_desc[$name]}"
    done
}

if [ "${1:-}" = "--list" ] || [ "${1:-}" = "-l" ]; then
    list_gates
    exit 0
fi
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    usage
    exit 0
fi

selected=()
if [ "$#" -eq 0 ]; then
    selected=("${all_gates[@]}")
else
    for name in "$@"; do
        if [ -z "${gate_desc[$name]:-}" ]; then
            printf 'ci: unknown gate: %s\n' "$name" >&2
            printf 'ci: known gates: %s\n' "${all_gates[*]}" >&2
            exit 2
        fi
        selected+=("$name")
    done
fi

gate_names=()
gate_results=()
gate_codes=()
passed=0
failed=0
skipped=0

run_gate() {
    local name="$1"
    printf '\n=== %s: %s ===\n' "$name" "${gate_desc[$name]}"
    local log="$ci_log_dir/$name.log"
    "gate_$name" 2>&1 | tee "$log"
    local code=${PIPESTATUS[0]}
    local result
    case "$code" in
        0) result=PASS; passed=$((passed + 1));;
        2) result=SKIP; skipped=$((skipped + 1));;
        *) result=FAIL; failed=$((failed + 1));;
    esac
    gate_names+=("$name")
    gate_results+=("$result")
    gate_codes+=("$code")
    printf -- '--- %s: %s (exit %s)\n' "$name" "$result" "$code"
    if [ "$result" = SKIP ] && [ "${GITHUB_ACTIONS:-}" = "true" ]; then
        printf '::notice title=ci::%s skipped (see target/ci/%s.log)\n' "$name" "$name"
    fi
}

for name in "${selected[@]}"; do
    run_gate "$name"
done

summary="$ci_log_dir/summary.txt"
{
    printf 'CI summary\n'
    printf '==========\n'
    for index in "${!gate_names[@]}"; do
        printf '%-10s %-5s exit=%s\n' "${gate_names[$index]}" "${gate_results[$index]}" "${gate_codes[$index]}"
    done
    printf '\n%d passed, %d failed, %d skipped\n' "$passed" "$failed" "$skipped"
    printf 'logs: %s/<gate>.log\n' "$ci_log_dir"
} | tee "$summary"

[ "$failed" -eq 0 ]
