#!/usr/bin/env bash
# Bounded differential fuzz run: seeded A64/AdvSIMD/SVE cases under qemu-aarch64 and rox T0.
#
#   ./tools/fuzz.sh                         # the CI bound (ROX_FUZZ_CASES, default 40)
#   ./tools/fuzz.sh --kind sve --keep       # one family, keep passing artifacts
#   ./tools/fuzz.sh --corpus target/fuzz/corpus
#   ROX_FUZZ_CASES=200 ROX_FUZZ_SEED=0x1234 ./tools/fuzz.sh
#
# Missing aarch64-linux-gnu-gcc or qemu-aarch64 is reported as SKIP (exit 0) by the harness, so
# this script follows the same policy as the rest of tools/ci.sh. A real mismatch exits 1 and
# leaves a minimized corpus entry under target/fuzz/corpus/.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

cases="${ROX_FUZZ_CASES:-40}"
seed="${ROX_FUZZ_SEED:-0x00726f785f66757a}"
out="${ROX_FUZZ_OUT:-target/fuzz}"
kind="${ROX_FUZZ_KIND:-}"

args=(--iters "$cases" --seed "$seed" --out "$out")
if [ -n "$kind" ]; then
    args+=(--kind "$kind")
fi

if [ "${1:-}" = "--list" ] || [ "${1:-}" = "-l" ]; then
    printf 'cases=%s seed=%s out=%s kind=%s\n' "$cases" "$seed" "$out" "${kind:-mixed}"
    exit 0
fi

printf 'fuzz: cases=%s seed=%s kind=%s out=%s\n' "$cases" "$seed" "${kind:-mixed}" "$out"
cargo run -q -p rox-difftest --bin rox-fuzz -- "${args[@]}" "$@"
code=$?
if [ "$code" -ne 0 ]; then
    printf 'fuzz: mismatch or harness error (exit %s); see %s/corpus/\n' "$code" "$out" >&2
    exit "$code"
fi
printf 'fuzz: bounded run passed (%s cases)\n' "$cases"

# Replay the fixed regressions. A passing campaign against them is part of the bounded gate; the
# qemu-gaps compatibility directory is deliberately not replayed here.
regressions="crates/rox-difftest/corpus/regressions"
if [ -d "$regressions" ] && [ "${1:-}" != "--corpus" ] \
    && command -v aarch64-linux-gnu-gcc >/dev/null && command -v qemu-aarch64 >/dev/null; then
    printf 'fuzz: replaying fixed regressions (%s)\n' "$regressions"
    cargo run -q -p rox-difftest --bin rox-fuzz -- --corpus "$regressions" --out "$out/regressions"
    code=$?
    if [ "$code" -ne 0 ]; then
        printf 'fuzz: regression replay failed (exit %s)\n' "$code" >&2
        exit "$code"
    fi
elif [ -d "$regressions" ] && [ "${1:-}" != "--corpus" ]; then
    printf 'fuzz: toolchain missing; skipping regression replay\n'
fi
exit 0
