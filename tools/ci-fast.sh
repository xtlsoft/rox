#!/usr/bin/env bash
# Fast CI profile: format, targeted tests, guest fixtures, e2e 45/45 and busybox 10/10.
#
#   ./tools/ci-fast.sh          # the fast profile, with per-gate wall times
#   ./tools/ci-fast.sh --full   # delegate to ./tools/ci.sh (the full profile)
#   ./tools/ci-fast.sh --list   # the gates in this profile
#
# The profile is self-contained: guest fixtures are rebuilt, e2e compares every fixture across
# T0/T1/T2 against qemu-aarch64, and busybox fetches the Alpine minirootfs when it is missing.
# Missing qemu/cross tools are reported as SKIP by ./tools/ci.sh, never as failures. Logs stay in
# target/ci/<gate>.log.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

gates=(fmt fast guests e2e busybox)

case "${1:-}" in
    --full)
        exec ./tools/ci.sh
        ;;
    --list|-l)
        for gate in "${gates[@]}"; do
            printf '%-9s\n' "$gate"
        done
        exit 0
        ;;
    --help|-h)
        sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    "")
        ;;
    *)
        printf 'ci-fast: unknown argument: %s\n' "$1" >&2
        exit 2
        ;;
esac

start_ns=$(date +%s%N)
failed=0
declare -a names results seconds

for gate in "${gates[@]}"; do
    printf '\n=== fast profile: %s ===\n' "$gate"
    gate_start=$(date +%s%N)
    ./tools/ci.sh "$gate"
    code=$?
    gate_end=$(date +%s%N)
    elapsed_ms=$(( (gate_end - gate_start) / 1000000 ))
    names+=("$gate")
    if [ "$code" -eq 0 ]; then
        results+=(PASS)
    else
        results+=(FAIL)
        failed=$((failed + 1))
    fi
    seconds+=("$((elapsed_ms / 1000)).$(( elapsed_ms % 1000 / 100 ))s")
done

total_ms=$(( ($(date +%s%N) - start_ns) / 1000000 ))

printf '\nFast CI profile\n===============\n'
for index in "${!names[@]}"; do
    printf '%-9s %-5s %s\n' "${names[$index]}" "${results[$index]}" "${seconds[$index]}"
done
printf '\ntotal: %d.%03ds (%d gate(s) failed)\n' "$((total_ms / 1000))" "$((total_ms % 1000))" "$failed"
printf 'logs: target/ci/<gate>.log\n'
printf 'full profile: ./tools/ci.sh\n'

[ "$failed" -eq 0 ]
