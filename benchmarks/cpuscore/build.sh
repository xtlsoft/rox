#!/usr/bin/env bash
# Build the freestanding cpuscore binaries for x86-64 and AArch64 into $OUT (default
# target/cpuscore). Same flags and optimisation level for both; baseline ISA only.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${OUT:-$(cd "$here/../.." && pwd)/target/cpuscore}"
mkdir -p "$out"

common=(-O2 -std=gnu11 -static -nostdlib -ffreestanding -fno-builtin -fno-stack-protector
        -fno-pie -no-pie -fno-asynchronous-unwind-tables -fno-unwind-tables
        -ffp-contract=off -fno-math-errno -fno-tree-loop-distribute-patterns
        -Wall -Wextra -Wno-unused-function -Wl,--build-id=none -Wl,-z,noexecstack)

CC_X86="${CC_X86:-gcc}"
CC_A64="${CC_A64:-aarch64-linux-gnu-gcc}"

"$CC_X86" "${common[@]}" -march=x86-64 -mtune=generic -fcf-protection=none \
    -o "$out/cpuscore-x86_64" "$here/cpuscore.c"
"$CC_A64" "${common[@]}" -march=armv8-a -mtune=generic -mbranch-protection=none \
    -mno-outline-atomics -o "$out/cpuscore-aarch64" "$here/cpuscore.c"

# Freestanding checks: no undefined symbols, no dynamic section, no interpreter.
for b in "$out/cpuscore-x86_64" "$out/cpuscore-aarch64"; do
    if [ -n "$(nm -u "$b")" ]; then
        echo "build.sh: $b has undefined symbols:" >&2; nm -u "$b" >&2; exit 1
    fi
    if readelf -d "$b" 2>/dev/null | grep -q 'Dynamic section'; then
        echo "build.sh: $b has a dynamic section" >&2; exit 1
    fi
    if readelf -l "$b" | grep -q INTERP; then
        echo "build.sh: $b has a PT_INTERP" >&2; exit 1
    fi
done
ls -l "$out"/cpuscore-x86_64 "$out"/cpuscore-aarch64
