#!/usr/bin/env bash
# System-mode boot smoke gate: boot the pinned Alpine arm64 Image + initramfs under rox's S
# executor and require the earlycon, GICv3 and arch_timer milestones asserted by
# rox-system's real_linux_image_earlycon_boot test.
#
# The images are not committed. tools/fetch-system-images.sh verifies a cached copy or downloads
# a pinned, checksummed copy when ROX_SYSTEM_IMAGES_URL (a CI secret/mirror) or
# ROX_SYSTEM_ALLOW_DOWNLOAD=1 is set. Without either, this gate exits 2 (skip) instead of
# failing, so developers without the 42 MiB images can still run the rest of CI.
#
# This is the correctness gate. For the performance comparison against
# qemu-system-aarch64 on the same images, run tools/bench/system-boot.sh.
#
# Exit codes: 0 = boot passed, 1 = boot failed, 2 = skipped (images unavailable).
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

image="$root/testdata/images/Image"
initramfs="$root/testdata/images/initramfs-virt"

./tools/fetch-system-images.sh
fetch_status=$?
if [ "$fetch_status" -eq 2 ]; then
    echo "SKIP: system-mode boot smoke test (no verified testdata/images and no ROX_SYSTEM_IMAGES_URL)" >&2
    exit 2
fi
if [ "$fetch_status" -ne 0 ]; then
    echo "system-boot: image preparation failed (exit $fetch_status)" >&2
    exit 1
fi

for path in "$image" "$initramfs"; do
    [ -f "$path" ] || { echo "system-boot: missing $path" >&2; exit 1; }
done

log="$(mktemp "${TMPDIR:-/tmp}/rox-system-boot.XXXXXX")" || exit 1
trap 'rm -f "$log"' EXIT INT TERM

budget="${ROX_BOOT_BUDGET:-150000000}"
echo "system-boot: Alpine Image + initramfs (budget=$budget instructions)"
if command -v timeout >/dev/null 2>&1; then
    timeout 300 env ROX_INITRD="$initramfs" cargo test -q -p rox-system --lib \
        real_linux_image_earlycon_boot -- --nocapture 2>&1 | tee "$log"
else
    env ROX_INITRD="$initramfs" cargo test -q -p rox-system --lib \
        real_linux_image_earlycon_boot -- --nocapture 2>&1 | tee "$log"
fi
status=${PIPESTATUS[0]}

if [ "$status" -eq 124 ]; then
    echo "system-boot: timed out after 300s" >&2
    exit 1
fi
if [ "$status" -ne 0 ]; then
    echo "system-boot: FAILED (cargo test exit $status)" >&2
    exit 1
fi

missing=0
for needle in "Booting Linux" "real Image outcome:" "test result: ok"; do
    if ! grep -q "$needle" "$log"; then
        echo "system-boot: missing boot evidence: $needle" >&2
        missing=1
    fi
done
if [ "$missing" -ne 0 ]; then
    exit 1
fi

lines="$(sed -n 's/.*real Image outcome:.*lines=\([0-9][0-9]*\).*/\1/p' "$log" | tail -n 1)"
echo "system-boot: PASS (console lines=${lines:-unknown})"
