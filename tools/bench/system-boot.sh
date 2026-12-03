#!/usr/bin/env bash
# Run the system-mode boot comparison series: rox's S executor against
# qemu-system-aarch64 on the pinned Alpine Image + initramfs.
#
# rox runs exactly 150M retired guest instructions at 1/2/4 vCPUs. qemu runs the same
# Image + initramfs with -M virt,gic-version=3 -cpu max -smp 1/2/4 to the boot marker
# (ROX_BOOT_MARKER, default "pinctrl core: initialized pinctrl subsystem") under a bounded
# timeout (ROX_QEMU_BOOT_TIMEOUT, default 120 s). The bench table reports both wall
# times and the 150M-instruction normalized rox/qemu ratio.
#
# Exit codes: 0 = bench rows all ok or skipped, 1 = a boot row failed, 2 = skipped
# (images or qemu-system-aarch64 unavailable).
set -uo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root" || exit 1

skip() {
    printf 'system-boot-bench: SKIP: %s\n' "$*" >&2
    exit 2
}

command -v qemu-system-aarch64 >/dev/null 2>&1 \
    || skip "qemu-system-aarch64 is missing"
[ -f testdata/images/Image ] || skip "testdata/images/Image is missing"
[ -f testdata/images/initramfs-virt ] || skip "testdata/images/initramfs-virt is missing"

runs="${ROX_BOOT_RUNS:-1}"
exec cargo xtask bench --groups boot "$@" --runs "$runs"
