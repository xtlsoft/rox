#!/usr/bin/env bash
# Build an Alpine initramfs with cpuscore inside, for `rox system` or qemu-system-aarch64.
#
# The Alpine virt initramfs has no 9p module (it lives in modloop), so instead of --share
# we append a small uncompressed cpio to the stock gzip'd initramfs: Linux unpacks
# concatenated archives in order. The overlay adds
#   /usr/local/bin/cpuscore   the AArch64 binary
#   /cpuscore-run             an rdinit that runs `cpuscore $(cat /cpuscore.args)` and powers off
#   /cpuscore.args            the arguments (default: none; set with ARGS=...)
# Boot with rdinit=/cpuscore-run for an unattended run, or without it for the normal Alpine
# initramfs shell (cpuscore is then on PATH in the emergency shell).
#
# usage: system-initrd.sh [OUT.cpio]   (env: BIN=aarch64 binary, ALPINE=dir with initramfs-virt,
#                                        ARGS="--quick")
# Prints the output path. Default output: ~/.cache/rox/system/cpuscore/initramfs-cpuscore
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
bin="${BIN:-$root/target/cpuscore/cpuscore-aarch64}"
alpine="${ALPINE:-$(ls -d "$HOME"/.cache/rox/system/alpine-* 2>/dev/null | sort -V | tail -1)}"
out="${1:-$HOME/.cache/rox/system/cpuscore/initramfs-cpuscore}"
[ -f "$bin" ] || { echo "system-initrd.sh: missing $bin (run build.sh)" >&2; exit 1; }
[ -f "$alpine/initramfs-virt" ] || {
    echo "system-initrd.sh: no Alpine initramfs; run 'rox system --alpine' once to download it" >&2
    exit 1
}
mkdir -p "$(dirname "$out")"
stage="$(mktemp -d "${TMPDIR:-/tmp}/cpuscore-initrd.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/usr/local/bin"
install -m 755 "$bin" "$stage/usr/local/bin/cpuscore"
printf '%s\n' "${ARGS:-}" >"$stage/cpuscore.args"
cat >"$stage/cpuscore-run" <<'SH'
#!/bin/sh
/bin/busybox mount -t proc proc /proc 2>/dev/null
/bin/busybox mount -t devtmpfs dev /dev 2>/dev/null
echo "=== cpuscore start"
/usr/local/bin/cpuscore $(/bin/busybox cat /cpuscore.args)
echo "=== cpuscore exit $?"
/bin/busybox poweroff -f
SH
chmod 755 "$stage/cpuscore-run"
( cd "$stage" && printf '%s\n' usr usr/local usr/local/bin usr/local/bin/cpuscore \
      cpuscore-run cpuscore.args | cpio -o -H newc -R 0:0 --quiet ) >"$stage/overlay.cpio"
cat "$alpine/initramfs-virt" "$stage/overlay.cpio" >"$out"
echo "$out"
