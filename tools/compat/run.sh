#!/usr/bin/env bash
# One command for the real-world compatibility matrix.
#   tools/compat/run.sh [--filter REGEX]... [--engine t2,interp] [-j N] [--rox PATH] [--rootfs-flag]
#                       [--no-cache] [--timeout S] [--list]
# Fetches missing rootfs images (tools/compat/fetch.sh), runs every case under qemu-aarch64 and rox,
# writes target/compat/results.json and (full runs only) docs/COMPAT.md.
# Needs: docker (pull/export), passwordless sudo (chroot/overlay mounts), qemu-aarch64 and a built
# target/release/rox. Re-runs use cached qemu results (~/.cache/rox-compat/qcache; rootfs trees live in ~/.cache/rox-compat/rootfs) unless --no-cache.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ "${1:-}" != "--list" ]; then
  "$here/fetch.sh" >/dev/null
fi
exec python3 "$here/runner.py" "$@"
