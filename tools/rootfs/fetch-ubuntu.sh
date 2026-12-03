#!/usr/bin/env bash
# Fetch, verify and unpack the Ubuntu 24.04 arm64 base rootfs for `rox --rootfs` / `rox shell`.
#
#   tools/rootfs/fetch-ubuntu.sh [DEST]      (default DEST: target/rootfs/ubuntu)
#
# The tarball is checked against a pinned sha256. Device nodes (dev/*) are skipped, since rox
# binds the host /dev. After extraction every absolute symlink is rewritten as a relative one
# with the same meaning inside the rootfs (contain_rootfs, as in tools/bench/apps.sh). rox
# resolves absolute links inside the rootfs either way, but host-side tools that follow links
# (sync daemons, backups, find -L) would otherwise escape to the host, e.g. var/run -> /run.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION=24.04.5
SHA256=a91d5a93010193712d346d761372b7c9db6dfcf093893161c64ca107f05914f2
NAME="ubuntu-base-$VERSION-base-arm64.tar.gz"
URL="https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/$NAME"
DEST="${1:-$root/target/rootfs/ubuntu}"
DL="$(dirname "$DEST")"

contain_rootfs() {
    local root="$1" link target
    while IFS= read -r -d '' link; do
        target="$(readlink "$link")"
        ln -sfn "$(realpath -m --relative-to="$(dirname "$link")" "$root$target")" "$link"
    done < <(find "$root" -type l -lname '/*' -print0)
    chmod -R u+rwX "$root" 2>/dev/null || true
}

mkdir -p "$DL"
file="$DL/$NAME"
if ! echo "$SHA256  $file" | sha256sum -c --status 2>/dev/null; then
    echo "fetch-ubuntu: downloading $URL"
    curl -fL --retry 3 -o "$file.part" "$URL"
    mv "$file.part" "$file"
fi
echo "$SHA256  $file" | sha256sum -c

if [ -e "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then
    echo "fetch-ubuntu: $DEST already exists and is not empty; remove it to re-extract" >&2
    contain_rootfs "$DEST"
    exit 0
fi
mkdir -p "$DEST"
tar -xzf "$file" -C "$DEST" --exclude='dev/*'
contain_rootfs "$DEST"
echo "fetch-ubuntu: ready: rox --rootfs $DEST /bin/bash   (or: rox shell $DEST)"
