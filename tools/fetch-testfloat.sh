#!/usr/bin/env bash
# Fetch and build Berkeley SoftFloat 3e and TestFloat 3e into target/testfloat.
#
# The sources are pinned by commit and SHA-256 so the oracle is reproducible. Nothing is vendored
# into the repository: target/testfloat is build output, like target/guests.
#
#   ./tools/fetch-testfloat.sh
#   ROX_TESTFLOAT_DIR=/tmp/testfloat ./tools/fetch-testfloat.sh
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
dest="${ROX_TESTFLOAT_DIR:-$root/target/testfloat}"

soft_sha="07ebd29db0cfb55723a79fbbffe99103ef38e305"
test_sha="a9c849f1b0eb0264b626d9686ffae167d996e3be"
soft_sum="4b003e4983b53f11919c9375a589199f74b86339e4f746165812f3d9c18bfd78"
test_sum="54852fd1d11f0109011e54d69952cda097d3c49709ce46e4800353a6e8c764c3"
jobs="${ROX_TESTFLOAT_JOBS:-$(nproc)}"

marker="$dest/.built"
if [ -x "$dest/bin/testfloat_gen" ] && [ -f "$marker" ] \
    && grep -qx "$soft_sha $test_sha" "$marker"; then
    echo "fetch-testfloat: reusing $dest/bin/testfloat_gen"
    exit 0
fi

mkdir -p "$dest/dl" "$dest/src" "$dest/bin"

fetch_archive() {
    local name="$1" sha="$2" sum="$3"
    local file="$dest/dl/$name-$sha.tar.gz"
    if [ -f "$file" ] && printf '%s  %s\n' "$sum" "$file" | sha256sum -c - >/dev/null 2>&1; then
        return 0
    fi
    local url="https://github.com/ucb-bar/berkeley-$name-3/archive/$sha.tar.gz"
    echo "fetch-testfloat: downloading $name $sha"
    curl -fsSL --retry 3 -o "$file.tmp" "$url"
    if ! printf '%s  %s\n' "$sum" "$file.tmp" | sha256sum -c - >/dev/null 2>&1; then
        echo "fetch-testfloat: SHA-256 mismatch for $url" >&2
        rm -f "$file.tmp"
        exit 1
    fi
    mv "$file.tmp" "$file"
}

fetch_archive softfloat "$soft_sha" "$soft_sum"
fetch_archive testfloat "$test_sha" "$test_sum"

extract_archive() {
    local name="$1" sha="$2"
    local src="$dest/src/berkeley-$name-3"
    local tmp
    tmp="$(mktemp -d "$dest/src/.extract-$name.XXXXXX")"
    tar -xzf "$dest/dl/$name-$sha.tar.gz" -C "$tmp"
    local top
    top="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    if [ -z "$top" ]; then
        echo "fetch-testfloat: $name archive has no top-level directory" >&2
        exit 1
    fi
    rm -rf "$src"
    mv "$top" "$src"
    rm -rf "$tmp"
}

extract_archive softfloat "$soft_sha"
extract_archive testfloat "$test_sha"

echo "fetch-testfloat: building SoftFloat (jobs=$jobs)"
if ! make -C "$dest/src/berkeley-softfloat-3/build/Linux-x86_64-GCC" -j"$jobs" \
    >"$dest/build-softfloat.log" 2>&1; then
    echo "fetch-testfloat: SoftFloat build failed; see $dest/build-softfloat.log" >&2
    tail -n 20 "$dest/build-softfloat.log" >&2
    exit 1
fi

echo "fetch-testfloat: building testfloat_gen"
if ! make -C "$dest/src/berkeley-testfloat-3/build/Linux-x86_64-GCC" -j"$jobs" testfloat_gen \
    SOFTFLOAT_DIR="$dest/src/berkeley-softfloat-3" \
    >"$dest/build-testfloat.log" 2>&1; then
    echo "fetch-testfloat: testfloat_gen build failed; see $dest/build-testfloat.log" >&2
    tail -n 20 "$dest/build-testfloat.log" >&2
    exit 1
fi

install -m 0755 "$dest/src/berkeley-testfloat-3/build/Linux-x86_64-GCC/testfloat_gen" \
    "$dest/bin/testfloat_gen"
printf '%s %s\n' "$soft_sha" "$test_sha" > "$marker"
echo "fetch-testfloat: built $dest/bin/testfloat_gen"
