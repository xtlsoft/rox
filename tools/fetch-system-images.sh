#!/usr/bin/env bash
# Fetch, verify and extract the Alpine arm64 netboot images used by the system-mode boot gate.
#
# The boot smoke test needs a raw arm64 Image and an initramfs in testdata/images. Alpine ships
# vmlinuz-virt (a PE image with a gzip-compressed arm64 Image inside) rather than the raw Image,
# so this script downloads the pinned netboot files, verifies their SHA-256, extracts the Image,
# and verifies that too.
#
# Downloading is opt-in:
#   ROX_SYSTEM_IMAGES_URL=https://mirror.example/...  fetch from that base URL (CI secret)
#   ROX_SYSTEM_ALLOW_DOWNLOAD=1                       use the public Alpine v3.20.9 netboot base
# With neither set, and no verified testdata/images present, the script exits 2 (skip).
#
# Exit codes: 0 = images present and verified, 1 = error/checksum mismatch, 2 = skipped.
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

images="$root/testdata/images"
image="$images/Image"
initramfs="$images/initramfs-virt"
vmlinuz="$images/vmlinuz-virt"

alpine_version="3.20.9"
kernel_release="6.6.134-0-virt"
default_base="https://dl-cdn.alpinelinux.org/alpine/v3.20/releases/aarch64/netboot"
image_sha256="f8fbdc03e49084b03518c35f13c7a1295a8f7d5bc5ac47f8af1ee4b9f061fa1f"
initramfs_sha256="90f5159c2cbf81b5d6ad7b14a314815589a7077d0e8fa4e8aa0403c3fef458ae"
vmlinuz_sha256="573d0eb4713fc7b631e7242a95fa9d048c60365993658b24d5106a69d0a0e7f2"

say() { printf '%s\n' "$*"; }
skip() { printf 'SKIP: %s\n' "$*" >&2; exit 2; }
fail() { printf 'fetch-system-images: %s\n' "$*" >&2; exit 1; }

sha256_of() {
    sha256sum "$1" | cut -d' ' -f1
}

# Verify one file against an expected digest. A missing file is a normal "not present" result;
# a present file with the wrong digest is a hard error so a corrupted cache is never used.
verify() {
    local path="$1" expected="$2" label="$3" actual
    [ -f "$path" ] || return 1
    actual="$(sha256_of "$path")"
    if [ "$actual" != "$expected" ]; then
        fail "$label checksum mismatch at $path (expected $expected, got $actual)"
    fi
    return 0
}

if verify "$image" "$image_sha256" "Image" && verify "$initramfs" "$initramfs_sha256" "initramfs-virt"; then
    say "system images present and verified: $image (Alpine $alpine_version, $kernel_release)"
    exit 0
fi

base="${ROX_SYSTEM_IMAGES_URL:-}"
if [ -z "$base" ]; then
    if [ "${ROX_SYSTEM_ALLOW_DOWNLOAD:-0}" = "1" ]; then
        base="$default_base"
    else
        skip "testdata/images is incomplete and no ROX_SYSTEM_IMAGES_URL is set (set ROX_SYSTEM_ALLOW_DOWNLOAD=1 to use the public Alpine $alpine_version netboot)"
    fi
fi
base="${base%/}"

for tool in curl sha256sum python3; do
    command -v "$tool" >/dev/null 2>&1 || fail "$tool is required"
done

tmp="$(mktemp -d "${TMPDIR:-/tmp}/rox-system-images.XXXXXX")" || fail "mktemp failed"
trap 'rm -rf "$tmp"' EXIT INT TERM

say "downloading Alpine $alpine_version netboot kernel and initramfs from $base"
curl -fsSL --retry 3 --connect-timeout 20 --max-time 300 \
    -o "$tmp/vmlinuz-virt" "$base/vmlinuz-virt" || fail "download vmlinuz-virt failed"
curl -fsSL --retry 3 --connect-timeout 20 --max-time 300 \
    -o "$tmp/initramfs-virt" "$base/initramfs-virt" || fail "download initramfs-virt failed"

verify "$tmp/vmlinuz-virt" "$vmlinuz_sha256" "vmlinuz-virt"
verify "$tmp/initramfs-virt" "$initramfs_sha256" "initramfs-virt"

# Extract the raw arm64 Image from the compressed payload inside vmlinuz-virt. Scanning for the
# gzip magic and accepting only a complete stream with the arm64 Image header is robust against
# unrelated gzip-looking bytes in the PE wrapper.
python3 - "$tmp/vmlinuz-virt" "$tmp/Image" <<'PY'
import pathlib
import sys
import zlib

source = pathlib.Path(sys.argv[1]).read_bytes()
output = pathlib.Path(sys.argv[2])
offset = 0
while True:
    offset = source.find(b"\x1f\x8b\x08", offset)
    if offset < 0:
        raise SystemExit("no gzip-compressed arm64 Image found in vmlinuz-virt")
    try:
        inflater = zlib.decompressobj(31)
        payload = inflater.decompress(source[offset:]) + inflater.flush()
    except zlib.error:
        offset += 1
        continue
    if inflater.eof and len(payload) > 0x100000 and payload[0x38:0x3C] == b"ARMd":
        output.write_bytes(payload)
        print("extracted " + str(len(payload)) + " byte Image at vmlinuz offset " + str(offset))
        break
    offset += 1
PY
[ -f "$tmp/Image" ] || fail "extracting Image from vmlinuz-virt failed"
verify "$tmp/Image" "$image_sha256" "Image"

mkdir -p "$images" || fail "cannot create $images"
mv "$tmp/Image" "$image"
mv "$tmp/initramfs-virt" "$initramfs"
mv "$tmp/vmlinuz-virt" "$vmlinuz"
( cd "$images" && sha256sum Image initramfs-virt vmlinuz-virt > SHA256SUMS ) \
    || say "warning: could not write $images/SHA256SUMS"

say "system images ready at $images"
