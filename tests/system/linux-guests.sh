#!/usr/bin/env bash
# Build the Linux-guest 9P/network fixtures and run the gated boot tests.
#
# The checked-in Alpine netboot initramfs does not carry the 9p, 9pnet or virtio_net
# modules, so the Linux guest tests need a kernel plus a flat module directory.  This
# script extracts both from Alpine's pinned linux-virt package, exactly as
# tools/system-rootfs.sh extracts the ISO initramfs: the vmlinuz EFI zboot payload is
# decompressed to a raw arm64 Image and the selected .ko.gz modules are expanded into
# testdata/images/modules-6.6.142/.
#
# The package is not downloaded implicitly.  Place it at testdata/images/ or set
# ROX_SYSTEM_ALLOW_DOWNLOAD=1 to use the public Alpine mirror; without either the gate
# exits 2 (skip), like tools/system-boot.sh.
#
# Outputs (testdata/images is gitignored):
#   testdata/images/Image-6.6.142              raw arm64 Image
#   testdata/images/modules-6.6.142/*.ko       flat, uncompressed module directory
#
# Then run:
#   tests/system/linux-guests.sh
# Exit codes: 0 = both tests passed, 1 = failure, 2 = skipped (assets unavailable).
set -uo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root" || exit 1

images="$root/testdata/images"
kernel="$images/Image-6.6.142"
modules="$images/modules-6.6.142"
apk="$images/linux-virt-6.6.142-r0.apk"
release="6.6.142-0-virt"
apk_sha256="35cb4b105e28bf34ed192a33cf23dc834e90492d9d7e8467a699885cf12b0e89"
url="https://dl-cdn.alpinelinux.org/alpine/v3.20/main/aarch64/linux-virt-6.6.142-r0.apk"

module_list=(
    failover.ko net_failover.ko virtio_mmio.ko virtio_net.ko
    netfs.ko fscache.ko 9p.ko 9pnet.ko 9pnet_virtio.ko
    rng-core.ko virtio_rng.ko virtio_blk.ko
)

fail() { printf 'linux-guests: %s\n' "$*" >&2; exit 1; }
skip() { printf 'SKIP: %s\n' "$*" >&2; exit 2; }

if [ ! -s "$kernel" ] || [ ! -d "$modules" ] || [ "$(find "$modules" -name '*.ko' | wc -l)" -lt "${#module_list[@]}" ]; then
    mkdir -p "$images"
    if [ ! -s "$apk" ]; then
        if [ "${ROX_SYSTEM_ALLOW_DOWNLOAD:-0}" != "1" ]; then
            skip "testdata/images/linux-virt-6.6.142-r0.apk missing (set ROX_SYSTEM_ALLOW_DOWNLOAD=1 to download it)"
        fi
        command -v curl >/dev/null 2>&1 || fail "curl is required to download the kernel package"
        echo "linux-guests: downloading $url"
        curl -fL --retry 3 --connect-timeout 20 --max-time 300 -o "$apk.part" "$url" || fail "download failed"
        actual="$(sha256sum "$apk.part" | awk '{print $1}')"
        if [ "$actual" != "$apk_sha256" ]; then
            rm -f "$apk.part"
            fail "kernel package checksum mismatch (expected $apk_sha256, got $actual)"
        fi
        mv "$apk.part" "$apk"
    fi

    command -v tar >/dev/null 2>&1 || fail "tar is required"
    command -v gzip >/dev/null 2>&1 || fail "gzip is required"
    command -v python3 >/dev/null 2>&1 || fail "python3 is required"

    tmp="$(mktemp -d "${TMPDIR:-/tmp}/rox-linux-guests.XXXXXX")" || fail "mktemp failed"
    trap 'rm -rf "$tmp"' EXIT INT TERM

    tar -xzf "$apk" -C "$tmp" --warning=no-unknown-keyword \
        "boot/vmlinuz-virt" \
        "lib/modules/$release/kernel/net/core/failover.ko.gz" \
        "lib/modules/$release/kernel/drivers/net/net_failover.ko.gz" \
        "lib/modules/$release/kernel/drivers/virtio/virtio_mmio.ko.gz" \
        "lib/modules/$release/kernel/drivers/net/virtio_net.ko.gz" \
        "lib/modules/$release/kernel/fs/netfs/netfs.ko.gz" \
        "lib/modules/$release/kernel/fs/fscache/fscache.ko.gz" \
        "lib/modules/$release/kernel/fs/9p/9p.ko.gz" \
        "lib/modules/$release/kernel/net/9p/9pnet.ko.gz" \
        "lib/modules/$release/kernel/net/9p/9pnet_virtio.ko.gz" \
        "lib/modules/$release/kernel/drivers/char/hw_random/rng-core.ko.gz" \
        "lib/modules/$release/kernel/drivers/char/hw_random/virtio-rng.ko.gz" \
        "lib/modules/$release/kernel/drivers/block/virtio_blk.ko.gz" 2>/dev/null \
        || fail "cannot extract $apk (need boot/vmlinuz-virt and the linux-virt modules)"

    python3 - "$tmp/boot/vmlinuz-virt" "$kernel" <<'PY' || fail "cannot decompress vmlinuz-virt"
import sys
import zlib

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
if data[0x38:0x3c] == b"ARMd":
    image = data
else:
    offset = data.find(b"\x1f\x8b\x08")
    if offset < 0:
        raise SystemExit(f"{src}: not a raw Image and no gzip payload found")
    image = zlib.decompressobj(31).decompress(data[offset:])
if image[0x38:0x3c] != b"ARMd":
    raise SystemExit(f"{src}: decompressed payload is not an arm64 Image")
open(dst, "wb").write(image)
print(f"linux-guests: decompressed {len(image)} byte arm64 Image")
PY

    rm -rf "$modules"
    mkdir -p "$modules"
    while IFS= read -r gz; do
        name="$(basename "$gz" .gz)"
        gzip -dc "$gz" > "$modules/$name" || fail "cannot decompress $gz"
    done < <(find "$tmp/lib/modules" -name '*.ko.gz' | sort)
    echo "linux-guests: extracted $(find "$modules" -name '*.ko' | wc -l) modules to $modules"
fi

for module in "${module_list[@]}"; do
    [ -s "$modules/$module" ] || fail "missing $modules/$module"
done

echo "linux-guests: kernel=$kernel modules=$modules"
status=0

run_test() {
    local name="$1"
    echo "linux-guests: running $name"
    if ! env ROX_LINUX_KERNEL="$kernel" ROX_LINUX_MODULES="$modules" \
        cargo test -q -p rox-system --lib "$name" -- --ignored --nocapture; then
        status=1
    fi
}

run_test linux_initramfs_mounts_and_writes_9p_share
run_test linux_guest_virtio_net_loopback_smoke
run_test linux_guest_uses_multiport_virtio_console
run_test linux_guest_reads_virtio_rng
run_test linux_guest_uses_virtio_pci_block
run_test linux_guest_binds_virtio_pci_with_msix
# ACPI cannot boot Linux on rox without EFI firmware; the probe asserts the recorded
# blocker (see tests/system/ACPI-BOOT.md) under its own 180 s wall bound.
run_test linux_acpi_boot_probe_documents_the_efi_blocker

if [ "$status" -ne 0 ]; then
    echo "linux-guests: FAILED" >&2
    exit 1
fi
echo "linux-guests: PASS (9P mount/write, network UDP/TCP, multiport console, virtio-rng, virtio-pci INTx block, virtio-pci MSI-X through the GICv3 ITS, and the bounded ACPI boot probe that documents the EFI-only table mapping)"
