#!/usr/bin/env bash
# Build the real-rootfs system-mode fixtures: an ext4 image of testdata/rootfs and a kernel
# whose initramfs can mount it (virtio_blk + virtio_mmio + ext4).
#
# The Alpine netboot `initramfs-virt` pinned by fetch-system-images.sh does not include the
# ext4 module (it is built for network/squashfs roots).  Alpine's standard ISO initramfs does,
# so this script takes the kernel/initramfs pair from the ISO, decompresses the EFI zboot
# `vmlinuz-virt` into a raw arm64 `Image`, and combines it with the minirootfs image.
#
# The images are not committed (testdata/images is ignored).  The ISO is not downloaded
# implicitly: pass --download, set ROX_SYSTEM_ALLOW_DOWNLOAD=1, or place the ISO at the path
# below.  The ISO is checked against Alpine's published .sha256 when it is downloaded.
#
# Usage:
#   tools/system-rootfs.sh [--iso PATH] [--download] [--size-mib N] [--force]
#
# --force rebuilds the rootfs image; an existing kernel/initramfs pair is reused.
#
# Outputs:
#   testdata/images/rootfs.ext4                ext4 image of testdata/rootfs
#   testdata/images/Image-6.6.121              uncompressed arm64 Image
#   testdata/images/initramfs-virt-6.6.121     ISO initramfs (virtio_blk/mMIO/ext4)
#
# Then run the gated boot test:
#   cargo test -p rox-system --lib alpine_ext4_rootfs_boots_userspace -- --ignored --nocapture
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

iso="${ROX_ALPINE_ISO:-$root/testdata/images/alpine-virt-3.20.9-aarch64.iso}"
download=0
force=0
size_mib=32
while [ $# -gt 0 ]; do
    case "$1" in
        --iso) iso="$2"; shift 2 ;;
        --download) download=1; shift ;;
        --size-mib) size_mib="$2"; shift 2 ;;
        --force) force=1; shift ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "system-rootfs: unknown argument $1" >&2; exit 2 ;;
    esac
done

image="$root/testdata/images/rootfs.ext4"
kernel="$root/testdata/images/Image-6.6.121"
initrd_iso="$root/testdata/images/initramfs-virt-6.6.121"
initrd="$root/testdata/images/initramfs-rootfs-6.6.121"

if [ ! -d "$root/testdata/rootfs" ]; then
    echo "system-rootfs: testdata/rootfs missing; running cargo xtask rootfs"
    cargo xtask rootfs
fi

# 1. ext4 image of the minirootfs.  fakeroot makes `mke2fs -d` copy root ownership.
if [ "$force" -eq 1 ] || [ ! -s "$image" ]; then
    echo "system-rootfs: building $image"
    cargo build -q -p rox-system --example build-rootfs-image
    builder="$root/target/debug/examples/build-rootfs-image"
    if command -v fakeroot >/dev/null 2>&1; then
        fakeroot "$builder" "$root/testdata/rootfs" "$image" "$size_mib"
    else
        "$builder" "$root/testdata/rootfs" "$image" "$size_mib"
    fi
    if command -v e2fsck >/dev/null 2>&1; then
        e2fsck -fn "$image" >/dev/null
        echo "system-rootfs: e2fsck -fn clean"
    fi
else
    echo "system-rootfs: reusing $image (use --force to rebuild)"
fi

# 2. kernel + initramfs from the Alpine ISO.  The ISO's vmlinuz-virt is an EFI zboot wrapper
#    around a gzip-compressed raw Image; rox boots the raw Image.
if [ ! -s "$kernel" ] || [ ! -s "$initrd_iso" ]; then
    if [ ! -s "$iso" ]; then
        if [ "$download" -eq 1 ] || [ "${ROX_SYSTEM_ALLOW_DOWNLOAD:-0}" = 1 ]; then
            url="https://dl-cdn.alpinelinux.org/alpine/v3.20/releases/aarch64/alpine-virt-3.20.9-aarch64.iso"
            echo "system-rootfs: downloading $url"
            mkdir -p "$(dirname "$iso")"
            curl -fL --retry 3 -o "$iso.part" "$url"
            curl -fL --retry 3 -o "$iso.sha256" "$url.sha256"
            expected="$(awk '{print $1}' "$iso.sha256")"
            actual="$(sha256sum "$iso.part" | awk '{print $1}')"
            if [ "$expected" != "$actual" ]; then
                echo "system-rootfs: ISO checksum mismatch (expected $expected, got $actual)" >&2
                exit 1
            fi
            mv "$iso.part" "$iso"
        else
            echo "system-rootfs: missing $iso" >&2
            echo "  download it, pass --iso PATH, or use --download / ROX_SYSTEM_ALLOW_DOWNLOAD=1" >&2
            exit 2
        fi
    fi
    if [ ! -s "$kernel" ] || [ ! -s "$initrd_iso" ]; then
        tmp="$(mktemp -d "${TMPDIR:-/tmp}/rox-iso.XXXXXX")"
        trap 'rm -rf "$tmp"' EXIT
        echo "system-rootfs: extracting boot files from $iso"
        if command -v 7z >/dev/null 2>&1; then
            7z e -y -o"$tmp" "$iso" boot/vmlinuz-virt boot/initramfs-virt >/dev/null
        elif command -v xorriso >/dev/null 2>&1; then
            xorriso -osirrox on -indev "$iso" \
                -extract /boot/vmlinuz-virt "$tmp/vmlinuz-virt" \
                -extract /boot/initramfs-virt "$tmp/initramfs-virt" >/dev/null 2>&1
        else
            echo "system-rootfs: need 7z or xorriso to read the ISO" >&2
            exit 1
        fi
        python3 - "$tmp/vmlinuz-virt" "$tmp/Image" <<'PY'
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
print(f"system-rootfs: decompressed {len(image)} byte arm64 Image")
PY
        install -m 0644 "$tmp/Image" "$kernel"
        install -m 0644 "$tmp/initramfs-virt" "$initrd_iso"
    fi
fi

# 3. A small rootfs initramfs: the stock Alpine init waits for a udev event in
#    nlplug-findfs before it mounts root, which rox does not deliver.  Replace only /init
#    with a script that loads virtio-mmio, virtio-blk and ext4 directly, mounts /dev/vda and
#    switch_roots to the real rootfs.  This is the same module set and the same kernel; the
#    root filesystem, /bin/sh and init are the Alpine ones from the disk.
if [ "$force" -eq 1 ] || [ ! -s "$initrd" ]; then
    if ! command -v cpio >/dev/null 2>&1 || ! command -v gzip >/dev/null 2>&1; then
        echo "system-rootfs: need cpio and gzip to build the rootfs initramfs" >&2
        exit 1
    fi
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/rox-initrd.XXXXXX")"
    trap 'rm -rf "$tmp"' EXIT
    (cd "$tmp" && gzip -dc "$initrd_iso" | cpio -idm --quiet)
    cat > "$tmp/init" <<'INIT'
#!/bin/sh
PATH=/sbin:/bin:/usr/sbin:/usr/bin
export PATH
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sys /sys
$BB mount -t devtmpfs dev /dev 2>/dev/null
echo ROX_INIT_LOADING_MODULES
$BB modprobe virtio_mmio
$BB modprobe virtio_blk
$BB modprobe ext4
echo ROX_INIT_MODULES_OK
i=0
while [ ! -b /dev/vda ]; do
    i=$((i+1))
    [ $i -gt 50 ] && break
    $BB sleep 0.1
done
$BB mkdir -p /root
$BB mount -t ext4 -o rw /dev/vda /root
rc=$?
echo ROX_ROOTFS_MOUNT_RC=$rc
if [ $rc -eq 0 ]; then
    init=
    for arg in $($BB cat /proc/cmdline); do
        case "$arg" in
            init=*) init=${arg#init=} ;;
        esac
    done
    # switch_root does not move the initramfs /proc, /sys and /dev mounts into the new
    # root; do it explicitly so the real rootfs sees /proc/mounts and devtmpfs. Read
    # /proc/cmdline before moving /proc.
    for d in proc sys dev; do
        $BB mkdir -p /root/$d
        $BB mount --move /$d /root/$d 2>/dev/null || true
    done
    echo ROX_ROOTFS_MOUNTED
    exec $BB switch_root /root ${init:-/sbin/init}
fi
echo ROX_ROOTFS_MOUNT_FAILED
exec $BB sh
INIT
    chmod 755 "$tmp/init"
    (cd "$tmp" && find . -print | cpio -o -H newc --quiet | gzip -9 > "$initrd")
    rm -rf "$tmp"
    echo "system-rootfs: built $initrd with the rox rootfs init"
fi

for path in "$image" "$kernel" "$initrd"; do
    [ -s "$path" ] || { echo "system-rootfs: missing $path" >&2; exit 1; }
    printf 'system-rootfs: %-58s %s bytes\n' "$path" "$(stat -c %s "$path")"
done
if command -v cpio >/dev/null 2>&1; then
    listing="$(gzip -dc "$initrd" | cpio -t 2>/dev/null)"
    for module in virtio_mmio virtio_blk ext4; do
        if ! printf '%s\n' "$listing" | grep -c "$module\.ko" >/dev/null; then
            echo "system-rootfs: initramfs has no $module.ko" >&2
            exit 1
        fi
    done
    echo "system-rootfs: initramfs carries virtio_mmio, virtio_blk and ext4"
fi

cat <<MSG
system-rootfs: ready
  kernel:    $kernel  (Alpine 6.6.121-0-virt, raw Image)
  initramfs: $initrd (virtio-mmio, virtio-blk, ext4)
  rootfs:    $image
  cmdline:   earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps root=/dev/vda rw rootfstype=ext4 init=/bin/sh
  test:      cargo test -p rox-system --lib alpine_ext4_rootfs_boots_userspace -- --ignored --nocapture
MSG
