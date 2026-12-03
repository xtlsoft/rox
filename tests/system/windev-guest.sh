#!/usr/bin/env bash
# Boot the Alpine virt kernel with the Windows-on-Arm device models (NVMe, xHCI + USB HID /
# mass storage) and check that the stock Linux drivers bind and move data.
#
# Usage: tests/system/windev-guest.sh [nvme|xhci|all] [extra rox args...]
# Env:   ROX (rox binary, default target/release/rox), ROX_SYSTEM_IMAGES (dir with Image,
#        initramfs-virt, modloop-virt; default ~/.cache/rox/system/alpine-3.20.9),
#        ROX_WINDEV_WORK (scratch dir, default target/tmp/windev).
# Exit codes: 0 = pass, 1 = failure, 2 = skipped (images or host tools missing).
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
what="${1:-all}"; shift || true
rox="${ROX:-$root/target/release/rox}"
images="${ROX_SYSTEM_IMAGES:-$HOME/.cache/rox/system/alpine-3.20.9}"
work="${ROX_WINDEV_WORK:-$root/target/tmp/windev}"
skip() { printf 'SKIP: %s\n' "$*" >&2; exit 2; }
fail() { printf 'windev-guest: FAIL: %s\n' "$*" >&2; exit 1; }
for f in Image initramfs-virt modloop-virt; do
    [ -s "$images/$f" ] || skip "$images/$f missing (run 'rox system --alpine' once and fetch modloop-virt)"
done
for t in unsquashfs mksquashfs cpio gzip; do
    command -v "$t" >/dev/null || skip "$t not installed"
done
[ -x "$rox" ] || fail "rox binary $rox missing"
mkdir -p "$work"
kver="$(gzip -dc "$images/initramfs-virt" | cpio -t 2>/dev/null | sed -n 's@^lib/modules/\([^/]*\)/.*@\1@p' | head -1)"
[ -n "$kver" ] || fail "cannot find the kernel version in initramfs-virt"
mods="$work/mods"
# Modules in load order (all taken from modloop-virt so their versions match).
modlist=(lib/crc64 lib/crc64-rocksoft crypto/crc64_rocksoft_generic block/t10-pi
    drivers/nvme/host/nvme-core drivers/nvme/host/nvme drivers/input/evdev
    drivers/scsi/scsi_common drivers/scsi/scsi_mod drivers/scsi/sd_mod)
if [ ! -s "$mods/nvme.ko" ] || [ ! -s "$mods/order" ]; then
    rm -rf "$work/sq" "$mods" && mkdir -p "$mods"
    paths=(); for m in "${modlist[@]}"; do paths+=("modules/$kver/kernel/$m.ko"); done
    unsquashfs -q -n -d "$work/sq" "$images/modloop-virt" "${paths[@]}" >/dev/null 2>&1
    : > "$mods/order"
    for m in "${modlist[@]}"; do
        f="$work/sq/modules/$kver/kernel/$m.ko"
        [ -s "$f" ] || fail "$m.ko not found in modloop-virt"
        cp "$f" "$mods/" && basename "$f" >> "$mods/order"
    done
    rm -rf "$work/sq"
fi
# Guest init: load the drivers from the stock initramfs plus the extracted ones, then probe.
ov="$work/overlay"; rm -rf "$ov"; mkdir -p "$ov/windev"
cp "$mods"/*.ko "$mods/order" "$ov/windev/"
cat > "$ov/windev-init" <<INIT
#!/bin/busybox sh
/bin/busybox --install -s /bin 2>/dev/null
mount -t proc proc /proc; mount -t sysfs sys /sys; mount -t devtmpfs dev /dev; mkdir -p /tmp
k=/lib/modules/$kver/kernel
ld() { insmod "\$1" 2>/dev/null; }
for m in \$(cat /windev/order); do ld /windev/\$m; done
mode="\$(sed -n 's/.*windev=\([a-z]*\).*/\1/p' /proc/cmdline)"
if [ "\$mode" = nvme ] || [ "\$mode" = all ]; then
    ld \$k/fs/squashfs/squashfs.ko
    for i in 1 2 3 4 5 6 7 8 9 10; do [ -b /dev/nvme0n1 ] && break; sleep 1; done
    cat /sys/class/nvme/nvme0/model 2>/dev/null | sed 's/^/NVME_MODEL /'
    echo "NVME_SIZE \$(cat /sys/block/nvme0n1/size 2>/dev/null)"
    mkdir -p /mnt && mount -t squashfs -o ro /dev/nvme0n1 /mnt && cat /mnt/marker.txt
    sum="\$(cat /mnt/blob.bin | md5sum | cut -d' ' -f1)"; echo "NVME_BLOB \$sum"
    umount /mnt
    # Write 1 MiB of a pattern at 8 MiB, drop caches, read it back.
    yes ROXNVME | head -c 1048576 > /tmp/pat
    dd if=/tmp/pat of=/dev/nvme0n1 bs=65536 seek=128 conv=fsync 2>/dev/null
    echo 3 > /proc/sys/vm/drop_caches
    w="\$(dd if=/dev/nvme0n1 bs=65536 skip=128 count=16 2>/dev/null | md5sum | cut -d' ' -f1)"
    p="\$(md5sum < /tmp/pat | cut -d' ' -f1)"
    [ "\$w" = "\$p" ] && echo NVME_WRITE_OK
    grep -m1 -i nvme /proc/interrupts | sed 's/^/NVME_IRQ /'
fi
if [ "\$mode" = xhci ] || [ "\$mode" = all ]; then
    for m in usb-common usbcore xhci-hcd xhci-pci; do ld \$(find \$k/drivers/usb -name \$m.ko); done
    ld \$k/drivers/hid/hid.ko; ld \$k/drivers/hid/usbhid/usbhid.ko; ld \$k/drivers/hid/hid-generic.ko
    ld \$k/drivers/usb/storage/usb-storage.ko; ld \$k/fs/squashfs/squashfs.ko
    sleep 4
    for d in /sys/bus/usb/devices/*; do
        [ -f \$d/idVendor ] && echo "USB_DEV \$(basename \$d) \$(cat \$d/idVendor):\$(cat \$d/idProduct) \$(cat \$d/product 2>/dev/null)"
    done
    grep -h "^N: Name" /proc/bus/input/devices | sed 's/^/INPUT /'
    for i in 1 2 3 4 5 6; do [ -b /dev/sda ] && break; sleep 1; done
    mkdir -p /mnt && mount -t squashfs -o ro /dev/sda /mnt && sed 's/^/USB_/' /mnt/marker.txt && umount /mnt
fi
echo WINDEV_DONE
poweroff -f
INIT
chmod +x "$ov/windev-init"
(cd "$ov" && find . | cpio -o -H newc 2>/dev/null) > "$work/overlay.cpio"
cat "$images/initramfs-virt" "$work/overlay.cpio" > "$work/initrd"
# Disk: a squashfs with a marker and a random blob, padded to 16 MiB for the write test.
rm -rf "$work/fs" && mkdir -p "$work/fs"
echo "NVME_MARKER windev-ok" > "$work/fs/marker.txt"
head -c 3000000 /dev/urandom > "$work/fs/blob.bin"
blob_sum="$(md5sum < "$work/fs/blob.bin" | cut -d' ' -f1)"
rm -f "$work/disk.img"
mksquashfs "$work/fs" "$work/disk.img" -quiet -noappend >/dev/null || fail "mksquashfs"
truncate -s 16M "$work/disk.img"
cp "$work/disk.img" "$work/usb.img"
args=()
case "$what" in
    nvme) args+=(--nvme "$work/disk.img") ;;
    xhci) args+=(--usb="$work/usb.img") ;;
    all) args+=(--nvme "$work/disk.img" --usb="$work/usb.img") ;;
    *) fail "unknown mode $what" ;;
esac
log="$work/console-$what.log"
timeout 600 "$rox" system -k "$images/Image" -i "$work/initrd" -m 512M --timeout "${ROX_WINDEV_TIMEOUT:-500}" \
    -a "console=ttyAMA0 rdinit=/windev-init panic=-1 windev=$what ${ROX_WINDEV_APPEND:-}" "${args[@]}" "$@" \
    </dev/null >"$log" 2>&1
status=$?
grep -E "^(NVME|USB|INPUT|WINDEV)" "$log" | tr -d '\r'
grep -q WINDEV_DONE "$log" || fail "guest did not finish (status $status); see $log"
if [ "$what" != xhci ]; then
    grep -q "NVME_MARKER windev-ok" "$log" || fail "NVMe squashfs mount failed; see $log"
    grep -q "NVME_BLOB $blob_sum" "$log" || fail "NVMe blob checksum mismatch; see $log"
    grep -q NVME_WRITE_OK "$log" || fail "NVMe write/read-back failed; see $log"
    host="$(dd if="$work/disk.img" bs=65536 skip=128 count=16 2>/dev/null | md5sum | cut -d' ' -f1)"
    want="$(yes ROXNVME | head -c 1048576 | md5sum | cut -d' ' -f1)"
    [ "$host" = "$want" ] || fail "NVMe write did not reach the host file"
fi
if [ "$what" != nvme ]; then
    grep -q "USB_NVME_MARKER windev-ok" "$log" || fail "USB mass storage mount failed; see $log"
    grep -q "INPUT.*[Kk]eyboard" "$log" || fail "USB keyboard not bound; see $log"
    grep -q "INPUT.*[Tt]ablet" "$log" || fail "USB tablet not bound; see $log"
fi
echo "windev-guest: $what PASS"
