#!/usr/bin/env bash
# Privileged part of one compat run. Invoked by runner.py as:
#   sudo -n unshare -m -p -f [-n] --kill-child guest-run.sh \
#        ROOTFS WORK HOSTDIR USER NET MODE ENGINE TIMEOUT -- CMD...
# Mounts a throw-away overlay over ROOTFS (so the base tree is never modified), a minimal /dev,
# /proc and /tmp, bind-mounts HOSTDIR (rox + host libs + qemu-aarch64) at /opt/compat-host and runs
# `/bin/sh -c CMD` inside a chroot under the chosen emulator.
#   MODE: qemu | rox (chroot + `rox -L /`) | rox-rootfs (host `rox --rootfs`, needs WS-C)
set -u
rootfs=$1 work=$2 hostdir=$3 user=$4 net=$5 mode=$6 engine=$7 tmo=$8; shift 9
cmd=$*
mkdir -p "$work/up" "$work/wk" "$work/m"
mount -t overlay overlay -o "lowerdir=$rootfs,upperdir=$work/up,workdir=$work/wk" "$work/m" || exit 125
m=$work/m
mkdir -p "$m/opt/compat-host" "$m/proc" "$m/dev" "$m/tmp" "$m/root" "$m/run"
mount --bind "$hostdir" "$m/opt/compat-host" && mount -o remount,bind,ro "$m/opt/compat-host"
mount -t proc proc "$m/proc"
mount -t tmpfs -o mode=755,size=64m tmpfs "$m/dev"
for d in "null 1 3" "zero 1 5" "full 1 7" "random 1 8" "urandom 1 9" "tty 5 0"; do
  set -- $d; mknod -m 666 "$m/dev/$1" c "$2" "$3"
done
mkdir -p "$m/dev/shm" "$m/dev/pts"; mount -t tmpfs -o mode=1777 tmpfs "$m/dev/shm"
mount -t devpts -o newinstance,ptmxmode=0666,mode=620 devpts "$m/dev/pts" && ln -sf pts/ptmx "$m/dev/ptmx"
# Never hand the (root) guest a descriptor on a host device node: an inherited stdin opened on
# the host's /dev/null let a guest fchmod(0, 0755) break /dev/null for the whole machine.
exec <"$m/dev/null"
ln -sf /proc/self/fd "$m/dev/fd"; ln -sf /proc/self/fd/0 "$m/dev/stdin"; ln -sf /proc/self/fd/1 "$m/dev/stdout"; ln -sf /proc/self/fd/2 "$m/dev/stderr"
mount -t tmpfs -o mode=1777,size=1g tmpfs "$m/tmp"
[ -d "$m/var/tmp" ] && chmod 1777 "$m/var/tmp"
if [ "$net" = 0 ]; then ip link set lo up 2>/dev/null; else cp /etc/resolv.conf "$m/etc/resolv.conf" 2>/dev/null; fi
# image environment (docker Config.Env) + defaults
envargs=(HOME=/root TERM=dumb LANG=C.UTF-8 PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
if [ -f "$rootfs/.compat-env" ]; then while IFS= read -r l; do [ -n "$l" ] && envargs+=("$l"); done <"$rootfs/.compat-env"; fi
[ "$user" != root ] && envargs+=(HOME=/tmp)
# The thread-shuffle debug knob, when the caller set it (tools/soak/soak.sh --shuffle).
[ -n "${ROX_THREADS_SHUFFLE:-}" ] && envargs+=("ROX_THREADS_SHUFFLE=$ROX_THREADS_SHUFFLE" "ROX_THREADS_SHUFFLE_SEED=${ROX_THREADS_SHUFFLE_SEED:-1}")
H=/opt/compat-host
# An engine spelled ENGINE+coop runs rox with --threads=coop (one host thread schedules the guest
# threads); ENGINE+parallel runs --threads=parallel (the default, so the same as plain ENGINE).
# The suffix is not part of the engine name rox sees.
roxargs=()
# A further +perf suffix (t2+perf, t2+coop+perf) runs rox with --profile=performance.
case $engine in
  *+perf) engine=${engine%+perf}; roxargs+=(--profile=performance) ;;
esac
case $engine in
  *+parallel) engine=${engine%+parallel}; roxargs+=(--threads=parallel) ;;
  *+coop) engine=${engine%+coop}; roxargs+=(--threads=coop) ;;
esac
case $mode in
  qemu)  emu=("$H/qemu-aarch64" -L /) ;;
  rox)
    if [ -x "$H/ld.so" ]; then
      rox_exec=("$H/ld.so" --library-path "$H" "$H/rox")
    else
      rox_exec=("$H/rox")
    fi
    if [ "$engine" = strace ]; then emu=("${rox_exec[@]}" --strace -L /); else emu=("${rox_exec[@]}" --engine "$engine" "${roxargs[@]}" -L /); fi ;;
  rox-rootfs) emu=() ;;
esac
ulimit -c 0
# resolve a user name against the guest's /etc/passwd (chroot would consult the host's)
case $user in *[!0-9:]*) uid=$(awk -F: -v u="$user" '$1==u{print $3":"$4}' "$m/etc/passwd"); [ -n "$uid" ] && user=$uid ;; esac
t0=$EPOCHREALTIME
# rox-rootfs runs as root outside the chroot: never let it bind the host's /dev or /tmp (a root
# guest's `ld -o /dev/null` chmods the node to 0755). Bind the private ones built above instead.
if [ "$mode" = rox-rootfs ]; then
  /usr/bin/env -i "${envargs[@]}" /usr/bin/timeout -k 5 "$tmo" "$hostdir/rox" --rootfs "$m" --no-default-binds --bind "$m/dev:/dev" --bind "$m/tmp:/tmp" --engine "$engine" "${roxargs[@]}" /bin/sh -c "$cmd"
  rc=$?
else
  if [ "$engine" = strace ]; then   # diagnosis run: keep only the interesting stderr lines
    /usr/bin/env -i "${envargs[@]}" /usr/bin/timeout -k 5 "$tmo" /usr/bin/chroot --userspec="$user" "$m" "${emu[@]}" /bin/sh -c "$cmd" 2>"$work/err"
    rc=$?
    grep -aE 'syscall unknown|undefined instruction' "$work/err" | sed -E 's/^rox: [^ ]+ ?//; s/\[[0-9]+\]//; s/args=.*//; s/pc=0x[0-9a-f]+//' | sort | uniq -c | sort -rn | head -20 >&2
  else
    /usr/bin/env -i "${envargs[@]}" /usr/bin/timeout -k 5 "$tmo" /usr/bin/chroot --userspec="$user" "$m" "${emu[@]}" /bin/sh -c "$cmd"
    rc=$?
  fi
fi
t1=$EPOCHREALTIME
echo "$t0 $t1" >"$work/time"
exit $rc
