#!/usr/bin/env bash
# Fetch arm64 rootfs images listed in images.lock into ${ROX_COMPAT_STORE:-~/.cache/rox-compat}/rootfs/<name>/ (kept outside the view: file watchers choke on it).
#   fetch.sh [--pin] [name...]
# Uses `docker pull --platform linux/arm64` + create + export (via sudo if the docker socket is not
# accessible). Trees are extracted as root (ownership/setuid matter for postgres etc.), so removing
# them needs `sudo rm -rf`. With --pin, images.lock is rewritten with name@sha256 digests.
# Re-running skips names whose extracted tree already matches the pinned digest.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"
store="${ROX_COMPAT_STORE:-$HOME/.cache/rox-compat}"; out="$store/rootfs"; mkdir -p "$out"
pin=0; [ "${1:-}" = "--pin" ] && { pin=1; shift; }
want=" $* "
D=docker; docker info >/dev/null 2>&1 || D="sudo -n docker"
# Absolute symlinks (var/run -> /run ...) make host-side tree walkers (cobuild sync) leave the tree
# and fail with EACCES: rewrite them relative to the rootfs (same meaning inside the chroot), and
# make everything readable (trees are root-owned, ownership is kept for the guest).
contain_rootfs() {
  local root="$1" link target
  sudo -n find "$root" -type l -lname '/*' -print0 | while IFS= read -r -d '' link; do
    target="$(sudo -n readlink "$link")"
    sudo -n ln -sfn "$(realpath -m --relative-to="$(dirname "$link")" "$root$target")" "$link"
  done
  sudo -n chmod -R u+rwX,go+rX "$root" 2>/dev/null || true
}
[ "${1:-}" = "--contain" ] && { shift; names=("$@"); [ ${#names[@]} = 0 ] && names=($(ls "$out")); for n in "${names[@]}"; do contain_rootfs "$out/$n"; done; exit 0; }
tmplock="$(mktemp)"
while read -r name ref; do
  case "$name" in ''|\#*) continue;; esac
  if [ -n "$*" ] && [[ "$want" != *" $name "* ]]; then echo "$name $ref" >>"$tmplock"; continue; fi
  if [ -f "$out/$name/.compat-digest" ] && [[ "$ref" == *@sha256:* ]] && [ "$(cat "$out/$name/.compat-digest")" = "${ref#*@}" ]; then
    echo "[fetch] $name up to date"; echo "$name $ref" >>"$tmplock"; continue
  fi
  echo "[fetch] $name <- $ref"
  $D pull -q --platform linux/arm64 "$ref" >/dev/null
  digest="$($D image inspect --format '{{index .RepoDigests 0}}' "$ref" | sed 's/.*@//')"
  base="${ref%%@*}"
  cid="$($D create --platform linux/arm64 "$ref" /bin/true)"
  sudo -n rm -rf "$out/$name"; sudo -n mkdir -p "$out/$name"
  $D export "$cid" | sudo -n tar -x -p -C "$out/$name" --exclude='dev/*'
  $D rm "$cid" >/dev/null
  $D image inspect --platform linux/arm64 --format '{{range .Config.Env}}{{println .}}{{end}}' "$ref" | sudo -n tee "$out/$name/.compat-env" >/dev/null
  contain_rootfs "$out/$name"
  echo "$digest" | sudo -n tee "$out/$name/.compat-digest" >/dev/null
  echo "$name ${base}@${digest}" >>"$tmplock"
done <"$here/images.lock"
[ "$pin" = 1 ] && cp "$tmplock" "$here/images.lock.new" && { { grep '^#' "$here/images.lock"; cat "$tmplock"; } >"$here/images.lock.tmp"; mv "$here/images.lock.tmp" "$here/images.lock"; rm -f "$here/images.lock.new"; }
rm -f "$tmplock"
