#!/usr/bin/env bash
# Interleaved A/B timing of two rox binaries on the Alpine app workloads.
#   BASE=<rox> NEW=<rox> tools/bench/ab.sh [RUNS] [APPS] [ENGINE]
#   APPS: comma list from xz,zstd,gzip,bzip2,lua,sqlite,sh (default all); ENGINE default t2.
# Runs BASE and NEW alternately (ABAB...) to cancel host drift, checks both produce the same
# output digest, and prints medians plus NEW/BASE speedup. Code cache is forced off.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
runs="${1:-5}"; apps="${2:-xz,zstd,gzip,bzip2,lua,sqlite,sh}"; engine="${3:-t2}"
: "${BASE:?set BASE=<baseline rox>}"; : "${NEW:?set NEW=<candidate rox>}"
A="$root/target/apps"; R="$A/root-aarch64"; IN="$A/input.txt"
export ROX_CODE_CACHE=0
cmd_for() {
  case "$1" in
    xz)     echo "$R/usr/bin/xz -6 -c -T1 $IN" ;;
    zstd)   echo "$R/usr/bin/zstd -16 -c -q $IN" ;;
    gzip)   echo "$R/bin/gzip -6 -c $IN" ;;
    bzip2)  echo "$R/usr/bin/bzip2 -9 -c $IN" ;;
    lua)    echo "$R/usr/bin/lua5.4 $A/work.lua" ;;
    sqlite) echo "$R/usr/bin/sqlite3 :memory: -init $A/work.sql .quit" ;;
    *) return 1 ;;
  esac
}
now() { date +%s%N; }
median() { sort -n | awk '{a[NR]=$1} END{print (NR%2)?a[(NR+1)/2]:int((a[NR/2]+a[NR/2+1])/2)}'; }
printf '%-8s %10s %10s %8s\n' app base_ms new_ms speedup
for app in ${apps//,/ }; do
  if [ "$app" = sh ]; then
    run() { "$1" --engine "$engine" -L "$R" "$R/bin/busybox" sh -c 'i=0; while [ $i -lt 200000 ]; do i=$((i+1)); done; echo $i'; }
  else
    c="$(cmd_for "$app")" || { echo "unknown app $app" >&2; continue; }
    # shellcheck disable=SC2086
    run() { "$1" --engine "$engine" -L "$R" $c; }
  fi
  bt=(); nt=(); bd=""; nd=""
  for ((i=0;i<runs;i++)); do
    for side in base new; do
      bin=$BASE; [ $side = new ] && bin=$NEW
      t0=$(now); d=$(run "$bin" 2>/dev/null | sha256sum | cut -c1-16); t1=$(now)
      ms=$(( (t1-t0)/1000000 ))
      if [ $side = base ]; then bt+=("$ms"); bd=$d; else nt+=("$ms"); nd=$d; fi
    done
  done
  bm=$(printf '%s\n' "${bt[@]}" | median); nm=$(printf '%s\n' "${nt[@]}" | median)
  flag=""; [ "$bd" != "$nd" ] && flag="  OUTPUT MISMATCH"
  awk -v a="$app" -v b="$bm" -v n="$nm" -v f="$flag" 'BEGIN{printf "%-8s %10d %10d %7.3fx%s\n",a,b,n,(n>0?b/n:0),f}'
done
