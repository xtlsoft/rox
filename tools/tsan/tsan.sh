#!/usr/bin/env bash
# ThreadSanitizer build of rox and runs under it (docs/design/PARALLEL-THREADS.md §24).
#   tools/tsan/tsan.sh build                 build target/tsan/.../rox (and the thread test binaries)
#   tools/tsan/tsan.sh run [rox args...]     run the TSAN rox; reports go to target/tsan/logs/run.<pid>
#   tools/tsan/tsan.sh guests [REPS]         the thread guests of tools/soak/guests.tsv (parallel mode)
#   tools/tsan/tsan.sh tests [FILTER]        rox-cli tests threads, parallel_threads, parallel_regions
#   tools/tsan/tsan.sh apps                  zstd -T4, xz -T4, busybox pipelines in the Alpine root
#   tools/tsan/tsan.sh summary [LOGDIR]      reports grouped by their top rox frames
# The toolchain is the pinned stable one with RUSTC_BOOTSTRAP=1: it ships rust-src and the
# sanitizer runtime, so std is rebuilt instrumented (-Zbuild-std; needs the registry online
# once for std's own dependencies). Generated code and the guest memory it touches are
# invisible to TSAN. ROX_THREADS_SHUFFLE and friends pass through.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
target=x86_64-unknown-linux-gnu
dir="$root/target/tsan"
rox="$dir/$target/release/rox"
logs="${TSAN_LOGS:-$dir/logs}"
mkdir -p "$logs" "$root/target/tmp"
export TMPDIR="${TMPDIR:-$root/target/tmp}"

cargo_tsan() {
  # No LTO and unwinding panics: build-std has no panic_abort unless asked, and the reports
  # want line tables. `rox_tsan` makes the address-space reservation skip TSAN's shadow.
  ( cd "$root" && RUSTC_BOOTSTRAP=1 \
    RUSTFLAGS="-Zsanitizer=thread --cfg rox_tsan --check-cfg cfg(rox_tsan)" \
    CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_PANIC=unwind CARGO_PROFILE_RELEASE_DEBUG=1 \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_TARGET_DIR="$dir" \
    cargo "$@" -Zbuild-std --target "$target" --release )
}
options() {  # $1: log name
  echo "suppressions=$here/suppressions.txt log_path=$logs/$1 exitcode=0 die_after_fork=0 history_size=4 second_deadlock_stack=1 ${TSAN_EXTRA:-}"
}
need_rox() { [ -x "$rox" ] || cargo_tsan build -p rox-cli; }

cmd="${1:-}"; [ $# -gt 0 ] && shift
case "$cmd" in
build)
  cargo_tsan build -p rox-cli
  cargo_tsan test -p rox-cli --test threads --test parallel_threads --test parallel_regions --no-run
  ;;
run)
  need_rox
  TSAN_OPTIONS="$(options run)" exec "$rox" "$@"
  ;;
guests)
  need_rox
  reps="${1:-1}"; g="$dir/guests"; mkdir -p "$g"
  for src in "$root"/crates/rox-cli/tests/guests/par/*.c; do
    exe="$g/$(basename "$src" .c)"
    [ "$exe" -nt "$src" ] || aarch64-linux-gnu-gcc "$src" -o "$exe" -O2 -pthread -static -w
  done
  fail=0
  for rep in $(seq "$reps"); do
    while IFS= read -r line; do
      case "$line" in '#'*|'') continue ;; esac
      name="$(cut -f1 <<<"$line")"; src="$(cut -f2 <<<"$line")"; args="$(cut -f3 <<<"$line")"
      want="$(cut -f5 <<<"$line")"
      start=$(date +%s); rc=0
      # shellcheck disable=SC2086
      got="$(cd "$g" && TSAN_OPTIONS="$(options "guest-$name")" timeout 600 "$rox" --engine t2 \
        "./${src%.c}" $args 2>"$logs/guest-$name.stderr" </dev/null)" || rc=$?
      verdict=ok
      case "$want" in
        @*) [ "$rc" = 0 ] || verdict=FAIL ;;
        *) [ "$rc" = 0 ] && [ "$got" = "$(printf '%b' "$want")" ] || verdict=FAIL ;;
      esac
      [ "$verdict" = ok ] || fail=1
      n=$(cat "$logs/guest-$name".[0-9]* 2>/dev/null | grep -c '^WARNING: ThreadSanitizer' || true)
      echo "$name: $verdict rc=$rc $(( $(date +%s) - start ))s, $n report(s) so far"
    done < "$root/tools/soak/guests.tsv"
  done
  exit $fail
  ;;
tests)
  # The test binaries run the rox next to them, which is the TSAN build here. Slow hosts trip
  # the tests' own time limits: the reports matter, not every verdict.
  # (Built without TSAN_OPTIONS in the environment: rustc fails to load proc macros with it.)
  cargo_tsan test -p rox-cli --test threads --test parallel_threads --test parallel_regions \
    --no-run --message-format=json 2>/dev/null | python3 -c '
import json, sys
for l in sys.stdin:
    try: m = json.loads(l)
    except ValueError: continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") and "test" in m["target"]["kind"]:
        print(m["executable"])' | while read -r exe; do
    echo "== $(basename "$exe")"
    ( cd "$root/crates/rox-cli" && TSAN_OPTIONS="$(options test)" "$exe" --test-threads "${TSAN_JOBS:-4}" "$@" ) || true
  done
  ;;
apps)
  need_rox
  r="${ROX_APPS_ROOT:-/home/ubuntu/repos/rox/target/apps/root-aarch64}"
  [ -d "$r" ] || { echo "tsan: no Alpine root at $r (set ROX_APPS_ROOT)" >&2; exit 2; }
  work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
  head -c 32000000 "$rox" > "$work/data"
  run() { local name=$1; shift; TSAN_OPTIONS="$(options "app-$name")" "$rox" --engine t2 -L "$r" "$@"; }
  sum="$(sha256sum < "$work/data")"
  check() { [ "$2" = "$sum" ] && echo "$1: ok" || { echo "$1: FAIL"; return 1; }; }
  fail=0
  check zstd-T4 "$(run zstd "$r/usr/bin/zstd" -T4 -3 -c "$work/data" | zstd -dc | sha256sum)" || fail=1
  check xz-T4 "$(run xz "$r/usr/bin/xz" -T4 -1 -c "$work/data" | xz -dc | sha256sum)" || fail=1
  check sh-pipeline "$(run sh "$r/bin/busybox" sh -c "cat '$work/data' | gzip -1 | gzip -dc | cat" | sha256sum)" || fail=1
  check sh-jobs "$(run shjobs "$r/bin/busybox" sh -c "for i in 1 2 3 4; do (gzip -1 < '$work/data' | wc -c > /dev/null) & done; wait; cat '$work/data'" | sha256sum)" || fail=1
  exit $fail
  ;;
summary)
  exec python3 "$here/summary.py" "${1:-$logs}"
  ;;
*)
  sed -n '2,9p' "$0" >&2; exit 2 ;;
esac
