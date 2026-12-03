#!/usr/bin/env bash
# Long, resumable differential fuzz campaign: seeded A64/AdvSIMD/SVE cases over many seeds,
# run as independent rox-fuzz workers under qemu-aarch64 and rox T0.
#
#   ./tools/fuzz-long.sh --list
#   ./tools/fuzz-long.sh                                  # 4000 extended cases, four seeds
#   ./tools/fuzz-long.sh --hours 24 --cases 0 --profile core --jobs 8
#   ./tools/fuzz-long.sh --hours 72 --cases 0 --profile core --jobs 8
#   ./tools/fuzz-long.sh --seeds 0x1000-0x100f --cases 8000 --jobs 8
#   ./tools/fuzz-long.sh --status
#
# A campaign is resumable. Every seed owns target/fuzz-long/seed-0x<seed>/ with its corpus/,
# logs/ and an atomically replaced state file; the next run continues each seed at the first
# case that was not committed. The campaign-level progress.log, failures.log and campaign
# manifest make a killed run auditable, and a lock file keeps two invocations from sharing one
# output directory. --hours turns the case count into a time budget: --cases 0 with --hours 24
# (or 72) runs for the wall-clock budget and can be restarted with the same command until the
# operator stops it.
#
# The default is the extended profile, which deliberately includes the forms tracked in
# crates/rox-difftest/corpus/known-gaps. A mismatch is shrunk to a self-contained assembly case
# under the seed's corpus/ and recorded in failures.log. Use the core profile for a green long
# regression run.
#
# Environment variables (CLI flags override them):
#   ROX_FUZZ_LONG_CASES        total cases across all seeds (default 4000; 0 means unbounded)
#   ROX_FUZZ_LONG_SEEDS        space/comma separated seeds or inclusive ranges (default four)
#   ROX_FUZZ_LONG_JOBS         parallel seed workers (default 4)
#   ROX_FUZZ_LONG_PROFILE      core|extended (default extended)
#   ROX_FUZZ_LONG_KIND         a64|advsimd|sve or empty for mixed (default empty)
#   ROX_FUZZ_LONG_OUT          campaign root (default target/fuzz-long)
#   ROX_FUZZ_LONG_HOURS        wall-clock budget in hours, fractions allowed (default 0 = none)
#   ROX_FUZZ_LONG_CHUNK        cases per resumable chunk (default 25)
#   ROX_FUZZ_LONG_MAX_FAILURES stop the campaign after N new mismatches (default 0 = no cap)
#   ROX_FUZZ_LONG_SHRINK       1 to delta-debug mismatches, 0 to keep full sequences (default 1)
#   ROX_FUZZ_LONG_MAX_SEEDS    cap on expanded seed ranges (default 256)
set -uo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root" || exit 1

die() {
    printf 'fuzz-long: %s\n' "$*" >&2
    exit 2
}
info() {
    printf 'fuzz-long: %s\n' "$*"
}
now() {
    date -u +%Y-%m-%dT%H:%M:%SZ
}

usage() {
    cat <<'EOF'
usage: tools/fuzz-long.sh [options]

  --list, -l              print the resolved campaign and exit
  --status                print the campaign manifest and per-seed state, then exit
  --hours H               wall-clock budget in hours (fractions allowed); 0 disables it
  --cases N               total cases across seeds; 0 with --hours runs until the deadline
  --seeds LIST            seeds or inclusive ranges, e.g. "0x10-0x13 0x99"
  --jobs N                parallel seed workers
  --profile P             core or extended
  --kind K                a64, advsimd, sve or empty for mixed
  --out DIR               campaign root (default target/fuzz-long)
  --chunk N               cases per resumable chunk
  --max-failures N        stop after N mismatches; 0 means no cap
  --no-shrink             keep the full failing sequence instead of delta-debugging it
  --reset                 archive an existing campaign root and start over
  -h, --help              show this help

Re-running the same command resumes every seed at its first uncommitted case. The state files
are replaced atomically after each chunk, so a killed process repeats at most one chunk.
EOF
}

cases="${ROX_FUZZ_LONG_CASES:-4000}"
seed_text="${ROX_FUZZ_LONG_SEEDS:-0x00726f785f66757a 0x0bad1dea0bad1dea 0x5eed5eed5eed5eed 0x0123456789abcdef}"
jobs="${ROX_FUZZ_LONG_JOBS:-4}"
profile="${ROX_FUZZ_LONG_PROFILE:-extended}"
kind="${ROX_FUZZ_LONG_KIND:-}"
out="${ROX_FUZZ_LONG_OUT:-target/fuzz-long}"
hours="${ROX_FUZZ_LONG_HOURS:-0}"
chunk="${ROX_FUZZ_LONG_CHUNK:-25}"
max_failures="${ROX_FUZZ_LONG_MAX_FAILURES:-0}"
shrink="${ROX_FUZZ_LONG_SHRINK:-1}"
max_seeds="${ROX_FUZZ_LONG_MAX_SEEDS:-256}"
reset=0
list=0
status_only=0

need_value() {
    [ "$#" -ge 2 ] || die "$1 needs a value"
}
is_uint() {
    [[ $1 =~ ^[0-9]+$ ]]
}
is_hours() {
    [[ $1 =~ ^[0-9]+([.][0-9]+)?$ ]]
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --list | -l) list=1 ;;
        --status) status_only=1 ;;
        --reset) reset=1 ;;
        --no-shrink) shrink=0 ;;
        --shrink) shrink=1 ;;
        --hours)
            need_value "$@"
            hours="$2"
            shift
            ;;
        --hours=*) hours="${1#*=}" ;;
        --cases)
            need_value "$@"
            cases="$2"
            shift
            ;;
        --cases=*) cases="${1#*=}" ;;
        --seeds)
            need_value "$@"
            seed_text="$2"
            shift
            ;;
        --seeds=*) seed_text="${1#*=}" ;;
        --jobs)
            need_value "$@"
            jobs="$2"
            shift
            ;;
        --jobs=*) jobs="${1#*=}" ;;
        --profile)
            need_value "$@"
            profile="$2"
            shift
            ;;
        --profile=*) profile="${1#*=}" ;;
        --kind)
            need_value "$@"
            kind="$2"
            shift
            ;;
        --kind=*) kind="${1#*=}" ;;
        --out)
            need_value "$@"
            out="$2"
            shift
            ;;
        --out=*) out="${1#*=}" ;;
        --chunk)
            need_value "$@"
            chunk="$2"
            shift
            ;;
        --chunk=*) chunk="${1#*=}" ;;
        --max-failures)
            need_value "$@"
            max_failures="$2"
            shift
            ;;
        --max-failures=*) max_failures="${1#*=}" ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (try --help)"
            ;;
    esac
    shift
done

case "$profile" in
    core | extended) ;;
    *) die "unknown profile $profile (expected core or extended)" ;;
esac
case "$kind" in
    '' | a64 | advsimd | sve) ;;
    *) die "unknown kind $kind (expected a64, advsimd, sve or empty)" ;;
esac
is_uint "$cases" || die "invalid cases $cases"
is_uint "$jobs" || die "invalid jobs $jobs"
[ "$jobs" -ge 1 ] || die "jobs must be at least 1"
is_uint "$chunk" || die "invalid chunk $chunk"
[ "$chunk" -ge 1 ] || die "chunk must be at least 1"
is_uint "$max_failures" || die "invalid max-failures $max_failures"
is_uint "$max_seeds" || die "invalid max-seeds $max_seeds"
[ "$max_seeds" -ge 1 ] || die "max-seeds must be at least 1"
is_hours "$hours" || die "invalid hours $hours"
case "$shrink" in
    0 | 1) ;;
    *) die "ROX_FUZZ_LONG_SHRINK must be 0 or 1" ;;
esac
if [ "$cases" -eq 0 ] && [ "$hours" = 0 ]; then
    die "cases=0 needs a finite --hours budget"
fi

# --- seed parsing -------------------------------------------------------------------------
# Seeds are kept as 16 lowercase hex digits so range arithmetic never goes through a signed
# decimal parser; 0x-prefixed input therefore covers the full unsigned 64-bit space.
norm_hex() {
    local s="${1,,}"
    s="${s#0x}"
    [[ $s =~ ^[0-9a-f]{1,16}$ ]] || return 1
    while [ "${#s}" -lt 16 ]; do
        s="0$s"
    done
    printf '%s' "$s"
}
parse_seed() {
    local t="${1,,}" h
    if [[ $t == 0x* ]]; then
        norm_hex "${t#0x}"
    elif is_uint "$t"; then
        h="$(printf '%016x' "$t" 2>/dev/null)" || return 1
        norm_hex "$h"
    else
        return 1
    fi
}
hex_inc() {
    local s="$1" out="" i d carry=1
    for ((i = 15; i >= 0; i--)); do
        d="${s:i:1}"
        if [ "$carry" -eq 1 ]; then
            case "$d" in
                0) d=1; carry=0 ;;
                1) d=2; carry=0 ;;
                2) d=3; carry=0 ;;
                3) d=4; carry=0 ;;
                4) d=5; carry=0 ;;
                5) d=6; carry=0 ;;
                6) d=7; carry=0 ;;
                7) d=8; carry=0 ;;
                8) d=9; carry=0 ;;
                9) d=a; carry=0 ;;
                a) d=b; carry=0 ;;
                b) d=c; carry=0 ;;
                c) d=d; carry=0 ;;
                d) d=e; carry=0 ;;
                e) d=f; carry=0 ;;
                f) d=0; carry=1 ;;
                *) return 1 ;;
            esac
        fi
        out="$d$out"
    done
    printf '%s' "$out"
}
seeds=()
expand_seeds() {
    local text="${1//,/ }" token lo hi cur existing
    for token in $text; do
        [ -n "$token" ] || continue
        if [[ $token == *..* ]]; then
            lo="${token%%..*}"
            hi="${token##*..}"
        elif [[ $token == *-* ]]; then
            lo="${token%%-*}"
            hi="${token#*-}"
        else
            cur="$(parse_seed "$token")" || die "invalid seed: $token"
            for existing in "${seeds[@]}"; do
                [ "$existing" = "$cur" ] && die "duplicate seed: $token"
            done
            seeds+=("$cur")
            [ "${#seeds[@]}" -le "$max_seeds" ] || die "more than $max_seeds seeds"
            continue
        fi
        lo="$(parse_seed "$lo")" || die "invalid seed range start: $token"
        hi="$(parse_seed "$hi")" || die "invalid seed range end: $token"
        [[ $lo > $hi ]] && die "descending seed range: $token"
        cur="$lo"
        while :; do
            for existing in "${seeds[@]}"; do
                [ "$existing" = "$cur" ] && die "duplicate seed 0x$cur"
            done
            seeds+=("$cur")
            [ "${#seeds[@]}" -le "$max_seeds" ] || die "more than $max_seeds seeds"
            [ "$cur" = "$hi" ] && break
            cur="$(hex_inc "$cur")" || die "seed range overflow: $token"
        done
    done
}
expand_seeds "$seed_text"
[ "${#seeds[@]}" -gt 0 ] || die "no seeds"
nseeds="${#seeds[@]}"
if [ "$cases" -eq 0 ]; then
    per_seed=0
else
    per_seed=$(((cases + nseeds - 1) / nseeds))
fi
seed_list=""
for seed in "${seeds[@]}"; do
    seed_list+="0x$seed "
done
seed_list="${seed_list% }"

if [ "$list" -eq 1 ]; then
    printf 'cases=%s seeds=%s jobs=%s profile=%s kind=%s out=%s hours=%s chunk=%s per_seed=%s\n' \
        "$cases" "$seed_list" "$jobs" "$profile" "${kind:-mixed}" "$out" "$hours" "$chunk" "$per_seed"
    exit 0
fi

manifest="$out/campaign"
manifest_get() {
    [ -f "$manifest" ] || return 1
    sed -n "s/^$1=//p" "$manifest" | tail -1
}

if [ "$status_only" -eq 1 ]; then
    if [ ! -d "$out" ]; then
        die "no campaign at $out"
    fi
    printf 'campaign: root=%s profile=%s kind=%s seeds=%s per_seed=%s\n' \
        "$out" "$(manifest_get profile 2>/dev/null || echo '?')" \
        "$(manifest_get kind 2>/dev/null || echo '?')" \
        "$(manifest_get seeds 2>/dev/null || echo '?')" \
        "$(manifest_get per_seed 2>/dev/null || echo '?')"
    # Prefer the campaign's own seed list over the caller's defaults, so --status works
    # without repeating --seeds.
    if [ -f "$manifest" ]; then
        status_seeds="$(manifest_get seeds 2>/dev/null || true)"
        if [ -n "$status_seeds" ]; then
            seeds=()
            for status_seed in $status_seeds; do
                seeds+=("${status_seed#0x}")
            done
            nseeds=${#seeds[@]}
        fi
    fi
    total_next=0
    total_passed=0
    total_failed=0
    for seed in "${seeds[@]}"; do
        dir="$out/seed-0x$seed"
        state="$dir/state"
        next=0
        passed=0
        failed=0
        complete=0
        status=missing
        if [ -f "$state" ]; then
            next="$(sed -n 's/^next_iter=//p' "$state" | tail -1)"
            passed="$(sed -n 's/^passed=//p' "$state" | tail -1)"
            failed="$(sed -n 's/^failed=//p' "$state" | tail -1)"
            complete="$(sed -n 's/^complete=//p' "$state" | tail -1)"
            status="$(sed -n 's/^status=//p' "$state" | tail -1)"
        fi
        printf 'seed=0x%s next=%s passed=%s failed=%s complete=%s status=%s\n' \
            "$seed" "${next:-0}" "${passed:-0}" "${failed:-0}" "${complete:-0}" "${status:-missing}"
        total_next=$((total_next + ${next:-0}))
        total_passed=$((total_passed + ${passed:-0}))
        total_failed=$((total_failed + ${failed:-0}))
    done
    printf 'total: next=%s passed=%s failed=%s\n' "$total_next" "$total_passed" "$total_failed"
    if [ -f "$out/failures.log" ]; then
        printf 'failures:\n'
        tail -20 "$out/failures.log" | sed 's/^/  /'
    fi
    exit 0
fi

# --- campaign root, reset and lock --------------------------------------------------------
if [ "$reset" -eq 1 ] && [ -e "$out" ]; then
    archive="$out.reset-$(date -u +%Y%m%dT%H%M%SZ)"
    info "archiving previous campaign to $archive"
    mkdir -p "$(dirname "$out")" || die "create parent of $out"
    mv "$out" "$archive" || die "archive $out"
fi
mkdir -p "$out" || die "create $out"
exec 9>"$out/.lock" || die "open $out/.lock"
if command -v flock >/dev/null 2>&1; then
    flock -n 9 || die "another fuzz-long campaign is running in $out"
fi
# A control file left by an interrupted or failure-capped run must not stop the next resume.
rm -f "$out/STOP"

if [ -f "$manifest" ]; then
    old_profile="$(manifest_get profile 2>/dev/null || true)"
    old_kind="$(manifest_get kind 2>/dev/null || true)"
    old_seeds="$(manifest_get seeds 2>/dev/null || true)"
    if [ "$old_profile" != "$profile" ] || [ "$old_kind" != "$kind" ] || [ "$old_seeds" != "$seed_list" ]; then
        die "campaign in $out was started with profile=$old_profile kind=${old_kind:-mixed} seeds=$old_seeds; use --reset or a different --out"
    fi
else
    tmp="$out/.campaign.tmp.$$"
    {
        printf 'rox-fuzz-long v1\n'
        printf 'created=%s\n' "$(now)"
        printf 'profile=%s\n' "$profile"
        printf 'kind=%s\n' "$kind"
        printf 'seeds=%s\n' "$seed_list"
        printf 'per_seed=%s\n' "$per_seed"
    } >"$tmp" && mv -f "$tmp" "$manifest" || die "write $manifest"
fi

if [ ! -f "$out/failures.count" ]; then
    printf '0\n' >"$out/failures.count"
fi

deadline=0
if [ "$hours" != 0 ]; then
    budget="$(awk -v h="$hours" 'BEGIN { printf "%d", h * 3600 + 0.5 }')"
    [ "$budget" -ge 1 ] || budget=1
    deadline=$(( $(date +%s) + budget ))
fi

info "cases=$cases per_seed=$per_seed seeds=$nseeds jobs=$jobs profile=$profile kind=${kind:-mixed} chunk=$chunk out=$out"
if [ "$hours" != 0 ]; then
    info "wall-clock budget ${hours}h (deadline $(date -u -d "@$deadline" +%Y-%m-%dT%H:%M:%SZ))"
fi

cargo build -q -p rox-difftest --bin rox-fuzz || die "build rox-fuzz"

# --- state, progress and failure accounting ----------------------------------------------
state_get() {
    [ -f "$2" ] || return 1
    sed -n "s/^$1=//p" "$2" | tail -1
}
write_state() {
    local dir="$1" seed="$2" next="$3" passed="$4" failed="$5" complete="$6" status="$7"
    local tmp="$dir/.state.tmp.$$"
    {
        printf 'rox-fuzz-long-state v1\n'
        printf 'seed=0x%s\n' "$seed"
        printf 'profile=%s\n' "$profile"
        printf 'kind=%s\n' "$kind"
        printf 'next_iter=%s\n' "$next"
        printf 'passed=%s\n' "$passed"
        printf 'failed=%s\n' "$failed"
        printf 'complete=%s\n' "$complete"
        printf 'status=%s\n' "$status"
        printf 'updated=%s\n' "$(now)"
    } >"$tmp" || return 1
    mv -f "$tmp" "$dir/state"
}
record_failure() {
    local total
    {
        flock -x 6
        total="$(cat "$out/failures.count" 2>/dev/null || echo 0)"
        total=$((total + 1))
        printf '%s\n' "$total" >"$out/failures.count"
        printf '%s seed=%s profile=%s iter=%s repro=%s log=%s\n' \
            "$(now)" "$1" "$profile" "$2" "$3" "$4" >>"$out/failures.log"
    } 6>>"$out/.failures.lock"
    printf '%s' "$total"
}
log_line() {
    local line
    line="$(now) $*"
    if [ -n "${seed_dir:-}" ]; then
        printf '%s\n' "$line" >>"$seed_dir/progress.log"
    fi
    {
        flock -x 7
        printf '%s\n' "$line" >>"$out/progress.log"
    } 7>>"$out/.progress.lock"
}

# --- one seed worker ----------------------------------------------------------------------
run_seed() {
    local seed="$1"
    local display="0x$seed"
    local dir="$out/seed-$display"
    local next=0 passed=0 failed=0 complete=0 status=running
    local state="$dir/state"
    seed_dir="$dir"

    mkdir -p "$dir/corpus" "$dir/logs" || {
        printf 'fuzz-long: seed %s: cannot create %s\n' "$display" "$dir" >&2
        return 2
    }
    if [ -f "$state" ]; then
        next="$(state_get next_iter "$state")"
        passed="$(state_get passed "$state")"
        failed="$(state_get failed "$state")"
        complete="$(state_get complete "$state")"
        status="$(state_get status "$state")"
    fi
    case "$next" in '' | *[!0-9]*) next=0 ;; esac
    case "$passed" in '' | *[!0-9]*) passed=0 ;; esac
    case "$failed" in '' | *[!0-9]*) failed=0 ;; esac
    case "$complete" in '' | *[!0-9]*) complete=0 ;; esac
    status="${status:-running}"

    if [ "$complete" -eq 1 ] && { [ "$per_seed" -eq 0 ] || [ "$next" -ge "$per_seed" ]; }; then
        printf 'fuzz-long: seed %s already complete at case %s\n' "$display" "$next"
        return 0
    fi
    if [ "$per_seed" -gt 0 ] && [ "$next" -ge "$per_seed" ]; then
        complete=1
        status=complete
        write_state "$dir" "$seed" "$next" "$passed" "$failed" "$complete" "$status"
        printf 'fuzz-long: seed %s already complete at case %s\n' "$display" "$next"
        return 0
    fi

    local resumed_at="$next"
    if [ "$next" -gt 0 ]; then
        log_line "seed=$display profile=$profile event=resume at=$next"
    else
        log_line "seed=$display profile=$profile event=start cases=$per_seed"
    fi

    while :; do
        if [ -e "$out/STOP" ]; then
            status=stopped
            break
        fi
        if [ "$deadline" -gt 0 ] && [ "$(date +%s)" -ge "$deadline" ]; then
            status=paused
            break
        fi
        if [ "$per_seed" -gt 0 ] && [ "$next" -ge "$per_seed" ]; then
            complete=1
            status=complete
            break
        fi

        local n="$chunk"
        if [ "$per_seed" -gt 0 ]; then
            local remaining=$((per_seed - next))
            [ "$n" -gt "$remaining" ] && n="$remaining"
        fi
        [ "$n" -gt 0 ] || break
        local start="$next"
        local end=$((start + n - 1))
        local log_file="$dir/logs/$(printf '%08d-%08d' "$start" "$end").log"
        local args=(--iters "$n" --skip "$start" --seed "$display" --profile "$profile" --out "$dir" --max-failures 1)
        [ "$shrink" -eq 0 ] && args+=(--no-shrink)
        [ -n "$kind" ] && args+=(--kind "$kind")

        local t0 t1 code fail_iter repro total run_passed
        t0="$(date +%s)"
        target/debug/rox-fuzz "${args[@]}" >"$log_file" 2>&1
        code=$?
        t1="$(date +%s)"

        if [ "$code" -eq 0 ]; then
            if grep -q '^rox-fuzz: SKIP' "$log_file"; then
                status=skipped
                complete=1
                log_line "seed=$display profile=$profile chunk=$start-$end result=skip elapsed=$((t1 - t0))s next=$next"
                break
            fi
            next=$((end + 1))
            passed=$((passed + n))
            write_state "$dir" "$seed" "$next" "$passed" "$failed" "$complete" "$status" || {
                printf 'fuzz-long: seed %s: cannot write state\n' "$display" >&2
                return 2
            }
            log_line "seed=$display profile=$profile chunk=$start-$end result=pass cases=$n next=$next elapsed=$((t1 - t0))s"
            continue
        fi

        if [ "$code" -eq 1 ]; then
            fail_iter="$(sed -n 's/^fuzz \([0-9][0-9]*\) FAIL.*/\1/p' "$log_file" | head -1)"
            # The log pads the iteration to three digits; bash arithmetic would read that as
            # octal. Normalise before using it as an index.
            if [ -n "$fail_iter" ]; then
                fail_iter=$((10#$fail_iter))
            fi
            if [ -n "$fail_iter" ] && [ "$fail_iter" -ge "$start" ] && [ "$fail_iter" -le "$end" ]; then
                repro="$(sed -n 's/^  reproduce: //p' "$log_file" | head -1)"
                run_passed="$(sed -n 's/^rox-fuzz: \([0-9][0-9]*\) passed.*/\1/p' "$log_file" | tail -1)"
                if [ -n "$run_passed" ]; then
                    passed=$((passed + 10#$run_passed))
                fi
                failed=$((failed + 1))
                total="$(record_failure "$display" "$fail_iter" "${repro:-?}" "$log_file")"
                next=$((fail_iter + 1))
                write_state "$dir" "$seed" "$next" "$passed" "$failed" "$complete" "failed" || {
                    printf 'fuzz-long: seed %s: cannot write state\n' "$display" >&2
                    return 2
                }
                log_line "seed=$display profile=$profile iter=$fail_iter result=fail repro=${repro:-?} next=$next elapsed=$((t1 - t0))s"
                if [ "$max_failures" -gt 0 ] && [ "$total" -ge "$max_failures" ]; then
                    : >"$out/STOP"
                    status=stopped
                    break
                fi
                status=running
                continue
            fi
            status=error
            log_line "seed=$display profile=$profile chunk=$start-$end result=error code=1 (unparsable failure) log=$log_file"
            write_state "$dir" "$seed" "$next" "$passed" "$failed" "$complete" "$status" || true
            break
        fi

        if grep -q '^rox-fuzz: SKIP' "$log_file"; then
            status=skipped
            complete=1
            log_line "seed=$display profile=$profile chunk=$start-$end result=skip code=$code"
            break
        fi
        status=error
        log_line "seed=$display profile=$profile chunk=$start-$end result=error code=$code log=$log_file"
        write_state "$dir" "$seed" "$next" "$passed" "$failed" "$complete" "$status" || true
        break
    done

    write_state "$dir" "$seed" "$next" "$passed" "$failed" "$complete" "$status" || {
        printf 'fuzz-long: seed %s: cannot write final state\n' "$display" >&2
        return 2
    }
    log_line "seed=$display profile=$profile event=stop status=$status next=$next passed=$passed failed=$failed"
    printf 'seed %s: status=%s next=%s passed=%s failed=%s (resumed at %s)\n' \
        "$display" "$status" "$next" "$passed" "$failed" "$resumed_at"
}

trap 'touch "$out/STOP" 2>/dev/null; exit 130' INT TERM

running=0
for seed in "${seeds[@]}"; do
    run_seed "$seed" 9>&- &
    running=$((running + 1))
    if [ "$running" -ge "$jobs" ]; then
        wait -n
        running=$((running - 1))
    fi
done
wait

# --- campaign summary ---------------------------------------------------------------------
errors=0
mismatches=0
completed=0
paused=0
for seed in "${seeds[@]}"; do
    dir="$out/seed-0x$seed"
    state="$dir/state"
    next=0
    passed=0
    failed=0
    complete=0
    status=missing
    if [ -f "$state" ]; then
        next="$(state_get next_iter "$state")"
        passed="$(state_get passed "$state")"
        failed="$(state_get failed "$state")"
        complete="$(state_get complete "$state")"
        status="$(state_get status "$state")"
    fi
    printf 'fuzz-long: seed 0x%s status=%s next=%s passed=%s failed=%s\n' \
        "$seed" "${status:-missing}" "${next:-0}" "${passed:-0}" "${failed:-0}"
    mismatches=$((mismatches + ${failed:-0}))
    [ "${complete:-0}" -eq 1 ] && completed=$((completed + 1))
    [ "${status:-}" = paused ] && paused=$((paused + 1))
    case "${status:-}" in
        error | missing) errors=$((errors + 1)) ;;
    esac
done

if [ "$errors" -gt 0 ]; then
    info "campaign hit a harness error; state is unchanged for the affected seeds"
    exit 2
fi
if [ "$mismatches" -gt 0 ]; then
    info "campaign recorded $mismatches mismatch(es); see $out/failures.log"
    exit 1
fi
if [ "$completed" -eq "$nseeds" ]; then
    info "all $nseeds seeds complete (target $per_seed cases each)"
elif [ "$paused" -gt 0 ] || [ -e "$out/STOP" ]; then
    info "campaign paused with $completed/$nseeds seeds complete; rerun the same command to resume"
else
    info "campaign finished with $completed/$nseeds seeds complete"
fi
exit 0

