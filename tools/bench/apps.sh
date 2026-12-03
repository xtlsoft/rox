#!/usr/bin/env bash
# Real-application check: the same Alpine v3.20 programs (same package versions, same musl)
# run natively on x86_64 and under qemu-aarch64 / rox T1 / rox T2 on aarch64, with medians,
# output-checksum agreement and a geomean row (the same table as tools/bench/suite.sh).
#
#   tools/bench/apps.sh                         # default: native,qemu,t1,t2, 3 runs
#   tools/bench/apps.sh --engines native,t1 --only xz,lua --runs 5
#   tools/bench/apps.sh --timeout 60            # per-run limit in seconds (default 20)
#
# Packages are downloaded once into target/apps (never committed) and verified against the
# pinned SHA-256 sums below; a mismatch aborts. The x86_64 programs run through their own
# rootfs's ld-musl with --library-path, the aarch64 ones with ROX_SYSROOT (rox) or -L (qemu)
# pointing at the aarch64 rootfs, so both sides use the same libc build. All input arrives on
# stdin and all output leaves on stdout, which is what the checksum compares.
set -euo pipefail
# Measure the translator, not the on-disk code cache (on by default): ROX_CODE_CACHE=1 to include it.
export ROX_CODE_CACHE="${ROX_CODE_CACHE:-0}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/target/apps"
ROX="${ROX:-$ROOT/target/debug/rox}"
MIRROR="${ALPINE_MIRROR:-https://dl-cdn.alpinelinux.org/alpine/v3.20}"

runs=3
engines="native,qemu,t1,t2"
only=""
timeout_s=20
slow_s=4

while [ $# -gt 0 ]; do
    case "$1" in
        --runs) runs="$2"; shift 2 ;;
        --engines) engines="$2"; shift 2 ;;
        --only) only="$2"; shift 2 ;;
        --timeout) timeout_s="$2"; shift 2 ;;
        --slow) slow_s="$2"; shift 2 ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "apps.sh: unknown argument $1" >&2; exit 2 ;;
    esac
done

# name  aarch64-sha256  x86_64-sha256
PACKAGES="
minirootfs-3.20.9 7e8b4adbf33b1363b90b50e614bbe7bf3d2c8863f9f1718cbc65a883b27c2f43 ad094d86f5ae5189d4236524e8ebe042c42b3d4d8555825664cea34e103886ff
xz-5.8.3-r0 6e5c044753d55ff30d9493829bc7ca6c05b9cb98e2f03843ce014c43dc163b12 d3a0f794bf6c56f86b3bb48434c27f46f499de1d7efaafb09cb79551fd8d3a8b
xz-libs-5.8.3-r0 461900d59852c0ed5cd4c3c31aca156a2e10667cf804d5305ea597c1d68746d3 219c51fe555788c7cbfa447707b2a407233d6dfd7b46beb0c168d76e64a93ddf
zstd-1.5.6-r0 10f0c80ca354eb3eca9584b31466941d7517e4b133026489a172802124abd1e9 16ae325b9438f5fb32ae569be07b2d4899bf8f9039e4070cb1dfa4c4ea88efff
zstd-libs-1.5.6-r0 accb18819efcfaead2c9e04ec632ab3941bbe03af44af1754f65b7321030de70 69793fd27f1b83c4ab1b31e02bc3f8b5a6d4f9c3508aece8a259f475e196c475
libstdc++-13.2.1_git20240309-r1 ee68ab3af02350f2135b6c0de393a55be88fbb20171e6182cdda6517c38b60a0 af0fe894ef5051116e321bf4753a10fffa85abc2b71f30b2e949467775421ace
libgcc-13.2.1_git20240309-r1 0d6aabf922c91c8bfc62cf625366a6669d67048c3a4fef2318a1246f152de2c0 f348d99e10b5267566afe6f80861661b08cb5aa43a6d4d1c8f1792b5001d0995
lua5.4-5.4.6-r1 38ad22ed20eb74ec2d925a88c0c393b891183663e76f91ad7ec4d70be799fbff c13363aed9574a3ae546b76c0fb9704f565e8ff4b76359333ab09c95dc644580
lua5.4-libs-5.4.6-r1 31712a784d3ffdfd7fd3b3c746fc5e3f56c21b7dc2c77162b72b3c4b88c81c8c d969b5e669315c65835d9978c8bf1f03816b3aefe40210ead5b8c0898055bab4
readline-8.2.10-r0 9e69da5ea8ff8c0bdde1ffa272ec4287684eebda8fdfe0f4a45d842d0ff787e6 177b9c76718d0a12cd1c27f2a3e422341ad93259ad56d77f55da712563049aed
libncursesw-6.4_p20240420-r2 0def98cbfab5e85e4ddfacd85840d79039f60a7e9a7717294ffa68a9c63370d8 db40dff96b7bb668257e45a5d14cab346bdfc7992598d5c51ee64dfc4ad014d5
sqlite-3.45.3-r3 0b4a5b1050776e3e4abaa735b7a145a1169f54d532974d01b08e9b0214004916 200a9697a1064be9d8bb65df1651c805bc0507385225cb96f752cca099f90701
gzip-1.13-r0 f9c380d5659d3180adc0bbf07494c82653d4205d0042586d84d9887847f40aa5 f8fb586d6f4f0eaecb26930fa4b27f903713fc68d0c22d135f32135df483962c
bzip2-1.0.8-r6 7820b652e977b251f6990964c587ec0faad719cb2f0b582bc4a37c978446a620 ae484b43cfee97b924f31b5a8111af1621f56644f7fa701499cea3d577df1a20
libbz2-1.0.8-r6 64f969deaac481636109e1d5e741ab33a13ad4fa8f7a686090df9758773169d9 a7572e5cd00630c3d0a2aae657003d072048bb9136be4bbdefd45d22142d9100
"

# Keep an unpacked rootfs self-contained. Alpine ships absolute symlinks (var/run -> /run,
# usr/bin/gzip -> /bin/gzip, cert links), which would point into the *host* filesystem: tools
# that walk the tree (the cobuild sync daemon, find, du) then follow them into root-owned host
# directories and fail. Rewrite every absolute link relative to the rootfs, and make the tree
# readable by its owner.
contain_rootfs() {
    local root="$1" link target
    while IFS= read -r -d '' link; do
        target="$(readlink "$link")"
        ln -sfn "$(realpath -m --relative-to="$(dirname "$link")" "$root$target")" "$link"
    done < <(find "$root" -type l -lname '/*' -print0)
    chmod -R u+rwX "$root" 2>/dev/null || true
}

# Fetch, verify and unpack both rootfs trees (once; a stamp records the package set).
stamp="$(printf '%s' "$PACKAGES" | sha256sum | cut -c1-16)"
for arch in aarch64 x86_64; do
    rootfs="$OUT/root-$arch"
    [ "$(cat "$rootfs/.stamp" 2>/dev/null)" = "$stamp" ] && continue
    mkdir -p "$OUT/dl/$arch"
    rm -rf "$rootfs"
    mkdir -p "$rootfs"
    while read -r name sum_a64 sum_x86; do
        [ -n "$name" ] || continue
        sum="$sum_a64"
        [ "$arch" = x86_64 ] && sum="$sum_x86"
        if [ "$name" = minirootfs-3.20.9 ]; then
            file="$OUT/dl/$arch/minirootfs.tar.gz"
            url="$MIRROR/releases/$arch/alpine-minirootfs-3.20.9-$arch.tar.gz"
        else
            file="$OUT/dl/$arch/$name.apk"
            url="$MIRROR/main/$arch/$name.apk"
        fi
        if [ ! -f "$file" ] || ! echo "$sum  $file" | sha256sum -c --quiet - 2>/dev/null; then
            echo "apps.sh: fetching $url" >&2
            curl -fsSL -o "$file" "$url"
        fi
        echo "$sum  $file" | sha256sum -c --quiet - || { echo "apps.sh: checksum mismatch for $file" >&2; exit 2; }
        # An .apk is a concatenation of gzip'd tar streams (signature, control, data): inflate
        # them all and let tar read past each stream's end-of-archive blocks.
        gzip -dc "$file" | tar -x --ignore-zeros -C "$rootfs" 2>/dev/null || true
    done <<< "$PACKAGES"
    contain_rootfs "$rootfs"
    printf '%s' "$stamp" > "$rootfs/.stamp"
done

# Deterministic inputs.
data="$OUT/input.txt"
if [ ! -s "$data" ]; then
    # About 3 MB of word-like text from a fixed LCG: compressible, but not trivially.
    awk 'BEGIN {
        s = 12345; split("the of and to in is was that for it with as his on be at by this had not are but from or have an they which one you were her all she there would their we him been has when who will more no if out so said what up its about into than them can only other new some could time these two may then do first any my now such like our over man me even most made after also did many before must through back years where much your way well down should because each just those people", w, " ");
        n = length(w);
        for (i = 0; i < 400000; i++) {
            s = (s * 1103515245 + 12345) % 2147483648;
            printf "%s%s", w[1 + int(s / 65536) % n], (s % 13 == 0) ? "\n" : " ";
            if (s % 97 == 0) printf "%d ", s % 100000;
        }
    }' > "$data"
fi
lua_script="$OUT/work.lua"
cat > "$lua_script" <<'EOF'
local function fib(n) if n < 2 then return n end return fib(n - 1) + fib(n - 2) end
local t = {}
local s = 7
for i = 1, 400000 do s = (s * 1103515245 + 12345) % 2147483648; t[i] = s % 1000003 end
table.sort(t)
local acc = 0
for i = 1, #t, 7 do acc = (acc * 31 + t[i]) % 1000000007 end
local parts = {}
for i = 1, 20000 do parts[#parts + 1] = string.format("%x", (i * 2654435761) % 4294967296) end
local joined = table.concat(parts, ",")
local count = 0
for word in joined:gmatch("[0-9a-f]+") do if word:find("ab") then count = count + 1 end end
print(fib(30), acc, #joined, count)
EOF
sql_script="$OUT/work.sql"
cat > "$sql_script" <<'EOF'
CREATE TABLE t(id INTEGER PRIMARY KEY, k INTEGER, v TEXT);
WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 150000)
INSERT INTO t(k, v) SELECT (x * 2654435761) % 100003, printf('%08x', x * 40503) FROM c;
CREATE INDEX tk ON t(k);
SELECT count(*), sum(k), max(v) FROM t;
SELECT k % 97, count(*), min(v) FROM t GROUP BY k % 97 ORDER BY 2 DESC LIMIT 5;
SELECT count(*) FROM t a JOIN t b ON a.k = b.k AND a.id < b.id;
SELECT group_concat(v, '') FROM (SELECT v FROM t WHERE k BETWEEN 5000 AND 5100 ORDER BY v);
EOF
sh_script='i=0; s=0; while [ $i -lt 60000 ]; do i=$((i + 1)); s=$(((s * 31 + i) % 1000003)); case $((i % 7)) in 0) s=$((s ^ i));; esac; done; echo $s'

workloads=()
for name in xz zstd gzip bzip2 lua sqlite sh; do
    if [ -n "$only" ] && [[ ",$only," != *",$name,"* ]]; then
        continue
    fi
    workloads+=("$name")
done
[ ${#workloads[@]} -gt 0 ] || { echo "apps.sh: no workloads selected" >&2; exit 2; }
IFS=',' read -r -a engine_list <<< "$engines"
for engine in "${engine_list[@]}"; do
    case "$engine" in
        t1|t2) [ -x "$ROX" ] || { echo "apps.sh: $ROX missing (cargo build -p rox-cli)" >&2; exit 2; } ;;
        qemu) command -v qemu-aarch64 >/dev/null || { echo "apps.sh: qemu-aarch64 not installed" >&2; exit 2; } ;;
        native) ;;
        *) echo "apps.sh: unknown engine $engine" >&2; exit 2 ;;
    esac
done

# The program, its arguments and its stdin for one workload.
program() {
    case "$1" in
        xz) echo "usr/bin/xz -6 -T1 -c|$data" ;;
        zstd) echo "usr/bin/zstd -16 -q -c|$data" ;;
        gzip) echo "bin/gzip -6 -c|$data" ;;
        bzip2) echo "usr/bin/bzip2 -9 -c|$data" ;;
        lua) echo "usr/bin/lua5.4 -|$lua_script" ;;
        sqlite) echo "usr/bin/sqlite3 :memory:|$sql_script" ;;
        sh) echo "bin/busybox sh -c SCRIPT|/dev/null" ;;
    esac
}

mkdir -p "$OUT/logs"
# One run: prints "<ms> <checksum-or-status>".
run_once() {
    local engine="$1" name="$2" spec prog input cmd=() env_args=() status start end sum
    spec="$(program "$name")"
    prog="${spec%%|*}"
    input="${spec#*|}"
    read -r -a argv <<< "$prog"
    local bin="${argv[0]}" args=("${argv[@]:1}")
    for i in "${!args[@]}"; do
        [ "${args[$i]}" = SCRIPT ] && args[i]="$sh_script"
    done
    local a64="$OUT/root-aarch64" x86="$OUT/root-x86_64"
    case "$engine" in
        native) cmd=("$x86/lib/ld-musl-x86_64.so.1" --library-path "$x86/lib:$x86/usr/lib" "$x86/$bin" "${args[@]}") ;;
        qemu) cmd=(qemu-aarch64 -L "$a64" "$a64/$bin" "${args[@]}") ;;
        t1) cmd=("$ROX" run "$a64/$bin" "${args[@]}"); env_args=(ROX_JIT=1 "ROX_SYSROOT=$a64") ;;
        t2) cmd=("$ROX" run "$a64/$bin" "${args[@]}"); env_args=(ROX_T2=1 "ROX_SYSROOT=$a64") ;;
    esac
    local log="$OUT/logs/$name-$engine.err"
    start=$(date +%s%N)
    set +e
    sum=$(env "${env_args[@]}" timeout "$timeout_s" "${cmd[@]}" < "$input" 2> "$log" | sha256sum | cut -c1-16; exit "${PIPESTATUS[0]}")
    status=$?
    set -e
    end=$(date +%s%N)
    local ms=$(( (end - start) / 1000000 ))
    if [ $status -eq 124 ]; then
        echo "$ms TIMEOUT"
    elif [ $status -ne 0 ]; then
        echo "$ms FAIL"
    else
        echo "$ms $sum"
    fi
}

declare -A TIME STATUS
failed=0
for name in "${workloads[@]}"; do
    reference=""
    for engine in "${engine_list[@]}"; do
        times=()
        result=""
        mark=""
        for ((i = 0; i < runs; i++)); do
            read -r ms sum < <(run_once "$engine" "$name")
            if [[ ! "$sum" =~ ^[0-9a-f]+$ ]]; then
                result="$sum"
                times=("$ms")
                break
            fi
            if [ "$engine" = native ] || [ -z "$reference" ]; then
                reference="${reference:-$sum}"
            fi
            if [ "$sum" != "$reference" ]; then
                result="MISMATCH"
                times=("$ms")
                break
            fi
            times+=("$ms")
            if [ "$ms" -gt $((slow_s * 1000)) ]; then
                mark="*"
                break
            fi
        done
        median=$(printf '%s\n' "${times[@]}" | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
        TIME["$name/$engine"]="$median"
        STATUS["$name/$engine"]="${result:-ok}$mark"
        [ -n "$result" ] && failed=1
        printf '  %-8s %-6s %7s ms %s\n' "$name" "$engine" "$median" "${result:-$reference}" >&2
    done
done

pct() { awk -v n="$1" -v e="$2" 'BEGIN { if (n == "" || n == 0) print "-"; else printf "%.1f%%", 100 * n / e }'; }
xq() { awk -v q="$1" -v e="$2" 'BEGIN { if (q == "" || q == 0) print "-"; else printf "%.2fx", q / e }'; }
printf '\n%-9s' workload
for engine in "${engine_list[@]}"; do
    case "$engine" in
        native) printf ' %10s' "native ms" ;;
        qemu) printf ' %10s %7s' "qemu ms" "%nat" ;;
        *) printf ' %10s %7s %7s' "$engine ms" "%nat" "x qemu" ;;
    esac
done
printf '\n'
declare -A LOGSUM
complete=0
for name in "${workloads[@]}"; do
    all_ok=1
    for engine in "${engine_list[@]}"; do
        [[ "${STATUS[$name/$engine]}" == ok* ]] || all_ok=0
    done
    printf '%-9s' "$name"
    native="${TIME[$name/native]:-}"
    qemu="${TIME[$name/qemu]:-}"
    for engine in "${engine_list[@]}"; do
        status="${STATUS[$name/$engine]}"
        t="${TIME[$name/$engine]}"
        mark=""
        [[ "$status" == *'*' ]] && mark="*"
        if [[ "$status" != ok* ]]; then
            case "$engine" in
                native) printf ' %10s' "${status%\*}" ;;
                qemu) printf ' %10s %7s' "${status%\*}" "-" ;;
                *) printf ' %10s %7s %7s' "${status%\*}" "-" "-" ;;
            esac
            continue
        fi
        case "$engine" in
            native) printf ' %10s' "$t" ;;
            qemu) printf ' %10s %7s' "$t$mark" "$(pct "$native" "$t")" ;;
            *) printf ' %10s %7s %7s' "$t$mark" "$(pct "$native" "$t")" "$(xq "$qemu" "$t")" ;;
        esac
        if [ $all_ok -eq 1 ]; then
            LOGSUM["$engine"]=$(awk -v s="${LOGSUM[$engine]:-0}" -v t="$t" 'BEGIN { printf "%.12f", s + log(t) }')
        fi
    done
    printf '\n'
    [ $all_ok -eq 1 ] && complete=$((complete + 1))
done
printf '%-9s' "geomean"
if [ $complete -gt 0 ]; then
    gm() { awk -v s="${LOGSUM[$1]}" -v n="$complete" 'BEGIN { printf "%.0f", exp(s / n) }'; }
    native_gm=""
    qemu_gm=""
    for engine in "${engine_list[@]}"; do
        [ "$engine" = native ] && native_gm=$(gm native)
        [ "$engine" = qemu ] && qemu_gm=$(gm qemu)
    done
    for engine in "${engine_list[@]}"; do
        g=$(gm "$engine")
        case "$engine" in
            native) printf ' %10s' "$g" ;;
            qemu) printf ' %10s %7s' "$g" "$(pct "$native_gm" "$g")" ;;
            *) printf ' %10s %7s %7s' "$g" "$(pct "$native_gm" "$g")" "$(xq "$qemu_gm" "$g")" ;;
        esac
    done
    printf '   (%d of %d workloads completed on every engine)\n' "$complete" "${#workloads[@]}"
else
    printf '   (no workload completed on every engine)\n'
fi
exit $failed
