#!/usr/bin/env bash
# Lightweight AArch64 Ubuntu 24.04 build & apt/dpkg benchmark (no Docker required).
# Uses throw-away overlayfs + unshare + chroot over cached Ubuntu 24.04 arm64 rootfs trees
# to compare rox (cold and warm code cache) vs qemu-aarch64 on:
#   - C builds:   Lua 5.4.7 (gcc vs clang, -j1 and -j8) and zlib 1.3.1 (gcc vs clang, -j4)
#   - C++ builds: 8-TU C++17 project using nlohmann/json + fmt + <regex> (g++ vs clang++, -j1 and -j4)
#   - Linking:    10x pure links of 56 -O2 -g .o files into .so + app (ld.bfd vs ld.lld)
#   - APT/DPKG:   offline apt-get update, dpkg --unpack, dpkg --unpack+configure, apt-get install
#
# Usage:
#   tools/bench/build-apt.sh [--runs N] [--only REGEX] [--engines LIST] [--rebuild]
#                            [--rox PATH] [--qemu PATH] [--out FILE] [--merge FILE]
#
# Defaults:
#   --runs 3
#   --engines qemu,rox-cold,rox-warm
#   --rox  target/x86_64-unknown-linux-gnu/release/rox (fallback: target/release/rox)
#   --qemu ~/.cache/rox-bench/qemu-aarch64-static (fallback: qemu-aarch64-static, qemu-aarch64)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STORE="${ROX_BENCH_STORE:-$HOME/.cache/rox-bench}"
BASE_ROOTFS="$STORE/ubuntu-base"
BUILD_ROOTFS="$STORE/rootfs-build"
APT_ROOTFS="$STORE/rootfs-apt"
WARM_CACHE="$STORE/rox-code-cache"

RUNS=3
ONLY=""
ENGINES="qemu,rox-cold,rox-warm"
REBUILD=0
ROX_BIN=""
QEMU_BIN=""
OUT_JSON="$ROOT/target/bench-build-apt.json"
MERGE_JSON=""

while [ $# -gt 0 ]; do
    case "$1" in
        --runs) RUNS="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --engines) ENGINES="$2"; shift 2 ;;
        --rebuild) REBUILD=1; shift ;;
        --rox) ROX_BIN="$2"; shift 2 ;;
        --qemu) QEMU_BIN="$2"; shift 2 ;;
        --out) OUT_JSON="$2"; shift 2 ;;
        --merge) MERGE_JSON="$2"; shift 2 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "build-apt.sh: unknown option $1" >&2; exit 2 ;;
    esac
done

if [ -z "$ROX_BIN" ]; then
    for cand in \
        "$ROOT/target/x86_64-unknown-linux-gnu/release/rox" \
        "$ROOT/target/static-pie/x86_64-unknown-linux-gnu/release/rox" \
        "$ROOT/target/release/rox"; do
        if [ -x "$cand" ]; then
            ROX_BIN="$cand"
            break
        fi
    done
fi
if [ -z "$ROX_BIN" ] || [ ! -x "$ROX_BIN" ]; then
    echo "error: rox binary not found; build with 'cargo xtask dist' or 'cargo build --release -p rox-cli'" >&2
    exit 1
fi
ROX_BIN="$(realpath "$ROX_BIN")"

if [ -z "$QEMU_BIN" ]; then
    for cand in \
        "$STORE/qemu-aarch64-static" \
        "$(command -v qemu-aarch64-static 2>/dev/null || true)" \
        "$(command -v qemu-aarch64 2>/dev/null || true)"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            QEMU_BIN="$cand"
            break
        fi
    done
fi
if [ -z "$QEMU_BIN" ] || [ ! -x "$QEMU_BIN" ]; then
    echo "error: qemu-aarch64 binary not found (pass --qemu PATH)" >&2
    exit 1
fi
QEMU_BIN="$(realpath "$QEMU_BIN")"

sudo -n true || { echo "error: passwordless sudo is required for overlayfs + chroot" >&2; exit 1; }

BINFMT_DIR="/proc/sys/fs/binfmt_misc"
AARCH64_MAGIC='\x7f\x45\x4c\x46\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\xb7\x00'
AARCH64_MASK='\xff\xff\xff\xff\xff\xff\xff\x00\xff\xff\xff\xff\xff\xff\xff\xff\xfe\xff\xff\xff'

ORIG_ROX_REG=0
ORIG_ROX_INTERP=""
ORIG_QEMU_STATE=""
if [ -f "$BINFMT_DIR/rox-aarch64" ]; then
    ORIG_ROX_REG=1
    ORIG_ROX_INTERP="$(awk '/^interpreter /{print $2}' "$BINFMT_DIR/rox-aarch64")"
fi
if [ -f "$BINFMT_DIR/qemu-aarch64" ]; then
    ORIG_QEMU_STATE="$(head -n1 "$BINFMT_DIR/qemu-aarch64")"
fi

RESULTS_FILE=""
clear_bench_binfmt() {
    for name in rox-bench-aarch64 qemu-bench-aarch64 rox-aarch64; do
        [ -f "$BINFMT_DIR/$name" ] && echo -1 | sudo -n tee "$BINFMT_DIR/$name" >/dev/null || true
    done
}

restore_binfmt() {
    [ -n "$RESULTS_FILE" ] && rm -f "$RESULTS_FILE" || true
    clear_bench_binfmt
    if [ "$ORIG_ROX_REG" = 1 ] && [ -n "$ORIG_ROX_INTERP" ] && [ -x "$ORIG_ROX_INTERP" ]; then
        printf ':rox-aarch64:M::%s:%s:%s:FP' "$AARCH64_MAGIC" "$AARCH64_MASK" "$ORIG_ROX_INTERP" \
            | sudo -n tee "$BINFMT_DIR/register" >/dev/null
    fi
    if [ -f "$BINFMT_DIR/qemu-aarch64" ]; then
        if [ "$ORIG_QEMU_STATE" = "enabled" ]; then
            echo 1 | sudo -n tee "$BINFMT_DIR/qemu-aarch64" >/dev/null
        else
            echo 0 | sudo -n tee "$BINFMT_DIR/qemu-aarch64" >/dev/null
        fi
    fi
}
trap restore_binfmt EXIT

activate_binfmt() {
    local which="$1"
    clear_bench_binfmt
    [ -f "$BINFMT_DIR/qemu-aarch64" ] && echo 0 | sudo -n tee "$BINFMT_DIR/qemu-aarch64" >/dev/null
    case "$which" in
        qemu)
            printf ':qemu-bench-aarch64:M::%s:%s:%s:FP' "$AARCH64_MAGIC" "$AARCH64_MASK" "$QEMU_BIN" \
                | sudo -n tee "$BINFMT_DIR/register" >/dev/null
            ;;
        rox)
            # Only needed if a guest ever leaves rox; rox itself handles child execve in-place.
            if ! ldd "$ROX_BIN" 2>&1 | grep -q 'ld-linux'; then
                printf ':rox-bench-aarch64:M::%s:%s:%s:FP' "$AARCH64_MAGIC" "$AARCH64_MASK" "$ROX_BIN" \
                    | sudo -n tee "$BINFMT_DIR/register" >/dev/null
            fi
            ;;
        *) echo "internal error: unknown binfmt target $which" >&2; exit 1 ;;
    esac
}

mkdir -p "$STORE/work" "$WARM_CACHE"

# Stage rox (plus host libs if dynamically linked) and qemu into a read-only bind dir.
EMU_DIR="$STORE/emu"
rm -rf "$EMU_DIR"
mkdir -p "$EMU_DIR"
cp -a "$ROX_BIN" "$EMU_DIR/rox"
if ldd "$ROX_BIN" 2>&1 | grep -q 'ld-linux'; then
    while IFS= read -r line; do
        lib="$(printf '%s\n' "$line" | sed -nE 's/.*=> (\/[^ ]+).*/\1/p; s/^[[:space:]]*(\/[^ ]+) \(.*/\1/p')"
        if [ -n "$lib" ] && [ -e "$lib" ]; then
            real="$(realpath "$lib")"
            name="$(basename "$lib")"
            case "$lib" in *ld-linux*) name="ld.so" ;; esac
            cp -a "$real" "$EMU_DIR/$name"
        fi
    done < <(ldd "$ROX_BIN")
fi
cp -a "$QEMU_BIN" "$EMU_DIR/qemu-aarch64"

# Run one command inside a chroot over either a throw-away overlay (RO=1) or directly (RO=0).
run_in_rootfs() {
    local rootfs="$1" emu="$2" net="$3" rw="$4" cache_bind="$5" cmd="$6"
    local work=""
    if [ "$rw" = 0 ]; then
        work="$(mktemp -d -p "$STORE/work" run-XXXXXX)"
    fi
    local rc=0
    local unshare_net=()
    [ "$net" = 0 ] && unshare_net=(-n)

    sudo -n unshare -m -p -f "${unshare_net[@]}" --kill-child bash -euo pipefail -c '
rootfs=$1 work=$2 emudir=$3 emu=$4 net=$5 rw=$6 cache_bind=$7 cmd=$8 probe_jit=$9
if [ "$rw" = 0 ]; then
    mkdir -p "$work/up" "$work/wk" "$work/m"
    mount -t overlay overlay -o "lowerdir=$rootfs,upperdir=$work/up,workdir=$work/wk" "$work/m"
    m="$work/m"
else
    m="$rootfs"
fi
mkdir -p "$m/opt/emu" "$m/proc" "$m/dev" "$m/tmp" "$m/root" "$m/run"
mount --bind "$emudir" "$m/opt/emu"
mount -o remount,bind,ro "$m/opt/emu"
mount -t proc proc "$m/proc"
mount -t tmpfs -o mode=755,size=64m tmpfs "$m/dev"
for d in "null 1 3" "zero 1 5" "full 1 7" "random 1 8" "urandom 1 9" "tty 5 0"; do
    set -- $d; mknod -m 666 "$m/dev/$1" c "$2" "$3"
done
mkdir -p "$m/dev/shm" "$m/dev/pts"
mount -t tmpfs -o mode=1777 tmpfs "$m/dev/shm"
mount -t devpts -o newinstance,ptmxmode=0666,mode=620 devpts "$m/dev/pts"
ln -sf pts/ptmx "$m/dev/ptmx"
ln -sf /proc/self/fd "$m/dev/fd"
ln -sf /proc/self/fd/0 "$m/dev/stdin"
ln -sf /proc/self/fd/1 "$m/dev/stdout"
ln -sf /proc/self/fd/2 "$m/dev/stderr"
exec <"$m/dev/null"
mount -t tmpfs -o mode=1777,size=2g tmpfs "$m/tmp"
if [ "$net" = 0 ]; then
    ip link set lo up 2>/dev/null || true
else
    cp /etc/resolv.conf "$m/etc/resolv.conf" 2>/dev/null || true
fi
envargs=(
    HOME=/root
    TERM=dumb
    LANG=C.UTF-8
    DEBIAN_FRONTEND=noninteractive
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
)
if [ -n "$cache_bind" ]; then
    mkdir -p "$m/root/.cache/rox"
    mount --bind "$cache_bind" "$m/root/.cache/rox"
fi
if [ "$probe_jit" = 1 ]; then
    envargs+=(ROX_JIT_VERBOSE=1)
fi
case "$emu" in
    qemu)
        # Executed via binfmt_misc (FP) so every child execve stays inside qemu-aarch64-static.
        exec_cmd=()
        ;;
    rox-cold)
        envargs+=(ROX_CODE_CACHE=0)
        if [ -x "$m/opt/emu/ld.so" ]; then
            exec_cmd=(/opt/emu/ld.so --library-path /opt/emu /opt/emu/rox -L /)
        else
            exec_cmd=(/opt/emu/rox -L /)
        fi
        ;;
    rox-warm)
        if [ -x "$m/opt/emu/ld.so" ]; then
            exec_cmd=(/opt/emu/ld.so --library-path /opt/emu /opt/emu/rox -L /)
        else
            exec_cmd=(/opt/emu/rox -L /)
        fi
        ;;
    rox-perf)
        envargs+=(ROX_PROFILE=performance)
        if [ -x "$m/opt/emu/ld.so" ]; then
            exec_cmd=(/opt/emu/ld.so --library-path /opt/emu /opt/emu/rox -L /)
        else
            exec_cmd=(/opt/emu/rox -L /)
        fi
        ;;
    *)
        echo "unknown engine: $emu" >&2; exit 2 ;;
esac
ulimit -c 0
/usr/bin/env -i "${envargs[@]}" /usr/sbin/chroot "$m" "${exec_cmd[@]}" /bin/bash -c "$cmd"
' -- "$rootfs" "$work" "$EMU_DIR" "$emu" "$net" "$rw" "$cache_bind" "$cmd" "${ROX_BENCH_PROBE:-0}" || rc=$?

    if [ -n "$work" ]; then
        sudo -n rm -rf "$work"
    fi
    return "$rc"
}

setup_rootfses() {
    # 1. Fetch clean Ubuntu 24.04.5 arm64 base tarball via existing repo helper.
    if [ ! -f "$STORE/.ready-base" ]; then
        echo "==> Fetching Ubuntu 24.04.5 arm64 base rootfs..." >&2
        sudo -n rm -rf "$BASE_ROOTFS"
        "$ROOT/tools/rootfs/fetch-ubuntu.sh" "$BASE_ROOTFS" >&2
        rm -f "$BASE_ROOTFS/.ready"
        touch "$STORE/.ready-base"
    fi

    # 2. Build the compiler/linker benchmark rootfs (gcc, g++, clang, lld, Lua, zlib, C++17 project).
    if [ "$REBUILD" = 1 ] || [ ! -f "$STORE/.ready-build" ]; then
        echo "==> Preparing $BUILD_ROOTFS (gcc, g++, clang, lld, Lua 5.4.7, zlib 1.3.1, C++17 project)..." >&2
        sudo -n rm -rf "$BUILD_ROOTFS"
        sudo -n cp -a "$BASE_ROOTFS" "$BUILD_ROOTFS"

        # Fetch sources on the host (fast!) and place them directly into the rootfs.
        sudo -n mkdir -p "$BUILD_ROOTFS/bench/src/cpp_proj" "$BUILD_ROOTFS/bench/objs/lua" "$BUILD_ROOTFS/bench/objs/zlib" "$BUILD_ROOTFS/bench/objs/cpp"
        mkdir -p "$STORE/dl"
        [ -f "$STORE/dl/lua-5.4.7.tar.gz" ] || curl -fsSL -o "$STORE/dl/lua-5.4.7.tar.gz" https://www.lua.org/ftp/lua-5.4.7.tar.gz
        [ -f "$STORE/dl/zlib-1.3.1.tar.gz" ] || curl -fsSL -o "$STORE/dl/zlib-1.3.1.tar.gz" https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz
        sudo -n tar -xzf "$STORE/dl/lua-5.4.7.tar.gz" -C "$BUILD_ROOTFS/bench/src"
        sudo -n tar -xzf "$STORE/dl/zlib-1.3.1.tar.gz" -C "$BUILD_ROOTFS/bench/src"

        # Generate an 8-TU C++17 benchmark project exercising nlohmann::json, fmt, <regex>, STL.
        tmpcpp="$(mktemp -d)"
        cat >"$tmpcpp/common.hpp" <<'HPP'
#pragma once
#include <algorithm>
#include <map>
#include <numeric>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <nlohmann/json.hpp>

struct Record {
    int id;
    std::string tag;
    std::vector<double> values;
    std::map<std::string, std::variant<int, double, std::string>> attrs;
};
HPP
        for i in 1 2 3 4 5 6 7 8; do
            cat >"$tmpcpp/unit_${i}.cpp" <<CPP
#include "common.hpp"
namespace u${i} {
using json = nlohmann::json;
std::string render_batch(int seed, int count) {
    std::vector<Record> recs;
    recs.reserve(count);
    for (int k = 0; k < count; ++k) {
        Record r;
        r.id = seed * 100 + k;
        r.tag = fmt::format("u${i}-item-{:04d}", r.id);
        r.values = {double(k + ${i}), double(k * 2 + 1) * 0.5, double((k * 17 + ${i}) % 97)};
        r.attrs["k"] = k;
        r.attrs["ratio"] = double(k + 1) / double(${i} + 1);
        r.attrs["label"] = fmt::format("{}:{}", r.tag, fmt::join(r.values, ","));
        recs.push_back(std::move(r));
    }
    std::sort(recs.begin(), recs.end(), [](const Record& a, const Record& b) {
        return a.tag > b.tag;
    });
    json arr = json::array();
    static const std::regex re("u[0-9]+-item-[0-9]{4}");
    std::unordered_map<std::string, double> sums;
    for (const auto& r : recs) {
        if (!std::regex_match(r.tag, re)) continue;
        double s = std::accumulate(r.values.begin(), r.values.end(), 0.0);
        sums[r.tag] = s;
        json obj;
        obj["id"] = r.id;
        obj["tag"] = r.tag;
        obj["sum"] = s;
        obj["vals"] = r.values;
        arr.push_back(std::move(obj));
    }
    return arr.dump();
}
} // namespace u${i}
uint64_t eval_unit_${i}(int n) {
    auto s = u${i}::render_batch(${i}, n);
    auto parsed = nlohmann::json::parse(s);
    uint64_t h = 1469598103934665603ULL;
    for (const auto& item : parsed) {
        h ^= uint64_t(item["id"].get<int>()) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}
CPP
        done
        cat >"$tmpcpp/main.cpp" <<'CPP'
#include <cstdint>
#include <iostream>
uint64_t eval_unit_1(int); uint64_t eval_unit_2(int);
uint64_t eval_unit_3(int); uint64_t eval_unit_4(int);
uint64_t eval_unit_5(int); uint64_t eval_unit_6(int);
uint64_t eval_unit_7(int); uint64_t eval_unit_8(int);
int main() {
    uint64_t acc = 0;
    acc ^= eval_unit_1(8); acc ^= eval_unit_2(8);
    acc ^= eval_unit_3(8); acc ^= eval_unit_4(8);
    acc ^= eval_unit_5(8); acc ^= eval_unit_6(8);
    acc ^= eval_unit_7(8); acc ^= eval_unit_8(8);
    std::cout << std::hex << acc << "\n";
    return 0;
}
CPP
        cat >"$tmpcpp/Makefile" <<'MK'
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17
LDFLAGS ?=
SRCS := main.cpp unit_1.cpp unit_2.cpp unit_3.cpp unit_4.cpp unit_5.cpp unit_6.cpp unit_7.cpp unit_8.cpp
OBJS := $(SRCS:.cpp=.o)

cpp_bench: $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $(OBJS) -lfmt

%.o: %.cpp common.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) cpp_bench
MK
        sudo -n cp -a "$tmpcpp/." "$BUILD_ROOTFS/bench/src/cpp_proj/"
        rm -rf "$tmpcpp"

        # Install toolchains inside BUILD_ROOTFS and pre-compile .o files for pure link bench.
        run_in_rootfs "$BUILD_ROOTFS" rox-warm 1 1 "$WARM_CACHE" '
            set -e
            apt-get update -qq
            apt-get install -y -qq --no-install-recommends \
                gcc g++ clang lld binutils make nlohmann-json3-dev libfmt-dev
            rm -rf /var/lib/apt/lists/*
            cd /bench/src/lua-5.4.7/src
            for f in lapi.c lcode.c lctype.c ldebug.c ldo.c ldump.c lfunc.c lgc.c llex.c lmem.c lobject.c lopcodes.c lparser.c lstate.c lstring.c ltable.c ltm.c lundump.c lvm.c lzio.c lauxlib.c lbaselib.c lcorolib.c ldblib.c liolib.c lmathlib.c loadlib.c loslib.c lstrlib.c ltablib.c lutf8lib.c linit.c; do
                gcc -O2 -g -fPIC -DLUA_USE_LINUX -c "$f" -o "/bench/objs/lua/${f%.c}.o" &
            done
            wait
            cd /bench/src/zlib-1.3.1
            for f in adler32.c crc32.c deflate.c infback.c inffast.c inflate.c inftrees.c trees.c zutil.c compress.c uncompr.c gzclose.c gzlib.c gzread.c gzwrite.c; do
                gcc -O2 -g -fPIC -c "$f" -o "/bench/objs/zlib/${f%.c}.o" &
            done
            wait
            cd /bench/src/cpp_proj
            for f in main.cpp unit_1.cpp unit_2.cpp unit_3.cpp unit_4.cpp unit_5.cpp unit_6.cpp unit_7.cpp unit_8.cpp; do
                g++ -O2 -g -fPIC -std=c++17 -c "$f" -o "/bench/objs/cpp/${f%.cpp}.o" &
            done
            wait
        ' >&2
        touch "$STORE/.ready-build"
    fi

    # 3. Build the clean offline apt/dpkg benchmark rootfs.
    if [ "$REBUILD" = 1 ] || [ ! -f "$STORE/.ready-apt" ]; then
        echo "==> Preparing $APT_ROOTFS (clean Ubuntu 24.04 arm64 + offline local APT repo)..." >&2
        sudo -n rm -rf "$APT_ROOTFS" "$STORE/apt-dl"
        sudo -n cp -a "$BASE_ROOTFS" "$STORE/apt-dl"
        run_in_rootfs "$STORE/apt-dl" rox-warm 1 1 "$WARM_CACHE" '
            set -e
            apt-get update -qq
            apt-get install -y -qq --download-only git python3 jq rsync tree file
            mkdir -p /apt-repo
            cp /var/cache/apt/archives/*.deb /apt-repo/
            apt-get install -y -qq --no-install-recommends dpkg-dev
            cd /apt-repo
            dpkg-scanpackages . /dev/null | gzip -9c > Packages.gz
        ' >&2
        sudo -n cp -a "$BASE_ROOTFS" "$APT_ROOTFS"
        sudo -n mkdir -p "$APT_ROOTFS/bench"
        sudo -n cp -a "$STORE/apt-dl/apt-repo" "$APT_ROOTFS/bench/apt-repo"
        sudo -n rm -rf "$STORE/apt-dl"
        printf 'deb [trusted=yes] file:/bench/apt-repo ./\n' | sudo -n tee "$APT_ROOTFS/bench/local.list" >/dev/null
        ls "$APT_ROOTFS/bench/apt-repo/"*.deb | wc -l | sudo -n tee "$APT_ROOTFS/bench/deb-count" >/dev/null
        touch "$STORE/.ready-apt"
    fi
}

setup_rootfses

HOST_CPU="$(awk -F: '/model name/{gsub(/^ +/,"",$2); print $2; exit}' /proc/cpuinfo)"
ROX_VER="$("$ROX_BIN" --version | head -n1)"
QEMU_VER="$("$QEMU_BIN" --version | head -n1)"
TOOL_INFO="$(run_in_rootfs "$BUILD_ROOTFS" rox-warm 0 0 "$WARM_CACHE" '
    echo "gcc:    $(gcc --version | head -n1)"
    echo "clang:  $(clang --version | head -n1)"
    echo "ld.bfd: $(ld.bfd --version | head -n1)"
    echo "ld.lld: $(ld.lld --version | head -n1)"
')"
APT_INFO="$(run_in_rootfs "$APT_ROOTFS" rox-warm 0 0 "$WARM_CACHE" '
    echo "dpkg:   $(dpkg --version | head -n1)"
    echo "apt:    $(apt-get --version | head -n1)"
    echo "debs:   $(cat /bench/deb-count) packages ($(du -sh /bench/apt-repo | awk "{print \$1}"))"
')"

echo "=== AArch64 Ubuntu 24.04 Build & APT/DPKG Benchmark (overlay+chroot, offline) ==="
echo "host:   $HOST_CPU ($(nproc) CPUs)"
echo "rox:    $ROX_VER ($ROX_BIN)"
echo "qemu:   $QEMU_VER ($QEMU_BIN)"
echo "$TOOL_INFO"
echo "$APT_INFO"
echo "runs:   $RUNS (median wall time over fresh overlayfs chroots)"
echo ""

# Benchmark catalog: id|rootfs|command
# Single-threaded (-j1) cases compile a representative subset (~15-30s on QEMU) while parallel
# (-j8 / -j4) cases build every project in full.
LUA_CORE="lapi.o lcode.o ldebug.o ldo.o lgc.o llex.o lparser.o ltable.o lvm.o lstrlib.o"
CASES=(
    "gcc-lua-j1|$BUILD_ROOTFS|cp -a /bench/src/lua-5.4.7 /tmp/w && cd /tmp/w/src && make -s -j1 $LUA_CORE CC=gcc MYCFLAGS='-O2' && echo ok"
    "clang-lua-j1|$BUILD_ROOTFS|cp -a /bench/src/lua-5.4.7 /tmp/w && cd /tmp/w/src && make -s -j1 $LUA_CORE CC=clang MYCFLAGS='-O2' && echo ok"
    "gcc-lua-j8|$BUILD_ROOTFS|cp -a /bench/src/lua-5.4.7 /tmp/w && cd /tmp/w && make -s -C src -j8 linux-noreadline CC=gcc MYCFLAGS='-O2' && ./src/lua -e 'print(6*7)'"
    "clang-lua-j8|$BUILD_ROOTFS|cp -a /bench/src/lua-5.4.7 /tmp/w && cd /tmp/w && make -s -C src -j8 linux-noreadline CC=clang MYCFLAGS='-O2' && ./src/lua -e 'print(6*7)'"
    "gcc-zlib-j4|$BUILD_ROOTFS|cp -a /bench/src/zlib-1.3.1 /tmp/w && cd /tmp/w && CC=gcc CFLAGS='-O2' ./configure >/dev/null && make -s -j4 libz.a && test -s libz.a && echo ok"
    "clang-zlib-j4|$BUILD_ROOTFS|cp -a /bench/src/zlib-1.3.1 /tmp/w && cd /tmp/w && CC=clang CFLAGS='-O2' ./configure >/dev/null && make -s -j4 libz.a && test -s libz.a && echo ok"
    "gxx-cpp-j1|$BUILD_ROOTFS|cp -a /bench/src/cpp_proj /tmp/w && cd /tmp/w && make -s -j1 unit_1.o CXX=g++ CXXFLAGS='-O2 -std=c++17' && test -s unit_1.o && echo ok"
    "clangxx-cpp-j1|$BUILD_ROOTFS|cp -a /bench/src/cpp_proj /tmp/w && cd /tmp/w && make -s -j1 unit_1.o CXX=clang++ CXXFLAGS='-O2 -std=c++17' && test -s unit_1.o && echo ok"
    "gxx-cpp-j8|$BUILD_ROOTFS|cp -a /bench/src/cpp_proj /tmp/w && cd /tmp/w && make -s -j8 CXX=g++ CXXFLAGS='-O2 -std=c++17' && ./cpp_bench"
    "clangxx-cpp-j8|$BUILD_ROOTFS|cp -a /bench/src/cpp_proj /tmp/w && cd /tmp/w && make -s -j8 CXX=clang++ CXXFLAGS='-O2 -std=c++17' && ./cpp_bench"
    "link-bfd-10x|$BUILD_ROOTFS|for i in 1 2 3 4 5 6 7 8 9 10; do g++ -fuse-ld=bfd -shared -o /tmp/liball.so /bench/objs/lua/*.o /bench/objs/zlib/*.o -lm && g++ -fuse-ld=bfd -o /tmp/app /bench/objs/cpp/*.o /tmp/liball.so -lfmt -Wl,-rpath,/tmp; done && /tmp/app"
    "link-lld-10x|$BUILD_ROOTFS|for i in 1 2 3 4 5 6 7 8 9 10; do clang++ -fuse-ld=lld -shared -o /tmp/liball.so /bench/objs/lua/*.o /bench/objs/zlib/*.o -lm && clang++ -fuse-ld=lld -o /tmp/app /bench/objs/cpp/*.o /tmp/liball.so -lfmt -Wl,-rpath,/tmp; done && /tmp/app"
    "apt-update-10x|$APT_ROOTFS|for i in 1 2 3 4 5 6 7 8 9 10; do rm -rf /var/lib/apt/lists/* && apt-get -qq -o Dir::Etc::sourcelist=/bench/local.list -o Dir::Etc::sourceparts=- update; done && echo ok"
    "dpkg-unpack|$APT_ROOTFS|dpkg --unpack --force-depends /bench/apt-repo/*.deb >/dev/null 2>&1 && echo ok"
    "dpkg-unpack+cfg|$APT_ROOTFS|dpkg --unpack --force-depends /bench/apt-repo/*.deb >/dev/null 2>&1 && dpkg --configure -a >/dev/null 2>&1 && python3 -c 'print(42)'"
    "apt-install|$APT_ROOTFS|apt-get -qq -o Dir::Etc::sourcelist=/bench/local.list -o Dir::Etc::sourceparts=- update && apt-get -qq -y -o Dir::Etc::sourcelist=/bench/local.list -o Dir::Etc::sourceparts=- install git python3 jq rsync tree file >/dev/null 2>&1 && git --version >/dev/null && python3 -c 'print(42)' && jq -n 42"
)

run_case_once() {
    local engine="$1" rootfs="$2" cmd="$3"
    local cache_bind=""
    if [ "$engine" = "rox-warm" ] || [ "$engine" = "rox-perf" ]; then
        cache_bind="$WARM_CACHE"
    fi
    local t0 t1 out rc=0
    t0="$(date +%s.%N)"
    out="$(run_in_rootfs "$rootfs" "$engine" 0 0 "$cache_bind" "$cmd" 2>&1)" || rc=$?
    t1="$(date +%s.%N)"
    if [ "$rc" -ne 0 ]; then
        echo "FAIL [$engine] rc=$rc output: $out" >&2
        return 1
    fi
    # Return elapsed seconds and trimmed last line of output for cross-engine agreement check.
    python3 -c "import sys; print(f'{float(sys.argv[2])-float(sys.argv[1]):.4f}\t{sys.argv[3].strip().splitlines()[-1] if sys.argv[3].strip() else \"\"}')" "$t0" "$t1" "$out"
}

IFS=',' read -r -a ENGINE_LIST <<< "$ENGINES"
RESULTS_FILE="$(mktemp)"

for eng in "${ENGINE_LIST[@]}"; do
    case "$eng" in
        qemu) activate_binfmt qemu ;;
        rox-*) activate_binfmt rox ;;
    esac
    # Sanity-check that the intended emulator (and only that emulator) runs child execve.
    probe="$(ROX_BENCH_PROBE=1 run_in_rootfs "$BUILD_ROOTFS" "$eng" 0 0 "" '/usr/bin/true' 2>&1 || true)"
    if [ "$eng" = "qemu" ] && printf '%s' "$probe" | grep -q 'rox jit:'; then
        echo "error: qemu engine accidentally executed under rox!" >&2
        exit 1
    fi
    if [[ "$eng" == rox-* ]] && ! printf '%s' "$probe" | grep -q 'rox jit:'; then
        echo "error: $eng engine did not execute under rox! probe=$probe" >&2
        exit 1
    fi
    echo "--- Running engine: $eng ---" >&2
    for entry in "${CASES[@]}"; do
        IFS='|' read -r id rootfs cmd <<< "$entry"
        if [ -n "$ONLY" ] && ! [[ "$id" =~ $ONLY ]]; then
            continue
        fi
        if [ "$eng" = "rox-warm" ] || [ "$eng" = "rox-perf" ]; then
            printf '  %-18s [%s] warmup...' "$id" "$eng" >&2
            w_res="$(run_case_once "$eng" "$rootfs" "$cmd")"
            w_t="${w_res%%	*}"
            printf ' %ss' "$w_t" >&2
        else
            printf '  %-18s [%s]' "$id" "$eng" >&2
        fi
        times=()
        last_out=""
        for ((r = 1; r <= RUNS; r++)); do
            res="$(run_case_once "$eng" "$rootfs" "$cmd")"
            t="${res%%	*}"
            last_out="${res#*	}"
            times+=("$t")
            printf ' %ss' "$t" >&2
        done
        printf '  (%s)\n' "$last_out" >&2
        printf '%s\t%s\t%s\t%s\n' "$id" "$eng" "${times[*]}" "$last_out" >> "$RESULTS_FILE"
    done
done

python3 - "$RESULTS_FILE" "$ENGINES" "$OUT_JSON" "$MERGE_JSON" <<'PY'
import json, math, os, statistics, sys

res_file, engines_arg, out_json, merge_json = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
engines = []
data = {}
order = []
if merge_json and os.path.exists(merge_json):
    prev = json.load(open(merge_json))
    for e in prev.get("engines", []):
        if e not in engines:
            engines.append(e)
    for cid, ed in prev.get("cases", {}).items():
        data[cid] = dict(ed)
        order.append(cid)

for e in engines_arg.split(","):
    if e and e not in engines:
        engines.append(e)

with open(res_file) as f:
    for line in f:
        cid, eng, ts, out = line.rstrip("\n").split("\t", 3)
        vals = [float(x) for x in ts.split()]
        if cid not in data:
            data[cid] = {}
            order.append(cid)
        data[cid][eng] = {
            "runs": vals,
            "median": statistics.median(vals),
            "min": min(vals),
            "output": out,
        }

# Verify outputs agree across engines.
mismatches = []
for cid in order:
    outs = {eng: data[cid][eng]["output"] for eng in engines if eng in data[cid]}
    if len(set(outs.values())) > 1:
        mismatches.append((cid, outs))

with open(out_json, "w") as f:
    json.dump({"engines": engines, "cases": data, "mismatches": mismatches}, f, indent=2)

hdr = f"{'benchmark':<18}"
for e in engines:
    hdr += f" {e + ' (s)':>13}"
if "qemu" in engines:
    for e in engines:
        if e != "qemu":
            hdr += f" {e + '/qemu':>14}"
print(hdr)
print("-" * len(hdr))

groups = [
    ("build (C)", lambda c: c.startswith(("gcc-", "clang-"))),
    ("build (C++)", lambda c: c.startswith(("gxx-", "clangxx-"))),
    ("link", lambda c: c.startswith("link-")),
    ("apt/dpkg", lambda c: c.startswith(("apt-", "dpkg-"))),
]

ratios = {e: [] for e in engines if e != "qemu"}
group_ratios = {g: {e: [] for e in engines if e != "qemu"} for g, _ in groups}

for cid in order:
    row = f"{cid:<18}"
    for e in engines:
        v = data[cid].get(e)
        row += f" {v['median']:13.2f}" if v else f" {'-':>13}"
    if "qemu" in engines and "qemu" in data[cid]:
        qm = data[cid]["qemu"]["median"]
        for e in engines:
            if e == "qemu":
                continue
            v = data[cid].get(e)
            if v and v["median"] > 0:
                sp = qm / v["median"]
                ratios[e].append(sp)
                for g, pred in groups:
                    if pred(cid):
                        group_ratios[g][e].append(sp)
                row += f" {sp:13.2f}x"
            else:
                row += f" {'-':>14}"
    print(row)

if "qemu" in engines:
    print("-" * len(hdr))
    for g, _ in groups:
        if not any(group_ratios[g].values()):
            continue
        row = f"{'geomean ' + g:<18}"
        for _ in engines:
            row += f" {'':>13}"
        for e in engines:
            if e == "qemu":
                continue
            rs = group_ratios[g][e]
            gm = math.exp(sum(math.log(x) for x in rs) / len(rs)) if rs else 0.0
            row += f" {gm:13.2f}x"
        print(row)
    print("-" * len(hdr))
    row = f"{'geomean ALL':<18}"
    for _ in engines:
        row += f" {'':>13}"
    for e in engines:
        if e == "qemu":
            continue
        rs = ratios[e]
        gm = math.exp(sum(math.log(x) for x in rs) / len(rs)) if rs else 0.0
        row += f" {gm:13.2f}x"
    print(row)

if mismatches:
    print("\nWARNING: output mismatch across engines:", mismatches, file=sys.stderr)
    sys.exit(1)
print(f"\nAll outputs matched across engines. Raw JSON: {out_json}")
PY
