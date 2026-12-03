# rox — Arm Over X86

A high-performance AArch64 emulator for x86-64 hosts, written in Rust.

- **Linux user mode**: run aarch64 Linux binaries on x86-64 Linux at near-native speed.
- **Full-system mode**: boot aarch64 Linux with virtio devices. It can use KVM, Windows Hypervisor
  Platform or Hypervisor.framework on Intel Macs, or run in pure software.
- **Modern Arm ISA**: NEON, SVE/SVE2, SME/SME2 and crypto, mapped onto AVX2, AVX-512, AVX10, AMX,
  AES-NI, SHA-NI and APX where the host has them.

> Status: **T0 user mode works, including dynamic glibc and a shell**. Static and dynamically
> linked AArch64 Linux binaries run under the T0 interpreter with qemu-identical output: scalar
> FP/NEON fixtures, CoreMark (20 iterations, all CRCs match), dynamic glibc + TLS programs, and
> Alpine's musl busybox (`sh`, `ls`, `grep`, `awk`, `sed`, `wc`). The system-mode S executor boots the Alpine
> Linux 6.6 arm64 kernel through SMP, GICv3, arch_timer and into EL0 userspace: a static hello
> prints `hello`, a minimal initramfs runs dynamic musl busybox with a `~ #` prompt, and the full
> Alpine initramfs reaches its emergency recovery shell, and a real Alpine ext4 rootfs boots from
> virtio-blk with /bin/sh reading /etc/alpine-release from disk. SVE2.1 (Z/P/FFR, the full
> predicated integer/FP surface, qemu differential) and the SME1 instruction surface (ZA, streaming
> mode, SMOPA/FMOPA, FA64) are in. T1 (the template JIT, `ROX_JIT=1`) runs the 8-kernel suite at
> 70% of native x86-64 (3.3x qemu-aarch64), seven real Alpine apps at 62% of native (3.2x qemu)
> and CoreMark at 81% of native (2.6x qemu). T2 (`ROX_T2=1`) is the region tier, T1 plus compiled
> hot loops: correct on every e2e fixture, 78% of native on the suite. The old SSA tier is
> `ROX_T2_LEGACY=1` (27% of native). Start with **[docs/PLAN.md](docs/PLAN.md)** and the current
> **[execution plan](docs/EXECUTION.md)**.
>
> ```sh
> cargo xtask guest-tests          # build aarch64 fixtures
> cargo run -p rox-cli -- target/guests/arith   # or: rox run PROGRAM
> ./tools/e2e.sh                   # compare rox against qemu-aarch64
> ./tools/ci-fast.sh               # fmt + targeted tests + e2e + busybox
> ./tools/ci.sh                    # every CI gate, with a summary
> cargo xtask bench --runs 5       # T0/T1/T2 vs qemu, CRC-gated
> tools/bench/suite.sh --runs 5    # % of native: native/qemu/T1/T2
> benchmarks/cpuscore/run-modes.sh # freestanding CPU score in every mode (benchmarks/cpuscore)
> ```

## Layout

| Path | Purpose |
|------|---------|
| `crates/rox-a64` | A64 decoder, feature model and disassembler (generated from Arm AARCHMRS) |
| `crates/rox-state` | shared guest architectural state (`CpuState`) for every execution tier |
| `crates/rox-sem`, `rox-interp`, `rox-softfloat` | semantics DSL, T0 reference interpreter, Arm soft-float |
| `crates/rox-asm`, `rox-t1`, `rox-ir`, `rox-t2` | x86 encoder, template JIT, SSA IR and passes, optimising region compiler |
| `crates/rox-cache`, `rox-runtime`, `rox-mem` | code cache and dispatch, freestanding runtime, guest-memory abstractions |
| `crates/rox-linux-user`, `rox-thunks` | Linux user-mode personality, host-library thunks |
| `crates/rox-system`, `rox-vmrt`, `rox-devices`, `rox-hv` | system mode, in-VM runtime, device models, hypervisor layer |
| `crates/rox-difftest` | differential testing and fuzzing |
| `crates/rox-cli` | the `rox` binary |
| `xtask` | developer tasks (`cargo xtask …`) |
| `docs/PLAN.md`, `docs/design/`, `docs/research/` | plan, design deep dives, independent design memo |
| `docs/EXECUTION.md` | current agent-wave plan, team ownership and interface contract |

## Building

```sh
cargo build            # toolchain pinned in rust-toolchain.toml
```

Development extras: `qemu-aarch64`, `qemu-system-aarch64`, `aarch64-linux-gnu-gcc`, and Intel SDE
for testing AVX-512, AVX10, APX and AMX code paths.

## CI and local gates

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) and `./tools/ci.sh` run the same
gates. The local script needs no CI-only environment, streams each gate's output to
`target/ci/<gate>.log`, prints a PASS/FAIL/SKIP summary and exits non-zero only when a gate
fails. Run one gate with `./tools/ci.sh <gate>` or list them with `./tools/ci.sh --list`.
Gates run sequentially because they share Cargo's `target/` directory; Cargo parallelises the
build and test work inside each gate.

For day-to-day iteration use the **fast profile**, `./tools/ci-fast.sh`: fmt, the targeted
`fast` tests, guest fixtures, e2e 45/45 and busybox 10/10, with per-gate wall times. The full
profile is `./tools/ci.sh` (what CI runs); `./tools/ci-fast.sh --full` delegates to it.

| Gate | Command | Covers |
|------|---------|--------|
| format | `./tools/ci.sh fmt` | `cargo fmt --all --check` |
| clippy | `./tools/ci.sh clippy` | `cargo clippy --workspace --all-targets -- -D warnings` |
| test | `./tools/ci.sh test` | full `cargo test --workspace`; the slow system boot test runs in `system` |
| guests | `./tools/ci.sh guests` | `cargo xtask guest-tests` (static, static-PIE, dynamic fixtures) |
| e2e | `./tools/ci.sh e2e` | `ROX_E2E_STRICT=1 ./tools/e2e.sh`, 45/45 T0/T1/T2 + crypto vs qemu |
| busybox | `./tools/ci.sh busybox` | Alpine minirootfs download + `./tools/busybox-e2e.sh`, 10/10 applets |
| coremark | `./tools/ci.sh coremark` | 20-iteration CoreMark CRC report vs qemu (T0 and T1) |
| difftest | `./tools/ci.sh difftest` | RISU-lite differential + the SVE qemu differential |
| system | `./tools/ci.sh system` | Alpine `Image` + initramfs earlycon boot smoke test; skips without images |
| rustdoc | `./tools/ci.sh rustdoc` | `cargo doc --workspace --no-deps` |
| docs | `./tools/ci.sh docs` | relative links in this file and `docs/**/*.md` |

Skips are explicit, never silent failures:

- `e2e`, `busybox`, `coremark` and `difftest` require `qemu-aarch64`; `e2e`, `coremark`,
  `difftest` and `guests` also require `aarch64-linux-gnu-gcc` (plus the
  `/usr/aarch64-linux-gnu` sysroot for the dynamic e2e fixtures). Missing tools produce
  `SKIP`, so a Rust-only checkout still runs fmt/clippy/tests/rustdoc/docs.
- The system boot gate needs the uncommitted Alpine `Image` and `initramfs-virt`. Cached images
  are checksum-verified; otherwise `ROX_SYSTEM_IMAGES_URL` (a mirror, wired to a repository
  secret in CI) or `ROX_SYSTEM_ALLOW_DOWNLOAD=1 ./tools/fetch-system-images.sh` bootstraps the
  pinned Alpine v3.20.9 / 6.6.134-0-virt netboot files. With neither, the gate reports `SKIP`.
  CI restores `testdata/images` from `actions/cache`; a cache miss downloads only when the
  secret is configured.
- The docs link check needs `python3`; without it the gate reports `SKIP`.

The Rustdoc gate builds documentation but does not set `RUSTDOCFLAGS=-D warnings`: the existing
crate docs contain broken intra-doc links and a few unclosed HTML tags. Those are crate-owned
documentation fixes, not a CI relaxation. Likewise, a red clippy gate is a crate-code issue; the
workflow keeps `-D warnings` rather than allowing the current lints.

## Benchmarks

`cargo xtask bench` is the comparable performance harness: seven groups (CoreMark, SVE, SME,
AdvSIMD, fork/exec, blocking pipe I/O, system boot) run under T0, T1, T2 and `qemu-aarch64`, and
one fixed-width table reports median/min wall time, normalized throughput, TSC cycles per unit
and the speedup over qemu. Output is CRC-gated across engines: a checksum mismatch fails the run.

```sh
cargo build -p rox-cli
cargo xtask guest-tests
cargo xtask bench --runs 5
cargo xtask bench --groups sve,sme --runs 10
```

Beyond `cargo xtask bench`, `tools/bench/suite.sh`, `tools/bench/apps.sh` and
`tools/bench/coremark.sh` compare against native x86-64 builds of the same sources. Current
numbers (T1: suite 77% of native, apps 69%, CoreMark 81%; AdvSIMD 3.8x qemu, SVE 1.2-1.5x, SME
~4.7x), host details and what is still slow (call-heavy code, interpreter dispatch, start-up,
scalar FP, SVE beyond VL 512, multi-vCPU boot, call-heavy loops in the T2 region tier) are in
[docs/STATUS.md](docs/STATUS.md#benchmarks-and-ci); units, columns and how to add a benchmark are
in [tools/bench/README.md](tools/bench/README.md).

## Usage

```sh
rox ./prog args...                      # run an aarch64 Linux program (same as: rox run ./prog)
rox -L /srv/arm64-root ./dyn-prog       # dynamically linked: point --sysroot at an arm64 rootfs
rox -E LANG=C -U DISPLAY ./prog         # set/unset guest environment variables
rox --engine t1 --stats ./prog          # pick an engine, print its statistics at exit
rox --strace ./prog                     # syscall trace (interpreter)
rox --help                              # all options, ROX_* variables and exit codes
```

### Whole distributions (rootfs mode)

```sh
rox --rootfs ubuntu-arm64 /bin/bash -c 'cat /etc/os-release'   # proot-like: / is ubuntu-arm64
rox shell ubuntu-arm64                  # its login shell, clean environment, cwd /root
rox --fake-root --rootfs ubuntu-arm64 apt-get -o APT::Sandbox::User=root update
rox binfmt install                      # register with binfmt_misc (prints the sudo command)
```

With `--rootfs DIR` every guest path resolves inside DIR, symlinks included (an absolute link
target names a path inside DIR, `..` stops at the root). `/proc` and `/sys` are emulated; `/dev`,
`/tmp`, `/etc/resolv.conf` and `/etc/hosts` are bound from the host by default
(`--no-default-binds` drops them, `--bind HOST[:GUEST]` adds more, e.g. `--bind $HOME`). AArch64
programs and `#!` scripts the guest executes stay in rox; an x86-64 program runs natively only
when it comes from a bind. Bare program names are searched in the guest `PATH` inside the
rootfs. `--fake-root` reports uid 0 and ignores `chown` failures, like `proot -0`.
The bound `/dev` is the host's own device tree, so a guest running as root (real or
`--fake-root`) cannot change it: `chmod`, `chown` and `utimensat` on anything there are accepted
but not applied (a linker writing `-o /dev/null` would otherwise make the host's `/dev/null`
0755), and `unlink`, `rename`, `mkdir`, `mknod`, `symlink`, `link` and `O_CREAT` of a new name
fail with `EPERM`; rox prints one warning per process. Descriptor links (`/proc/self/fd/N`,
`/proc/<pid>/fd/N`, `/dev/fd/N`, `/dev/stdin`) always name the guest's descriptor, never the
emulator's descriptor with the same number.
`tools/rootfs/fetch-ubuntu.sh [DEST]` downloads the Ubuntu 24.04 arm64 base image, checks its
sha256 and unpacks it to `target/rootfs/ubuntu`. It also rewrites the image's absolute symlinks
as relative ones (`var/run -> /run` would otherwise lead host-side tools such as backups or sync
daemons out of the rootfs); rox itself resolves them inside the rootfs either way.

Arguments after the program are passed to it unchanged (`rox ./prog --help` is the program's
help). Exit status is the program's, 128+N if it died of signal N, and 125/126/127 when rox
itself fails / the program cannot be run / it was not found.

### Booting Linux (system mode)

```sh
rox system --alpine                     # Alpine shell; downloads the pinned kernel+initramfs once
rox system -k Image -i initramfs.cpio.gz            # your own kernel (Image, Image.gz, zboot vmlinuz)
rox system -k Image -d rootfs.ext4 -a 'console=ttyAMA0 root=/dev/vda rw'
rox system --alpine --smp 4 --mem 2G --share ./work=work --net user,hostfwd=tcp::2222-:22
printf 'uname -a\npoweroff -f\n' | rox system --alpine --timeout 300   # scripted
```

`rox system` boots an arm64 kernel on a QEMU-`virt`-compatible machine (GICv3, arch timer, PSCI,
PL011, PL031, virtio-mmio block/net/9p/rng) with the system JIT. The serial console is the
terminal (raw mode, restored on every exit): Ctrl-A x quits, Ctrl-A h shows help, Ctrl-C goes to
the guest; pipes work too. `poweroff`/`reboot` exit 0, a kernel panic exits 1, `--timeout` 124.
An idle guest sleeps instead of spinning; while it boots (and in scripted runs) idle time is
skipped, and once you type the guest clock follows the wall clock. `--net user` is a user-mode
NAT: the guest is 10.0.2.15/24 behind gateway 10.0.2.2 (configure it statically; no DHCP), and
guest connections to 10.0.2.2:PORT reach the host's 127.0.0.1:PORT. `--share DIR=TAG` is mounted
with `mount -t 9p -o trans=virtio TAG /mnt`. vCPUs run cooperatively on one host thread by default;
`--threads parallel` (one thread per vCPU) is experimental. `rox system --help` lists everything.

## Engines

- `t2` (default): the region tier, T1 plus compiled hot loops.
- `t1`: the template JIT alone.
- `interp`: the T0 reference interpreter (slow; used by `--strace` and differential tests).

Select with `--engine`, or `ROX_ENGINE` when the flag is absent. The legacy switches still work:
if `ROX_T2` or `ROX_JIT` is set, `ROX_T2=1` selects T2, else `ROX_JIT=1` selects T1, else the
interpreter. Precedence: `--engine`, `--strace`, `ROX_ENGINE`, `ROX_T2`/`ROX_JIT`, `ROX_TRACE`,
then the default. `ROX_T2_LEGACY=1` with an explicitly requested T2 (or `--engine t2-legacy`)
selects the old SSA tier. Guest `fork`/`execve` children stay on the parent's engine.

## Profiles

rox ships two settings profiles. `compatibility` (the default) keeps every knob at its built-in
default: exact semantics, no unsound shortcut. `performance` additionally turns on the
correctness/speed trade-offs that only assume the guest follows the AAPCS64 calling convention
(today: condition flags are dead across calls and returns, `ROX_T1_ABI_CALL_FLAGS` and
`ROX_T1_ABI_RETURN_FLAGS`), plus the always-correct tunable `ROX_T1_COLD=8`. Compiler output always conforms; hand-written assembly that passes
values in NZCV across a `bl`/`ret` may not.

```sh
rox --profile performance ./app        # also: ROX_PROFILE=perf, or profile = "performance" in the config file
rox --set t1_abi_call_flags=1 ./app    # one knob (repeatable); names are ROX_* without the prefix, lower case
rox config                             # effective settings and their source (default/profile/file/env/flag)
rox config --list                      # every knob: class, default, performance value, risk
```

Precedence: built-in default < profile < config file (`$XDG_CONFIG_HOME/rox/config.toml`, or
`$ROX_CONFIG`) < `ROX_*` variable < `--set` / dedicated flags. The settings follow guest
`fork`/`execve` and nested rox processes, show in `--stats` and `rox doctor`, and key the code cache.
[docs/PROFILES.md](docs/PROFILES.md) has every knob, what it risks, and the measurements.

## Opt-in tuning switches

- `ROX_T1_ABI_CALL_FLAGS=1`: the call half of the same rule: flags are dead at `bl`/`blr`, so a
  call does not materialise NZCV for its callee. In the performance profile.
- `ROX_T1_ABI_RETURN_FLAGS=1` (in the performance profile): assumes condition flags are dead across function returns, as
  AAPCS64 specifies, so a `RET x30` does not materialise NZCV. True for compiler-generated code;
  hand-written assembly that passes flags across `ret` may break. Off by default; measured neutral
  on CoreMark; one interleaved run measured lua and sqlite about 4% faster.
- `ROX_FP_TRAP=0`: exact floating point normally runs with the host FP exception traps armed:
  translated FADD/FSUB/FMUL/FDIV/FSQRT are the bare host instruction, and the rare operation
  that raises an FPSR flag (or a NaN the host defines differently) is replayed exactly from a
  host SIGFPE (docs/design/FP-TRAP.md). `0` keeps the older per-operation result checks.
  `ROX_FP_TRAP_STORM=0` disables the automatic fallback to those checks when traps become
  frequent (code that computes mostly with subnormals).
- `ROX_FP_NO_FLAGS=1` (**unsound**): translated FADD/FSUB/FMUL/FDIV/FSQRT (scalar and vector)
  stop accumulating the FPSR cumulative exception flags, which removes the per-operation result
  range check. Values stay bit-exact, NaNs included; a guest that reads FPSR (`fetestexcept`)
  can miss IOC/DZC/OFC/UFC/IXC from those instructions. Off by default.
- `ROX_FP_HOST_NAN=1` (**unsound**, only with `ROX_FP_NO_FLAGS=1`): a NaN result of those
  instructions keeps the host pattern, so the NaN check goes too. Differs from AArch64 for an
  invalid operation without a NaN operand (the x86 default NaN has the sign bit set) and for a
  quiet NaN first operand with a signalling second one; every non-NaN result is unchanged.
  Visible to guests that print or bit-compare NaNs or box values in NaN payloads. Off by
  default. With both, cpuscore fp/vector/matrix kernels run 1.5-2.5x faster than exact.
- `ROX_T1_INLINE_CALLS=0`: kill switch for call inlining (on by default). A direct call of a
  small leaf function is translated in line with its caller; with the switch every call is a
  paired host call again. Measured 5-7% on lua and 2% on busybox sh, neutral elsewhere.

## License

Not chosen yet.
