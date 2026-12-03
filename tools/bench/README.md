# Benchmark harness

`cargo xtask bench` runs the same aarch64 workloads under rox's three user-mode tiers and under
`qemu-aarch64`, prints one fixed-width table, and fails when a guest checksum differs between
engines. The boot group is a system-mode series instead: rox's S executor for a fixed
150M-instruction budget, and `qemu-system-aarch64` running the same Alpine Image + initramfs to a
boot marker at 1/2/4 vCPUs. Two derived reports follow the table: CoreMark's measured guest
retirement rate in guest instructions per second per core (with the P1 T1 gate of 5M), and the
syscall group in guest syscall entries per second. This file is the reference for the performance
numbers in [docs/STATUS.md](../../docs/STATUS.md) and for the performance phase checklist in
[docs/PLAN.md](../../docs/PLAN.md).

```sh
cargo build -p rox-cli
cargo xtask guest-tests            # builds the benchmark and e2e fixtures
cargo xtask bench --runs 5         # every group, all tiers, qemu when installed
cargo xtask bench --list           # benchmark names and units
cargo xtask bench --groups sve,sme --runs 10
cargo xtask bench --groups coremark --coremark-iterations 20
cargo xtask bench --groups syscall --runs 5   # fork/exec, pipe, open/read/write calls per second
cargo xtask bench --engines t0,qemu
cargo xtask bench --groups boot --runs 1       # rox S vs qemu-system-aarch64, 1/2/4 vCPUs
./tools/bench/system-boot.sh                  # the same boot series, skipping when assets are absent
```

The boot group needs the Alpine images in `testdata/images`; without them it reports SKIP. It
also reports SKIP for the qemu rows when `qemu-system-aarch64` is missing, while still measuring
the rox rows. The harness builds `target/guests/coremark` itself and builds any missing guest
fixture via `cargo xtask guest-tests`.

## Groups

| Group | Fixture | Unit | Notes |
|---|---|---|---|
| `coremark` | vendored CoreMark | CoreMark iteration | 20 iterations by default (T0's instruction budget); CRC report compared to qemu |
| `sve` | `tests/guests/bench_sve.s` | guest instruction | PR_SVE_SET_VL pins VL=256 bits; 12 SVE ops + loop control per iteration |
| `sme` | `tests/guests/bench_sme.s` | guest instruction | streaming mode, SVL=512; 4 SMOPA .D (I16I64) + 2 streaming SVE ops + loop control |
| `advsimd` | `tests/guests/bench_advsimd.s` | guest instruction | NEON integer kernel; 12 vector ops + loop control |
| `fork` | `bench_fork.c`, `bench_fork_exec.c` | fork/exec operation | 300 fork+wait and 100 fork+exec+wait round trips |
| `io` | `bench_io.c` | pipe round trip | 5000 blocking one-byte ping-pong round trips |
| `syscall` | `tools/bench/syscall_*.c` | guest syscall entry | 200 fork+exec, 4000 pipe round trips and 4000 open/read/close+write loops; four calls per iteration |
| `boot` | Alpine Image + initramfs | retired guest instruction | rox S executor for exactly 150M instructions and qemu-system to the boot marker, each at 1/2/4 vCPUs |

## Columns

- **median ms / min ms** - whole-process wall time over the measured runs. One warm-up run per
  engine is discarded. The median is robust to a scheduling hiccup; the minimum is the least
  disturbed run.
- **Kunit/s** - units per second, in thousands. One unit is one guest instruction, one CoreMark
  iteration, one fork/exec operation, one pipe round trip or one guest syscall entry, and the
  unit column names it. For the syscall group this is Kcall/s. This makes the number comparable
  across very different workload sizes.
- **cyc/unit** - invariant-TSC ticks per unit, measured around the same child process and
  calibrated against `Instant` once per harness run. On a 4.1 GHz host the header prints the
  calibrated frequency. This is a stable relative measure across tiers; it is not `perf stat`
  core cycles and does not model turbo or migration. Boot rows leave this blank because the S
  executor and qemu timers are inside their own runs, not around a child process.
- **speedup** - qemu's median divided by this engine's median, so values above 1 mean rox is
  faster than qemu-aarch64 on this host. The qemu row is 1.00x by definition. For the boot group
  qemu stops at the marker after fewer instructions, so its median is first scaled by
  `150M / qemu-instructions-to-marker`; the column is the 150M-instruction normalized rox/qemu
  ratio, not a raw wall-time ratio.
- **status** - `ok`, `skip` (missing qemu/images/single-tier) or `FAIL`. Skips print a note with
  the reason; failures exit non-zero.

The SVE/SME/AdvSIMD fixtures execute an exact, fixed instruction count per iteration, so their
guest-instruction totals are arithmetic from the known iteration count rather than a sample. The
comments in each fixture state the count and the harness mirrors it in `Bench::units`. CoreMark
and the fork/io/syscall guests do not expose an architectural instruction count, so their table
unit is the operation they actually perform; the derived reports below add the instruction and
syscall rates.

## Retirement rate and the P1 gate

After the table, the harness counts CoreMark's executed guest instructions once and divides the
count by each tier's already-measured median wall time:

```
retirement rate (CoreMark, 20 iterations)
guest instructions executed: 6,084,218 (whole process, measured with qemu-aarch64 -one-insn-per-tb -d exec,nochain; CoreMark is single-threaded, so this is per core)
engine  median ms        insn/s/core P1 >=5M
T0         223.03         27,279,853 -
T1           6.38        953,211,286 PASS
T2          45.49        133,761,251 -
qemu         6.48        938,613,715 -
P1 gate T1 guest retirement: 953,211,286 insn/s/core vs 5,000,000 insn/s/core: PASS (190.64x)
```

The count uses `qemu-aarch64 -cpu max -one-insn-per-tb -d exec,nochain`. One instruction per
translation block plus disabled chaining makes QEMU emit exactly one `Trace` line per retired
guest instruction, and the harness counts those lines. This is an architectural count of the same
guest binary the tiers run, not a host `perf` counter: the CRC gate proves the tiers execute the
same guest program, and CoreMark is single-threaded, so the rate is already per core. The count
covers the whole process (startup and syscall instructions included), matching the whole-process
median it is divided by. If `qemu-aarch64` is missing the report prints a note instead of a rate.
The T1 line is the P1 exit gate (>= 5M guest insn/s/core); T0, T2 and qemu are printed for
context and the other rows do not carry a verdict. This is not a substitute for `perf stat`
uops/insn on bare metal, which the P3 exit still requires.

## Syscall rate

The `syscall` group is built from `tools/bench/syscall_*.c` and reported both in the table
(Kcall/s) and as full calls per second:

```
syscall rate (guest syscall entries per second)
benchmark            calls             T0             T1             T2           qemu   T1/qemu
fork-exec              800          3,747          5,509          2,141          1,553     3.55x
pipe-pingpong        16000        328,983        149,153        136,028        161,411     0.92x
open-read-write      16000        590,507      1,258,701      1,087,530      1,498,424     0.84x
```

One call is one guest syscall entry. The fixtures keep the count exact per iteration: fork-exec
is clone + execve + the exec'd child's exit_group + wait4; a pipe round is parent write, child
read, child write, parent read; an open-read-write loop is openat + read + close + write. Fixture
setup, teardown and the final process exits are excluded, and the headers state that. The
fork-exec line reflects the T1/T2 host-fork bridge; it is not evidence about LTP pass rates. The
P1 exit still requires a real LTP run whose pass rate is at least qemu-user's; these numbers are
the syscall-bound microbenchmark evidence for that gate.

## System boot comparison

The boot group runs the pinned Alpine arm64 Image and `initramfs-virt` from `testdata/images`:

```sh
# rox: the S executor, exactly 150M retired guest instructions at each vCPU count
ROX_SMP_BENCH_WORKLOAD=linux ROX_SMP_BENCH_CPUS=1,2,4 ROX_SMP_BENCH_MODES=cooperative \
ROX_SMP_BENCH_REPEAT=1 ROX_SMP_BENCH_BUDGET=150000000 \
cargo run -q -p rox-system --example smp_bench

# qemu: the same images, stopped at the boot marker
qemu-system-aarch64 -M virt,gic-version=3 -cpu max -smp 1 -m 512M \
  -kernel testdata/images/Image -initrd testdata/images/initramfs-virt \
  -append 'earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps' \
  -display none -no-reboot -serial file:/tmp/qemu-serial.log \
  -icount shift=0,align=off,sleep=off -qmp stdio
```

`cargo xtask bench` starts qemu paused, sends `cont` over QMP, and stops measuring when the
console carries the marker. The default marker is
`pinctrl core: initialized pinctrl subsystem` (after SMP bring-up and the first driver init, and
reached by rox inside 150M instructions at every vCPU count); override it with
`ROX_BOOT_MARKER`. The default per-run bound is 120 s; override
it with `ROX_QEMU_BOOT_TIMEOUT`. QEMU runs under `-icount shift=0,align=off,sleep=off` so
`query-replay` can report the exact retired-instruction count for the marker interval. That count
scales qemu's wall time to the rox 150M budget in the `speedup` column.

The group skips cleanly: a missing `qemu-system-aarch64` leaves the rox rows and marks only the
qemu rows `skip`; missing images mark every boot row `skip`. A qemu run that is present but does
not reach the marker within the bound is a failure, with the console tail in the note.

The default series measures the interpreter S executor. To record the opt-in system JIT, run the
same `smp_bench` command with `ROX_SYSTEM_JIT=1` (keep `ROX_SYSTEM_JIT_FREE_CHAIN` unset for the
deterministic 1/2/4-vCPU schedule). The machine's default cooperative scheduler
quantum is 1024 (`ROX_SMP_QUANTUM=1` restores the per-instruction round-robin); the bench harness
clears `ROX_SMP_QUANTUM`, so both rox rows use the default and follow the same deterministic
schedule.

## Correctness gate

For user-mode groups, every engine's stdout and exit status are compared after dropping only
CoreMark's timing lines (`Total ticks`, `Total time (secs)`, `Iterations/Sec`). A mismatch is
printed with the first differing line and makes the command exit 1, even if every timing is
healthy. T0 is the reference when qemu is absent; qemu is the reference when it is installed. The
boot group has no shared guest checksum: both engines boot the same images independently and the
marker plus the exact rox instruction count are the evidence.

## CI profiles

- `./tools/ci-fast.sh` — fmt, targeted tests (`cargo test -p xtask -p rox-a64 -p rox-asm -p
  rox-softfloat`), guest fixtures, e2e 51/51 and busybox 10/10, with per-gate wall times. This is
  the profile used while iterating; it finishes in a few minutes on the dev machine.
- `./tools/ci.sh` — the full profile (all gates, including the workspace test suite, clippy,
  rustdoc, difftest and the system-mode boot smoke test).

Neither profile runs `cargo xtask bench`; benchmarks are a measurement tool, not a gate, because
their absolute times vary with host load and CPU frequency. The CRC checks are the correctness
gate and can be run directly with `cargo xtask bench --runs 1`.

## Adding a benchmark

1. Add a deterministic freestanding fixture under `tests/guests/` (a `.s` file gives an exact
   instruction count; a `.c` file must print a checksum and no timing or PID). The `syscall`
   group instead keeps its fixtures in `tools/bench/`, because the harness compiles them on
   demand and they must not join the e2e manifest.
2. Name it `bench_*` so `guest-tests` builds it without adding it to the qemu e2e manifest.
   Fixtures that need a helper binary get the helper path as their last argument, like
   `bench_fork_exec`.
3. Add a `Bench` entry in `xtask/src/bench.rs` with the group, persona, qemu `-cpu` string,
   unit count and unit label. For the syscall group, also add the source to
   `ensure_syscall_guests`.
4. Run `cargo xtask bench --groups <group> --runs 1` and check that qemu, T0, T1 and T2 produce
   the same checksum.

## Current gaps (2026-11-24)

- SVE, SME and AdvSIMD are helper-call heavy in T1/T2 and remain far slower than qemu-aarch64;
  the table is intended to expose this, not to hide it.
- T1 is slower than T0 on the NEON and blocking-pipe kernels on this host.
- `fork` times are noisy under system load; use `--runs 9` for a stable median.
- The retirement rate clears the P1 5M insn/s/core gate: T1 measured 953M (191x the gate) on the
  dev host, with T0 at 27.3M, T2 at 134M and qemu at 939M. The P3 <=1.30 host uops/insn target is
  still unmeasured because it needs `perf stat` on bare metal; guest insn/s is not that metric.
- The syscall proxy is mixed: T1 beats qemu on fork-exec (3.55x, host-fork bridge) but trails on
  the pipe (0.92x) and open-read-write (0.84x) loops. The P1 exit condition is an LTP pass rate at
  least qemu-user's; the microbench is supporting evidence, not an LTP run.
- The interpreted S executor is still far from the P5 exit target of 0.5x QEMU-TCG on the boot
  series: 0.033x/0.049x/0.068x at 1/2/4 vCPUs on the dev host. The opt-in system JIT narrows
  the 1-vCPU gap to about 0.16x, but has not reached 0.5x yet.
- CoreMark at 20 iterations is short enough that T1 process startup is a visible fraction of the
  time; larger `--coremark-iterations` values are useful for T1/T2/qemu but exceed T0's 50M-step
  budget.

## "% of native" suite

`tools/bench/suite.sh` builds the C workloads in [benchmarks/suite](../../benchmarks/suite/README.md)
for both the host and the guest from one source and reports native, qemu, T1 and T2 times with
% of native, × qemu and a geomean row; every engine's checksum must match the native one. The
default run (3 runs, 10 s per-run limit) takes under two minutes.
