# Status

Snapshot of what rox can do today, with the commands that prove it. The plan is
[docs/PLAN.md](PLAN.md); the working agreements are [docs/EXECUTION.md](EXECUTION.md).

## Run these

```sh
cargo xtask guest-tests                 # build static fixtures
cargo xtask rootfs                      # Alpine aarch64 minirootfs (busybox)
cargo build -p rox-cli

target/debug/rox target/guests/arith                       # default engine: T2
target/debug/rox --persona=sve target/guests/arith         # SVE1 HWCAP
ROX_PERSONA=sme target/debug/rox target/guests/arith       # SME HWCAP + ID registers
target/debug/rox --engine t1 target/guests/coremark        # T1 (legacy: ROX_JIT=1)
target/debug/rox --engine interp target/guests/arith       # T0 interpreter (ROX_ENGINE=interp)
target/debug/rox cache                                     # on-disk code cache: on by default, `clear` empties it
target/debug/rox target/guests/dyn_work                    # dynamic glibc + TLS
target/debug/rox -L testdata/rootfs testdata/rootfs/bin/busybox sh -c 'for i in 1 2 3; do echo $i $((i*i)); done'

ROX_E2E_STRICT=1 ./tools/e2e.sh                             # T0/T1/T2 vs qemu
./tools/busybox-e2e.sh                                      # applets vs qemu
./tools/kselftest.sh                                        # arm64 signal/fp/abi vs qemu
cargo run -p xtask -- coremark --iterations 20 --run        # CRCs vs qemu (T0+T1)
cargo xtask bench --runs 5                                 # T0/T1/T2 vs qemu, CRC-gated
tools/bench/suite.sh --runs 5                              # % of native: 8 kernels
tools/bench/apps.sh --runs 3                               # % of native: 7 Alpine apps
tools/bench/coremark.sh --runs 5                           # CoreMark 2000 vs native x86-64
cargo xtask bench --groups coremark --runs 5               # retirement rate + P1 T1 gate
cargo xtask bench --groups syscall --runs 5                # fork/pipe/file calls per second
./tools/ci-fast.sh                                         # fmt + targeted tests + e2e + busybox
./tools/openssl.sh                                         # pinned OpenSSL speed evidence
```

## Benchmarks and CI

Measured 2026-11-25 on an Intel Core Ultra 7 265K inside a Hyper-V VM (10 vCPUs, AVX2, no
AVX-512, no hardware performance counters), Ubuntu 26.04, Linux 7.0, rustc 1.90.0, qemu 10.2.1,
dev profile (optimized + debuginfo, which is what every harness runs). The VM is shared, so
single runs vary by about ±5%; all values are medians. **% native** = native time / engine
time, **x qemu** = qemu time / engine time (above 1 means rox is faster). Every harness
checksum-gates its engines against native (or qemu): a mismatch fails the run.

### "% of native" suite

`tools/bench/suite.sh --engines native,qemu,t1,t2 --runs 5`: eight kernels in
`benchmarks/suite/*.c`, each built from one source for x86-64 (native) and aarch64.

| Kernel | native ms | qemu % nat | T1 ms | T1 % nat | T1 x qemu | T2 ms | T2 % nat | T2 x qemu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hash | 275 | 39.2% | 355 | 77.5% | 1.98x | 354 | 77.7% | 1.98x |
| interp | 281 | 12.6% | 284 | 98.9% | 7.86x | 285 | 98.6% | 7.84x |
| lz77 | 292 | 28.0% | 388 | 75.3% | 2.69x | 375 | 77.9% | 2.78x |
| matrix | 200 | 15.7% | 242 | 82.6% | 5.27x | 229 | 87.3% | 5.57x |
| pointer | 293 | 57.8% | 325 | 90.2% | 1.56x | 329 | 89.1% | 1.54x |
| recurse | 279 | 12.8% | 460 | 60.7% | 4.74x | 467 | 59.7% | 4.67x |
| sort | 302 | 16.8% | 382 | 79.1% | 4.70x | 386 | 78.2% | 4.66x |
| strings | 252 | 16.6% | 406 | 62.1% | 3.74x | 411 | 61.3% | 3.69x |
| **geomean** | 270 | **21.5%** | 349 | **77.4%** | **3.60x** | 347 | **77.8%** | **3.63x** |

Measured on main v21328 (2026-11-25), release build. T2 is now the region tier built on T1
(`ROX_T2=1`; the old SSA tier is `ROX_T2_LEGACY=1`, 27% native); see docs/T2-BACKEND.md.

### Real applications

`tools/bench/apps.sh --engines native,qemu,t1,t2 --runs 3`: Alpine v3.20 aarch64 and x86-64
binaries of the same package versions (pinned sha256), same input, output digests compared.

| App (workload) | native ms | qemu % nat | T1 ms | T1 % nat | T1 x qemu | T2 ms | T2 % nat |
|---|---:|---:|---:|---:|---:|---:|---:|
| xz -6 (1.8 MB text) | 179 | 30.8% | 266 | 67.3% | 2.18x | 271 | 66.1% |
| zstd -16 | 37 | 38.5% | 64 | 57.8% | 1.50x | 58 | 63.8% |
| gzip -6 | 111 | 43.9% | 125 | 88.8% | 2.02x | 128 | 86.7% |
| bzip2 -9 | 300 | 19.6% | 385 | 77.9% | 3.98x | 353 | 85.0% |
| lua 5.4 (fib, sort, string ops) | 151 | 7.1% | 249 | 60.6% | 8.60x | 253 | 59.7% |
| sqlite3 (in-memory SQL script) | 203 | 14.3% | 244 | 83.2% | 5.82x | 260 | 78.1% |
| busybox sh (loop script) | 185 | 14.7% | 255 | 72.5% | 4.94x | 237 | 78.1% |
| **geomean** | 143 | **20.4%** | 200 | **71.5%** | **3.50x** | 196 | **73.0%** |

Runs 3, main v21419 (after T2 call inlining, the tier re-arm fix and T1 loop-form decode;
zstd varies ±10% run to run on this host). Hotspot analysis: docs/APPS-HOTSPOTS.md, docs/T1-HOTSPOTS.md.

### CoreMark

`tools/bench/coremark.sh --runs 5` builds the vendored CoreMark for aarch64 and, from the same
sources, for the host (`cargo xtask coremark --iterations 2000 --native` writes
`target/bench/coremark-native`; the port's write/clock_gettime/exit stubs have x86-64 forms),
then times 2000 iterations. crcfinal is 0x4983 on every engine.

Measured on main v21329 (2026-11-25), release build, `ROX=target/release/rox
tools/bench/coremark.sh --runs 5`, medians of 5. T2 = region tier (T1 + compiled hot loops). One
run of the same script gave T1 70 ms / T2 76 ms on this shared host.

| Engine | ms | % native | x qemu |
|---|---:|---:|---:|
| native x86-64 (gcc -O2) | 57 | 100% | 3.25x |
| T1 | 70 | **81.4%** | **2.64x** |
| T2 | 61 | **93.4%** | **3.03x** |
| qemu-aarch64 | 185 | 30.8% | 1.00x |
| T0 | 13,663 | 0.4% | 0.01x |

### Vector groups

`cargo xtask bench --groups advsimd,sve,sme --runs 5` (fixed hot loops, CRC-gated). The SVE and
SME T1 rows are from main v20880 (the NEON agent's SVE/SME round); the SVE fast paths need AVX2.

| Group / benchmark | qemu ms | T0 x qemu | T1 x qemu | T2 x qemu |
|---|---:|---:|---:|---:|
| advsimd / neon-integer | 8.61 | 0.011x | **3.76x** | 1.00x |
| sve / sve-integer | 12.9 | 0.012x | **1.24x-1.49x** | 0.08x |
| sme / sme-outer (SMOPA .D) | 21.3 | 0.040x | **~4.7x** | 0.04x |

A realistic SVE workload, `tools/bench/sve.sh` (`benchmarks/sve/kernels.c`, auto-vectorised SVE
against AVX2 native, checksums equal everywhere):

| VL, rounds | native ms | qemu ms | T1 ms | T1 x qemu | T2 |
|---|---:|---:|---:|---:|---:|
| 256, 5000 | 16 | 1838 | 202 | 9.1x (~8% native) | 15.4 s |
| 128, 2000 | - | 751 | 143 | 5.3x | - |
| 512 | - | 486 | 83 | 5.9x | - |

### System boot

`cargo xtask bench --groups boot --runs 1 --engines t0,t1,qemu`: rox runs exactly 150M guest
instructions of the Alpine arm64 Image + initramfs (T0 = S interpreter, T1 = system JIT);
`qemu-system-aarch64 -M virt,gic-version=3 -cpu max` runs to `pinctrl core: initialized pinctrl
subsystem`, scaled to 150M instructions. Needs `testdata/images/Image` and `initramfs-virt`.
Both rox rows run the cooperative scheduler (`--threads=coop`; the default thread mode is now parallel) quantum of 1024 (a vCPU keeps the machine
for at least 1024 instructions, until its next taken branch or `WFI`/`WFE`; devices are polled at
turn starts). The schedule is deterministic and the JIT ends in exactly the interpreter's state
(`multi_vcpu_jit_matches_interpreter_state_at_boot_budgets`); `ROX_SMP_QUANTUM=1` restores the
per-instruction round-robin, where 2/4 vCPUs measured 9.7/10.3 s (0.084x/0.090x).

| vCPUs | T0 ms | T1 (system JIT) ms | qemu ms to marker (insns) | T0 x qemu | T1 x qemu |
|---:|---:|---:|---:|---:|---:|
| 1 | 9,223 | 649 | 316 (65.0M) | 0.079x | **1.13x** |
| 2 | 8,973 | 781 | 354 (65.9M) | 0.090x | **1.03x** |
| 4 | 8,913 | 814 | 418 (67.5M) | 0.104x | **1.14x** |

(2026-11-25, one run on a shared host; runs of the same build spread 1.05x-1.13x / 1.03x-1.05x /
1.06x-1.23x.)

Re-run on main v21329 (2026-11-25): `cargo xtask bench --groups boot --engines t0,t1,qemu --runs 3`,
medians, on the Alpine 3.20.9 netboot Image and initramfs fetched by `tools/fetch-system-images.sh`.
T2 was not in this run.

| vCPUs | T0 ms | T1 (system JIT) ms | qemu ms to marker (insns) | T0 x qemu | T1 x qemu |
|---:|---:|---:|---:|---:|---:|
| 1 | 9,778 | 735 | 487 (65.0M) | 0.115x | **1.53x** |
| 2 | 9,338 | 821 | 401 (65.9M) | 0.098x | **1.11x** |
| 4 | 9,313 | 891 | 488 (67.5M) | 0.117x | **1.22x** |

### What is still slow

| Area | State | Cause / next step |
|---|---|---|
| recurse (53% native), strings (61%) | call-heavy and byte-loop code | x30/frame traffic through memory homes; per-call shadow-stack bookkeeping |
| lua (52%), interpreter dispatch | `BR`-dispatched handlers | indirect-branch probe and mispredicts; a profile-chosen register map (`ROX_T1_REMAP=1`, opt-in) gains 7% on interp/lz77 but costs 2-4% elsewhere |
| zstd (60%), short programs | start-up | translation ~8 us/block (cold blocks now run in T0 for their first 3 visits); guest loader ~10% of a trivial run |
| multi-vCPU boot | system JIT | at qemu parity at 1/2/4 vCPUs; about half of the 2/4-vCPU time is T1 compilation, and each vCPU compiles its own copy of the kernel blocks it runs |
| T2 region tier | 77.8% suite, 69.5% apps; wins on lz77/matrix/sh/xz, neutral elsewhere | loops with calls/indirect branches gain nothing yet; see docs/T2-BACKEND.md |

Vector/FP gaps, ranked:

1. No SVE Z-register cache: every fast op loads/stores Z through `CpuState` and re-runs the VL
   guard; unpredicated ops also zero the 224-byte tail (7 stores). This caps sve-integer at
   ~1.3-1.5x qemu. Next: a ymm Z cache, a block-level VL guard, zero Z tails on VL decrease.
2. SVE fast paths cover VL <= 512 only; VL 1024-2048 and all SVE2 ops use generic per-element
   loops (~0.1x qemu). Missing fast forms: reductions (SADDV/UADDV/SMAXV), DUP/CPY imm,
   INCW/CNTW, PTEST, BRKA/B, LD1R, gather/scatter, FMAX/FMIN(NM), FP compares, FCVT/SCVTF,
   predicated shifts by register, 64-bit min/max/MUL.
3. SME: only SMOPA/SMOPS .H->.D is fast (and it bails when Zn holds -32768);
   UMOPA/SUMOPA/USMOPA, .B->.S, FMOPA/BFMOPA and the SME2 multi-vector forms are helpers or
   scalar loops.
4. (Fixed) RDVL in streaming mode returned the non-streaming VL; it now reads the current
   (streaming) VL like ADDVL and qemu-aarch64 `-cpu max` (rox-cli `guest_faults` test).
5. T0 SVE decode gaps likely remain (FMOV/MOV aliases, some SVE2, FP16); T2 runs all new SVE ops
   as helpers (~0.1x qemu).
6. matrix's scalar FP chain (see above).
7. (Fixed) T1 direct guest accesses (scalar, pair, vector, exclusive, DC ZVA, native NEON
   structure loads/stores, `sve_fast_memory` SVE fast paths) are recorded fault sites with
   recovery stubs; the host SIGSEGV/SIGBUS hook resumes at the stub and T0 re-executes the
   instruction, so guest handlers see precise PC/registers/si_addr/si_code and can repair and
   resume (tests/guests/pie/segv.c). Blocks replayed from a persistent AOT image carry no fault
   sites yet, so a fault there is still a host crash.
8. FP fast paths are bypassed when FPSR.IXC is clear or FPCR is non-default (FZ/DN/rounding), so
   numerics libraries that set FZ run on slow paths (MXCSR DAZ/FTZ could cover FZ).
9. (Fixed) The rox-t1 `sve_cost` assertion compares dispatcher round trips, not wall time.
10. While a guest timer is armed (`ITIMER_REAL` or a POSIX timer) the T1 dispatcher uses the
   counted (preemptible) translator and T2 one-block regions, so a chained loop still reaches
   a delivery point; they switch back after the timers stay disarmed for 4096 dispatcher
   iterations. Signals from other processes (kill, SIGCHLD) do not switch modes: they are
   delivered at the next syscall or dispatcher return, so a pure chained loop sees them late.

### Harness reference

`cargo xtask bench` runs the user-mode groups (coremark at 20 iterations, sve, sme, advsimd,
fork, io, syscall) under T0, T1, T2 and `qemu-aarch64`, plus the boot group; it prints one table
(median/min, Kunit/s, TSC cycles per unit, speedup over qemu) and fails on a guest checksum
difference. Methodology and group definitions: [`tools/bench/README.md`](../tools/bench/README.md).
The dated subsections below are earlier measurements (WSL2, qemu 8.2.2) kept for their
methodology; the tables above supersede their T1 numbers.

### Retirement rate and the P1 gate (2026-11-24)

`cargo xtask bench --groups coremark --runs 5` also prints CoreMark's measured guest
instruction count divided by each tier's median. The count is architectural: the harness runs the
same binary once under `qemu-aarch64 -cpu max -one-insn-per-tb -d exec,nochain`, where one
instruction per translation block plus disabled chaining makes QEMU emit one `Trace` line per
retired guest instruction. CoreMark is single-threaded, so the rate is already per core, and the
CRC gate proves the tiers executed the same guest program.

| Engine | Median ms | Guest insn/s/core | P1 >=5M |
|---|---:|---:|---|
| T0 | 223.03 | 27,279,853 | - |
| T1 | 6.38 | **953,211,286** | **PASS (190.64x)** |
| T2 | 45.49 | 133,761,251 | - |
| qemu-aarch64 | 6.48 | 938,613,715 | - |

The CoreMark workload is 20 iterations and 6,084,218 executed guest instructions (whole process,
including startup and syscall instructions). **The P1 T1 throughput criterion (>=5M guest
insn/s/core) is met on this host.** T2 is 134M and T0 27.3M. This is a guest-instruction rate, not
the P3 `<=1.30 host uops/guest insn` metric: the latter still needs `perf stat` on bare
metal, so the P3 exit remains open.

### Syscall rate (2026-11-24)

`cargo xtask bench --groups syscall --runs 5` runs three syscall-bound loops whose per-round
call count is fixed by the fixture (fork-exec = clone + execve + child exit_group + wait4; pipe
round = two writes and two reads; file loop = openat + read + close + write). Setup and teardown
are excluded. Values are guest syscall entries per second; the table's Kcall/s column is the same
number in thousands. This is LTP-style supporting evidence, not an LTP run.

| Benchmark | Calls | T0 calls/s | T1 calls/s | T2 calls/s | qemu calls/s | T1/qemu |
|---|---:|---:|---:|---:|---:|---:|
| fork-exec | 800 | 3,747 | **5,509** | 2,141 | 1,553 | **3.55x** |
| pipe-pingpong | 16000 | 328,983 | 149,153 | 136,028 | 161,411 | 0.92x |
| open-read-write | 16000 | 590,507 | 1,258,701 | 1,087,530 | 1,498,424 | 0.84x |

T1 is well ahead on fork+exec through the host-fork bridge, but it is slightly behind qemu on the
pipe (0.92x) and open/read/write (0.84x) loops. The P1 exit condition is "LTP syscalls pass rate
>= qemu-user's". The bounded LTP harness below covers 29 tests, and qemu, T0 and T1 now pass
every runnable one (the lone skip is root-only). The full syscalls suite is still absent, so the
P1 LTP condition stays open.

### LTP syscall subset (2026-11-25)

`./tools/ltp.sh` is the bounded LTP harness. It downloads the pinned release
`ltp-full-20250930.tar.xz` (sha256 `048fa4d6...aef1e4`) into `target/ltp/`, verifies the digest,
extracts it (the tree is gitignored and never committed), cross-builds 29 static aarch64 tests
with `aarch64-linux-gnu-gcc` against LTP's own `libltp.a`, and runs every binary under
`qemu-aarch64`, rox T0 and rox T1. Each run has a 20 s timeout; a warm tree completes in about a
minute, and `--rebuild` restores a clean extracted tree. `ROX_LTP_STRICT=1` makes the script
exit nonzero when a rox tier has FAIL/BROKEN/TIMEOUT/CRASH.

The harness applies two compatibility patches to the downloaded tree, kept in
`tools/ltp/patches/`: `tst_available_mem()` returns 0 when rox's minimal `/proc` has no
`meminfo`, and `tst_tmpdir` tolerates `chown` returning ENOSYS. They only relax harness
setup; no syscall under test is modified. T1 output is captured through a pty because LTP's
stderr is block-buffered to a file and the T1 run exits on `SIGUSR1` before a plain redirect
would flush the TAP lines.

The selection starts from the linux-user syscall surface. The msync/symlinkat/readlinkat commit
added `msync01`-`03`, `symlinkat01` and `readlinkat01`-`02`; the now-green `chdir`/`fchdir`,
`getcwd`, `symlink(3)` and `dup3` cases are included as collateral coverage. Root-only binaries
(`readlink01`, `symlink03`, `readlink03`, `chdir01`, `fchdir03`) are not selected because the
harness runs as uid 1000, and `getcwd01` is excluded because qemu-aarch64 itself fails it on
this host.

| test | qemu-aarch64 | rox T0 | rox T1 |
|---|---|---|---|
| getpid/getpid02 | PASS | PASS | PASS |
| getuid/getuid01 | PASS | PASS | PASS |
| getgid/getgid01 | SKIP | SKIP | SKIP |
| openat/openat01 | PASS | PASS | PASS |
| read/read01 | PASS | PASS | PASS |
| write/write01 | PASS | PASS | PASS |
| chdir/chdir04 | PASS | PASS | PASS |
| fchdir/fchdir01 | PASS | PASS | PASS |
| fchdir/fchdir02 | PASS | PASS | PASS |
| getcwd/getcwd02 | PASS | PASS | PASS |
| getcwd/getcwd03 | PASS | PASS | PASS |
| symlink/symlink02 | PASS | PASS | PASS |
| symlink/symlink04 | PASS | PASS | PASS |
| symlinkat/symlinkat01 | PASS | PASS | PASS |
| readlinkat/readlinkat01 | PASS | PASS | PASS |
| readlinkat/readlinkat02 | PASS | PASS | PASS |
| dup2/dup201 | PASS | PASS | PASS |
| dup3/dup3_01 | PASS | PASS | PASS |
| dup3/dup3_02 | PASS | PASS | PASS |
| pipe/pipe01 | PASS | PASS | PASS |
| mmap/mmap01 | PASS | PASS | PASS |
| msync/msync01 | PASS | PASS | PASS |
| msync/msync02 | PASS | PASS | PASS |
| msync/msync03 | PASS | PASS | PASS |
| clone/clone01 | PASS | PASS | PASS |
| futex/futex_wait01 | PASS | PASS | PASS |
| epoll_wait/epoll_wait03 | PASS | PASS | PASS |
| socketpair/socketpair01 | PASS | PASS | PASS |
| uname/uname01 | PASS | PASS | PASS |

Counts: qemu, T0 and T1 each 28 PASS + 1 SKIP. The only skip is `getgid01`, which needs
root and the harness runs as uid 1000; the host-signal bridge fix (81e3d35) had already stopped
T1 from dying on LTP's `SIGUSR1` heartbeat.

The last two T1 non-passes were the host-fork bridge, not the syscalls under test, and are now
green:

- **`getpid02`** stores the child's pid in a `MAP_ANONYMOUS | MAP_SHARED` page and reads it back
  in the parent. The host fork used to give the child a private host-COW copy, so the parent read
  0. Guest `MAP_SHARED` ranges are now remapped onto a per-process memfd with `MAP_SHARED`
  before the fork (see `HostSpace::share_fork_ranges`), so parent and child alias the page.
- **`mmap01`** printed TPASS and then `TBROK: Test haven't reported results!` because LTP's
  result counters live in a file-backed `MAP_SHARED` page. That range is now shared across the
  fork too, so the child's TPASS reaches the parent's counters.

Only private mappings keep the host kernel's copy-on-write behaviour across the host fork, which
is exactly what a private guest mapping needs; a shared range created after a fork stays
invisible to an already-forked child, as on Linux. `crates/rox-cli/tests/shared_fork.rs` is the
differential guest for this: it runs a `getpid02`-shaped anonymous exchange, `mmap01`-shaped
file-backed counters with an `msync` write-back, a second fork over the shared ranges and a
private control page under T0, T1, T2 and qemu-aarch64, and all four must print the same lines.

T0 is at qemu parity on this subset: all 28 runnable tests pass, including the previously
failing or broken `getpid02`, `openat01`, `read01`, `write01`, `dup201`, `mmap01` and
`epoll_wait03`. The earlier 6 PASS / 3 FAIL / 4 BROKEN table predated the guest-cwd,
RLIMIT-bounded `dup`, shared-`MAP_SHARED` and epoll-errno commits; `msync`, `symlinkat`,
`readlinkat`, `symlink(3)` and `dup3` now execute the real assertions rather than failing in
`tst_tmpdir`.

### LTP syscall rate (2026-11-25)

The same harness builds `tools/ltp/syscall_rate.c` as a static aarch64 guest and times four
syscall loops inside the guest (`clock_gettime(CLOCK_MONOTONIC)` around each loop). Counts are
guest syscall entries, not iterations (pipe/openat/mmap count 2 per iteration). qemu and T0
complete; the T1 run of this fixture times out before its first report, so its cells are TIMEOUT.

| loop | qemu calls/s | T0 calls/s | T0/qemu | T1 calls/s |
|---|---:|---:|---:|---:|
| getpid | 9,033,819 | 1,325,750 | 0.15x | TIMEOUT |
| pipe-pingpong | 4,377,644 | 369,298 | 0.08x | TIMEOUT |
| openat-close | 1,151,676 | 228,074 | 0.20x | TIMEOUT |
| mmap-munmap | 1,051,765 | 178,648 | 0.17x | TIMEOUT |

T0 is 5-12x slower than qemu on these raw syscall loops, and T1's separate syscall-rate fixture
does not complete. This is a narrower and less favourable picture than the older `cargo xtask
bench --groups syscall` numbers above, which use longer guest loops and include the T1 host-fork
bridge; both are reported because they measure different paths.

### OpenSSL speed (2026-11-25)

`./tools/openssl.sh` is the OpenSSL evidence harness. It downloads the pinned
OpenSSL 3.5.9 release (sha256 `603f5602...f1eb859a`), checks the digest, cross-builds
a static aarch64 `openssl` into `target/openssl/install/bin/openssl` (ELF64
AArch64, statically linked, `aarch64-linux-gnu-gcc` 13.3.0, `-O3 -static`), and
then runs `openssl speed -evp aes-128-gcm` and `-evp sha256` with
`-seconds 1 -elapsed` under `qemu-aarch64` 8.2.2 and rox T0/T1/T2. The build
gates the benchmark: the runs start only after the installed binary passes the AArch64, static
and version checks. Method, full table and raw-log layout are in
[tools/openssl/README.md](../tools/openssl/README.md).

Three harness-only patches are applied to the downloaded tree (kept in
`tools/openssl/patches/`): disable two `__builtin_prefetch` calls because T0 does
not decode the register-offset `PRFM` form (it died at startup on
`0xf8b46800`); replace OpenSSL's `times(2)`-based `app_tminterval` with
`clock_gettime` because rox has no `times(2)`; and enforce the one-second
speed window with `CLOCK_MONOTONIC` instead of relying only on `SIGALRM`, which
T2 does not honour. None of them changes AES-GCM or SHA-256; all engines run the same binary.

| algorithm | size B | qemu MB/s | T0 MB/s | T1 MB/s | T2 MB/s | T0/qemu | T1/qemu | T2/qemu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| aes-128-gcm | 16 | 12.47 | 0.08 | 0.23 | 0.23 | 0.007 | 0.018 | 0.019 |
| aes-128-gcm | 1024 | 226.93 | 1.93 | 2.45 | 2.81 | 0.009 | 0.011 | 0.012 |
| aes-128-gcm | 16384 | 306.15 | 2.95 | 2.87 | 3.85 | 0.010 | 0.009 | 0.013 |
| sha256 | 16 | 12.43 | 0.14 | 0.76 | 0.62 | 0.012 | 0.061 | 0.050 |
| sha256 | 1024 | 88.01 | 2.86 | 4.27 | 4.01 | 0.033 | 0.049 | 0.046 |
| sha256 | 16384 | 99.63 | 4.16 | 4.73 | 4.60 | 0.042 | 0.048 | 0.046 |

Across all six sizes T0 is 0.7%-4.2% of qemu, T1 is 0.9%-6.1% and T2 is 1.2%-5.0%; the full 12-row table is in
the harness README. This is the first OpenSSL build and speed run in this checkout. It does not
close the P2 gate: the target is 85% of **aarch64 native**, and this host is x86-64 with no
aarch64 hardware, so the native denominator cannot be measured. The qemu-based ratios are
supporting evidence only; the 85%-of-native condition remains open for a native run.

An earlier run of the harness caught a T1 crash before the T1 fix landed: `openssl version`
died in glibc `__free` at guest `pc=0x7e1780` with `x0=0xffffffff00000000`, and a minimal static
libcrypto `EVP_Digest` program showed the same crash. After the T1 fix, the same command
completes both cases and the table above includes T1 (`./tools/openssl.sh --strict` passes).

The full CI profile has an `openssl` gate that is a skip by default:
`ROX_OPENSSL_CI=1 ./tools/ci.sh openssl` runs it with `--strict`. Missing
cross/qemu tools or an unreachable tarball mirror is a SKIP; a build, version or engine failure
is a real failure.

### arm64 kselftest subset (2026-11-25)

`./tools/kselftest.sh` is the bounded arm64 kselftest harness. It downloads the pinned
`linux-6.18.tar.xz` (sha256 `9106a460...ced4b`) into `target/kselftest/`, installs that tree's
arm64 UAPI headers, cross-builds 35 `arm64/signal` testcases, nine `arm64/fp` binaries and four
`arm64/abi` binaries as static aarch64 with `aarch64-linux-gnu-gcc`, and runs each binary under
`qemu-aarch64 -cpu max`, rox T0 (`--persona=max`) and rox T1
(`ROX_JIT=1 ROX_T2=0 --persona=max`). The build is bounded to 20 minutes overall and each run to
15 seconds; a warm run takes about 8.5 s and a clean build about 35 s, while `--rebuild` restores a
clean extracted tree. Missing
cross tools or an offline fetch are a clean SKIP; a suite that fails to build is dropped and the
others still run. `ROX_KSFT_STRICT=1` makes a rox FAIL/TIMEOUT/CRASH/ERROR exit nonzero.

The selection omits the fp stress loops (`fp-stress`, `fpsimd-test`, `sve-test`, `ssve-test`,
`za-test`, `zt-test`) and the `fp-pidbench`/`vlset` helpers: they run until interrupted, are
benchmarks, or need kernel-only state, so they have no self-reported pass/fail. `zt-test` also
SIGILLs under qemu 8.2.2 (no ZT0). The fp list is `fp-ptrace`, `sve-ptrace`, `sve-probe-vls`,
`za-ptrace`, `zt-ptrace`, `vec-syscfg`, `rdvl-sve`, `rdvl-sme` and `za-fork`; abi is
`hwcap`, `ptrace`, `syscall-abi` and `tpidr2`; signal is every testcase in the 6.18 tree.

| engine | signal (35) | fp (9) | abi (4) | total (48) |
|---|---:|---:|---:|---:|
| qemu-aarch64 8.2.2 | 7 pass / 22 fail / 6 skip / 0 other | 3 / 4 / 2 / 0 | 1 / 2 / 1 / 0 | **11 / 28 / 9 / 0** |
| rox T0 | 5 / 26 / 4 / 0 | 0 / 4 / 2 / 3 | 0 / 2 / 1 / 1 | **5 / 32 / 7 / 4** |
| rox T1 | 5 / 26 / 4 / 0 | 0 / 5 / 2 / 2 | 0 / 3 / 1 / 0 | **5 / 34 / 7 / 2** |

"other" is TIMEOUT, CRASH (a signal with no test result) or ERROR (no kselftest result line). The
full per-binary table is written to `target/kselftest/results.tsv` and the logs stay under
`target/kselftest/logs/`.

qemu is a linux-user reference, not a kernel. It does not implement kernel sigreturn/PSTATE
validation, `PTRACE_TRACEME`, TPIDR2 or ZT0, and its SVE signal frame has a known "Extra DATAP
misaligned" bug. It therefore fails all eight `fake_sigreturn` and all eight `mangle_pstate`
cases, the four SVE/SME register cases, both TPIDR2 cases, and the ptrace tests; it also fails 60
`syscall-abi` assertions. The qemu pass set is the useful reference, not a green gate.

The signal tests where at least one engine passes:

| signal test | qemu | rox T0 | rox T1 |
|---|---|---|---|
| fpmr_siginfo | PASS | FAIL | FAIL |
| poe_siginfo | PASS | PASS | PASS |
| sme_trap_no_sm | PASS | PASS | PASS |
| sme_trap_za | PASS | PASS | PASS |
| sme_vl | PASS | FAIL | FAIL |
| sve_vl | PASS | PASS | PASS |
| za_no_regs | PASS | FAIL | FAIL |
| zt_no_regs | SKIP | PASS | PASS |

Every signal test qemu fails, rox also fails; rox additionally fails `fpmr_siginfo`, `sme_vl`,
`za_no_regs` (all three pass under qemu) and `zt_regs` (qemu skips). Rox passes only five of the 35
signal tests and no fp/abi test that qemu passes. The P2 exit condition "kselftest arm64
signal/fp/abi pass" is therefore **not met**.

The failures cluster into a small number of concrete gaps:

- **`PR_SVE_SET_VL` does not clamp.** Linux and qemu clamp a request above 256 bytes down to 256;
  rox returns EINVAL (`crates/rox-linux-user/src/syscall.rs`). `sve_fill_vls()` starts at
  `SVE_VQ_MAX` (512 bytes), so `sve-probe-vls`, `fp-ptrace`, `signal/sve_regs`,
  `signal/fake_sigreturn_sve_change_vl` and the other `sve_fill_vls()` users abort with
  "PR_SVE_SET_VL failed: Invalid argument (22)".
- **`PR_SME_SET_VL`/`PR_SME_GET_VL` are missing.** `abi/syscall-abi` bails at the first SME VL and
  every SME signal testcase (`sme_vl`, `za_regs`, `za_no_regs`, `ssve_regs`, `ssve_za_regs`,
  `fake_sigreturn_sme_change_vl`) fails "FAILED Testcase initialization" even though the `max`
  persona advertises SME.
- **RDVL/RDSVL are not decoded.** `0x04bf5020` (`RDVL`, `rdvl-sve`) and `0x04bf5820` (`RDSVL`,
  `rdvl-sme`) die as undefined instructions; `vec-syscfg` reaches the same RDVL after one missing
  `/proc/sys/abi` file.
- **FPMR is advertised but not in the signal frame.** `fpmr_siginfo` reports "FPMR sigframe absent
  on system with FPMR" (qemu passes).
- **`hwcap` crashes.** Both tiers fault in the `LSFE` SIGILL probe after `cpuinfo_match_LSFE` with
  a bad stack address (`0xfffdffffdb20`; T0 `...dac0`), and T1 additionally reports the LSE128
  encoding as an undefined instruction instead of delivering SIGILL to the guest; qemu passes 107
  assertions with 118 skips.
- **`zt_regs` frame ordering.** With SME2 advertised, the ZT record is not contiguous ("Extra DATAP
  misplaced"); `zt_no_regs` passes.
- **`tpidr2_restore`/`tpidr2_siginfo`.** rox SIGILLs on the TPIDR2 instruction before the frame is
  checked; qemu gets further but does not restore TPIDR2.
- **ptrace tests are not comparable under qemu.** qemu returns ENOSYS for `PTRACE_TRACEME`; rox
  bails with "Child died unexpectedly" in `abi/ptrace`, `sve-ptrace` and `za-ptrace`. This is a
  rox ptrace gap, but qemu cannot provide the reference.

One T1 run of `poe_siginfo` failed at load with `guest memory MapConflict at 0x7ffeff800000`;
20/20 isolated reruns passed and the table records a passing run. This is a rare loader/ASLR
collision, not a kselftest assertion.

### System boot against qemu-system (2026-11-24)

Superseded by the [system boot table](#system-boot) above (the system JIT now reaches qemu
parity at 1 vCPU); kept for the method.

`cargo xtask bench --groups boot --runs 1` on the same host (dev profile, which is how the
bench runs) executes exactly 150M retired guest instructions and runs
`qemu-system-aarch64 -M virt,gic-version=3 -cpu max` for 1/2/4 vCPUs until
`pinctrl core: initialized pinctrl subsystem` (QEMU is stopped under a 120 s bound via QMP;
`-icount` makes the retired-instruction count exact). qemu's marker run is scaled by 150M / its
instruction count to give the normalized ratio; values above 1 would mean rox is faster than
QEMU-TCG.

| vCPUs | rox S 150M (ms) | qemu to marker (ms) | qemu insns to marker | 150M-normalized rox/qemu | P5 target |
|---:|---:|---:|---:|---:|---|
| 1 | 25931.00 | 373.63 | ~64.9M | **0.033x** | ≤0.5x (not met) |
| 2 | 17887.00 | 387.17 | ~65.8M | **0.049x** | ≤0.5x (not met) |
| 4 | 14415.00 | 439.63 | ~67.3M | **0.068x** | ≤0.5x (not met) |

The interpreter is the default bench series. The opt-in system JIT (`ROX_SYSTEM_JIT=1` through
`smp_bench`) measures 5.43 s for the same 150M-instruction 1-vCPU boot, 11.46 s at 2 vCPUs and
12.08 s at 4 vCPUs, i.e. about 0.16x at 1 vCPU and 0.08x at 2/4 vCPUs after the same
normalization. P5 exit therefore remains open: the S executor is within an order of magnitude of
QEMU-TCG but not yet at the ≤0.5x target.

### CI profiles

| Profile | Command | Gates | Measured wall time |
|---|---|---|---|
| fast | `./tools/ci-fast.sh` | fmt, targeted tests (xtask/rox-a64/rox-asm/rox-softfloat), guests, e2e 54/54, busybox 10/10 | **8.7 s** warm build cache (fmt 1.3 s, fast tests 0.7 s, guests 3.4 s, e2e 1.6 s, busybox 1.4 s); 11.1 s on a busier run |
| full | `./tools/ci.sh` | fmt, clippy, workspace tests, guests, e2e, busybox, openssl (opt-in, SKIP by default), coremark, difftest, system boot, rustdoc, docs | **3 m 38 s** on the same host (the harness-owned gates passed; workspace-wide crate gates can be red while crate work is in flight) |

The fast profile is the iteration gate; the full profile is what CI runs. `./tools/ci-fast.sh
--full` delegates to the full profile. Logs are written to `target/ci/<gate>.log`. The fast
profile's wall time is measured with a warm Cargo cache; a cold build adds the usual compile time
but is still well inside "a few minutes".

## What works

| Area | State |
|------|-------|
| linux-user processes | fork/vfork/clone-without-VM with page-level COW, execve/execveat and #!, wait4/waitid/SIGCHLD, orphan reparenting, process groups/sessions, SIGPIPE on EPIPE; shell pipelines (2-4 stages, exec through sysroot) match qemu. Job control and a controlling terminal (TIOCSCTTY, /dev/tty, foreground pgrp, SIGTTIN/SIGTTOU, TOSTOP) are in |
| linux-user threads | clone/clone3 thread groups sharing an address space, per-thread CPU/TLS/tid/mask/altstack, round-robin scheduler (`--threads=coop`) and, by default under T1/T2, one host thread per guest thread (parallel runtime, PARALLEL-THREADS.md §22), futex WAIT/WAKE/WAIT_BITSET/REQUEUE/CMP_REQUEUE/WAKE_OP with timeout/EINTR, PI futexes and robust-list handover, per-thread signal targeting; pthread mutex/condvar/join/TLS guests match qemu. eventfd/epoll (exact ET/ONESHOT)/timerfd/signalfd/inotify/pidfd/memfd, guest sleeps and POSIX timers, an emulated /proc with maps/stat/status/fd/fdinfo. Job control (SIGSTOP/TSTP/TTIN/TTOU, SIGCONT, WUNTRACED/WCONTINUED, group stops) is in; T1/T2 dispatchers schedule guest threads cooperatively with `--threads=coop` (the default is parallel) (clone/futex/signals/TLS) and support fork/vfork/execve/wait4 plus shell pipelines through a host-fork bridge with per-process JIT contexts, and park blocking read/write/accept on host descriptor readiness (T1 1.5x faster than T0 on pipe ping-pong); controlling-terminal job control remains T0-only. rseq, membarrier, process_vm_readv/writev, kcmp, the full 52-field /proc/self/stat, ptrace (TRACEME/ATTACH/CONT/STEP/GETREGS/PEEK/POKE/SYSCALL, SETOPTIONS/events/siginfo/signal injection, hardware breakpoints/watchpoints), ELF core dumps (per-thread PRSTATUS/PRFPREG, SVE/ZA/ZT notes, AUXV/FILE, PT_LOAD, core_pattern, RLIMIT_CORE), /proc/<pid> process views and task directories, seccomp strict/BPF filtering, mountinfo/mounts, statfs and a /sys CPU/device-class tree, io_uring sockets/timers/cancellation/fixed buffers, futex_waitv/mseal/process_madvise/mempolicy/pkey, legacy POSIX AIO (io_setup/submit/getevents/cancel with eventfd), an emulated /sys CPU tree and /proc/cpuinfo, splice/sendfile/tee/vmsplice/fallocate/fadvise/readahead/linkat/pread/pwrite and a working io_uring (rings, SQ/CQ, fixed files, NOP/READ/WRITE/FSYNC/POLL) are in. Robust-list handover and PI futexes are missing |
| linux-user signals | rt_sigaction/procmask/sigreturn/sigaltstack/kill/tkill/tgkill/setitimer/getitimer, arm64 rt_sigframe with full GPR/SP/PC/PSTATE/FPSIMD context, fault-to-signal and alternate stacks, plus sve_context (Z/P/FFR/VL, with SVE_SIG_FLAG_SM and the SVL when streaming) and the SME za_context/zt_context records in frames and rt_sigreturn; wired into T0 and the T1/T2 CLI dispatchers. 185 linux-user tests, qemu-differential signal guests, and stop/continue + controlling-terminal semantics |
| T0 user mode | static ET_EXEC/static-PIE/dynamic glibc (including BSS-only RW segments), broad syscall set (statx, utimensat, getrandom, affinity); CoreMark CRCs exact; busybox shell + applets. An aarch64 Node 20.18 V8 JIT runs a 1M-iteration loop and recursive fib(24) under T0/T1/T2 with identical output (tools/node-e2e.sh); this required decoding DC CIVAC/CVAC/CVAU and implementing FIONBIO. Fixed FCMP/FCMPE #0.0 (musl awk comparisons/division) and the 32x32-to-64 multiply-add decode (busybox date/time_t); the full mandatory AdvSIMD surface executes in T0 (integer three-same/two-register/three-different/shift/across-lanes/by-element, the FP families, LD1R replicate loads and MOV-from-lane) plus FEAT_FCMA (including binary16), FEAT_FRINTTS, FEAT_BF16 (conversions, BFDOT and BFMMLA), FEAT_RDM (SQRDMLAH/SQRDMLSH), FMLAL/FMLSL and FEAT_I8MM, covered by a 1112-encoding audit test and 1785 qemu differential cases (706 FP + 1079 integer/optional); 303 interp tests. HWCAP_ASIMD is advertised for every persona; HWCAP2_I8MM and HWCAP_ASIMDRDM follow their persona flags, and HWCAP2_BF16 follows the bf16 persona flag (baseline off, MAX on). No optional AdvSIMD gap remains; see [ADVSIMD.md](ADVSIMD.md). busybox fractional sleep works |
| T1 | block-chained template JIT with flag liveness, BL/RET pairing, shadow-map dispatch, static homes, decode cache, direct conditional exits; CLI 1.45x/1.42x/1.42x faster than qemu at 20/100/400 iterations (flag-save coalescing, lahf/sahf, unsupported-block splitting, x19/x20 homes, shared out-of-line prologue/epilogue and shared cold exit stubs; code 99.5 kB -> 39.5 kB; native T1 SVE templates (PTRUE, predicated integer ops, LD1/ST1) run an SVE loop 8.9x faster than T0, native SVE/SME templates (unpredicated ADD/SUB and logical group, immediates, SEL, DUP, compares with NZCV, predicated FP, SME ZERO/MOVA, probing/ sign-extending/ LD1R loads) halved the SVE benchmark (392->194 ms) with fault recovery; native NEON templates now run the AdvSIMD benchmark 1.50x faster than qemu (4.29 ms vs 6.42 ms; 21x over the prior T1, 294x T0 on a pure kernel), with helper calls as fallback (1.27x T0) and SME at parity but 1.4x over whole-block fallback); 180+ tests; NZCV is kept in a 3-instruction host (`lahf`/`seto`) form inside translated code, so flag packs are unconditional and the former per-call-site/caller-liveness pack gating was removed. Persistent AOT cache v2 (`rox aot`, `ROX_AOT_CACHE`) reuses translated blocks for ET_EXEC and static PIE with per-block guest-word validation and SMC invalidation: CoreMark 1.43x, static-PIE 2.36-2.44x, dynamic glibc 2.69-2.75x (per-image cache v3), zero warm translations |
| T2 | SSA IR with integer, 128-bit V and scalar FP types; region lifter, linear-scan allocator, region-ABI pruning, stack-slot backend; SIMD loads/stores, integer/SIMD arithmetic, pairwise/permute/shift/TBL, exclusives/atomics, scalar and packed AdvSIMD FP, IEEE binary16 and bfloat16 (BFCVT/BFDOT/BFMMLA) with an FPCR guard; fixed-point VCVT and the remaining scalar FP forms; dynamic-hello/work, static PIE and the fp fixture run with **zero T2 T0 steps**; region chaining and indirect exits; guarded probes recover unmapped guest pages as architectural data aborts (CLI wired); V and Z are alias-consistent in T0/T1/T2 (AdvSIMD writes zero upper Z, SVE writes refresh V, sigreturn syncs); SVE and SME instructions lift as helper calls, with a native SVE step (multiply, MLA/MLS, indexed, min/max, compares, shifts and predicated FP) that made the SVE bench 2.4x faster than before (100 ms vs 242 ms) for ADD/SUB/AND/ORR/EOR including the unpredicated logical group and immediates, FP arithmetic, SEL/DUP (3.91x T0 on the SVE bench, 16.5x on a native-only loop); packed vector MUL/CMTST closed the AdvSIMD refusal hole and made the benchmark 61x faster (0.61x qemu, zero T0 steps); min/max, ABD/ABA, saturating/halving/by-element and reduction families were added too (32x on their own mix, zero T0 steps), and fork/exec plus blocking I/O work under the dispatcher; e2e 54/54 |
| e2e | 54/54: static/PIE/dynamic/crypto/SIMD-FP/SIMD-integer/pipeline/SMC fixtures through T0, T1 and T2 (including glibc NEON IFUNC kernels now that HWCAP_ASIMD is on); busybox 10/10 (including fractional sleep) |
| CPU persona | `--persona=<baseline\|sve\|sve2\|sme\|sme2\|max>` (alias `--cpu`) selects the decoder/loader persona for `run` (T0, T1 and T2) and `rox aot`; `ROX_PERSONA` (legacy `ROX_CPU`) is the environment equivalent and an explicit flag wins. Baseline remains the default. `sve` advertises HWCAP_SVE with HWCAP2_SVE2 clear and, because the SVE1 crypto group executes, HWCAP2_SVEAES/HWCAP2_SVEPMULL; `sve2` adds HWCAP2_SVE2, HWCAP2_SVE2P1, HWCAP_SVE_AES2 (AT_HWCAP bit 39) and the complete FEAT_FP8/FPMR group (HWCAP2_FPMR plus F8CVT/F8FMA/F8DP4/F8DP2/F8E4M3/F8E5M2), and HWCAP_SVE2P2 (AT_HWCAP bit 41) and HWCAP2_SVE_B16B16 (bit 45) because their /Z and non-widening BF16 groups now execute; `sme`/`sme2` add the complete FEAT_SME2 group (HWCAP2_SME2 and the optional SME2 feature bits) plus the SME2 ID_AA64SMFR0/PFR1 images and the EZT0-enabled SMCR reset, and `max` also sets HWCAP2_BF16 and HWCAP2_SVEBF16 and the remaining decoder features; ASIMD and I8MM stay on for every persona. The choice is threaded through execve reloads and the T1/T2 lifters, so all tiers observe the same auxv, ID registers and /proc/cpuinfo Features. Tests: CLI parsing/aliases/rejection, a getauxval/MRS/procfs guest under T0/T1/T2 for every persona (HWCAP2_SME2, PFR1.SME, SMFR0.SMEver, SMCR_EL1.EZT0 and the `sme2` feature token), and loader auxv/ID projection per persona. `sme2` is an explicit alias for `sme`; both advertise the complete base FEAT_SME2 set, while HWCAP2_SME2P1 stays clear because only a subset of SME2.1 is implemented (docs/SME.md section 4) |
| system mode | **`rox system`** boots Linux qemu-system style (`--kernel/--initrd/--disk/--append/--smp/--mem/--net user,hostfwd/--share/--timeout/--dtb-out`; Image, Image.gz and EFI zboot kernels; `--alpine` fetches the pinned Alpine kernel+initramfs once): tty console in raw mode with Ctrl-A x/h, pipes for scripts, poweroff/reboot exit 0, panic exits 1, idle guests sleep (0.1 s CPU per idle 5 s) and boot with idle time skipped. Alpine initramfs to its shell: 15 s wall / 15 s CPU on a quiet host, 20 s CPU under load, vs qemu-system (TCG) 7.4-11 s wall / 3.4 s CPU; 4 vCPUs 55 s CPU vs qemu 13 s. Disk (squashfs from virtio-blk), virtio-9p read/write and user-mode net (`wget` from a host server) verified through the CLI. System-JIT fixes behind it: full code cache rewound in place (it used to leak fallback slots and fall back to the interpreter), TTBR ASIDs ignored for block validity (every context switch dropped the kernel half), user blocks re-walked by physical page on a process switch instead of dropped, and the EL0-fault watchdog no longer interprets every page-fault handler. arm64 PE Image, stage-1 MMU, GICv3, arch_timer, PSCI with 4 vCPUs, EL0/ERET, lower-EL SVC/IRQ; interactive PL011 + virtio-mmio/blk + virtio-net with a user-mode UDP/TCP backend (198k pps loopback, +0.37% boot) virtio-9p with a host-directory share (Linux mount/write PASS), virtio-console multiport (Linux hvc0 PASS), virtio-rng (Linux /dev/hwrng PASS), virtio-input keyboard/tablet (Linux evdev PASS), virtio-balloon (106 pages inflated, stats queue PASS) a PCIe ECAM/virtio-pci transport (Linux /dev/vda PASS, FDT+ACPI MCFG), GICv3 ITS + MSI-X (Linux MSI-X gate PASS, INTx fallback PASS, ~508 ns LPI), and opt-in ACPI MADT/IORT/MCFG tables (parser and QEMU-diff tested; ACPI boot is blocked without EFI firmware, proven and documented in tests/system/ACPI-BOOT.md); full Alpine initramfs emergency shell, stock Alpine ISO init mounting an ext4 rootfs, and a custom-init rw rootfs. Host-thread parallel vCPUs (opt-in) run with per-vCPU stage-1 state, precise VA/ASID-scoped TLBI and a 2-way 256-entry TLB, shared RAM, a global exclusive monitor, a dedicated device thread and a lock-free executor: 2.10x/3.61x on pure ALU, 2.11x/2.53x on MMU-on compute, and 1.54x/2.11x on LL/SC counters at 2/4 vCPUs; Linux 150M boot 7.96 s cooperative and 4.70 s threaded, TLB walks down 82.9%; the opt-in system JIT runs 1/2/4 cooperative vCPUs and host threads with native MMU memory templates: 1-vCPU 150M Alpine boot 11.65s -> 1.80s (6.5x); 2/4-vCPU deterministic mode is console-identical and now faster than the interpreter (8.79s -> 6.39s, 1.38x, and 7.57s -> 6.67s), while the chained kill switch gives 1.79s/2.02s with ordering divergence; host-thread JIT uses per-vCPU sharded caches and generation-based invalidation: 4.69s -> 3.65s (2 vCPU, 1.28x) and 4.67s -> 3.77s (4 vCPU, 1.24x); 191 system + 39 device tests |
| system devices for Windows on Arm | `rox system --nvme FILE[,ro]` (NVMe 1.4 on PCIe: admin + 16 I/O queue pairs, PRP lists, MSI-X/INTx; Linux nvme mounts a squashfs, 1 MiB write read back, 4 vCPUs PASS; EDK2 NvmExpressDxe enumerates FS0 and offers a Boot#### entry), `--usb[=FILE[,ro]]` (xHCI 1.0, 4 USB2 + 4 USB3 ports, HID boot keyboard, HID absolute tablet, BOT mass storage; Linux xhci_hcd/usbhid/usb-storage PASS, EDK2 XhciDxe/UsbMassStorageDxe enumerate the disk, VNC key/pointer input routed to the USB HID devices), `--tpm[=SOCKET]` (TPM 2.0 over TIS MMIO at 0x0c100000, DT `tcg,tpm-tis-mmio` + ACPI TPM2/MSFT0101; built-in minimal TPM or a swtpm data socket; Linux tpm_tis: TPM 2.0, PCR read, tpm-rng PASS). Gate: tests/system/windev-guest.sh; checklist of what a Windows 11 boot still needs in tests/system/WINDOWS.md |
| difftest | RISU-lite 200/200, qemu per-instruction trace tools, a seeded A64/AdvSIMD/SVE differential fuzzer with a shrinker, and the Berkeley TestFloat soft-float replay (111 files, 5,550,000 cases); a 4000-case extended campaign found 13 real bugs (all fixed and promoted to a 20-case regression corpus) plus 2 documented qemu FZ16 gaps, and the TestFloat replay passes after the FMA exact-zero-sign fix (see the softfloat row) |
| softfloat | binary32/64 IEEE core, integrated into T0. The Berkeley TestFloat 3e replay (111 vector files, 5,550,000 cases, four FPCR rounding modes) passed 5,549,747 before the fix; all 253 failures were one rox-softfloat root: FMA exact-zero sign under round-toward-negative (128 F32 + 125 F64; `+0*5+(-0)` returned `+0` instead of `-0`). The fix makes the quick 909,312-case replay pass 909,312/909,312, and the probes are now un-ignored regressions. The harness accepts only the architectural value for SoftFloat-vs-AArch64 reference differences (NaN selection/default-NaN sign and invalid float-to-integer saturation) and records flags/input coverage; method and tables are in [docs/FUZZ.md](FUZZ.md). Ignored probes: `crates/rox-softfloat/tests/testfloat_findings.rs` |
| crypto | AES/AESMC/AESIMC, SHA-1 and SHA-256 decode+execute with FIPS/KAT vectors and a qemu differential guest; PMULL/PMULL2 decode+execute with GHASH vectors; SHA-512/SHA-3/SM3/SM4 trap |
| AdvSIMD | the complete mandatory surface for both vector and scalar forms: integer three-same (saturating/halving/absolute-difference/min-max/shift-by-register), two-register miscellaneous (REV/RBIT/CLZ/CLS/MVN/narrow/pairwise-long), three different, three same extra (SQRDMLAH/SQRDMLSH), shifts by immediate, across lanes, by element, copy, LD1R-LD4R and the FP families; optional FEAT_FCMA (16/32/64-bit), FEAT_FRINTTS, FEAT_BF16 (BFCVT/BFCVTN/BFDOT vector+by element/BFMMLA), FEAT_RDM, FMLAL/FMLSL, FEAT_I8MM and the crypto group. BFDOT/BFMMLA use the fixed EBF=0 environment (round-to-odd, overflow to infinity, flush-to-zero, default NaN) and BFMMLA is the column-major 2x4 by 4x2 product. Verified by a 1112-encoding audit test and 1785 qemu differential cases. HWCAP_ASIMD is advertised for every persona, HWCAP2_I8MM and HWCAP_ASIMDRDM follow their persona flags, and HWCAP2_BF16 follows the bf16 flag (baseline off, MAX on). There is no A64 FMMLA encoding (docs/ADVSIMD.md) |
| SME | complete SME1 instruction surface with a programmable SVL (128/256/512 bits via SMCR_EL1/SMCR_EL3.LEN, 512 maximum; 384 rounds to 256), ZA, SVCR streaming mode, SMSTART/SMSTOP and SVCR MRS/MSR, FA64 with the streaming-mode AdvSIMD trap allow-list, SMCR/ID_AA64SMFR0/PFR1 MRS/MSR, and ZA/ZT0 plus the streaming SVE context in the arm64 rt_sigframe. ZERO, MOVA B/H/S/D and .Q, LD1/ST1 ZA, LDR/STR ZA, ADDHA/ADDVA, integer SMOPA/UMOPA/SMOPS/UMOPS, FP32/FP64 FMOPA/FMOPS and BFMOPA/BFMOPS; 33 KB qemu differential; 2847 assembled forms decode. `sme_persona()` now advertises the complete FEAT_SME2 base set: HWCAP2_SME, the SME_I16I64/F64F64/I8I32/F16F32/B16F32/F32F32 optional groups, HWCAP2_SME2 with SME_I16I32/BI32I32/B16B16/F16F16, ID_AA64PFR1.SME = 2, the full ID_AA64SMFR0 SME2 image (SMEver 1, LUTv2 and every implemented optional field) and an EZT0-enabled SMCR reset. The spec-pinned SME2/SME2p1/SME2p3 slice (multi-vector MOVA/MOVAZ, strided predicate-as-counter loads/stores, LUTI6, FP/BF/FP8 outer products, 2/4-way MOP4, multi-vector ADD/SUB, min/max, shifts, SQDMULH, integer/FP clamp, conversions, ZA FMLA/FMLS/BFMLA/BFMLS, integer/FP/BF16/FP8 dot products and their by-element forms, widening SMLAL/SMLALL/UMLAL/FMLAL/BFMLAL classes and indexed variants, indexed non-widening FMLA/FMLS, FEAT_SME_F8F16 FP8 FMLAL, by-element FP/BF16/FP8 dot products, LDR/STR ZT0, ZERO ZT0, MOVT/LUTI2/LUTI4 and 2-way .S outer products) and all 17 FEAT_SME2 base families are decoded; the positive audit is pinned by `sme2_base_instruction_families_all_decode`. HWCAP2_SME2P1 stays clear; T1/T2 lower SME2 SEL/ZIP/UZP, rounding shifts, multi-vector MOVA/MOVAZ, integer dots (incl. indexed/vertical) and integer widening MACs natively; T1 also lowers multi-vector predicate-as-counter LD1/ST1. FP16/BF16/FP8 FDOT and FP widening MACs, plus T2's LD1/ST1, still use the T0 helper |
| SVE | every architectural VL (128..2048 in 128 steps), Z/P/FFR + ZCR_EL1, HWCAP_SVE/prctl and sve_context signal frames; broad integer/SVE2 coverage including dots, MATCH/NMATCH/HISTCNT/HISTSEG, COMPACT, permutes, structure/gather/scatter/first-fault loads and the predicate surface; full FP32/FP64 and IEEE FP16 (FZ16/FZ16) with FADDA/FTMAD/FEXPA/FTSSEL/FLOGB/FCMLA-by-element/SQRDML/ADCLB; qemu-differential at all VLs. FMLAL/FMLSL, FDOT, BFDOT/BFMMLA/FMMLA, BRKPA/B/BRKN/BRKNS, reductions, SADALP and LDNT1/STNT1/PRF are now covered too; A fresh 277-class FEAT_SVE2 audit decodes 277/277 (indexed MUL/MLA/MLS/SQDMULH/SQRDMLAH, SQRDCMLAH, SMMLA/UMMLA/USMMLA and the rest are in), so **HWCAP2_SVE2 is advertised for the sve2 persona**; a glibc SVE2 IFUNC selects its SRSHR kernel under both rox and qemu. Both the SVE and the Advanced SIMD I8MM matrix families execute, so HWCAP2_I8MM is consistent for every persona now that the baseline advertises HWCAP_ASIMD ([ADVSIMD.md](ADVSIMD.md)). FAMINMAX (`FAMAX/FAMIN` .H/.S/.D) and the complete FEAT_SVE2p1 surface are in: the quadword permutes and reductions, `PMOV`/`PEXT`/`PSEL`, `REVD`, `SCLAMP/UCLAMP/FCLAMP`, `SQCVTN/UQCVTN/SQCVTUN`, `SQRSHRN/UQRSHRN/SQRSHRUN`, `TBLQ/TBXQ`, the two-way `SDOT/UDOT`, `BFMLSLB/T`, `LD2Q-LD4Q`/`ST2Q-ST4Q`, the 128-bit-element `LD1W/LD1D/ST1W/ST1D`, `LD1Q/ST1Q`, the two- and four-register `LD1/ST1` forms and the predicate-as-counter `PTRUE/CNTP/WHILE` forms, all pinned from the Arm ARM 2025-12 pseudocode with LLVM-18 encodings because binutils 2.42 cannot assemble any SVE2.1/FAMINMAX form and qemu 8.2.2 SIGILLs on them. A 99-word `sve2p1_full_surface_encoding_audit` gates the surface, so **HWCAP2_SVE2P1 (bit 36) is advertised for the sve2 persona**. The SVE2.2 surface is complete: `FRINT32Z/FRINT32X/FRINT64Z/FRINT64X`, `COMPACT .B/.H`, `FIRSTP/LASTP`, `EXPAND`, the zeroing `REVD .Q`, the six `SXTB/UXTB/SXTH/UXTH/SXTW/UXTW /Z` extends, `FSQRT /Z`, `BFCVT /Z`, all `FCVTZS/FCVTZU /Z` width pairs and `FCVTNT/FCVTLT/BFCVTNT /Z` all execute, and the non-widening `BFADD/BFSUB/BFMUL/BFMAX/BFMIN/BFMAXNM/BFMINNM/BFMLA/BFMLS` group is in; so are the complete FEAT_SVE_AES2 group (vector `AESE/AESD`, indexed two/four-register `AESE/AESD/AESEMC/AESDIMC`, `PMULL/PMLAL`) and the last SVE FEAT_BF16 form (`BFMLALB/T`). FEAT_FP8 executes with a writable FPMR, so E5M2 and E4M3, LSCALE/LSCALE2/NSCALE and OSC/OSM are live: `F1CVT/F2CVT/BF1CVT/BF2CVT`, `FCVTN/FCVTNB/FCVTNT/BFCVTN`, the 2-way binary16 and 4-way binary32 `FDOT`, and the `FMLALB/FMLALT`/`FMLALLBB/BT/TB/TT` group (vector and indexed; the indexed forms take the first-source container byte from the encoding and the second-source byte from the 128-bit segment index, so the two bytes are independent). `FSCALE` covers H/S/D with one rounding. A 108-word `sve2p2_fp8_aes2_bf16_full_surface_encoding_audit` gates every encoding and the multi-VL tests sweep all five lengths, including E4M3 through FPMR and all four indexed `FMLALL` variants. The loader advertises HWCAP_SVE_AES2 (AT_HWCAP bit 39) plus HWCAP2_SVEAES/SVEPMULL for the SVE crypto personas, HWCAP2_BF16/HWCAP2_SVEBF16 for `max`, and HWCAP2_FPMR/F8CVT/F8FMA/F8DP4/F8DP2/F8E4M3/F8E5M2 for every SVE2 persona. HWCAP_SVE2P2 (AT_HWCAP bit 41) and HWCAP2_SVE_B16B16 (45) are advertised for the same personas: every /Z form above and the non-widening SVE BF16 group execute and are pinned by the execution and negative audits. A loader decode audit and the linux-user `sve_fp8_hwcap` execution test pin every advertised FP8 bit, a negative audit pins the clear ones, and `crates/rox-cli/tests/sve2p2_fp8.rs` reads the exact bits through getauxval and `/proc/cpuinfo` under T0/T1/T2. The baseline keeps every SVE-only bit clear. The SME1 surface (including a programmable SVL, FA64 traps, signal frames and HWCAP2_SME for `sme_persona()`) is complete, and the complete FEAT_SME2 base set is advertised by `sme`/`sme2`/`max`; T1/T2 SME translation remains (`docs/SME.md`) |

## Known blockers

- System mode boots Linux and **runs a shell**: with a minimal initramfs whose `/init` is a script, Linux executes dynamic musl busybox, prints `SYSTEM_SHELL_OK` and reaches the interactive `~ #` prompt (job control warns about no tty). The full Alpine initramfs boots all the way through `Alpine Init 3.10.1-r0`, `Mounting boot media... failed.` and the `initramfs emergency recovery shell launched` `~ #` prompt (3B instructions, 208 console lines), matching QEMU. A static hello `/init` also prints `hello` and exits 0. Getting there required lower-EL abort EC 0x20/0x24, SVC ELR=pc+4, an initramfs `/dev/console`, EL1 publish before IRQ vector fetch and INS (element). The console is now interactive (PL011 RX + GIC SPI 33): the emergency shell accepts typed commands and can power off via PSCI; 32 modern virtio-mmio transports with a virtio-blk slot and split-queue executor serve an optional host disk. Linux boots with **four vCPUs** (PSCI CPU_ON, per-CPU GICv3 redistributors, SGI/IPI routing, per-vCPU stage-1 MMU and timer; CPU1/2/3 Booted secondary processor / 4 CPUs). The **stock Alpine ISO initramfs** also mounts the ext4 disk and reaches its shell (`Mounting root: ok.`, `/dev/vda / ext4 ro`, Alpine 3.20.9, poweroff) after nlplug's serialized mdev coldplug; the custom-init path covers the read-write mount. 78 system + 23 device tests.
- T2 is correct (e2e 54/54) but slower than T1: 27% of native on the suite and 10% on the apps (new SVE ops run as helpers). Its development is paused; T1 is the default fast tier.
- T1 call/return pairing, the static register map and shadow-map indirect dispatch are in; the remaining T1 costs are listed under [What is still slow](#what-is-still-slow).
- SME2: all 17 previously missing FEAT_SME2 base families are decoded and executed (SEL/ZIP/UZP, SUNPK/UUNPK, the saturating rounding-shift family, SUMLALL/USMLALL, FVDOT/BFVDOT, BMOPA/BMOPS), with a positive completeness audit; the loader now advertises HWCAP2_SME2 plus the SME2 optional HWCAP2 bits, projects PFR1.SME = 2/SMFR0 SMEver = 1 and installs an EZT0-enabled SMCR reset for the `sme`/`sme2`/`max` personas, and `/proc/cpuinfo` reports the upper HWCAP2 names. HWCAP2_SME2P1 stays clear (partial SME2.1), and the optional FP8 vertical dot products (`FVDOT ZA.H`, `FVDOTB`/`FVDOTT ZA.S`) are implemented and pinned; T1/T2 execute SME1 and SVE through helper calls, fall back to T0 for SME2, and native recovery maps are still missing.
