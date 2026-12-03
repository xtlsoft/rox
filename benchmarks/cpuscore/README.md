# cpuscore: a freestanding cross-ISA CPU benchmark

`cpuscore` is a small, single-threaded CPU benchmark built from one C source for x86-64 and
AArch64. The binary is fully static and freestanding: no libc, no libgcc runtime, no dynamic
section and no vDSO. It makes only four raw syscalls: `write`, `uname`,
`clock_gettime(CLOCK_MONOTONIC)` and `exit_group`. The same file therefore runs natively, under
qemu-user, under every rox engine and persona, and inside a guest kernel booted by `rox system`
or `qemu-system-aarch64`.

```
$ cpuscore --quick
category  kernel       reps   time ms      us/rep    score  check
logic     bitops         86      19.0       221.0      982  PASS
...
FINAL SCORE: 1004
CPUSCORE v1 arch=x86_64 mode=quick final=1004 logic=990 int=1002 fp=1003 vector=1012 matrix=1015 memory=1002 valid=1
```

## Categories and kernels

| category | weight | kernels |
|---|---|---|
| **logic** | 15% | `bitops` (SWAR popcount, branchy clz/ctz, bit reverse, parity), `lexer` (branchy tokenizer state machine), `nqueens` (recursive bitboard N-queens 6..10), `life` (Conway's life on a 64x64 bitboard with bit-parallel adders) |
| **int** | 25% | `hash` (FNV-1a and xxh64-style 4-lane mixing), `crc32` (table-driven), `muldiv` (64- and 32-bit unsigned and signed division and modulo, Euclid steps), `sort` (quicksort of 16K u32 keys) |
| **fp** | 20% | `poly` (Horner Taylor series and a rational form, double), `nbody` (5-body simulation with sqrt and divide), `mandel` (160x120 Mandelbrot, 200 iterations), `sqrtdiv` (single precision sqrt/div/Newton loops) |
| **vector** | 15% | GCC vector extensions, 128-bit (SSE2 or NEON): `bytes` (u8x16 saturating add/sub, average, min/max via masks), `dot16` (i16x8 multiply-accumulate and widening to i32x4), `saxpy` (f32x4 SAXPY and dot product), `shuffle` (4x4 transposes, word and byte permutes, u32x4 multiply hashing) |
| **matrix** | 15% | blocked 128x128 `sgemm` (float), `dgemm` (double) and `igemm` (int32) |
| **memory** | 10% | `copy` (8 MiB 16-byte copy, bandwidth), `chase16k`, `chase256k` and `chase32m` (dependent random pointer chase in L1-, L2- and RAM-sized working sets, latency) |

Only the baseline ISA is used: x86-64 v1 with SSE2, and armv8.0-a with NEON. There is no
`-march=native` build, so one binary per architecture runs everywhere. The vector kernels were
checked in `objdump` and compile to real SSE2 and NEON code, not scalar code. The scalar
kernels are compiled at -O2, which may auto-vectorise some loops, the same way on both
architectures.

## Scoring

- Each kernel runs a fixed number of repetitions (`reps`). The default mode takes about
  0.15 s per kernel, or about 0.6 s per category, on the reference machine.
- **Kernel score** = `ref_ns_per_rep / measured_ns_per_rep * 1000`. **1000 = the reference
  machine running the native x86-64 build**: a shared 10-vCPU x86-64 VM, the rox development
  host. The reference values are the medians of 7 default-mode runs, stored in
  `reference.h`.
- **Category score** = geometric mean of its kernel scores.
- **Final score** = weighted geometric mean of the category scores, with weights int 25%, fp
  20%, logic 15%, vector 15%, matrix 15% and memory 10%.
- **Checksums:** every kernel produces a 64-bit checksum, and every repetition must reproduce
  the constant in `reference.h`. That constant is the same on x86-64 and AArch64: the
  integer code avoids UB and plain `char`, and the floating-point code is built with
  `-ffp-contract=off`, without fast-math, and uses IEEE `sqrt` only. Checking every
  repetition also catches a JIT that miscompiles only after warm-up.
  - Any mismatch prints `FAIL` with the expected and actual checksums, marks the final score
    `INVALID`, and makes the exit status 1.
- The last line is for scripts: `CPUSCORE v1 arch=<build> mode=<mode> final=<n|INVALID>
  logic=.. int=.. fp=.. vector=.. matrix=.. memory=.. valid=<0|1>`.

The memory kernels, especially `chase32m`, are the noisiest on a shared host. Use
`--best-of 3` (or more) for comparisons.

## Options

```
cpuscore [--tiny | --quick | --long] [--best-of N] [--only CAT[,CAT...]] [--list] [--help]
  --tiny       1/64 of the default work (slow interpreters)
  --quick      1/8 of the default work (~0.1 s per category natively)
  --long       4x the default work
  --best-of N  time each kernel N times and keep the fastest
  --only LIST  e.g. --only int,fp (the final score is then partial)
```

Scores are normalised per repetition, so the modes are comparable. Short modes give a JIT
less time to warm up, though, and they are noisier.

## Build

```
benchmarks/cpuscore/build.sh        # -> target/cpuscore/cpuscore-{x86_64,aarch64}
```

The script uses `gcc` and `aarch64-linux-gnu-gcc` (override them with `CC_X86` and `CC_A64`),
with the same flags for both: `-O2 -static -nostdlib -ffreestanding -fno-builtin
-fno-stack-protector -fno-pie -no-pie -ffp-contract=off -fno-math-errno
-fno-tree-loop-distribute-patterns`. The x86-64 build adds `-march=x86-64
-fcf-protection=none`, and the AArch64 build adds `-march=armv8-a -mbranch-protection=none
-mno-outline-atomics`. The script fails if `nm -u` is non-empty, or if the binary has a
dynamic section or a PT_INTERP. Each binary is about 30 KB.

- **Sources:** `cpuscore.c` holds all the kernels, the output code and the scoring.
  `arch_x86_64.h` and `arch_aarch64.h` are the per-architecture `_start` and syscall shims.
- **Re-baselining:** `gen-reference.sh` regenerates `reference.h` (reps, checksums and
  reference times) on the reference machine and verifies the AArch64 checksums under
  qemu-aarch64. Re-baselining changes every score, so only do it when a kernel changes.

## Comparing two machines

Copy the same static binary to both machines, with no rebuild:

```
scp target/cpuscore/cpuscore-aarch64 arm-box:/tmp/cpuscore
ssh arm-box /tmp/cpuscore --best-of 3
target/cpuscore/cpuscore-x86_64 --best-of 3
```

Both builds score against the same reference, so an AArch64 machine and an x86-64 machine can
be compared directly. Compare the `CPUSCORE v1` lines.

## Running under emulators and rox

Installed copies:

- `target/apps/root-aarch64/usr/local/bin/cpuscore` and
  `target/apps/root-x86_64/usr/local/bin/cpuscore` (in the main repo's app roots);
- `~/.cache/rox/system/cpuscore/cpuscore-{aarch64,x86_64}` and
  `~/.cache/rox/system/cpuscore/initramfs-cpuscore`.

```
qemu-aarch64 target/cpuscore/cpuscore-aarch64 --quick
rox target/cpuscore/cpuscore-aarch64                        # T2 (default engine)
rox --engine t1 target/cpuscore/cpuscore-aarch64
rox --engine interp target/cpuscore/cpuscore-aarch64 --tiny
rox --rootfs target/apps/root-aarch64 /usr/local/bin/cpuscore
```

### System mode

The Alpine `initramfs-virt` has no 9p module (it ships in modloop), so `--share` cannot be
mounted from the initramfs shell. `system-initrd.sh` instead appends a small uncompressed cpio
to the stock gzip'd initramfs; Linux unpacks concatenated archives in order. The overlay adds
`/usr/local/bin/cpuscore` and an `rdinit` script that runs it and powers off:

```
ARGS="--quick" benchmarks/cpuscore/system-initrd.sh      # -> ~/.cache/rox/system/cpuscore/initramfs-cpuscore
A=~/.cache/rox/system/alpine-3.20.9
# unattended: run cpuscore, then power off
rox system -k $A/Image -i ~/.cache/rox/system/cpuscore/initramfs-cpuscore \
    -a 'earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps panic=-1 quiet rdinit=/cpuscore-run'
qemu-system-aarch64 -M virt,gic-version=3 -cpu max -m 1G -nographic -no-reboot \
    -kernel $A/Image -initrd ~/.cache/rox/system/cpuscore/initramfs-cpuscore \
    -append 'console=ttyAMA0 panic=-1 quiet rdinit=/cpuscore-run'
# interactive: the normal Alpine boot; cpuscore is on PATH in the initramfs shell
rox system --alpine -i ~/.cache/rox/system/cpuscore/initramfs-cpuscore
```

**Timing caveat for `rox system`:** the rox system counter is virtual. `CNTVCT_EL0` counts
retired guest instructions at `CNTFRQ` = 62.5 MHz, which keeps runs deterministic, and this
holds with `--threads parallel` too. Inside the guest every instruction therefore "takes"
16 ns, whatever the host speed, and the jit and interp engines report the same scores. A
cpuscore run under `rox system` measures instruction counts, not speed. `run-modes.sh`
converts the rox-system row to a wall-clock estimate using the `rox system -v` instruction
count and wall time. qemu-system-aarch64 (without `-icount`) uses the host clock, so its
scores are real.

### All modes in one table

```
benchmarks/cpuscore/run-modes.sh                       # native, qemu, rox interp/t1/t2, rox system, qemu-system
ROX=/path/to/rox ARGS="--long" benchmarks/cpuscore/run-modes.sh --modes native,qemu,rox-t2
```

The script prints per-category scores, the final score, `% native` and `x qemu` (user modes
are compared with qemu-aarch64, system modes with qemu-system-aarch64), plus PASS/FAIL. The
default `ARGS` is `--best-of 3`, rox-interp uses `INTERP_ARGS` (default `--tiny`), and the
two system modes use `SYS_ARGS` (default `--quick`).
