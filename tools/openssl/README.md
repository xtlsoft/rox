# OpenSSL speed evidence

`tools/openssl.sh` builds a pinned, statically linked aarch64 OpenSSL and
runs the two OpenSSL speed cases named by the P2 exit gate:

* `openssl speed -evp aes-128-gcm`
* `openssl speed -evp sha256`

Each run is bounded with `-seconds N` (default 1 second per block size) and
runs under `qemu-aarch64` and rox T0/T1/T2. The harness records the raw
`-mr` logs and a rox/qemu ratio table under `target/openssl/`.

## Pinned input

| item | value |
|---|---|
| release | OpenSSL 3.5.9 (29 Sep 2026) |
| tarball | `openssl-3.5.9.tar.gz` |
| sha256 | `603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a` |
| configure | `linux-aarch64 no-shared no-tests no-docs no-module` |
| compiler | `aarch64-linux-gnu-gcc 13.3.0` (Ubuntu 24.04 cross toolchain) |
| flags | `CFLAGS=-O3 LDFLAGS=-static` |
| artifact | `target/openssl/install/bin/openssl`, ELF64 AArch64, `statically linked` |
| qemu reference | `qemu-aarch64 8.2.2` |

The download tries openssl.org, GitHub, and two GitHub release mirrors. Every
candidate is checked against the pinned sha256 before it is used. Set
`ROX_OPENSSL_URL` to select another mirror; the digest check stays on.

## Usage

```sh
./tools/openssl.sh                    # fetch, build, verify, run all four engines
./tools/openssl.sh --no-build         # rerun the benchmark on the installed binary
./tools/openssl.sh --rebuild          # rebuild from the pinned tarball
./tools/openssl.sh --seconds 2        # two seconds per block size
./tools/openssl.sh --engines qemu,T0,T2
./tools/openssl.sh --strict           # nonzero if any selected engine has no result
./tools/openssl.sh --ci               # missing prerequisites become exit 2 (SKIP)
```

The build is the gate. The speed runs start only after the installed binary is
verified as an AArch64 static ELF that `qemu-aarch64` can execute and that
reports `OpenSSL 3.5.9`. A failed configure/build/install, a wrong
architecture, a dynamic link, or a missing `times(2)`-independent timer
stops the harness before any speed result is recorded.

## Compatibility patches

The rox tree is not modified. Three harness-only patches are applied to the
downloaded OpenSSL tree and are kept in `tools/openssl/patches/`:

| patch | why |
|---|---|
| `0001-disable-prefetch.patch` | GCC emits `PRFM pldl1keep, [x0, x20]` in OpenSSL's hashtable code. rox T0 decodes only the literal PRFM form and reports `undefined instruction 0xf8b46800` at startup. The patch disables the two `__builtin_prefetch` macros in `crypto/hashtable/hashtable.c`. |
| `0002-clock-gettime-timer.patch` | OpenSSL's `app_tminterval` uses `times(2)`, which rox does not implement. The patch uses `clock_gettime(CLOCK_MONOTONIC)` for `-elapsed` and `CLOCK_PROCESS_CPUTIME_ID` for the default CPU-time mode. |
| `0003-speed-deadline.patch` | `openssl speed` bounds each size with `SIGALRM`. T0 delivers the signal; T2 does not, so its first 16-byte AES test runs until the T2 instruction budget instead of one second. The patch keeps the same one-second window but enforces it from the loop with `CLOCK_MONOTONIC`, checking once per 64 iterations. |

The patches are benchmark-harness adaptations, not changes to the AES-GCM or
SHA-256 implementations. All four engines run the same patched binary.

## Result (2026-11-25)

Host: Intel Core Ultra 7 265K, 20 threads, Ubuntu on WSL2, Linux 6.6.87.2,
x86-64. Command: `./tools/openssl.sh --no-build`, one second per block
size, one run per size. Throughput is MB/s as reported by
`openssl speed -mr`.

| algorithm | size | qemu | T0 | T1 | T2 | T0/qemu | T1/qemu | T2/qemu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| aes-128-gcm | 16 | 12.47 | 0.08 | 0.23 | 0.23 | 0.007 | 0.018 | 0.019 |
| aes-128-gcm | 64 | 44.20 | 0.33 | 0.74 | 0.80 | 0.007 | 0.017 | 0.018 |
| aes-128-gcm | 256 | 121.34 | 0.98 | 1.66 | 1.88 | 0.008 | 0.014 | 0.015 |
| aes-128-gcm | 1024 | 226.93 | 1.93 | 2.45 | 2.81 | 0.009 | 0.011 | 0.012 |
| aes-128-gcm | 8192 | 305.07 | 2.92 | 2.95 | 3.78 | 0.010 | 0.010 | 0.012 |
| aes-128-gcm | 16384 | 306.15 | 2.95 | 2.87 | 3.85 | 0.010 | 0.009 | 0.013 |
| sha256 | 16 | 12.43 | 0.14 | 0.76 | 0.62 | 0.012 | 0.061 | 0.050 |
| sha256 | 64 | 33.24 | 0.50 | 1.85 | 1.59 | 0.015 | 0.056 | 0.048 |
| sha256 | 256 | 64.61 | 1.47 | 3.40 | 3.07 | 0.023 | 0.053 | 0.047 |
| sha256 | 1024 | 88.01 | 2.86 | 4.27 | 4.01 | 0.033 | 0.049 | 0.046 |
| sha256 | 8192 | 99.20 | 4.09 | 4.65 | 4.58 | 0.041 | 0.047 | 0.046 |
| sha256 | 16384 | 99.63 | 4.16 | 4.73 | 4.60 | 0.042 | 0.048 | 0.046 |

Reading the table:

* qemu and rox run the same static AArch64 binary. qemu is the only reference
  available on this host; it is not an aarch64-native reference.
* T0/T1/T2 are 0.7%-6.1% of qemu on these two EVP cases. T1 is best on
  SHA-256 (4.7%-6.1% of qemu) and T2 is best on AES-GCM (1.2%-1.9%); the
  absolute rates are still a few MB/s against qemu's 100-314 MB/s.
* The gap is largest on AES-GCM (0.7%-1.9% of qemu). SHA-256 is better but still
  only 1.1%-6.1%. Both are far below the P2 85%-of-native criterion, even
  before the native denominator is considered.

## T1 note

The first run of this harness on 2026-11-25 caught a T1 crash before the current
T1 fix landed in the working tree: `openssl version` died in glibc `__free` at
guest `pc=0x7e1780` with `x0=0xffffffff00000000`, and a minimal static
`EVP_Digest` program showed the same crash. That was a T1 execution defect, not
an OpenSSL configuration choice.

After the T1 fix, the same `--no-build` command completes both cases and the
table above includes T1. `--strict` now passes with all four engines. The
harness still records any future T1 crash as `CRASH` with empty ratio cells and
a full log under `target/openssl/logs/`.

## The 85%-of-native criterion

The P2 exit condition is "`openssl speed` AES-GCM and SHA-256 >= 85% of
native". This host is x86-64 and there is no AArch64 native machine available,
so the native denominator cannot be measured. The qemu-based ratios above are
recorded as supporting evidence only; they must not be read as the P2
percentage. The 85%-of-native gate therefore remains open for a future
AArch64-native run, independent of the T0/T1/T2 numbers.

## CI

The full CI profile includes an `openssl` gate that is a skip by default:

```sh
./tools/ci.sh openssl                       # SKIP (no download, no build)
ROX_OPENSSL_CI=1 ./tools/ci.sh openssl      # run the harness (build gated, --strict)
```

The gate skips when the aarch64 cross compiler or qemu-aarch64 is missing, and
the harness' `--ci` mode turns a missing tool or an unreachable tarball
mirror into exit 2. A build or AArch64/static/version verification failure is
a real failure, not a skip. The CI gate passes `--strict`, so a crash on any
selected engine fails; the standalone harness records a T1 crash without failing
unless `--strict` is given.

## Files

| path | contents |
|---|---|
| `tools/openssl.sh` | the harness |
| `tools/openssl/patches/` | the three compatibility patches |
| `target/openssl/build-info.txt` | pinned version, digest, compiler, qemu, flags |
| `target/openssl/status.tsv` | engine/algorithm status and exit code |
| `target/openssl/ratios.tsv` | raw bytes/s and rox/qemu ratios |
| `target/openssl/logs/` | full `-mr` output per engine and algorithm |

Everything under `target/` is gitignored; only the harness, the patches and
the documentation are committed.
