# The "% of native" suite

Eight self-contained C workloads, each printing one checksum. Every workload is built twice from
the same source — `aarch64-linux-gnu-gcc -O2 -static -ffp-contract=off` for the guest and host
`gcc` with the same flags for the native baseline — and runs for roughly 0.2–0.3 s natively at its
default scale (`argv[1]` overrides the scale).

| Workload | What it stresses |
|---|---|
| `hash` | SHA-256 and table-driven CRC-32 (32-bit rotates, table lookups; GCC vectorises parts) |
| `interp` | stack-bytecode interpreter with switch dispatch (indirect branches) |
| `lz77` | LZ77 compress + decompress with a hash-chain matcher (bytes, branches, memcpy) |
| `matrix` | integer matrix multiply (vectorised by GCC) and a double Jacobi stencil |
| `pointer` | binary search tree and a random pointer chase (load latency) |
| `recurse` | fib, Ackermann and malloc'd binary trees (calls, returns, allocator) |
| `sort` | libc `qsort` with a comparator plus a merge sort on 16-byte records |
| `strings` | tokenising text with `strchr`/`strlen`/`memcmp`/`memcpy` and byte loops |

Rules that keep the checksums identical on x86-64 and AArch64 are in `bench.h`: fixed-width
types only, no plain `char` arithmetic, total-order comparators, no pointer values in checksums,
and doubles limited to + − × ÷ without FMA contraction.

Run it with `tools/bench/suite.sh` (see its header for options): it builds both variants into
`target/suite/`, runs native, `qemu-aarch64`, rox T1 and rox T2 (T0 on request), checks every
checksum against the native one, and prints medians, % of native, × qemu and a geomean row over
the workloads every engine completed. `SUITE_CFLAGS` overrides the compiler flags (for example
`-O2 -static -ffp-contract=off -fno-tree-vectorize` to take auto-vectorised NEON out of the
picture).
