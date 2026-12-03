# Plan exit gates — evidence and blockers

This page separates what is measured and repeatable in this checkout from the
exit criteria that need assets, hardware or wall-clock time that are not
available here. It complements [PLAN.md](PLAN.md) and [STATUS.md](STATUS.md).

## Repeatable gates (run in this checkout)

| gate | command | last result |
|---|---|---|
| workspace tests | `cargo test --workspace` | pass |
| clippy | `cargo clippy --workspace --all-targets -- -D warnings` | clean |
| e2e (T0/T1/T2 vs qemu) | `ROX_E2E_STRICT=1 ./tools/e2e.sh` | 54/54 |
| busybox | `./tools/busybox-e2e.sh` | 10/10 |
| differential fuzz | `./tools/fuzz.sh` | 40 core + 43 regressions |
| long campaign | `./tools/fuzz-long.sh --cases N --seeds A-B --profile extended` | 20k-case campaign recorded in FUZZ.md |
| system boot + qemu-system | `cargo xtask bench --groups boot --runs 3` | P5 gap recorded in PLAN.md |
| V8 guest JIT | `ROX_NODE=<aarch64 node> ./tools/node-e2e.sh` | PASS under T0/T1/T2 (loop + fib) |

## Gates that need external assets or hardware

| gate | status | what is missing |
|---|---|---|
| TestFloat clean | **pass (quick)** | `tools/testfloat.sh --quick`: 909,312 cases, 0 fail after the FMA fix. The full 5,550,000-case run's 253 FMA failures are fixed; rerun `tools/testfloat.sh` for the full count. |
| `openssl speed` ≥85% of native AES-GCM/SHA-256 | **measured, native unavailable** | `tools/openssl.sh` builds static aarch64 OpenSSL 3.5.9; rox is 0.7–6.1% of qemu-aarch64 across AES-128-GCM/SHA-256, but the target denominator is aarch64-native hardware, which this x86-64 host does not have. |
| litmus7 | not run | litmus7/herd are not installed |
| kselftest arm64 signal/fp/abi | **measured, not met** | `tools/kselftest.sh`: 48 binaries; qemu 11P/28F/9S, T0 5P/32F/7S/4 other, T1 5P/34F/7S/2 other. Root causes in STATUS.md (PR_SME_SET_VL/GET_VL missing, PR_SVE_SET_VL not clamping, RDVL/RDSVL undecoded, FPMR absent from sigframe, LSE128/ZT issues). |
| T0-vs-T1 24 h fuzz | not run | bounded campaigns only; the resumable driver supports `--hours 24` |
| P3 ≤1.30 host uops/guest insn | not measured | `perf` is not installed; the metric needs `perf stat` on bare metal |
| P5 boot ≤0.5x QEMU-TCG | **not met** | measured 2.56x slower at 1 vCPU, 8.63x/8.22x at 2/4 (deterministic) |
| P5 full login / in-guest kernel build / 24 h stress | not run | no full login image, no cross kernel build tree, no 24 h window |
| V executor on KVM/WHP | not implemented | out of scope for this host |
| P6 native T1/T2 for every SME2 family | partial | permutes, rounding shifts, MOVA, integer dots are native; the remaining families (FP dots, widening MACs, multi-vector LD1/ST1, ...) use the T0 helper |
| P6 APX backend / Vulkan thunks | not implemented | APX hardware and a Vulkan ICD are not available |

## Notes

- The V8 gate downloads nothing by itself: set `ROX_NODE` to an extracted
  aarch64 Node 20 binary. Node's stdio needs `FIONBIO` (implemented) and V8's
  code flush needs the DC CIVAC family (implemented).
- The system-JIT gap is measured with the same Image and boot marker as
  QEMU-TCG; the numbers and their normalization are in PLAN.md section 5.
- All percentages are host-specific (WSL2, qemu 8.2.2) and are medians of at
  least three runs where the harness supports it.
