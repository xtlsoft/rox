# 09 — Verification and performance methodology

Detail and rationale: [research memo](../research/design-memo.md) §11.

## 1. Oracles, in order of authority

1. **Real hardware traces** (RISU-style). Random instruction sequences run on real cores
   (Graviton 2/3/4 for N1/V1/V2, a Cortex-A76 board, Apple Silicon under Linux, an SVE2/SME2
   core when needed), recording register, flag, FPSR and memory deltas. The traces are **checked
   into the repo**, so x86 CI needs no Arm machine. Hardware decides NaN payloads, FPSR bits and
   CONSTRAINED UNPREDICTABLE cases.
2. **The architecture spec.** AARCHMRS JSON for encodings and features; ASL via ASLi/ASLRef or
   the Sail Arm model (and Isla for symbolic execution) to cross-check `rox-sem`. Licensing of the
   pseudocode-bearing packages must be checked before generating shipped code from them.
3. **QEMU**: a second opinion and the system-mode lockstep partner. Not ground truth.
4. **Self-consistency**: T0 vs T1 vs T2 on identical inputs. The cheapest check, and always on.

## 2. Techniques

* **Exhaustive decode test**: all 2³² words, rox decoder vs a spec-derived reference (class,
  operands, UNDEFINED per feature set). About 2 core-minutes.
* **Exhaustive value tests** where the domain is small: every f32 input for unary FP ops (FRECPE,
  FRSQRTE, FCVT*, FRINT*, FSQRT), all f16 pairs for half-precision binary ops, all 16-bit lane
  pairs for 8/16-bit NEON ops, all NZCV × condition pairs, all bitmask immediates.
* **Tier-differential fuzzing**: random valid blocks, then random CFGs with bounded loops, random
  state, and memory in a scratch arena. Also inject random unmapped pages (tests recovery maps),
  random async signals (safepoints), random `IC IVAU` (invalidation) and random subsets of T2
  passes with **optimisation fuel** for automatic bisection. The seeded A64/AdvSIMD/SVE
  qemu-user harness is described in [FUZZ.md](../FUZZ.md).
* **SMT equivalence** (Alive2-style) of T1 templates and T2 rewrite rules, including the
  declared flag kind and polarity. Used for integer and integer-SIMD; FP uses exhaustive or
  random testing.
* **FP conformance**: Berkeley TestFloat against SoftFloat with the Arm specialisation (the same
  engine as `rox-softfloat`).
* **Memory model**: herdtools7 `diy7`/`litmus7` AArch64 tests run for millions of iterations
  under rox, asserting that no Arm-forbidden outcome appears (STLR/LDAR Dekker, exclusives, LSE,
  mixed sizes). This gates every fence relaxation.
* **Translator fuzzing for memory safety**: coverage-guided fuzzing of the decoder, T1 and T2 on
  arbitrary bytes. The translator consumes untrusted input by definition.
* **ABI layout differ** (07 §2); **kselftest arm64** (signal, fp, sve, sme, tags, abi) as guests;
  LTP; glibc and musl libc-test; Go, OpenJDK jtreg tier1, V8 and CPython suites; kvm-unit-tests
  and in-guest LTP/stress-ng for system mode.
* **Latency/throughput unit tests for templates** (nanoBench-style): assert, for example, that a
  translated FADD chain runs at `vaddsd` latency. This catches false dependencies, domain
  crossings and accidental flag saves that functional tests miss.
* **Host-feature coverage** via **Intel SDE** (`-spr`, `-dmr`, `-nvl`, `-future`) for AVX-512,
  AVX10.2, APX and AMX paths before the hardware exists. CI hosts to arrange: Zen 4/5, Xeon SPR+
  (AMX, LA57), an old Haswell/Skylake (generic lowerings), and Nova Lake when available.

## 3. Measuring "% of native" honestly

* **Definition**: same source, same compiler and version, equivalent flags. Built for aarch64
  and run under rox, versus built for x86-64 and run natively **on the same machine**. Report
  `t_native / t_rox` per benchmark plus the geomean, against two native baselines: generic
  (`-O2`, `x86-64-v3` vs `armv8.2-a`) and best-native (`-march=native`).
* Report cold (empty cache), warm (persistent cache) and steady state separately, including
  translation time, RSS and code bytes per guest byte.
* **Primary engineering metric: host uops retired per guest instruction retired**, per opcode
  class, plus host mispredicts per guest branch. Target: ≤ 1.25–1.30 on hot paths.
* Hygiene: bare-metal Linux for published numbers (WSL2 adds noise and may hide PMU counters).
  Pin to P-cores and, separately, to E-cores. Fixed governor, ≥ 5 runs with confidence
  intervals, outputs verified. Never present cross-machine numbers as % of native, and never use
  QEMU as the only baseline.
* **Workloads**: SPEC CPU 2017 (and 2006 for comparison with the literature), LLVM test-suite,
  Geekbench aarch64 (third-party codegen), compilers (clang/gcc/rustc), pyperformance, guest JITs
  (Node/V8, OpenJDK DaCapo/Renaissance, LuaJIT), Go, `openssl speed`, codecs with NEON asm
  (dav1d, x264, libjpeg-turbo), ML (XNNPACK, llama.cpp), string/JSON (simdjson, ripgrep),
  servers (redis, nginx, pgbench), BLAS/FFTW/NPB. System mode: boot time, in-guest kernel build,
  fio, iperf, hackbench, lmbench.
* **Always-on instrumentation** from day one: perf jitdump and perf-map output; host counters
  (uops/guest insn, branch and indirect mispredicts, DSB vs MITE, L1I/ITLB, `machine_clears.smc`,
  `assists.fp`); rox counters (RAS pairing hit rate, indirect misses, FP/TBI/first-fault traps,
  STLR drains, tier-up latency, cache hit rate). A nightly dashboard of these is worth more than
  any single benchmark number.
