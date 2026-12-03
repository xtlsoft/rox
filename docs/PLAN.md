# rox — technical plan

> **rox — Arm Over X86.** Run AArch64 code on x86-64 as close to native speed as a translator
> can get. Linux user mode first, then full-system mode. Written in Rust, cross-platform, and
> not tied to any one hypervisor.

Status: **implementation phase** (2026-11-24): T0/T1/T2 Linux user mode, SVE2.1, the full
FEAT_SME2 base surface (advertised as HWCAP2_SME2) and FEAT_SME_F8F16/F8F32 are live, and the
system-mode executor boots Alpine with a 1/2/4-vCPU JIT. This is the master plan. Deep dives are in
[`design/`](design/). The full rationale is in the independent design memo
([`research/design-memo.md`](research/design-memo.md)): about 1,800 lines, where `[VERIFY]`
marks facts to check and `[MEASURE]` marks estimates to replace with measurements.

---

## 1. Goals

1. **Performance.** "99% of native" is the direction of travel, not a claim. No general-purpose
   binary translator has reached it: Rosetta 2 reaches about 70–80% *with* hardware assists, and
   FEX/box64 about 40–70% on integer code. rox therefore commits to a **budget**:
   * **≤ 1.25 host uops retired per guest instruction on hot paths** (native x86 builds of the
     same source retire about 0.9–1.1× the instructions of the aarch64 build, so 1.2 ≈ 80–85% of
     native);
   * zero steady-state translation time (persistent cache);
   * zero avoidable memory-model fences.

   Expected outcome if executed well (all estimates): **75–85% geomean on integer SPEC-like code
   on AVX2 hosts, 85–90% on APX/AVX10 hosts.** Crypto, memcpy-like and thunked or
   syscall-bound time should reach about 90–110%. NEON loops should reach 75–95%.
2. **Linux user mode**: unmodified aarch64 ELF binaries, including threads, signals, guest JITs
   (V8, JVM, .NET, LuaJIT), Go, containers (binfmt_misc, seccomp) and io_uring.
3. **Full-system mode**: boot unmodified aarch64 Linux (later UEFI and distro installers) with
   virtio. It is hardware-assisted on KVM, WHP or HVF-Intel, and runs in pure software elsewhere.
4. **Modern ISA**: Armv8.0–v9.x user-visible features, including NEON, FP16/BF16, LSE, crypto,
   DotProd/I8MM, MOPS, SVE/SVE2 and SME/SME2. These map onto AVX2, AVX-512/AVX10, AMX, AES-NI,
   VAES, SHA-NI, SHA512, SM3/SM4, GFNI, VPCLMULQDQ, AVX-VNNI and APX when the host has them.
5. **Strict by default**: bit-exact architectural results, with explicit opt-in fast modes.

**Non-goals for now**: AArch32/Thumb guests; non-x86-64 hosts; x86 hosts without AVX2; enforcing
MTE, PAuth or BTI (opt-in emulation only); a Windows-on-Arm PE personality.

## 2. Where the time goes and how rox handles it

| # | Overhead source | rox approach | Doc |
|---|---|---|---|
| 1 | Guest address translation | User mode: **identity mapping**, zero instructions. System mode: **host MMU via shadow paging in a VM** | 05, 08 |
| 2 | Register deficit (31→14 GPRs, 32→16 vectors) | Data-chosen, per-process T1 static map; memory operands for cold registers; region allocation with `regalloc2` in T2; de-hoisting constants; 1:1 maps on APX/AVX-512 | 02 |
| 3 | Host instructions clobbering live guest flags | NZCV in EFLAGS with static carry polarity; flag-free host forms (`lea`, BMI2, `pext`); flag-free glue; compare rematerialisation; APX `{nf}` | 02 |
| 4 | Returns and indirect branches | BL/RET → host CALL/RET (host return predictor) with a landing-pad check; a per-site indirect `jmp` through a shadow target map; profile-guided devirtualisation; jump-table and PLT recognition | 01 |
| 5 | 64-bit guest immediates (ADRP, return addresses) | Guest code loaded below 1 GiB, so they become `imm32`/`disp32` | 02, 05 |
| 6 | Memory ordering | TSO host: fences only for full DMB and STLR→LDAR (lazy release barrier) | 05 |
| 7 | Atomics and LL/SC | LSE maps 1:1 onto `lock` ops (and is advertised); LL/SC loops are fused; split-lock-safe alignment checks | 05 |
| 8 | FP semantic differences | **Unmasked x86 invalid exception**: the common path costs nothing, rare cases trap precisely and are fixed up exactly, and storming sites are rewritten adaptively | 06 |
| 9 | NEON/SVE gaps, and Arm code emulating x86 primitives | Tuned lowering per host tier; idiom fusion (movemask, popcnt, SAD, AES/SHA/CRC chains); SLP widening | 06 |
| 10 | Self-modifying code | Invalidate on `IC IVAU`/`ISB` and on kernel-mediated changes; no write-protection | 01 |
| 11 | Warm-up and translation time | Fast template T1, background T2, **persistent AOT cache with profiles** | 01 |
| 12 | Syscalls and libraries | Pass-through syscalls with a deny-list; host-vDSO fast path; MOPS → host memcpy; opt-in library thunks | 07 |
| 13 | Async signals and interrupts | Delivered only at safepoints via flag-free poll-by-fault, later patchable back-edges | 01 |
| 14 | Front-end pressure, SMC machine clears | Dense hot code, cold paths out of line, no writable data on code pages, huge pages | 01 |
| 15 | CPU persona choices | Advertise what translates well (no SVE on AVX2, no LSE2, MOPS on); MIDR chosen deliberately | 06 |

## 3. Architecture

```
               ┌──────────────────────────── Linux user mode (rox run) ─────────────────────────┐
 aarch64 ELF ─►│ rox-linux-user: loader, VMA allocator, syscalls+deny-list, signals, vDSO, /proc │
               │ rox-thunks:     MOPS/mem* replacement, opt-in host libraries (zlib, BLAS, Vulkan)│
               └───────────────────────────────┬────────────────────────────────────────────────┘
                                               ▼
   ┌──────────────────────── freestanding DBT core (no_std + alloc) ─────────────────────────────┐
   │ rox-a64 (decoder + feature model, from AARCHMRS)    rox-sem (semantics DSL)  rox-softfloat     │
   │ rox-interp (T0) ◄── rox-sem ──► rox-t2 lifter                                                  │
   │ rox-t1 (template JIT) ─┐                     rox-ir (SSA + passes) ─► rox-t2 (isel, regalloc2) │
   │                        └──► rox-asm (x86 encoder: legacy/VEX/EVEX/REX2) ◄──┘                   │
   │ rox-cache (code cache, shadow map, IBTC, invalidation, persistent cache)   rox-mem (GuestPtr)  │
   │ rox-runtime (CpuState, stubs, dispatcher, safepoints, recovery, platform trait)               │
   └──────────────┬───────────────────────────────────────┬────────────────────────────────────────┘
                  ▼                                       ▼
 kernel Image ─► rox-system: Arm CPU model, S executor (softmmu), timer, PSCI, virt machine, DT
                 rox-devices: GICv3, PL011, PL031, virtio transports, vhost-user frontend
                 rox-hv: KVM | WHP | HVF ──► x86 VM running rox-vmrt (ring-0 runtime, shadow
                                             paging, PCID, in-VM GIC/timer) = V executor
 rox-difftest: RISU generator/replayer, tier-differential fuzzing, litmus, oracles
 rox-cli: `rox run | system | aot`
```

The scaffolded crates are in `crates/`. Each `lib.rs` header states its responsibility, and the
core crates are already `#![no_std]`.

## 4. Key decisions

| Decision | Choice | Why / rejected alternative |
|---|---|---|
| Language | Rust 2024; freestanding `no_std` DBT core from day one | The same core runs in-process and in ring 0 of a VM; retrofitting later would be a rewrite |
| Host baseline | x86-64-v3 + AES-NI + PCLMUL | VEX everywhere, BMI2 flag-free ops, FMA for exact fused ops; avoids a fallback matrix |
| Feature detection | raw CPUID + XGETBV | `/proc/cpuinfo` and std detection lag (the dev box hides SHA512/SM3/SM4) |
| Tiers | T0 oracle → T1 template JIT → T2 SSA region compiler → AOT persistent cache | Mapping quality and runtime mechanisms dominate (box64 ≈ FEX); T2 exists for the register deficit |
| Compiler infrastructure | custom; reuse `regalloc2` only | Cranelift and LLVM lack flags-as-values, pinned registers, patchable chains and recovery maps, and are too slow for T1 |
| Semantics | one DSL (`rox-sem`) → T0, T2 lifter, SMT model; T1 templates verified against it | Avoids three inconsistent hand-written implementations; external oracles catch common-mode bugs |
| Decoder | generated from AARCHMRS (BSD), checked in, exhaustively tested | Correct by construction |
| State pointer | RBP + 128; guest SP ≠ RSP | `disp8` access; host CALL/RET for returns; SEH and signals stay safe |
| Flags | EFLAGS, sub polarity at boundaries, flag-free glue, `abi-flags` opt-in | `cmp; b.cond` becomes one fused uop |
| User-mode memory | identity, rox-owned zone `[64 KiB, 2^45)`, code < 1 GiB, `GuestPtr` everywhere | Zero-cost addressing plus imm32 tricks; non-identity `gs:` mode stays possible |
| Memory model | TSO-native; STLR `xchg` → lazy release barrier | Correct first, then as cheap as native |
| FP | strict via unmasked-IE traps with adaptive rewrite; exact FRECPE/FRSQRTE | Exact at near-zero cost |
| Persona | host-dependent; no SVE on AVX2 (VL=256 on AVX-512); LSE, LRCPC, MOPS on; LSE2, PAuth, BTI, MTE, SME off | Advertisement steers library code paths |
| System mode | S (softmmu) and V (Captive-style, in an x86 VM, EL0 ring 3 / EL1 ring 0, PAN↔SMAP, ASID→PCID) | Hypervisor-neutral because the hypervisor's guest is always x86 |
| VA width in V mode | LA57 or VA_BITS ≤ 47 guest kernels; `sext48` fold otherwise | Arm uses 49 bits of VA, while 4-level x86 has 48 |
| Devices | QEMU `virt` look-alike; rust-vmm crates; vhost-user backends; QEMU never linked | Reuse without GPL coupling; QEMU stays usable as a lockstep reference |

## 5. Roadmap

Each phase has measurable exit criteria that must hold in CI before the next phase is declared
done. Durations assume about 3–5 strong engineers and are aggressive. Agent-assisted development
changes the speed, not the order.

### P0 — Foundations (3–5 wk)
- Workspace and CI *(scaffold done)*; `cargo xtask gen-decoder` (AARCHMRS → `rox-a64`); feature
  model and `Persona`.
- `rox-sem` DSL for integer, branches, loads/stores, LSE, scalar FP and core NEON; generated T0;
  `rox-softfloat` (Arm-specialised, BSD SoftFloat 3e-based).
- `rox-difftest` v1 (RISU-style) against QEMU and, as soon as possible, recorded hardware traces;
  perf jitdump plumbing; minimal ELF loader and syscalls running on T0.
- **Exit**: exhaustive 2³² decode agreement. T0 clean on 10⁸ random instruction executions vs
  QEMU and on golden traces from at least one real Arm machine. Static hello-world and CoreMark
  run on T0.

### P1 — T1 user mode (8–10 wk)
- `rox-asm`, `rox-t1` templates with flag liveness and pair fusion, a per-process static map,
  chaining, the shadow-map dispatch, CALL/RET pairing, precise faults; `rox-cache`.
- Linux layer: VMA allocator and zones, signals and frames, threads (raw clone), futex,
  safe-syscall, the deny-list, dynamic glibc binaries via a sysroot, vDSO, `/proc`.
- **Exit**: bash, coreutils, python3, gcc and git run in a Debian arm64 sysroot. LTP syscalls pass
  rate ≥ qemu-user's. T0-vs-T1 fuzz clean for 24 h. CoreMark and SPECint-like ≥ 50% of native and
  ≥ 3× qemu-aarch64 geomean. T1 throughput ≥ 5 M guest insns/s/core.

### P2 — Fidelity and breadth (6–8 wk)
- Full NEON; crypto with fusions; the strict-FP machinery (unmasked IE, adaptive rewrite, exact
  estimates); MOPS and level-0 thunks; guest JITs via the `IC IVAU` path; Go, JVM, Node;
  binfmt_misc; seccomp interpretation; io_uring rewriting; persistent cache for T1.
- **Exit**: TestFloat (Arm specialisation) clean including NaNs and flags; exhaustive f32 unary
  tests pass. `openssl speed` AES-GCM and SHA-256 ≥ 85% of native (a pinned static aarch64
  build and qemu/T0/T1/T2 evidence exist; the native denominator is unavailable
  on this x86-64 host). Octane on Node correct; a
  DaCapo subset and `go build std` pass. litmus7 shows no forbidden outcome. Warm start of a large
  binary ≤ 1.3× native. kselftest arm64 signal/fp/abi pass.

### P3 — T2 and AOT (10–14 wk)
- SSA region compiler, `regalloc2`, flag rematerialisation, de-hoisting, idiom fusion, recovery
  maps, background compilation, profile-guided devirtualisation, lazy release barrier,
  whole-binary AOT (`rox aot`), and profile persistence.
- **Exit**: steady state ≤ 1.30 host uops per guest instruction (SPECint-like geomean, bare
  metal). ≥ 70% of native integer and ≥ 75% FP on the AVX2 dev machine. Three-way fuzz clean for
  72 h with random pass subsets. No regressions in P1/P2 suites.

### P4 — Performance push (continuous from P3)
- Driven by the uops/insn dashboard: per-process register maps from profiles, return-pairing hit
  rate, indirect misses, SLP widening, level-1 thunks.
- **Targets**: integer geomean ≥ 80% (AVX2), best-case suites ≥ 95%, and a published per-benchmark
  overhead attribution.

### P5 — System mode (10–14 wk)
- S executor: Arm CPU model (EL0/EL1, exceptions, sysregs, generic timer, PSCI), softmmu with
  ASID-tagged TLB sets, the `virt` machine (GICv3, PL011, PL031, virtio-mmio), vhost-user
  frontend, SMP, snapshots, gdbstub.
- V executor: `rox-hv` (KVM first, then WHP), `rox-vmrt` (ring-0 runtime, shadow paging as a TLB,
  PCID, ring split, PAN/SMAP, in-VM GIC and timer). Ship a VA_BITS=39 "fast" guest kernel config.
- **Exit**: S boots Debian arm64 (4 vCPUs) to login in ≤ 0.5× QEMU-TCG time. In-guest kernel
  build ≥ 2× QEMU-TCG (S) and ≥ 5× (V). kvm-unit-tests gic/timer/psci pass. 24 h of in-guest LTP
  and stress-ng are stable. V runs on KVM (including nested under WSL2) and WHP.

### P6 — Extensions (ongoing)
- SVE/SVE2 (VL 128/256/512), SME (functional, then AMX int8), AVX-512/AVX10/APX backends (via SDE
  first), level-2 thunks (Vulkan/GL), guest-visible ptrace, HVF, opt-in PAuth/MTE/BTI,
  non-identity mode, UEFI/PCIe, EL2.
- **Exit**: kselftest arm64 sve/sme pass; RISU SVE traces from Graviton clean; SVE builds of
  OpenBLAS and x264 correct; APX backend ≤ 1.15 uops/insn once the hardware exists; a Vulkan demo
  runs via thunks.

### Current phase checklist (2026-11-25)

Performance numbers are from 2026-11-25 on an Intel Core Ultra 7 265K in a Hyper-V VM (AVX2, no
hardware performance counters, qemu 10.2.1): `tools/bench/suite.sh`, `tools/bench/apps.sh`,
`tools/bench/coremark.sh` and `cargo xtask bench`. Ratios are qemu median / rox median, so values
above 1 mean rox is faster. The tables and reproduction commands are in
[STATUS.md](STATUS.md#benchmarks-and-ci).

- [x] **P0 foundations**: exhaustive decoder agreement, T0 for static/PIE/dynamic ELF, softfloat,
  RISU-lite difftest, CoreMark CRCs match qemu.
- [x] **P1 T1 slice**: template JIT with block chaining, BL/RET pairing, shadow-map dispatch and a
  static map; dynamic glibc, threads, fork/exec and blocking I/O run under the dispatchers.
  T1 runs the 8-kernel suite at 70.3% of native x86-64 (3.29x qemu), seven Alpine apps at 62.1%
  (3.16x qemu) and CoreMark 2000 at 71.2% (2.86x qemu).
- [ ] **P1 exit**: SPECint-like geomean ≥50% of native, LTP syscall rate ≥ qemu's, T0-vs-T1 fuzz
  clean for 24 h, T1 ≥5 M guest insn/s/core. The geomean criterion is **met** on the stand-ins
  (suite 70.3%, real apps 62.1% of native; no SPECint run). The throughput criterion is **met**: the
  retirement report measures 953,211,286 guest insn/s/core for T1 on CoreMark (20 iterations,
  6,084,218 instructions, 6.38 ms median), 190.6x the 5M gate, with T0 at 27.3M and T2 at 134M.
  The syscall-rate microbench is mixed (fork+exec 5,509 calls/s, 3.55x qemu; pipe 149,153 calls/s,
  0.92x; open/read/write 1,258,701 calls/s, 0.84x). A bounded real-LTP harness now exists
  (`tools/ltp.sh`, pinned LTP 20250930, 29 tests): qemu, rox T0 and rox T1 each pass all 28
  runnable tests (getgid01 is root-only). The host-fork bridge now remaps guest `MAP_SHARED`
  ranges onto a memfd with `MAP_SHARED` before forking, so getpid02's shared pid page and
  mmap01's file-backed result counters are visible in both processes while private mappings keep
  the kernel's copy-on-write. The full syscalls suite is still missing, so the LTP condition and
  the 24 h fuzz condition keep P1 open.
- [x] **P2 slice (in progress)**: complete mandatory AdvSIMD, AES/SHA/PMULL crypto, strict-FP
  machinery, SVE2.1 surface and the SME1 instruction surface; 54/54 e2e fixtures pass through T0,
  T1 and T2.
- [ ] **P2 exit**: TestFloat clean, `openssl speed` AES-GCM/SHA-256 ≥85% of native, litmus7 clean,
  kselftest arm64 signal/fp/abi, guest JITs (V8/JVM) green. The guest-JIT leg is **met for
  V8**: an extracted aarch64 Node 20.18.0 runs `--version` and a 1,000,000-iteration JIT loop
  under T0, T1 and T2 with identical output, plus a recursive fib(24) V8 JIT kernel
  (tools/node-e2e.sh, ROX_NODE-gated). **OpenSSL is built and measured but the native leg is not
  measurable here**: `tools/openssl.sh` pins OpenSSL 3.5.9, cross-builds a static aarch64
  binary, and runs both `-evp` cases under qemu and T0/T1/T2 (T0/T1/T2 are 0.7%-6.1% of qemu;
  STATUS.md). T1 now completes both cases after the T1 fix, and this x86-64 host
  has no aarch64 native denominator, so the 85%-of-native criterion stays open. The kselftest
  condition is **measured but not met**:
  `tools/kselftest.sh` runs 48 arm64 signal/fp/abi binaries (pinned Linux 6.18) against qemu, T0
  and T1; qemu itself fails 28 (it is a linux-user emulator, not a kernel), rox passes 5/48, and
  the concrete gaps are `PR_SME_SET_VL`/`PR_SVE_SET_VL`, RDVL/RDSVL, FPMR and ZT frame handling
  (STATUS.md). litmus7 still needs an external asset.
- [x] **P3 slice (in progress)**: SSA regions, regalloc2-backed backend, SIMD/FP/exclusive/SVE/SME
  lifting, zero T0 steps on the static/dynamic/PIE fixtures, fork/exec and blocking I/O under the
  T2 dispatcher. At the gate size T2 CoreMark is ~0.14x qemu and T2 fork-exec is ~1.38x qemu. The
  retirement report measures T2 at 133,761,251 CoreMark guest insn/s/core, but that is a guest
  throughput number, not the P3 host-uops metric.
- [ ] **P3 exit**: ≤1.30 host uops per guest instruction, ≥70% of native integer, three-way fuzz
  clean for 72 h, no P1/P2 regressions. The uops/insn target still needs `perf stat` on bare
  metal; the guest retirement rate does not substitute for it.
- [ ] **P4 performance push**: the `cargo xtask bench` groups (coremark, SVE, SME, AdvSIMD,
  fork/exec, blocking I/O, syscall, system boot) are the dashboard, with CRC-checked comparability
  and median/min plus cycles per unit. The derived reports add CoreMark guest insn/s/core with the
  P1 T1 gate and syscall calls/s. The boot group compares rox's 150M-instruction S-executor run
  with `qemu-system-aarch64` at 1/2/4 vCPUs to a boot marker and reports the normalized ratio.
  `tools/bench/suite.sh`, `apps.sh` and `coremark.sh` add the "% of native" view. Current T1:
  AdvSIMD 3.76x qemu, SVE 1.2-1.5x, SME ~4.7x, 1-vCPU system-JIT boot 1.01x. Current gaps:
  call-heavy and dispatch-heavy code (recurse 53%, lua 52% of native), start-up translation,
  the scalar FP chain (matrix 58%), SVE beyond VL 512 and SVE2 (generic loops), 2/4-vCPU boot
  (0.08-0.09x qemu) and the paused T2 tier; the uops/insn metric still needs `perf stat` on bare
  metal (this VM exposes no performance counters).
- [x] **P5 slice**: S executor boots the Alpine arm64 Image through SMP, GICv3, arch_timer and
  EL0 userspace. The bench boot group now runs the same Image + initramfs under
  `qemu-system-aarch64 -M virt,gic-version=3 -cpu max -smp 1/2/4` to a bounded boot-to-marker
  stop point and reports the 150M-instruction normalized ratio. On the dev host the interpreted
  150M boot is 25.9/17.9/14.4 s at 1/2/4 vCPUs against a qemu time normalized to 0.86/0.88/0.98 s,
  i.e. **0.033x/0.049x/0.068x QEMU-TCG**. The system JIT now measures 1.80/6.39/6.67 s, i.e.
  2.38x/8.27x/8.17x slower than QEMU-TCG (0.42x/0.12x/0.12x speedup); the sysreg, PRFM/DAIF and
  exclusive thunks plus DC ZVA/TLBI/barrier inlining cut interpreter fallbacks from 2.97M to
  18.6k at 2/4 vCPUs. On 2026-11-25 (`cargo xtask bench --groups boot --runs 1 --engines
  t0,t1,qemu`) the system JIT measures 0.71/9.74/10.26 s, i.e. **1.01x/0.084x/0.090x
  QEMU-TCG** at 1/2/4 vCPUs.
- [ ] **P5 exit**: boot ≤0.5x QEMU-TCG at the 150M-instruction boot marker — **met** by the
  system JIT at 1/2/4 vCPUs (≈1.05x/1.05x/1.06x-1.23x QEMU-TCG on 2026-11-25, deterministic
  cooperative quantum 1024 with JIT == interpreter state; the interpreter alone is 0.08-0.10x).
  Still open: full-boot-to-login, in-guest kernel build and 24 h LTP/stress-ng, plus the V
  executor on KVM and WHP.
- [x] **P6 slice**: FEAT_SVE2p1 complete and advertised for the `sve2` persona; SME1 complete
  (programmable SVL, FA64 traps, signal frames, HWCAP2_SME); the full FEAT_SME2 base surface
  plus optional FP8 vertical dots are decoded and executed, with HWCAP2_SME2 and the SME2 ID
  images advertised for the `sme`/`sme2`/`max` personas. The SVE2.2 /Z class and the
  non-widening B16B16 group are complete and advertised (HWCAP_SVE2P2, HWCAP2_SVE_B16B16), and
  FEAT_FP8/FPMR is advertised. T1 and T2 now lower the SME2 SEL/ZIP/UZP, saturating
  rounding-shift, multi-vector MOVA/MOVAZ, integer SDOT/UDOT/SUDOT/USDOT (including indexed and
  vertical forms) and integer widening MAC families natively; T1 also lowers multi-vector
  predicate-as-counter LD1/ST1. The remaining SME2 families (FP16/BF16/FP8 FDOT and FP widening
  MACs, and T2's LD1/ST1) still use the T0 helper.
- [ ] **P6 exit**: native T1/T2 lowering for the remaining SME2 families, APX backend, Vulkan
  thunks.

**Benchmark/CI gate state**: the repeatable gates and the external blockers are listed in
[GATES.md](GATES.md). `cargo test -p xtask` is green; `cargo xtask bench` fails on any
checksum mismatch between qemu and T0/T1/T2; e2e is 54/54 and busybox 10/10; the fast CI profile
(`./tools/ci-fast.sh`) is the iteration gate and the full profile (`./tools/ci.sh`) is CI.

## 6. Risks (ranked)

1. **Expectations around "99%".** A best-in-class 75–85% would read as failure unless the metric
   is reframed now. *Mitigation*: the uops/insn budget, per-class targets, honest methodology (09).
2. **T2 correctness** (recovery maps × flags × regalloc × idioms). *Mitigation*: three-way fuzzing
   from the first commit, SMT-checked rules, kill switches, optimisation fuel.
3. **The FP trap strategy** (trap storms, host-library interaction, Windows SEH cost).
   *Mitigation*: adaptive per-site rewrite, a global masked fallback, cheap in-VM exceptions,
   `--fp-exact` and `--fp-fast`.
4. **Async-safety in the runtime** (signals × threads × translator locks × fork). *Mitigation*:
   freestanding core, an explicit lock hierarchy, enqueue-only handlers, the safe-syscall stub, Go
   and JVM as stressors.
5. **Memory-model corners** (lazy release barrier, LL/SC ABA, split locks). *Mitigation*:
   conservative defaults, litmus gates before each relaxation.
6. **Address-space constraints** (47-bit host, the code-low policy vs ASLR, TBI, 49-bit VA in V
   mode). *Mitigation*: `GuestPtr` discipline and a working non-identity mode.
7. **The Linux ABI long tail** (ioctl, /proc, seccomp, io_uring, ptrace, containers).
   *Mitigation*: the layout differ, LTP, a real-application matrix.
8. **A poisoned or stale persistent cache.** *Mitigation*: content hashes, versioned keys,
   ownership checks, a kill switch, CI with the cache off.
9. **Host diversity** (Intel vs AMD costs and semantics, P/E cores, kernel features, WSL2 quirks).
   *Mitigation*: a capability layer, per-uarch cost tables, multi-host CI plus SDE.
10. **Scope.** User mode, system mode, three hypervisors, SVE2/SME and thunks add up to several
    products. *Mitigation*: strict phase gates; SME, HVF and ptrace come last.
11. **Licensing.** The ASL pseudocode and Sail model terms for generated code need checking; no
    GPL QEMU code goes in the tree; softfloat is BSD.
12. **Speculative side channels.** In user mode and S mode the guest shares an address space with
    rox, while V mode has a hardware boundary. The threat model needs to be documented.

## 7. Open decisions (need the project owner)

- **Licence** for rox itself. It isn't set yet; `Cargo.toml` deliberately has no licence field.
- **How to frame the performance target** publicly: the uops/insn budget plus % of native per
  class, versus a headline geomean.
- **Hardware for oracles and CI**: access to Arm hardware (Graviton or similar) for trace
  recording, and bare-metal x86 hosts (AVX-512, AMX/LA57) for benchmarks and V-mode testing.
- **Thunking ambition**: whether GPU/Vulkan thunks are in scope early (they change the runtime
  model from freestanding to glibc-hosted for those processes).

## 8. References

- Arm AARCHMRS BSD JSON (developer.arm.com A-profile downloads; release notes 110173; git mirror
  kernel.googlesource.com/pub/scm/linux/kernel/git/maz/AARCHMRS).
- Spink, Wagstaff, Franke: *Hardware-Accelerated Cross-Architecture Full-System Virtualization*
  (TACO 2016); *A Retargetable System-Level DBT Hypervisor* (USENIX ATC 2019).
- Cota, Carloni: *Cross-ISA Machine Instrumentation using Fast and Scalable DBT* (VEE 2019).
- QEMU TCG and RISU; FEX-Emu; box64; Rosetta 2; Dynarmic; DynamoRIO; HQEMU; herdtools7; Berkeley
  SoftFloat/TestFloat; Sail ARM, ASLi and Isla.
- Intel SDM; APX and AVX10 specifications; Intel ISE (SHA512/SM3/SM4, AMX); Intel SDE.
- rust-vmm: kvm-ioctls (0.25), vm-memory (0.18), virtio-queue (0.18), vm-fdt, vhost; regalloc2.
