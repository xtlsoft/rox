# rox (Arm Over X86) — Independent Design Memo

Status: scratch design memo, independent opinion, no code. Date: 2026-11-22.
Conventions: `[VERIFY]` marks a fact I believe but that must be checked before it is relied on
(ISA availability per CPU generation, kernel behaviour, third-party project internals).
`[MEASURE]` marks a number that is my estimate and must be replaced by a measurement.
Guest = AArch64, host = x86-64. "uop" counts are fused-domain estimates for Intel P-cores.

Facts measured on the dev machine while writing (raw CPUID inside WSL2, kernel 6.6.87):
- Present: AVX2, FMA, F16C, BMI1/2, ADX, LZCNT, MOVBE, AES, PCLMULQDQ, VAES, VPCLMULQDQ, GFNI,
  SHA-NI, **SHA512, SM3, SM4**, AVX-VNNI, AVX-VNNI-INT8/INT16, AVX-IFMA, AVX-NE-CONVERT,
  CMPCCXADD, WAITPKG, SERIALIZE, FSGSBASE, RDPID, FSRM, CPUID bits for CET_SS and CET_IBT.
- Absent: AVX-512, AVX10, APX, AMX, LAM, RTM/TSX, LA57, bus-lock-detect. 48-bit VA, 46-bit PA.
- `/proc/cpuinfo` on this 6.6 kernel does NOT list sha512/sm3/sm4/avx_ifma/cmpccxadd even though
  CPUID reports them. Consequence: **feature detection must be raw CPUID + XGETBV, never
  /proc/cpuinfo or `is_x86_feature_detected!` alone** (std_detect lags new features too).
- `vm.mmap_min_addr` = 65536; page size 4K; `/dev/kvm` present (nested under Hyper-V).

---------------------------------------------------------------------------------------------

## 0. Framing: what "99% of native" can and cannot mean

No general-purpose DBT has reached 99% of native. Reference points (all approximate, [VERIFY]):
Rosetta 2 ~70-80% on CPU-bound code *with* two hardware assists (TSO mode, extra flag bits);
FEX/box64 ~40-70% on integer code; QEMU TCG 10-20% (integer) and 3-10% (FP, softfloat);
Captive reported 2.2x (int) and 6.5x (FP) over QEMU system mode; HQEMU ~2.5-4x over TCG.

The honest target structure for rox is therefore a *budget*, not a slogan:

| Class of time                                   | Achievable | Why                                      |
|-------------------------------------------------|-----------:|------------------------------------------|
| Host-native work (syscalls, thunked libs, I/O)  |     ~100%  | It *is* native                           |
| Crypto / memcpy-like kernels (ISA-accelerated)  |   90-110%  | 1:1 or better mappings exist             |
| NEON-heavy loops (AVX2 host)                    |    75-95%  | mostly 1:1; a few 3-6 uop outliers       |
| Scalar FP loops                                 |    80-95%  | NaN/FMIN/convert fixups are the tax      |
| Integer, loop-dominated (tier 2)                |    80-92%  | register pressure, flags, 2-operand form |
| Integer, call/indirect-heavy (C++, interpreters)|    55-80%  | indirect branch translation is the tax   |
| Cold/startup code (tier 1 + translation time)   |    20-50%  | amortized by persistent cache            |

A realistic geomean on SPECint-rate-like code is 75-85% on an AVX2/non-APX host and perhaps
85-90% on an APX+AVX10 host, *if* everything in this memo is executed well [MEASURE]. I would
write the project goal as: "expansion ratio <= 1.25 host uops per guest instruction on hot
paths, zero steady-state translation, zero avoidable memory-model fences".

The single most useful engineering metric is **dynamic host uops retired per guest instruction
retired** (and its sibling, host branch mispredicts per guest branch). Native x86 code built
from the same source retires roughly 0.9-1.1x the instruction count of the AArch64 build, so a
steady-state ratio of 1.2 is about 80-85% of native, and every 0.01 is visible. Build the
tooling to measure this ratio per guest opcode class from day one (section 11).

Structural asymmetries of this direction (expanded in section 12):
- For us: TSO host (no fences for ordinary accesses), fixed-width guest decode (static
  discovery and AOT are tractable), explicit guest I-cache maintenance (cheap SMC detection),
  x86 memory operands and rich addressing modes (absorb register spills), guest flags are
  written only by S-suffixed instructions (few producers).
- Against us: 31+SP guest GPRs onto 15 usable host GPRs, 32 guest vector registers onto 16,
  3-operand non-destructive guest onto 2-operand destructive host, **host instructions clobber
  flags that the guest considers live** (the mirror image of the classic x86-on-ARM flags
  problem), FP default-NaN/min/max/convert semantics differ, SVE predicates and SME on a host
  without AVX-512/AMX, 64-bit guest immediates (ADRP, return addresses) on a host with 32-bit
  immediates, guest TBI (top-byte-ignore) on a host that faults on non-canonical addresses.

---------------------------------------------------------------------------------------------

## 1. Translation architecture

### 1.1 Recommendation in one paragraph

Three execution engines sharing one decoder and one semantic source of truth:
(T0) a **reference interpreter** that is never a performance tier (oracle, fallback, single
step, rare system instructions); (T1) a **single-pass template JIT** over extended basic
blocks with a static register map, tuned for compile speed (>= 5 M guest insns/s/core) and
"honest" code (1.6-2.0 uops/insn); (T2) a **custom SSA region compiler** run on background
threads over hot loops/functions with real register allocation and DBT-specific optimization
(target 1.15-1.3 uops/insn); plus (AOT) the T2 pipeline run ahead of time over whole ELF text
sections into a **persistent, mmap-able, position-independent code cache**. No LLVM and no
Cranelift on the execution path; `regalloc2` (the allocator crate, independent of Cranelift)
is a reasonable thing to reuse inside T2. All x86 encoding is done by our own table-driven
assembler (APX/EVEX/REX2 control is required; third-party encoders can be test oracles).

### 1.2 Why no "interpreter tier", and why T1 must exist anyway

- AArch64 decode is a 32-bit load plus a few masked compares; a template JIT costs roughly
  100-300 ns per guest instruction [MEASURE]. An interpreter costs 20-60 host insns per guest
  insn *every* execution. Break-even is at about the 3rd-10th execution of a block, so a
  profiling interpreter tier (JVM/JS style) is a net loss here. Guest code is already
  optimized machine code, not bytecode that needs type feedback.
- T1 is still mandatory even with AOT: JIT-generated guest code (V8, LuaJIT, .NET, Java),
  dlopen'd objects without a cache entry, self-modifying code, and the first run of anything.
  Guest JITs are also where compile latency matters most (V8 emits and executes megabytes of
  short-lived code); T1 speed is what makes browsers usable.
- T0 is the semantic oracle: the *same* instruction-semantics definitions should generate the
  interpreter and feed the T2 lifter (section 1.5), so differential testing T0 vs T1 vs T2 is
  meaningful. T0 is also the deopt target for "I cannot reconstruct state here" and executes
  one-off instructions (system registers, MMIO-faulting loads/stores in system mode).

### 1.3 Unit of translation

- **T1: extended basic block (EBB)** — single entry, multiple exits. Follow fallthrough of
  conditional branches and (bounded) unconditional direct branches; stop at indirect branch,
  SVC/exception-generating instruction, ~64-128 instructions, or (system mode) the end of the
  guest page. Decode the whole EBB first (it is nearly free), then run two cheap passes over
  the decoded array before emitting: backward flag-liveness, and forward pair-fusion marking
  (cmp+b.cond, cmp+csel, cmp+ccmp chains, adrp+add/ldr, movz+movk*, aese+aesmc, ldp/stp frame
  idioms, tst+b, adds+adcs chains). This "decode-ahead" is where T1 gets most of its quality.
- **T2: region** = a single-entry subgraph of hot EBBs, loops included, grown along profiled
  edges; a whole guest function when BL/RET structure is evident and it is small enough.
  Side exits carry compensation code that writes back guest state. Do not form traces
  (NET/LEI-style): traces duplicate tails and handle guest loops with internal control flow
  badly; guest code is already laid out by a compiler, so regions over the *static* CFG
  filtered by profile capture the same benefit without tail duplication.
- **AOT: function/compilation-unit granularity** using symbol tables, `.eh_frame` FDE ranges,
  BL targets and prologue patterns for function starts. Because AArch64 instructions are
  4-byte aligned, "decode everything in every executable section" is *sound as discovery*
  (literal pools decode to garbage that is never entered; wasted work, not wrong code).
  Indirect-branch targets that AOT did not predict fall back to T1 at run time.

### 1.4 IR design (T2/AOT)

SSA with block parameters (no phi nodes), typed values (`i8..i64`, `f16/f32/f64`, `v128`,
`v256`, `v512`, `pred` with a compile-time-known SVE VL, `flags`), and three properties that
generic compiler IRs do not give you:

1. **Guest-semantic-rich opcodes, lowered late.** Keep `AddS`, `Adc`, `Ccmp`, `Csel/Csinc`,
   `Ubfx/Bfi`, `FMinNm`, `FcvtZs`, `Tbl`, `AesE`, `Sha256H`, `Uzp/Zip`, `Sqrdmulh`, `Whilelo`
   as single nodes with exact ARM semantics. The x86 selector pattern-matches *trees of these*
   to host idioms (AESE+AESMC -> AESENC; Ccmp chains -> APX CCMP or setcc/and networks).
   Lowering to RISC-like micro-ops early (TCG style) destroys exactly the information needed.
2. **Flags are SSA values with a producer kind.** A `flags` value records how it was made
   (`sub`, `add`, `logic`, `fcmp`, `ccmp`, `explicit`). The selector decides per value whether
   it lives in host EFLAGS (and in which carry polarity), is *re-materialized* by re-issuing
   the compare next to its consumer, or is spilled to a byte pair. Section 3.
3. **Every guest-visible side effect and every faulting operation carries a recovery map**
   (guest register -> host location/constant/"recompute by expression", plus guest PC).
   Guest registers are promoted to SSA freely; nothing is stored to the in-memory guest
   context except on exits. Ordering rule: stores to guest memory and faulting operations are
   never reordered across each other; everything else is fair game. Section 5.4.

Other IR notes:
- Model guest memory as one alias class plus distinct classes for guest-context fields;
  never forward guest loads across guest stores unless addresses are provably equal/disjoint
  (same base register + constant offsets is the 95% case: prologue/epilogue pairs).
- Represent "value is zero-extended from 32 bits" and "upper 64/192 bits of vector are zero"
  as inferred facts on values; W-register writes and scalar FP writes zero-extend on ARM and
  the selector needs these facts to avoid redundant `mov r32,r32` / `vmovq`.
- SVE vectors are fixed-size in the IR because rox fixes VL at process/VM start (section 7).

### 1.5 One semantic source of truth

Write instruction semantics once in a small Rust-embedded DSL (or generate from ASL, section
11) that expands to: the T0 interpreter, the T2 lifter, and the symbolic model used by the
verifier. T1 templates are hand-written x86 (they are the performance-critical artifact) and
are *checked against* the DSL semantics by exhaustive/randomized differential tests and,
for integer/bit-vector instructions, by SMT equivalence proofs over the template (section 11).
A typical design hand-writes three inconsistent implementations and spends years on the diffs.

### 1.6 Why not Cranelift / LLVM

- **Cranelift**: no first-class flags values (it matches icmp+branch only), at most one pinned
  register, wasm-shaped SIMD (no AES/SHA/CLMUL/GFNI/ternlog/k-mask vocabulary), no patchable
  chain jumps or inline caches, no per-instruction recovery maps tied to host fault PCs,
  compile cost ~1-3 us per instruction (10x too slow for T1, and its output is not better than
  a DBT-specific T2). APX/AVX10 coverage [VERIFY] lags. Reuse `regalloc2` only.
- **LLVM**: milliseconds per function, enormous dependency, and its optimizations fight the
  precise-state requirement (statepoints/stackmaps at every load/store pin everything).
  HQEMU's gains came mostly from fixing TCG's weaknesses (softfloat, no regalloc across
  blocks), which a good custom T2 fixes directly. Use LLVM/Z3 *offline* only: to
  superoptimize/verify template rules, never in the product path. Optional later experiment:
  an offline "AOT-max" mode that lifts whole functions to LLVM IR for hot libraries; treat it
  as research, behind the same cache format.
- Evidence from the field: box64 (no IR, per-instruction emitters with multi-pass flag
  analysis) is competitive with FEX (SSA IR), and Rosetta 2 is essentially a careful
  instruction-wise translator with a fixed register map. Mapping quality and runtime
  mechanisms (chaining, returns, memory model) dominate generic optimization. The reason rox
  needs a real T2 anyway is specific to this direction: the register deficit.

### 1.7 Budgets

| Tier | Compile cost / guest insn | Code quality (uops/insn) | Bytes/insn | Trigger                     |
|------|---------------------------|--------------------------|-----------:|-----------------------------|
| T0   | 0                         | 30-60 (interpreted)      | 0          | oracle/fallback only        |
| T1   | 100-300 ns                | 1.6-2.0                  | 6-9        | first execution             |
| T2   | 3-10 us (background)      | 1.15-1.3                 | 5-7        | ~2k back-edges / ~1k entries|
| AOT  | 20-100 us (offline)       | 1.1-1.25                 | 5-7        | install / idle / first run  |

All numbers [MEASURE]. T1 should be simple enough that translation of a 50 MB guest binary's
hot 5% is not noticeable; T2 must never block the guest thread (install by patching the T1
block's entry jump). Tier-up counters live on back-edges and function entries only; prefer
supplementing with sampling (timer signal -> host PC -> block) so T1 code carries no counter
on straight-line blocks.

### 1.8 Persistent cache (design it in from the start)

- Key: (content hash of the mapped guest text range — use ELF build-id as a fast path but
  verify hash, translator version, host feature vector, guest config: VL, TBI mode, FP
  strictness mode, page size). Position-independent output with relocations against
  {guest load bias, runtime helper table, code-cache-relative}; file is mmap'ed
  `PROT_READ|PROT_EXEC`, shared across processes by the page cache.
- Store T2 output *and* profile summaries (hot edges, indirect-branch target sets, observed
  TBI/alignment/NaN behaviour) so the next run or an idle-time daemon can re-optimize.
- Guest JIT code is never cached (content-addressed caching of tiny hot JIT stubs is a
  possible later refinement).
- Security: the cache is executable content; per-user directory, verify hash on load, never
  trust a cache file writable by another principal.

---------------------------------------------------------------------------------------------

## 2. Register mapping

### 2.1 Host GPR budget on a non-APX host (16 GPRs)

| Host reg        | Role                                                                          |
|-----------------|-------------------------------------------------------------------------------|
| RSP             | **Host stack. Never the guest SP.** (see below)                                |
| RBP             | Pinned pointer to `CpuState`, biased +128 so 32 x 8-byte slots fit in disp8   |
| RAX, RCX, RDX   | Scratch: mul/div, cmpxchg, lahf/seto flag save, jrcxz, helper args            |
| RBX, RSI, RDI, R8-R15 (11) | T1: static home of the 11 hottest guest GPRs; T2: allocatable      |

Why guest SP must not be host RSP (a tempting "obvious" choice):
1. Return prediction needs host CALL/RET (section 5.3), which push/pop host return addresses;
   on AArch64 BL pushes nothing, so the two stacks cannot coincide.
2. Windows delivers exceptions (SEH/VEH) *on the current RSP*; POSIX signals do too unless
   every handler is SA_ONSTACK. A host fault frame written into guest stack memory is a
   correctness bug waiting for the first guest that keeps data below SP.
3. Rust runtime helpers need an ABI-conforming stack; switching RSP on every helper call is
   slower than never moving it.
4. CET shadow stacks only stay consistent if RSP-relative CALL/RET pairing is undisturbed.
Cost of the decision: SP-relative guest accesses use an ordinary base register. Negligible.

Why RBP for the state pointer: `[rbp+disp8]` needs no SIB and no REX.B, and RBP always needs a
displacement anyway. Constant-displacement accesses off a stable base are also the pattern
that modern memory renaming (Zen 2+ "memfile", Golden Cove+ zero-latency forwarding) handles
best [VERIFY which bases qualify per uarch]; this makes memory-resident guest registers much
cheaper than the classic "store-forward = 5 cycles" assumption.

### 2.2 T1: static map, chosen by data, parametric per process

- Start with {SP, x0-x4, x8, x19-x21, x29} in host registers [MEASURE with a dynamic
  register-use histogram over the benchmark corpus; do not guess]. x30 lives in memory:
  BL writes it with one `mov qword [rbp+x30], imm32` (fused, given the low-address trick
  in 2.4) and RET loads it into RCX for the landing-pad check (5.3). If strict-flags
  return checks prove hot, promote x30 to a host register [MEASURE].
- Make the map a **per-process parameter** (T1 templates are parametric in it anyway, and it
  is part of the cache key). Go binaries (g in x28, args in x0-x15, x26/x27 special), Android
  ART code (x19 = thread, x20 = marking register) and C/C++ have different hot sets. Pick the
  map from cache metadata/profile at startup; this is a cheap 2-5% that static-map designs
  leave on the table.
- Memory-resident guest registers are used as x86 memory operands directly
  (`add rbx, [rbp+0x38]` is one fused uop). T1 never loads-then-operates.
- The static map is also the **inter-unit calling convention**: every block/region entry and
  exit conforms to it, so chaining never shuffles registers.

### 2.3 T2: real allocation inside regions

All 14 non-pinned GPRs are allocatable (RAX/RCX/RDX with fixed-use constraints). Region entry
and side exits conform to the T1 map; inside, live ranges are split at loop boundaries and
guest registers that are not touched in a loop simply stay in memory at zero cost. Prefer an
SSA linear-scan/backtracking allocator with fixed-register constraints and memory-operand
folding of spilled *uses* (`regalloc2` supports reuse-input and fixed constraints; fold spills
into ModRM in a post-pass). The measurable goal: no reload inside innermost loops with <= 14
live integer values, which covers the large majority of hot loops [MEASURE].

### 2.4 The low-address trick for 64-bit immediates (cheap, large, non-obvious)

AArch64 code materializes addresses with ADRP+ADD/LDR and BL writes a return address; on x86
a 64-bit constant is a 10-byte `movabs` and cannot be an immediate operand or displacement.
In user mode **rox controls the address-space layout**: load guest executables/DSOs (they are
almost always PIE/PIC) below 1 GiB (the code zone of 4.1), and small data below 2 GiB where possible. Then:
- ADRP/ADR results and return addresses are `mov r32, imm32` (5 bytes) or immediates in
  `cmp`/`mov [mem], imm32`;
- `adrp x0, sym; ldr x1, [x0, #lo]` folds to a single load with an absolute disp32;
- `adrp+add` folds into the displacement of the *using* instruction's addressing mode;
- jump-table dispatch (`adr; ldrb/ldrh/ldrsw [tbl, idx]; add; br`) folds to x86-style
  table jumps with constant bases.
Fall back to 64-bit forms when a mapping lands high (non-PIE with high link address, guest
`mmap(MAP_FIXED)`, huge binaries). The translator asks "does this constant fit simm32/uimm32"
per site, so correctness never depends on the trick.

### 2.5 Integer selection cheat sheet (non-APX)

| AArch64                                  | x86-64                                               |
|------------------------------------------|------------------------------------------------------|
| `add xd,xn,xm` / `add xd,xn,#i` / `sub #i`| `lea` (3-operand, flag-free)                         |
| `add xd,xn,xm,lsl #0..3`                 | `lea rd,[rn+rm*2^s]`                                 |
| `sub xd,xn,xm`                           | `mov rd,rn; sub rd,rm` (flags dead) / `not t; lea rd,[rn+t+1]` (flags live) |
| `and/orr/eor xd,xn,xm`                   | `mov`+op, or op in place when d==n or d==m           |
| `bic` / `orn` / `eon`                    | `andn` / `not`+`or` / `xor`+`not`                    |
| `lslv/lsrv/asrv`, shift-imm, `ror #i`    | `shlx/shrx/sarx` (also for imm when flags live), `rorx` |
| `ubfx/sbfx/bfi/bfxil/ubfiz`              | `movzx/movsx`, `shr+and`, `bzhi`, `pext/pdep` for bfi-like merges |
| `extr xd,xn,xm,#lsb`                     | `shrd` (or `rorx` when n==m)                         |
| `clz` / `rbit;clz` / `rev`               | `lzcnt` / `tzcnt` (fuse!) / `bswap`                  |
| `rbit` alone                             | GFNI: `vmovq; gf2p8affineqb; vmovq; bswap` (4 uops)  |
| `fmov d,x; cnt; addv; fmov w,s`          | `popcnt` (idiom; ARM has no scalar popcount)         |
| `madd/msub`, `umulh/smulh`, `umull/smull`| `imul`+`lea/sub`, `mulx` (flag-free), `mov r32`/`movsxd`+`imul` |
| `udiv/sdiv` (no trap; x/0 = 0)           | `test; jz` + `div/idiv`; -1 divisor -> `neg`         |
| `sdiv q,a,b; msub r,q,b,a`               | one `idiv` (quotient+remainder) (fuse!)              |
| `csel` / `cset` / `csetm` / `cinc`       | `cmovcc` / `setcc`+`movzx` / `sbb r,r` or `setcc;neg` / `adc r,0`-family or `setcc;add` |
| W-register write                         | 32-bit op (implicit zero-extension matches exactly)  |
| `[xn, wm, sxtw #s]`                      | `movsxd t,rm_d` + SIB (skip when index known extended)|
| pre/post-index writeback                 | access, then `lea base,[base+imm]` (order matters for precise faults) |
| `ldp/stp`                                | two loads/stores; load into temps first only if Rt aliases the base |

Rules that fall out: (a) never emit `xor r,r` to zero or `inc/dec/neg/and/or/xor/sub r,r` while
guest flags are live in EFLAGS — use `mov r32,0`, `lea`, BMI2; (b) prefer legacy registers
(RBX/RSI/RDI) for the registers most often used in 32-bit operations (saves REX bytes);
(c) track "known zero-extended from 32" facts to drop `mov r32,r32`.

### 2.6 Vector/FP registers

- Non-AVX-512 host: 16 XMM/YMM. T1 statically maps 13 guest V registers (start with v0-v7,
  v16-v20 [MEASURE]) and keeps XMM13-15 as scratch. Unmapped V registers are VEX memory
  operands (unaligned memory operands are legal under VEX). No pinned zero register:
  `vpxor x,x,x` is eliminated at rename.
- AVX-512/AVX10 host: 32 ZMM. Map v0-v28 statically, 3 scratch. Guest P0-P5 -> k1-k6, k7
  scratch (k0 cannot be a writemask); P6-P15 in memory.
- **VEX.128 writes zero bits 128+ of the host register, which is exactly the AArch64 rule
  "writing V zeroes the rest of Z".** Use VEX/EVEX encodings exclusively; never emit legacy
  SSE encodings in generated code.
- Scalar FP writes zero bits 127:64 on ARM but x86 scalar ops merge them from the first
  source. Policy: unary ops and conversions use a freshly zeroed scratch as the merge source
  (`vsqrtsd x0, xZ, x1`, `vcvtsi2sd x0, xZ, rax`: canonical result and no false dependency);
  binary ops inherit the upper bits of src1, so track a per-value "upper is zero" fact and
  insert `vmovq x,x` / `vmovss`-zeroing only when src1 is not known clean. Cleanliness is
  inductive (loads, fmov, converts and prior scalar results are clean), so the fixup is rare
  in T2 and "first scalar op per block" in T1.
- Build the Rust helper library's hot entry points VEX-encoded (`target_feature(enable=
  "avx")` multiversioning) so no `vzeroupper` is ever needed around helper calls; with 256-bit
  guest state live in YMM, `vzeroupper` would destroy it.

### 2.7 How APX changes the picture (design for it, do not depend on it)

- 32 GPRs: RSP + RBP + 3 scratch leaves 27 homes; all guest GPRs except ~4 cold ones live in
  registers in T1. The T2 allocator becomes almost trivial and T1 quality approaches T2.
- **NF (no-flags) forms** remove the flag-clobber problem of section 3 entirely: guest
  non-S instructions map to `{nf}` forms, so EFLAGS simply *is* guest NZCV between producers.
- **NDD** gives 3-operand forms: no `mov`+op pairs (rename slots saved, not latency).
- **CCMP/CTEST with default flag value** are semantically AArch64 CCMP (Intel copied it):
  `ccmp xn,xm,#nzcv,cond` -> `ccmp<cc'> {dfv=nzcv'} rn, rm` where cc' is the mapped condition
  and nzcv' is the immediate with C inverted under the sub-polarity convention (3.2).
- `setzucc` (zero-upper setcc) makes CSET one uop; `cfcmov` gives fault-suppressed
  conditional load/store; push2/pop2 are irrelevant given 2.1.
- Costs: REX2 (+1 byte) for r16-r31, 4-byte EVEX for NDD/NF forms (code size +10-15%
  [MEASURE]); r16-r31 are caller-saved in the SysV APX ABI, so helper calls spill more;
  XSAVE area grows by 128 bytes.
- Availability [VERIFY as of late 2026]: Intel Nova Lake (client) and Diamond Rapids (server)
  are the first APX + AVX10.2 parts; Panther Lake and Arrow Lake have neither; AMD has
  announced intent (x86 ecosystem advisory group) but Zen 5 has no APX and Zen 6 support is
  unconfirmed. AVX10.2 was re-specified in 2025 to require 512-bit vectors on all cores
  [VERIFY]. Conclusion: the *abstractions* (register-file description, "can this op preserve
  flags", 2- vs 3-operand selection) must be host-parametric from day one; APX itself is a
  phase-5 backend variant. The dev machine is the worst-case modern host, which is the right
  place to make the baseline strong.

### 2.8 `CpuState` layout sketch

```
            RBP-128 .. RBP+120 : x0..x30, sp          (disp8, 32 slots)
            RBP+128 ..         : pc, nzcv_spill(u16), fpcr, fpsr_sticky, mxcsr_shadow,
                                 tpidr_el0, tpidrro_el0, tpidr2_el0, svcr
            ...                : excl_addr, excl_val[2], excl_size        (LL/SC, 4.6)
            ...                : poll_page_ptr / pending_event, code_epoch
            ...                : helper table (call [rbp+disp32]), ibtc pointer + mask
            64-aligned         : z0..z31 (VL bytes each; v = low 128), p0..p15, ffr
            separate alloc     : ZA (VL x VL bytes), ZT0                  (SME, lazily)
```
Keep everything a translated instruction can touch within one or two pages of RBP; keep
cross-thread-written fields (pending_event) on a separate cache line from the register file.

---------------------------------------------------------------------------------------------

## 3. Condition flags

### 3.1 The problem is inverted relative to x86-on-ARM

On AArch64 only S-suffixed instructions (ADDS/SUBS/ANDS/BICS/ADCS/SBCS/CCMP/CCMN/FCMP/FCCMP,
plus MSR NZCV and a few v8.4/v8.5 oddities: CFINV, RMIF, SETF8/16, AXFLAG/XAFLAG) write flags,
and compilers interleave flag-neutral instructions between a compare and its consumer freely.
On x86 nearly every ALU instruction clobbers EFLAGS. So the work is not "compute flags
lazily"; it is **"keep the host from destroying flags the guest still considers live"**, plus
getting the carry polarity right. PF/AF, the bane of x86 guests, do not exist here.

### 3.2 Exact mapping and carry polarity

N<->SF, Z<->ZF, V<->OF always. Carry depends on the producer:

| Producer kind         | x86 op        | Relation      | Notes                                   |
|-----------------------|---------------|---------------|-----------------------------------------|
| SUBS/CMP/SBCS/NEGS    | `sub/cmp/sbb` | **C = NOT CF**| ARM C is "no borrow"                    |
| ADDS/CMN/ADCS         | `add/adc`     | C = CF        |                                         |
| ANDS/TST/BICS         | `and/test/andn`| C = CF = 0, V = OF = 0 | i.e. "add polarity"            |
| CMN #imm (imm != 0)   | `cmp r, -imm` | C = NOT CF    | identical NZCV; lets CMN join sub kind  |

Condition mapping (guest cond -> host cc):

| Guest | after sub-kind | after add/logic-kind                  |
|-------|----------------|----------------------------------------|
| EQ/NE | E/NE           | E/NE                                   |
| CS/HS | AE (NC)        | B (C)                                  |
| CC/LO | B (C)          | AE (NC)                                |
| HI    | A              | CF=1 and ZF=0: two tests (rare)        |
| LS    | BE             | CF=0 or ZF=1: two tests (rare)         |
| MI/PL | S/NS           | S/NS                                   |
| VS/VC | O/NO           | O/NO                                   |
| GE/LT/GT/LE | GE/L/G/LE | GE/L/G/LE                             |

With CMP as the producer (the overwhelming majority) all 14 conditions are one native jcc /
setcc / cmovcc, and `cmp+b.cond` becomes a macro-fused cmp+jcc: one uop, same as native.

Carry consumers:
- `adc/adcs` want C=CF: direct after add-kind; needs `cmc` after sub-kind.
- `sbc/sbcs`: ARM computes Rn + NOT(Rm) + C = Rn - Rm - (1-C). With sub-kind (CF = NOT C) that
  is exactly x86 `sbb`. So `adds;adcs;adcs` -> `add;adc;adc` and `subs;sbcs;sbcs` ->
  `sub;sbb;sbb` are 1:1 with *no* polarity fixups; only mixed chains pay a `cmc` (1 uop).
- `ngc` = `sbc` from zero. `cset cs/cc` -> `setae/setb`. `csetm cc` -> `sbb r,r`.
  `cinc xd,xn,cs` after add-kind -> `adc rd,0`; after sub-kind -> `sbb rd,-1`.

### 3.3 Representation policy

Inside one translation unit a flags value is a static fact: "(kind, operands) currently in
EFLAGS" or "saved". No dynamic lazy-flag state, no in-memory `cc_op`.

1. **Fuse** producer+consumer when adjacent or separated only by flag-preserving host code.
2. **Preserve**: translate interleaved guest instructions with flag-preserving host forms
   while flags are live: `lea` (add/sub-imm/shift-add), `mov r32,imm` (not `xor`), BMI2
   `shlx/shrx/sarx/rorx/mulx/pext/pdep` (note: `bzhi/andn/bextr/blsr/lzcnt/popcnt` DO write
   flags; `pext r,r,mask` is a flag-free AND), `not`, `bswap`, `movzx/movsx`, `cmovcc`,
   `setcc`, `xchg`, `jrcxz`, all loads/stores, all VEX SIMD.
   The clobbering set without APX is: and/or/xor (reg forms), sub reg-reg, neg, imul, shifts by
   CL without BMI2, lzcnt/tzcnt/popcnt, andn, bzhi, adc/sbb, cmpxchg/xadd.
3. **Re-materialize** (T2): duplicate/sink the `cmp` next to its consumer if its operands are
   still available; this is "lazy flags at compile time" and costs nothing at run time.
4. **Save** as a last resort: `lahf; seto al` (2 uops) into AX or `CpuState.nzcv_spill`;
   restore with `add al,0x7f; sahf` (2 uops) or consume from the image with `test ah,imm`.
5. APX host: rule 2 becomes "use `{nf}`" and rules 3-4 almost never fire.

Fixed-width decode-ahead makes **flag liveness** cheap even in T1: scan forward from each
producer along both arms of direct branches, bounded (e.g. 48 instructions / 4 blocks), until
all four flags are redefined (dead), read (live), or an unknown edge is reached. Cache the
4-bit live-in mask per guest block start. In compiled code flags are dead at >95% of block
ends [MEASURE]; the exceptions are 3-way compares (`cmp; b.eq; b.gt`) and bignum carry loops.

### 3.4 Boundary convention between translation units

- **Canonical form: guest NZCV lives in EFLAGS in sub-polarity (SF=N, ZF=Z, OF=V, CF=NOT C)
  at every unit boundary where the successor's live-in mask says it matters.** After CMP this
  costs nothing. A live-out C from an add-kind producer costs `cmc`; from a logic-kind
  producer `stc`. N/Z/V never need fixing for integer producers.
- Chaining jumps, the safepoint poll, tier-up counters and the return landing-pad check
  must be **flag-free** wherever flags may be live (`lea`+`jrcxz`, poll by load; section 5).
- Indirect branches through the lookup path (BR/BLR, return misses) cannot be flag-free
  (the lookup needs a range check), so they **park the flags in AX** first: `lahf; seto al`
  (2 uops, off the critical path). A block whose live-in mask is non-empty gets a separate
  *indirect entry* stub that restores EFLAGS from AX (`add al,0x7f; sahf`) and falls into
  the normal entry; such blocks are rare, so the image is almost never consumed.
  Price of strictness on a non-APX host: about +2 uops per guest indirect branch or return
  [MEASURE].
- Indirect edges cannot prove liveness. Offer an explicit **`abi-flags` mode** ("NZCV is dead
  across BL/BLR/RET", true for all compiler-generated AAPCS64 code) that swaps the flag-free
  sequences for the 1-uop flagful ones. Default strict; record in the persistent profile
  whether any block entered through an indirect edge ever had a non-empty flag live-in mask
  (a static property of the *target* block, so it is cheap to detect), and surface that to
  the user/AOT pass as evidence for enabling the mode per binary.

### 3.5 Specific instructions

- **CCMP/CCMN chains.** Do not think of CCMP as "conditionally produce flags"; think of
  `cmp a,b; ccmp c,d,#nzcv,cc1; b.cc2 L` as `cc1(a,b) ? cc2(c,d) : K` where K = cc2(nzcv) is a
  *compile-time constant*, i.e. `A && B` or `A || B`. Lowerings:
  - **operand-select (default, branchless):** `cmp a,b; mov t,c; cmov<!cc1> t,[K1]; cmp t,imm;
    j<cc2> L` when the second compare is against an immediate (K1 chosen so that `cmp K1,imm`
    yields outcome K): 3 fused uops. Register-register form selects both operands
    (two `cmov`s), or for EQ/NE consumers precomputes `t = c xor d` *before* the first `cmp`
    and selects `t` against a constant: 4-5 uops;
  - APX: `cmp a,b; ccmp<cc1> {dfv} c,d; j<cc2> L` (native shape, 2 fused uops);
  - branchy short-circuit (`cmp a,b; jn<cc1> ...; cmp c,d; j<cc2> L`): 2 fused uops but **it
    turns guest data-oblivious code into host control flow** (`(a==b) & (c==d)` over MAC-tag
    words compiles to cmp+ccmp; a short-circuit leaks which word differed). Opt-in only.
  A real flag image (lahf/seto form) is built only when CCMP flags escape to an unknown
  consumer. General rule, restated in section 8.7: never lower CSEL/CSET/CCMP to branches.
- **CSEL/CSINC/CSINV/CSNEG**: `cmovcc` family; `csel` with one constant-zero arm and
  `cset`-like forms use `setcc`. FCSEL: `vblendvpd` from a compare mask (`vcmpsd`) when
  fused with FCMP, else `jcc` over a `vmovaps` (T1) — avoid moving the FP value through GPRs.
- **FCMP** via `vucomisd a,b` (ZF=eq|unord, CF=lt|unord, PF=unord). ARM gives lt=1000,
  eq=0110, gt=0010, unord=0011. Every guest condition maps to ONE host cc if the selector may
  swap the operands, except EQ/NE:

  | Guest cond | Meaning after FCMP        | Host                                  |
  |------------|---------------------------|---------------------------------------|
  | GT / LE    | gt / lt,eq,unord          | `ucomi a,b`; A / BE                   |
  | GE / LT    | gt,eq / lt,unord          | `ucomi a,b`; AE / B                   |
  | MI,CC / PL,CS | lt / gt,eq,unord       | `ucomi b,a`; A / BE                   |
  | HI / LS    | gt,unord / lt,eq          | `ucomi b,a`; B / AE                   |
  | VS / VC    | unord / ordered           | P / NP                                |
  | EQ / NE    | eq / lt,gt,unord          | `jp`+`je` pair (as native x86 does); AVX10.2 `vucomxsd` makes it one jcc [VERIFY] |

  Escaping FCMP flags (unknown consumer) are rebuilt in canonical form with
  `vucomisd a,b; jp cold; seta al; setb cl; cmp al,cl` (ordered cases produce exactly the
  canonical SF/ZF/CF/OF; the cold path does `mov al,0x80; cmp al,1` for unordered = 0011).
- **CBZ/CBNZ/TBZ/TBNZ** are flag-neutral on ARM: `test r,r; jz` / `bt r,i; jc` / `test r,imm`
  clobber. If flags are live across them (bignum loops keep C live across `cbnz`), use
  `jrcxz`-style (`mov rcx,r; jrcxz`) or save C with `setc`/restore with `add cl,0xff`. This is
  the single most common place where a naive translator silently corrupts carry chains.
- **MSR/MRS NZCV**, RMIF, SETF8/16, CFINV, AXFLAG/XAFLAG: via the lahf/seto image
  (`cmc` for CFINV). Rare; correctness only.

### 3.6 What a typical design gets wrong here

- Storing NZCV to memory after every flag-setting instruction (QEMU-style): +3-4 uops per
  compare, and it defeats macro-fusion.
- Canonicalizing carry to "ARM polarity" eagerly: adds a `cmc` after every CMP.
- Zeroing registers with `xor` or using `add/sub` for address arithmetic between a guest
  compare and its branch.
- Forgetting that host-side *glue* (dispatch, profiling counters, polls) clobbers flags.

---------------------------------------------------------------------------------------------

## 4. Memory

### 4.1 User-mode address space: identity by default, with discipline

- **Identity mapping (guest VA == host VA)** is the only layout compatible with the speed
  goal: guest addressing modes become host addressing modes, syscall pointer arguments pass
  through, thunked host libraries share pointers. User mode is Linux-host-only by nature, so
  Windows/macOS layout constraints do not apply to it.
- rox is its own loader and its own `mmap` allocator. Reserve the entire guest zone
  `[64 KiB, G)` up front as `PROT_NONE|MAP_NORESERVE` and carve guest mappings out of it with
  `MAP_FIXED`; then no host allocation (thunked GPU drivers, host malloc) can ever land in
  guest space, and guest `MAP_FIXED` can never hit rox. Put rox (static PIE, own allocator,
  code cache, tables) above G. Suggested split: guest zone `[64 KiB, 2^45)` with
  three carve-outs in the low 4 GiB: `[64 KiB, 1 GiB)` preferred for guest code,
  `[1 GiB, 2 GiB)` shadow dispatch map (5.2), `[2 GiB, 4 GiB)` code cache (5.1), the last
  two withheld from the guest allocator; rox itself above 2^45.
- **48-bit guest VA vs 47-bit host VA is a non-problem if we own the loader.** The familiar
  0xaaaa... (PIE base) and 0xffff... (stack/mmap top) addresses are kernel *choices*.
  arm64 kernels with 39-bit VA are common (Android), so portable software cannot assume more
  than 39 bits; presenting an effective TASK_SIZE of 2^45 (32 TiB) is within the envelope
  real software tolerates. Known exceptions: sanitizer runtimes with fixed shadow layouts (TSan
  on aarch64 hard-codes 39/42/48-bit layouts), and anything that `MAP_FIXED`s above 2^47.
- **Write the syscall/runtime layer against `GuestPtr<T>` / `GuestAddr`, never raw host
  pointers**, even though the conversion is the identity today. That keeps a **non-identity
  compatibility mode** possible: guest memory at `GS base + guest VA`, generated code using a
  `gs:` segment override (1 prefix byte, no register, ~0 uops; needs FSGSBASE, Linux >= 5.9).
  Use it for binaries that need high VA, for a hardened/sandbox mode (guard regions), and
  for LA57 hosts if a full 48-bit guest VA is ever required. A segment register as a free
  base register is an x86 advantage ARM-hosted translators do not have.
- Place guest executable mappings (ELF text, and by policy any `PROT_EXEC` anonymous mapping)
  low (below 1-2 GiB) to enable the immediate trick (2.4) and the shadow dispatch table (5.2).

### 4.2 TBI, MTE, PAC, BTI, GCS: advertise only what must be advertised

Principle: **the emulated CPU model is a product decision.** Advertise features that
software needs or that make translated code faster (LSE, LRCPC, crypto, DotProd, FP16, RDM,
CRC32, FlagM, SVE on capable hosts, MOPS); do *not* advertise pure hardening features by
default. Unadvertised hint-space instructions (PACIASP/AUTIASP/BTI/XPACLRI) are NOPs by
architecture, i.e. zero cost. `-cpu max` thinking is a performance bug.

- **TBI** is the exception: Linux enables TBI0 for all arm64 user processes unconditionally,
  so a guest may dereference tagged pointers without telling anyone (HWASan, Android's
  scudo heap tag 0xB4.., some language runtimes). On x86 a set top byte is a non-canonical
  address: `#GP`, delivered as SIGSEGV with **no fault address**.
  - Intel LAM and AMD UAI do not solve this: LAM_U57 masks bits 62:57 only (Linux supports
    only this mode [VERIFY]), LAM_U48 masks 62:48 but never bit 63, UAI masks 63:57 and is
    not upstream in Linux [VERIFY]; ARM tags occupy 63:56 and Android's tag sets bit 63.
    Neither is exposed on the dev machine. Treat LAM as "not a solution", not as plan A.
  - Design: **speculate "untagged"**. In the `#GP` handler, decode the faulting host access
    from the per-site recovery map, recompute the effective address, and if bits 63:56 are
    the only problem: strip, emulate that access, and count. After a small threshold
    retranslate the site (then the block, then switch the process to "tagged mode") with
    explicit untagging: `pext rt, raddr, rmask` (flag-free AND with a pinned
    0x00FF_FFFF_FFFF_FFFF mask; 1 uop, 3 cycles) or `shl/shr` when flags are dead. Untag
    once per base-register value per block (most blocks reuse a base), never for SP- or
    PC-relative accesses. Cost in tagged mode: roughly +0.3-0.5 uops per access [MEASURE].
  - Start in tagged mode when the guest is known to tag (bionic, HWASan note in the ELF,
    `PR_SET_TAGGED_ADDR_CTRL` with tags enabled).
  - Syscall layer: untag pointers at the boundary exactly as the kernel's tagged-address ABI
    does (and return -EFAULT for tagged pointers where the real kernel would).
- **MTE**: not advertised by default. If required later: shadow tag memory (4 bits per 16
  bytes), checks only on `PROT_MTE` ranges when TCF != none, sync mode only. Expect a 1.5-2x
  slowdown on checked accesses; it is a compatibility feature, not a performance one.
- **PAuth**: default not advertised (pac-ret binaries use hint-space forms: free). Binaries
  that hard-require v8.3 (`RETAA`, `BLRAA`, `LDRAA`) need `--pauth`: the architecture permits
  an IMPLEMENTATION DEFINED PAC algorithm (ID field "API" rather than "APA"), so compute the
  PAC with one or two `aesenc` rounds over (pointer, modifier, key): 2-4 uops, ~8 cycles,
  instead of QARMA. PAC field with 48-bit VA + TBI is bits 54:48.
- **BTI / GCS**: not advertised; BTI landing pads are NOPs. If ever wanted, BTI checking is
  nearly free in the *slow path* of indirect-branch resolution (check the first instruction
  when a block first becomes an indirect target on a guarded page).

### 4.3 Page size

Host pages are always 4K, and a 4K-page arm64 kernel is a completely standard configuration,
so user mode presents `AT_PAGESZ=4096`. aarch64 ELF objects are linked with 64K max-page-size
and load correctly on 4K. The hard case for translators (host page larger than guest page,
which forces FEX into a micro-VM on 16K Apple hosts) cannot occur in this direction.
System mode: 16K/64K guest granules only change the guest page-table walker; a Captive-style
host maps a 64K guest page with sixteen 4K host PTEs (or a 2M host page for guest blocks).

### 4.4 Alignment, splits, and the split-lock landmine

- Ordinary unaligned loads/stores: legal and identical on both sides (Linux arm64 runs with
  SCTLR_EL1.A=0). Use only alignment-agnostic host forms on guest memory (`vmovdqu`, VEX
  memory operands; never `vmovdqa/vmovaps` or legacy-SSE memory operands).
- **Exclusives and LSE atomics must be naturally aligned on ARM (alignment fault = SIGBUS
  BUS_ADRALN), and a `lock`-prefixed x86 access that straddles a cache line is a *split
  lock*: thousands of cycles, and on current kernels the offending thread is throttled
  (~10 ms sleeps) or killed with SIGBUS.** Emit `test addr_low, size-1; jnz align_fault`
  (one fused uop) before every locked operation. This is simultaneously required for
  fidelity and for survival; `split_lock_mitigate=1` is set on the dev machine.
  CASP/LDXP/STXP need 16-byte alignment and map to `lock cmpxchg16b`.
- SP alignment checking (SA0) is not emulated by default (affects only buggy guests); a
  debug mode can check SP at function-ish boundaries.
- Do not advertise **FEAT_LSE2 (HWCAP_USCAT)** by default: it makes 16-byte-aligned LDP/STP
  single-copy atomic (libatomic uses that for lock-free 128-bit loads), which would force
  every X-register LDP/STP through a 128-bit vector move instead of two scalar moves. Without
  USCAT, 128-bit atomics go through CASP, which maps cleanly. Provide a strict switch.

### 4.5 Memory ordering: the one place this direction is strictly easier

TSO is a legal refinement of the ARM model, so **plain loads/stores, LDAPR, and all
"weaker-than-TSO" barriers need no code at all.** Only store->load ordering is missing.

| Guest                                   | Host                                                   |
|-----------------------------------------|--------------------------------------------------------|
| `ldr/str`, `ldp/stp`, NEON/SVE loads/stores | plain moves                                        |
| `dmb ishld`, `dmb ishst` (and osh/nsh variants) | nothing                                        |
| `dmb ish` / `dmb sy` / `dsb *`          | `lock or dword [rsp-64], 0` (faster than `mfence`); add `sfence` only if rox itself emitted non-temporal stores |
| `isb`                                   | nothing (but ends the translation block; see 5.5)      |
| `ldapr`, `ldapur` (RCpc acquire)        | plain load                                             |
| `ldar` (RCsc acquire)                   | plain load, plus the lazy barrier check below          |
| `stlr`, `stlur`                         | see below                                              |
| `ldxr/stxr`, LSE atomics, any A/L/AL suffix | `lock`-prefixed instruction (full barrier for free)|

**STLR is the trap.** ARMv8 release/acquire is RCsc: a STLR followed by an LDAR in the same
thread must not be reordered (this is how AArch64 implements C++ `seq_cst`), and that is
exactly the store->load reordering TSO permits. The safe mapping is STLR -> `xchg [m], r`
(what x86 compilers emit for a seq_cst store, ~18-25 cycles). But AArch64 compilers also emit
STLR for *release* stores (spin unlock, RCU publish, Rust `Ordering::Release`), which are
plain `mov`s natively on x86. Translating every STLR as `xchg` therefore costs ~20 cycles per
unlock that native x86 code does not pay. Options, in order of sophistication:
1. Phase 1: STLR -> `xchg`. Always correct.
2. Static: a STLR followed in the same region by any locked instruction or full barrier
   before any LDAR -> plain `mov`.
3. **Lazy release barrier**: STLR -> `mov [m], r; mov byte [rbp+rel_pending], 1`;
   LDAR -> `cmp byte [rbp+rel_pending], 0; jne drain` then the load; `drain` does the locked
   no-op and clears the flag; every locked instruction site may clear it too. The number of
   drains is never more than the number of STLRs, and is zero for unlock-heavy code that
   never executes LDAR. Sound because the only RCsc obligation beyond TSO is "store buffer
   drained between a STLR and a later same-thread LDAR". [MEASURE: +1 uop/STLR, +2/LDAR.]
Mixed-size atomics need nothing special on x86 (byte-granular locked ops).

### 4.6 Exclusives (LL/SC) and LSE

- **Advertise LSE (HWCAP_ATOMICS) and LRCPC.** GCC (>= 10) and LLVM default to outline
  atomics on aarch64 Linux [VERIFY per distro], Go and the Linux kernel select LSE at run
  time; with LSE visible almost all hot atomics become single guest instructions:

  | LSE                              | x86                                                   |
  |----------------------------------|-------------------------------------------------------|
  | `cas{b,h,,x}` (+A/L/AL)          | `lock cmpxchg` (Xs <-> RAX: semantics match exactly)   |
  | `casp`                           | `lock cmpxchg16b` (16-byte alignment check)           |
  | `ldadd`                          | `lock xadd`                                           |
  | `swp`                            | `xchg`                                                |
  | `ldclr/ldset/ldeor` with Rt=ZR (`stclr/stset/steor`) | `lock and(not)/or/xor`            |
  | `ldclr/ldset/ldeor` returning old value; `ld[su]max/min` | `mov rax,[m]; L: compute; lock cmpxchg; jne L` |
  | LSE128 `swpp/ldclrp/ldsetp`      | `cmpxchg16b` loop                                     |

- **Remaining LL/SC** (musl, old static binaries, hand-written asm):
  - T2 **idiom fusion** of the canonical loops (`ldxr; op; stxr; cbnz`) into one locked
    instruction (`lock xadd`, `xchg`, `lock cmpxchg`, `lock and/or/xor`). This is exact,
    not an approximation, when the loop body is a pure function of the loaded value.
  - Generic path: LDXR records (address, size, value) in `CpuState`; STXR checks address/size
    and does `lock cmpxchg` against the recorded value, returning status. Clear the record on
    CLREX, guest signal delivery, and syscalls (mirrors "exception return clears the
    monitor"). LDXP/STXP use `cmpxchg16b`.
  - **ABA honesty**: the generic path succeeds if the value is unchanged even though the
    location was written (A->B->A); real hardware fails the STXR. Compiler-generated CAS-style
    loops cannot observe the difference; hand-written LL/SC that relies on ABA-freedom
    (pointer-swinging stacks written directly with LDXR/STXR) can. Without HTM (TSX is absent
    on the dev machine and effectively dead on clients) exact emulation needs store
    instrumentation or page-protection monitors (PICO-ST/HST-style), i.e. it is slow.
    Provide `--strict-llsc` (exclusive section + write-protect based) as an opt-in and
    log a one-time notice when a non-idiomatic LL/SC shape is first translated. In system
    mode with per-vCPU page tables (Captive-style) the page-protection variant is cheaper.
- **FEAT_MOPS (CPYF*/CPY*/SET*)**: advertise it. glibc >= 2.39 selects `memcpy/memmove/memset`
  MOPS variants via ifunc when HWCAP2_MOPS is set [VERIFY], and the three-instruction MOPS
  sequences translate to a call into a host-tuned AVX2/ERMS routine (`rep movsb` only for
  large forward copies; FSRM/FSRS present on the dev machine). This converts the hottest
  library routines in every program into native host code with almost no translator work.
  Preserve the architected final register state (Xn=0, Xd/Xs advanced) and make faults
  restartable by updating Xd/Xs/Xn to reflect progress, which is exactly what MOPS specifies.

---------------------------------------------------------------------------------------------

## 5. Control flow

### 5.1 Direct branches and the code cache

- Exits are `jmp rel32` / `jcc rel32` to cold exit stubs, patched to the target when it
  exists (lay the predicted successor out as fallthrough). Keep the rel32 field inside one
  cache line so a patch is a single aligned 4-byte store, and write through an **RW alias
  mapping** of the code cache (memfd double map; `MapViewOfFile` twice on Windows) rather
  than toggling `mprotect`: no syscalls, no TLB-shootdown IPIs per patch, W^X preserved.
- Each unit records its incoming patched jumps for unlinking. Allocation: bump within large
  generations; invalidate by guest page for SMC; full generation flush when exhausted.
- Constraints worth designing in now: in user mode reserve a hole in the low address
  space for the code cache (e.g. `[2 GiB, 4 GiB)`, withheld from the guest allocator) so
  that code addresses fit in 32 bits (shadow-map entries, patch immediates) and everything
  is rel32-reachable within the cache. The Rust runtime lives far away, so hot assembly
  stubs (entry/exit, miss paths, hot helpers) are emitted *into* the cache and cold runtime
  calls go through `call [rbp+slot]`. Keep hot code contiguous with all stubs/miss paths in
  a separate cold area; use 2 MiB pages (`MADV_HUGEPAGE`) for the hot area. Translated code is 1.5-2x larger than native x86 code
  for the same program, so I-TLB, L1I and uop-cache pressure are first-order effects, not
  polish (section 12).

### 5.2 Indirect branches (BR/BLR, and RET on the miss path)

Three invariants matter more than the lookup structure:
1. **Every guest indirect-branch site ends in its own host indirect jump.** Never funnel
   through a shared dispatcher `jmp`: the host indirect predictor is indexed by branch
   address and history, and a shared jump collapses all guest sites into one unpredictable
   branch. Per-site jumps give the host predictor the same information the guest had.
2. No call into the runtime and no register save/restore on a hit.
3. In strict-flags mode the flags are parked in AX before the lookup (3.4), because a sound
   lookup needs a range check and that clobbers EFLAGS.

Lookup structures, behind one "resolve guest PC in register -> host address" abstraction:
- **Shadow target map (primary on Linux hosts).** One 32-bit host-code address per 4-byte
  guest instruction slot, at a constant offset from the guest address, covering the low
  guest code zone (4.1):
  ```
  lahf ; seto al                 ; strict-flags mode only
  rorx  rcx, r_tgt, 2            ; rcx = pc>>2, with pc[1:0] rotated into the top bits
  cmp   rcx, CODE_ZONE_END >> 2  ; ONE compare rejects out-of-zone AND misaligned PCs
  jae   slow                     ; -> hashed IBTC / PC-alignment fault
  mov   ecx, [rcx*4 + SHADOW]    ; entry (SHADOW as disp32, or a gs: base)
  jmp   rcx                      ; per-site indirect jump
  ```
  4 uops (+2 strict), no tag compare, no hashing, and every site keeps its own indirect
  jump. Unpopulated shadow pages are `PROT_NONE`; the first lookup in a page faults and the
  handler fills it with the address of the miss stub. Entries are written with aligned
  32-bit stores (atomic). **The range check is not optional**: without it a wild guest
  target (a data pointer, `-EINVAL` called as a function, a kernel-looking address) indexes
  outside the map, including by wrap-around, and the "entry" read from arbitrary memory
  becomes a host jump target. I could not find a check-free total mapping for an
  identity-mapped address space; do not ship one without a proof.
  Cost: one data cache line (and dTLB entry) per distinct hot target [MEASURE vs IBTC].
- **Hashed IBTC (fallback: non-Linux hosts, non-identity mode, guest code outside the shadow
  zone).** Per-thread direct-mapped table of {guest_pc, host_ptr}; flagful compare or the
  negated-tag `lea`+`jrcxz` form.
- **T2: profile-guided devirtualization.** For sites with a dominant target, emit
  `lea rcx,[r_tgt-imm32]; jrcxz hit` (or `cmp/jne` in abi-flags mode) and continue the
  region *through* the target (inlining across the indirect call); fall back to the map.
- **Jump tables.** Recognize the compiler idiom (`cmp; b.hi; adr/adrp; ldrb/ldrh/ldrsw
  [tbl,idx]; add; br`) and emit a host jump table of translated case targets. Valid only
  while the guest table lives in a non-writable mapping; register the dependency so
  `mprotect`/`mmap` over it invalidates the unit.
- PLT stubs (`adrp x16; ldr x17,[x16,#o]; add x16,..; br x17`) are translated as one unit:
  a single GOT load plus the indirect sequence; T2 can speculate on the resolved target once
  lazy binding has settled (guard on the GOT slot value, or run guests with `LD_BIND_NOW`).

### 5.3 Returns: use the host RAS

Without help, guest returns become indirect jumps and lose the return-address stack; that
costs 3-10% on call-heavy code [MEASURE]. Pair them:

```
; guest: bl callee        (return address R, a 32-bit constant under 2.4)
  mov   qword [rbp+x30], R        ; or mov r_x30, imm32 if x30 is register-homed
  call  callee_entry              ; pushes host return address on the HOST stack
pad:                              ; host RET lands here
  lea   rcx, [rcx - R]            ; rcx = guest return target supplied by the RET site
  jrcxz cont                      ; flag-free check (abi-flags mode: cmp rcx, R; jne miss)
  jmp   miss_R                    ; cold: re-add R, go through 5.2
cont: ...

; guest: ret              (or ret xN)
  mov   rcx, [rbp+x30]
  ret                             ; predicted by the host RAS
```

- The host stack contains only return addresses and helper/thunk frames. **Any mismatch is
  merely a miss**: a stale or foreign pad runs its check, fails, and dispatches on RCX. That
  covers longjmp, C++ unwinding, `swapcontext`, Go goroutine switches, hand-written tail
  calls, and guests that never return.
- Overflow (deep recursion): guard page; the fault handler resets RSP to the top.
  Underflow: the top page of the stack is pre-filled with the address of an underflow stub
  that dispatches on RCX and re-parks RSP. No arbitrary address can ever be popped.
- **Invalidation rule (easy to miss):** stale host return addresses must never point into
  freed or rewritten code. On any code-cache invalidation, every thread's host return stack
  is scrubbed (overwritten with the underflow stub address) at its next safepoint, and freed
  code is not reused until all threads have passed one (epoch reclamation).
- CET: matched CALL/RET is shadow-stack-compatible in the hit case, but the reset/scrub
  paths desynchronize SSP. rox should not opt in to user shadow stacks (opt-in on Linux and
  Windows) and should explicitly disable them at startup if inherited; supporting SHSTK
  later means `incsspq`/`rstorssp` in the reset paths. IBT would need `endbr64` at every
  indirect entry (user IBT is not upstream in Linux [VERIFY]). CPUID shows both on the dev box.
- `bl .+4` (PC materialization) is translated as a move, not a call.
- Precedent: Rosetta 2 and recent FEX pair calls and returns [VERIFY]; Dynarmic uses a small
  software return-stack buffer instead (weaker: it does not engage the hardware RAS).

### 5.4 Precise exceptions

Reduce the problem before solving it:
- **Trapped FP exceptions do not exist** on the CPU we emulate: FPCR trap-enable bits are
  RES0/RAZ-WI on practically all Arm cores, an architecturally sanctioned choice. Host MXCSR
  exceptions stay masked forever. Integer division never traps on ARM. UDF/BRK/SVC and
  alignment checks for atomics are explicit in the translation.
- So the only *host* faults needing precise guest state are **memory-access faults at known
  load/store sites** (SIGSEGV/SIGBUS, including `#GP` for TBI/non-canonical).

T1: all guest registers are in their static homes at every guest instruction boundary, so a
fault needs only (a) host PC -> guest PC (delta-encoded side table, ~1-2 bytes per guest
instruction) and (b) a small per-site descriptor of where the flags are (EFLAGS kind/polarity
or saved image) so NZCV can be computed from the host `ucontext`. Ordering rules inside
T1 templates: access before writeback; for LDP load the first word into a scratch, the second
directly, then commit the first (no register changes if either half faults).

T2: per-site **recovery maps** (guest reg -> host reg / spill slot / home slot / constant /
simple expression such as `reg+imm` or "reload from guest memory"). Optimizer rules:
- pure computations may move freely across faulting sites (the map describes the result);
- dead guest-register writes can be deleted if the map can express the value;
- guest memory accesses stay in guest order; no speculative hoisting of loads out of loops
  unless dominated by an identical access; store elimination only for provably dead
  same-address stores with no intervening faulting site;
- fused read-modify-write (`ldr; add; str` -> `add [m], r`) is allowed in user mode: the map
  says "loaded register = reload from memory" and the fault is attributed to the store PC.
The handler locates the unit by binary search over a lock-free sorted table of code ranges.

**Asynchronous signals are never delivered at the interrupted host PC.** The host handler
queues the signal per thread and requests a safepoint; guest state is exact there by
construction. Safepoints:
- T1 units are acyclic (an EBB always leaves through an exit within a bounded number of
  instructions), so they need no inline polls if the kicker can redirect exits. Simple first
  implementation: a flag-free poll on back-edge exits only,
  `mov rcx,[rbp+poll_ptr]; mov cl,[rcx]` (arming = storing a non-canonical pointer; the fault
  *is* the safepoint; no mprotect, no flags).
- T2 loops: the same poll on back-edges, strip-mined for counted loops; later, patchable
  back-edge jumps with registered side exits make polls free.
- Latency target: < 50 us from kick to safepoint. Guest timers, `tgkill`, Go's SIGURG
  preemption and GC stop-the-world all depend on this path being fast.

Guest signal frames must be bit-exact `rt_sigframe`s (section 9): handlers in JVMs, Go, V8 and
Wasm runtimes read *and modify* PC/registers and expect `rt_sigreturn` to honor the changes.

### 5.5 Self-modifying and JIT-generated guest code

- **Exploit the architecture: AArch64 requires `IC IVAU` (+ISB) before new code is executed,
  and Linux lets EL0 execute it directly (`__clear_cache` is a user-mode loop, not a
  syscall).** Translate `IC IVAU` as "invalidate translations overlapping this line"; no
  write-protection of code pages, no per-store checks, no page-hash verification on the hot
  path. This removes one of the most expensive mechanisms an x86-guest translator needs.
  Stale execution until the flush is architecturally permitted, so this is strict, not lax.
- Make it cheap: per-guest-page translation counts for an O(1) "nothing to do" answer;
  invalidation proportional to affected units; end translation units at ISB.
  Tunable: advertise a larger `CTR_EL0.IminLine` (e.g. 4 KiB) so guest flush loops issue one
  invalidation per page instead of 64 [VERIFY that nothing else consumes IminLine].
- **Kernel-mediated changes have no IC IVAU**: invalidate on `munmap`, `mmap(MAP_FIXED)`
  over, `mremap`, `mprotect` that drops PROT_EXEC, `madvise(DONTNEED/FREE)` on file text,
  `brk` shrink, `shmdt`, and ptrace/`process_vm_writev` text pokes. Do nothing on RX->RW
  flips (W^X JITs toggle constantly and will flush after writing).
- Concurrency: read each guest instruction word exactly once when translating (snapshot);
  cross-thread patching is covered because invalidation unlinks and other threads leave
  their current unit within a bounded time, which satisfies the "eventually visible" rule.
- Opt-in paranoid mode for non-conforming guests: write-protect pages with translations
  (QEMU style). Never the default.
- T1 compile latency is the metric for guest JITs; track "guest JIT bytes translated per
  second" and "time from IC IVAU to first execution" as benchmarks.

---------------------------------------------------------------------------------------------

## 6. FP/SIMD: strict by default, paid for only when something exceptional happens

### 6.1 The organizing idea: trap on the exceptional case, adapt if it is not rare

Almost every ARM/x86 FP divergence is confined to inputs that raise the IEEE *invalid*
condition on x86: NaN generation, signaling NaNs, min/max with NaN operands, out-of-range
float->int conversion, `inf*0` inside FRECPS/FRSQRTS. So:

> **Run translated code with MXCSR.IM = 0 (invalid-operation exception unmasked, all others
> masked).** The fast path is the plain host instruction with *zero* fixup code. When the
> instruction traps (SIGFPE / `#XM`), the handler uses the site's recovery map to emulate
> that one guest instruction with the reference softfloat, writes the destination, sets
> guest FPSR.IOC, and resumes. Each site keeps a trap counter; a site that traps repeatedly
> is retranslated with an inline (pre-filtering) sequence; if the process still storms,
> fall back globally to masked mode with inline post-checks.

This is the "speculate no NaN and fix up lazily" strategy made precise, and it relies on a
property worth stating: *propagating* a quiet NaN raises nothing on x86, so only the first
generation of a NaN traps; NaN-poisoned data flowing through arithmetic stays on the fast
path. The canonical storm case is a vec3 kept in a 4-lane vector with a zero pad lane
(`0/0`, or `inf*0` in a Newton step, on every normalize): the per-site threshold must be
small (4-16 traps), the rewritten form must be recorded in the persistent profile so later
runs start with it, and the storm path must be a first-class benchmark. Costs: a host signal round trip per event (1-5 us on Linux; a few hundred cycles
inside a Captive-style VM where rox owns the exception vector). Restore the host-default
MXCSR around calls into host code that may do FP (thunks, FP helpers); integer-only helpers
do not care.

### 6.2 NaNs

| Case                                   | ARM                         | x86                       | Handling            |
|----------------------------------------|-----------------------------|---------------------------|---------------------|
| Generated NaN (0/0, inf-inf, sqrt(-1)) | default NaN, **sign = 0**   | "indefinite", **sign = 1**| trap -> emulate     |
| One QNaN operand                       | that NaN                    | that NaN                  | identical           |
| Two QNaN operands                      | first operand               | first source              | identical **iff operand order is preserved** |
| SNaN involved                          | SNaN has priority, quieted  | first source wins         | trap (SNaN => #IA)  |
| FPCR.DN = 1                            | always default NaN          | n/a                       | separate translation context with post-check |

- Rule for the selector: **never commute FP operands** for allocation convenience; src1 is
  the ARM first operand. FMA: choose the 132/213/231 form so the host's QNaN priority order
  equals ARM's (addend, then multiplicands) [VERIFY against the SDM FMA NaN table]; the one
  non-trapping divergence (QNaN addend with inf*0 product: ARM yields default NaN + IOC,
  x86 propagates the addend) is handled only in `--fp-exact` (post-check `vucomis x,x; jp`).
- The NaN sign is not cosmetic: it prints as `nan` vs `-nan`, breaks golden-output tests,
  and NaN-boxing runtimes built for arm64 (JS engines, LuaJIT) assume the arm64 canonical
  pattern; an unexpected 0xFFF8... can be a memory-safety problem in the guest. This is why
  strict must be the default.

### 6.3 FPCR/FPSR mapping

- RMode <-> MXCSR.RC (note the encodings differ: ARM 01=+inf, 10=-inf; x86 01=-inf, 10=+inf).
  FZ <-> FTZ+DAZ. Both are *dynamic host state*: `msr fpcr` recomputes MXCSR and executes
  `vldmxcsr`; no retranslation. Skip the reload when the mode bits are unchanged (libm's
  save/restore patterns mostly write back the same value).
- DN, AH, FIZ, NEP (FEAT_AFP), FZ16, plus SVE VL and SME streaming state are **translation
  context bits** (part of the unit key, as with QEMU TB flags); changing them switches the
  active dispatch context instead of adding dynamic checks.
- **FEAT_AFP is ARM adopting x86 behaviour** (AH=1: x86 NaN rules and default-NaN sign,
  tininess after rounding, `minsd/maxsd` semantics; NEP=1: scalar ops merge upper bits).
  It exists for x86-on-ARM translators; for rox it is the mode where everything maps 1:1.
  Cheap to support, relevant only to nested emulators; low priority.
- FPSR cumulative flags: **let MXCSR accumulate them natively**; `mrs fpsr` maps
  IE/ZE/OE/UE/PE to IOC/DZC/OFC/UFC/IXC and ORs in bits recorded by trap/slow paths;
  `msr fpsr` writes back. Zero per-operation cost. Known deviations (document them; fix
  only in `--fp-exact`): (a) ARM detects tininess before rounding, x86 after, so UFC and
  flush-to-zero differ for results that round up to the smallest normal; (b) IDC has no
  usable x86 source (DE semantics differ); (c) QC (NEON saturation) has no x86 source at
  all: tracking costs ~3 uops per saturating op, so enable it only when the loaded
  binaries contain an FPSR read whose bit 27 is not provably dead, or on request.
- Signaling vs quiet compares: `fcmpe` and vector FCMGE/FCMGT raise IOC on *quiet* NaNs;
  `vcomisd` / LT_OS-style predicates would therefore trap on NaN-laden data (missing-value
  arrays compare NaNs constantly). Use quiet host forms (`vucomisd`, `_OQ/_UQ` predicates)
  and set IOC in the already-existing unordered cold path for scalars; for vectors use the
  trapping form first and let the adaptive rewrite add the unordered check where needed.
- Trapped FP exceptions: not implemented (trap-enable bits RAZ/WI), as on real cores.

### 6.4 Per-operation notes (AVX2 host unless stated)

| AArch64                    | Fast path                                              | uops | Exceptional path          |
|----------------------------|--------------------------------------------------------|-----:|---------------------------|
| FADD/FSUB/FMUL/FDIV/FSQRT  | `vaddsd` etc., order preserved                         | 1    | trap                      |
| FMADD/FMSUB/FNMADD/FNMSUB, FMLA/FMLS | FMA3 (`vfmadd/vfnmadd/vfnmsub/vfmsub`)       | 1    | trap                      |
| FMAX / FMIN                | `vmaxsd t,a,b; vmaxsd d,b,a; vandpd` (min: `vorpd`)    | 3    | NaN operand traps (x86 min/max signal on QNaN) |
| FMAXNM / FMINNM            | same 3-uop form first; NaN-heavy sites get the blend form (replace each NaN operand by the other, then as above) | 3 / ~8 | trap, then adaptive |
| ... on AVX-512DQ / AVX10.2 | `vrangesd` / `vminmaxsd` with the right imm            | 1    | [VERIFY exact NaN/zero semantics] |
| FCVTZS (to x/w)            | `vcvttsd2si`                                           | 1    | NaN/out-of-range traps -> saturate |
| FCVTZU w                   | 64-bit `vcvttsd2si` + range check (`mov ecx,eax; cmp; jne`) | 3 | cold clamp + IOC      |
| FCVTZU x                   | split at 2^63 (~7 uops); AVX-512 `vcvttsd2usi`; AVX10.2 `vcvttsd2usis` | 7/1 | trap/cold    |
| FCVTNS/MS/PS               | `vroundsd imm` + `vcvttsd2si` (do not rely on MXCSR.RC)| 2    | trap                      |
| FCVTAS, FRINTA (ties away) | trunc, compare fraction against 0.5, adjust            | ~6   |                           |
| FRINTN/M/P/Z/I/X           | `vroundsd` (imm bit 3 suppresses inexact; only FRINTX may raise it) | 1 |                    |
| FJCVTZS (advertise JSCVT)  | `vcvttsd2si r64`; in range => low 32 bits; else helper | 2-3  | integer helper            |
| SCVTF / UCVTF w            | `vcvtsi2sd d, zero, r` (64-bit form for unsigned 32)   | 1    |                           |
| UCVTF x                    | sign test, halve-with-sticky path; AVX-512 `vcvtusi2sd`| ~7/1 |                           |
| FCMP/FCMPE (+b.cond/csel)  | `vucomisd` + mapped jcc (3.5)                          | 1-2  | SNaN traps                |
| FRECPS / FRSQRTS           | `vfnmadd` against 2.0 / 3.0 (then x0.5): they are *fused* on ARM | 1-2 | inf*0 traps -> 2.0 / 1.5 |
| FRECPE / FRSQRTE / URECPE  | exact ARM estimate (see below)                         | ~8   | zero/inf/NaN/denormal cold|
| FABS/FNEG/FMOV             | `vandpd/vxorpd` with constants, `vmovq`                | 1    | none (non-arithmetic)     |

- **Estimates.** ARM specifies FRECPE/FRSQRTE bit-exactly (8-bit table semantics); `rcpps/
  rsqrtps` are different *and differ between Intel and AMD*; `vrcp14ps` is exact but
  different again. These feed Newton iterations in NEON math, physics and DSP, so results
  would not be bit-identical to hardware and not even host-deterministic (lockstep games,
  replay verification, golden tests). Default: compute the ARM estimate exactly (truncate
  to the 9 significant bits, form the interval midpoint, one `vdivps`/`vsqrtps`+`vdivps`,
  round to 8 fraction bits); there are only 256/512 table cases, so **verify exhaustively**.
  Offer `--fp-fast-estimates` (raw `vrcpps/vrsqrtps`) as an explicit opt-out.
- **FP16.** Without AVX512-FP16, widen with F16C, operate in binary32, narrow: this is
  *correctly rounded* for add/sub/mul/div/sqrt because 24 >= 2*11+2 (innocuous double
  rounding); do half FMA in binary64. Cost 3-5 uops per op. Advertise FP16 only where needed
  (SVE mandates it) so that run-time-dispatched libraries pick f32 kernels on AVX2 hosts.
  FZ16 has no host equivalent (rare; separate context).
- **BF16.** bf16->f32 is a 16-bit shift. BFDOT/BFMMLA (EBF=0) were specified to be
  compatible with x86 `vdpbf16ps` behaviour [VERIFY]; on the dev machine only the
  AVX-NE-CONVERT conversions exist, so BFDOT is emulated in float/double (~10 uops).
- **Denormals are a hidden cliff**: Arm cores process subnormals at full speed, Intel cores
  take microcode assists (~100+ cycles) for many subnormal operations [VERIFY per uarch].
  A guest that never needed FZ (audio decay tails, IIR filters) can run 10-50x slower than
  uop counts predict, and rox cannot silently set DAZ/FTZ. Detect (perf counter
  `assists.fp`, or sampling) and report; offer an opt-in `--fp-daz` per application.

### 6.5 NEON integer/permute notes (things that are not 1:1)

- Most integer NEON maps 1:1 at 128 bits (add/sub/min/max/abs/avg/sat-add 8,16/shift-imm/
  logic/pack/unpack/`vpalignr` for EXT/`vpshufb` for REV, TBL-1).
- TBL/TBX: `vpaddusb idx,0x70` + `vpshufb` (out-of-range -> 0) for one table; 2-4 tables are
  pshufb+blend chains (6-12 uops) on AVX2 and `vpermi2b` on AVX-512VBMI.
- **GFNI is unexpectedly valuable** (present on the dev machine): `gf2p8affineqb` gives
  per-byte shifts/rotates, RBIT.16b in one uop, and scalar RBIT (2.5).
- Variable shifts (USHL/SSHL take *signed* per-lane counts): recognize `neg; ushl` as a
  right shift (`vpsrlv*`); general case computes both directions and blends (6-8 uops);
  8/16-bit lanes lack AVX2 variable shifts.
- SQRDMULH.16 = `vpmulhrsw` + a 2-uop fix for 0x8000*0x8000; SQDMULH/SQRDMULH.32 (the core of
  TFLite/gemmlowp fixed-point) needs `vpmuldq` on even/odd lanes (~10 uops): hand-tune it.
- SDOT/UDOT/USDOT -> **AVX-VNNI-INT8 `vpdpbssd/vpdpbuud`** and AVX-VNNI `vpdpbusd`, all
  present on the dev machine: int8 ML kernels map 1:1. Older AVX2 hosts need `vpmaddubsw`
  sign tricks (~5 uops).
- BSL/BIT/BIF: `vpternlogd` (AVX-512) or and/andn/or; use `vpblendvb` when T2 knows the mask
  is a per-lane boolean (result of a compare).
- Saturating 32/64-bit add/sub, unsigned compares, 64-bit multiplies, CNT, CLZ, per-lane
  narrowing saturation: 3-8 uop sequences on AVX2, 1 on AVX-512. Budget hand-tuning time by
  *dynamic* frequency in codec/ML/crypto workloads, not by opcode count.
- Idiom fusion pays more here than anywhere: `uabdl+uaddlv` -> `vpsadbw`; `cnt+addv` ->
  `popcnt`; `shrn #4` + `fmov` movemask idiom -> `vpmovmskb` (+`pext`/shift) -- AArch64 code
  spends 3-5 instructions emulating `pmovmskb`, and string/JSON/UTF-8 kernels (memchr,
  simdjson, hashbrown/SwissTable probing) are dominated by it.

---------------------------------------------------------------------------------------------

## 7. SVE / SVE2 / SME

### 7.1 Policy first: what to advertise, and which CPU to impersonate

- Almost no Linux software *requires* SVE; it is selected at run time (ifunc/HWCAP/MIDR) when
  the library believes it is faster. On an AVX2 host SVE is slower than NEON after
  translation (no mask registers, 16 host vector registers for 32 Z + 16 P registers,
  lane-crossing permutes). Advertising it there makes glibc, OpenBLAS, ffmpeg, XNNPACK pick
  their *worst-translating* kernels.
- Therefore the CPU persona is host-dependent, and **MIDR_EL1 is a tuning lever too**
  (glibc and BLAS libraries select routines by MIDR):

| Host                               | Persona (features)                                   | SVE default            |
|------------------------------------|------------------------------------------------------|------------------------|
| AVX2 only (dev machine)            | N1-like v8.2+: LSE, RCPC, DotProd, I8MM, FP16*, crypto, SHA3/SHA512/SM3/SM4, MOPS, JSCVT, FlagM | **off**; opt-in SVE2 at VL=128 for SVE-only binaries |
| AVX-512VL / AVX10 (Zen 4/5, Xeon, Nova Lake) | V1/V2-like: above + SVE2 (+BF16)            | on, **VL=256** (EVEX.256 + k-masks + 32 regs); VL=512 opt-in |
| + AMX (Xeon)                       | above; SME still off by default                      | as above               |

  (*FP16 is mandatory with SVE; without SVE prefer not advertising it on hosts lacking
  AVX512-FP16.) Always *implement* every instruction (binaries built with a high `-march`
  baseline must run); only the *advertisement* is selective. Offer `--cpu=max` for testing.
- Why VL=128 is the compatibility sweet spot when SVE is forced on: every Arm core with
  SVE2 except Neoverse V1 (256) and A64FX (512, SVE1) implements VL=128, so that is what
  software is tested against; it reuses the NEON lowering on XMM. Why VL=256 on AVX-512:
  all AVX-512 features without 512-bit frequency/double-pumping concerns, half the context
  and signal-frame size. Honor `prctl(PR_SVE_SET_VL)` within the supported set; VL is a
  translation-context bit. Report a correct `AT_MINSIGSTKSZ` (signal frames grow with VL).

### 7.2 Predicates

- SVE predicates have one bit per vector *byte* (the lowest bit of each element is
  significant); AVX-512 masks have one bit per *element*. Converting on every use costs
  `kmov; pext; kmov` (~7 cycles). So the IR types a predicate value by the element size of
  its producer, keeps it element-indexed in a k-register, and converts only on a mismatched
  use; the architectural byte-granular form is materialized only at unit boundaries. In
  practice a loop's predicate is produced and consumed at one element size, so T2 never
  converts. T1 pays conversions at block boundaries; SVE performance is a T2/AOT story.
- AVX2 hosts: a predicate is a vector mask (element-smeared 0/-1) in a YMM/XMM register or
  memory; merging = `vpblendvb`, zeroing = `vpand`, 32/64-bit masked load/store =
  `vpmaskmov*`/`vmaskmov*` (fault-suppressing; store form is slow on older AMD [VERIFY]).
- AVX-512 mapping is close to 1:1: `/m` = merge-masking, `/z` = zero-masking,
  `movprfx z0,z1; op z0,p/m,z0,z2` = `vmovdqa64` + masked op (the move is renamed away),
  `movprfx z0.d,p0/z,z1.d` + op = one `{k}{z}` instruction. COMPACT = `vpcompress*`.
  BRKA/BRKB/PFIRST/PNEXT = `kmov` + BMI1 `blsi/blsmsk/tzcnt` + `kmov`. CNTP = `kmov;popcnt`.
- Predicate-setting instructions also set NZCV (N = first active, Z = none, C = not last).
  Do not compute it eagerly: **recognize `whilelo pN, xi, xn; b.first/b.any loop` and branch
  on the integer compare** (`cmp; jb`). WHILELO = `sub; cmp/cmov clamp; bzhi; kmov`
  (AVX-512) or one load from a sliding mask table (AVX2).

### 7.3 Faults, first-faulting and gathers

- Predicated loads must not fault on inactive elements: AVX-512 masked loads and AVX2
  `vpmaskmov` suppress faults natively; for 8/16-bit elements on AVX2 use a full-width load
  when the access does not cross a page, else a slow path.
- **LDFF1/LDNF1 need no fast-path code**: emit an ordinary masked load and mark the site
  "first-fault tolerant". If it faults (only possible when the vector crosses into an
  unmapped page, i.e. the terminating iteration of strlen-like loops), the handler performs
  the element-wise semantics, fills the destination, clears FFR from the first faulting
  element, and resumes. FFR lives in memory.
- Gathers map to `vpgather*` (AVX2 has them; copy the mask first because the host clobbers
  it). Scatters need AVX-512; scalarize on AVX2. Hosts with the Downfall/GDS microcode
  mitigation (Skylake..Tiger Lake) have very slow gathers: make gather lowering a per-host
  choice. FADDA (ordered reduction) is inherently serial: a chain of scalar adds.
- SVE2 oddities worth a planned mapping: MATCH/NMATCH = `vpcmpestrm`/`vpcmpistrm`
  (equal-any, per 128-bit segment, exactly the same shape); HISTCNT ~ `vpconflict`;
  BDEP/BEXT = per-element `pdep/pext` (do not advertise BitPerm); SVE2-AES/SM4/PMULL on wide
  vectors = VAES/`vsm4*`/VPCLMULQDQ ymm/zmm directly.

### 7.4 SME

- Who uses it: hand-written matrix kernels (KleidiAI/XNNPACK, BLAS) that dispatch on
  HWCAP2_SME. If SME is not advertised they use NEON/SVE kernels, which translate better
  than ZA code ever will on a host without a matching tile engine. So SME is a
  **compatibility feature: implemented for correctness, off by default.**
- State: PSTATE.SM/ZA are translation-context bits; SMSTART/SMSTOP zero Z/P/FFR (and ZA on
  ZA-off) as architected; NEON is illegal in streaming mode without FA64 (a translation-time
  check, zero run-time cost). Streaming VL may differ from non-streaming VL; advertise
  SVL=512 only on AVX-512 hosts, else 256 or 128. ZA lives in memory (SVL x SVL bytes).
- Lowering without AMX: FMOPA.s at SVL=512 is 256 fused multiply-adds = sixteen
  `vbroadcastss` + masked `vfmadd231ps zmm, [za_row]` + store. That is the same work a
  native AVX-512 rank-1 update does; per-instruction translation is acceptable.
- **Can ZA map onto AMX? Partly, and the geometry coincidence is real:** at SVL=512 each
  ZA.S tile (ZA0.S-ZA3.S) is 16 rows x 64 bytes, exactly one AMX tile, and four of them fit
  in tmm0-tmm3 with tmm4-7 as operand scratch.
  - Integer SMOPA/UMOPA/SUMOPA/USMOPA (int8 -> int32) are *exactly* `tdpbssd/tdpbuud/
    tdpbsud/tdpbusd` with a degenerate shape: Zn loaded as a 16x4-byte tile (row stride 4),
    Zm as a 1x64-byte tile, K=1. Wrapping arithmetic matches. Predication by zeroing
    inactive operand lanes is exact for integers. [VERIFY operand order/signedness.]
  - BFMOPA ~ `tdpbf16ps` with K=1 if the bf16 rounding conventions match [VERIFY].
  - FMOPA f32/f64 has **no AMX equivalent** (no IEEE f32 tile multiply; AMX-TF32 is reduced
    precision [VERIFY]) and FP predication cannot be done by zeroing (signed zeros, NaN*0).
  - Vertical slices, ZA.B/H/D views, SME2 multi-vector and ZT0 ops need tile<->memory
    round trips (`tilestored`), so tiles must be a *cache* of in-memory ZA with dirty
    tracking at T2 region granularity, not the home of ZA.
  - Practicalities: AMX exists only on Xeon (SPR+), needs `arch_prctl(ARCH_REQ_XCOMP_PERM)`,
    adds 8 KiB of XSAVE state; `tilerelease` when PSTATE.ZA=0.
  Verdict: a worthwhile *late* optimization for int8 SME kernels on Xeon hosts; never the
  basis of SME support. Idiom-recognizing whole matmul kernels is fragile; if matrix speed
  matters, thunk the BLAS/NN library entry points to host libraries (section 9.4) instead.

---------------------------------------------------------------------------------------------

## 8. Crypto mapping

Host feature facts: AES-NI/PCLMUL everywhere relevant; SHA-NI (Zen 1+, Ice Lake+, Atom);
VAES/VPCLMULQDQ (Ice Lake+, Zen 3+); GFNI (Ice Lake+, Zen 4+, Gracemont+); SHA512/SM3/SM4
(Arrow Lake/Lunar Lake and later; **confirmed by CPUID on the dev machine**; AMD [VERIFY]).

### 8.1 AES

ARM splits a round differently from x86:
`AESE(s,k) = SubBytes(ShiftRows(s ^ k))`, `AESMC(s) = MixColumns(s)`;
x86 `AESENC(s,rk) = MixColumns(SubBytes(ShiftRows(s))) ^ rk`, `AESENCLAST` omits MixColumns.

| Guest pattern                          | Host                                              | uops |
|----------------------------------------|---------------------------------------------------|-----:|
| `aese v,k` alone                       | `vpxor t,v,k; vaesenclast v,t,zero`               | 2    |
| `aese v,k; aesmc v,v` (T1 peephole)    | `vpxor t,v,k; vaesenc v,t,zero`  (zero-key trick) | 2    |
| ...followed by `aese v,k'` (T2)        | the trailing XOR of round i *is* the key add of round i+1: `vaesenc v,t,k'` | 1 |
| last `aese v,k9; eor v,v,k10`          | `vaesenclast v,t,k10`                             | 1    |
| `aesd` / `aesd+aesimc` / chains        | `vaesdeclast` / `vaesdec` with the same re-association | 2 / 1 |
| `aesmc` alone / `aesimc` alone         | `vaesdeclast t,v,zero; vaesenc v,t,zero` / `vaesimc` | 2  |

T2 gets the 1-uop/round form mechanically if the lifter decomposes AESE into
`x = xor(s,k); y = SubShift(x)` and AESMC into `MixCol(y)`; then
`xor(MixCol(SubShift(x)), k')` selects `aesenc(x,k')` and `xor(SubShift(x), k')` selects
`aesenclast`. Result: native AES-NI speed for CTR/GCM/XTS bodies. SVE2-AES on wide vectors
uses VAES ymm/zmm.

### 8.2 SHA-256 and SHA-1

- Schedule: `SHA256SU0(d,n)` **is** `sha256msg1 d,n` (same lane order). `SHA256SU1(d,n,m)` =
  `vpalignr t,m,n,4; vpaddd d,d,t; sha256msg2 d,m`, which is exactly what native x86 code
  does. Parity with native.
- Rounds: ARM keeps state as {a,b,c,d} and {e,f,g,h} (a,e in lane 0) and does 4 rounds with
  the SHA256H/SHA256H2 pair; x86 keeps ABEF/CDGH and does 2 rounds per `sha256rnds2`.
  ```
  ABEF = vshufps(efgh, abcd, 0x11)      ; lanes F,E,B,A
  CDGH = vshufps(efgh, abcd, 0xBB)      ; lanes H,G,D,C
  CDGH = sha256rnds2(CDGH, ABEF, wk)    ; rounds 1-2  (xmm0 = wk implicit)
  wk   = vpshufd(wk, 0x0E)
  ABEF = sha256rnds2(ABEF, CDGH, wk)    ; rounds 3-4
  abcd = vshufps(ABEF, CDGH, 0xBB) ; efgh = vshufps(ABEF, CDGH, 0x11)
  ```
  Recognize the pair (`mov save,abcd; sha256h; sha256h2`) in the T1 peephole: 7 uops per 4
  rounds versus 3 native. In T2 the output shuffles of one group cancel against the input
  shuffles of the next, so the state stays in x86 layout across all 64 rounds: native speed.
  [VERIFY the shuffle constants by differential test; they are derived, not copied.]
- SHA-1: `sha1rnds4` adds the round constant itself (selected by imm8) while ARM's
  SHA1C/P/M take `w+K` precomputed. Feed `wk - K_imm` (one `vpsubd` with a pool constant):
  exact for any wk. State/schedule lane order is reversed (`vpshufd 0x1B`), E is added into
  the top lane, SHA1H is a rotate. ~8 uops per 4 rounds in T1, ~4-5 with layout tracking.
  SHA1SU0 = `sha1msg1` + `vpxor`; SHA1SU1 = `sha1msg2` (after lane reversal).
- The enabling T2 mechanism for all of this is generic: **shuffles are first-class IR nodes
  with composition folding**, so "keep this value in a permuted layout while all its users
  agree" needs no SHA-specific code. It also merges the guest's `rev32` byte swap with the
  host-layout lane reversal into a single `vpshufb`.

### 8.3 SHA-512, SHA-3, SM3, SM4

- **SHA-512.** ARM's SHA512H/SHA512H2 are partial-round operators on four 128-bit state
  registers with rotating roles; x86 `vsha512rnds2` wants 256-bit ABEF/CDGH. No per-
  instruction 1:1 mapping exists. Baseline: implement each of SHA512H/H2 with scalar BMI2
  `rorx` (flag-free, 1 uop) on extracted qwords, ~20-25 uops each; this is roughly the speed
  of *native scalar x86 SHA-512*, i.e. what every x86 CPU before Arrow Lake does anyway.
  Schedule: `SHA512SU0(d,n)` = `vinserti128 y,d,n,1; vsha512msg1 y,y,..` (low half is the
  result); `SHA512SU1` similarly with `vsha512msg2` + `vpaddq` [VERIFY lane usage]; without
  the extension use shift/xor sequences (AVX-512: `vprorq` + `vpternlogq`).
  Optional T2 upgrade: match the whole 2-round dataflow group (H, H2, the surrounding
  `ext`/`add`) and emit `vsha512rnds2` (2-3x on SHA-512-heavy workloads on new Intel).
- **SHA-3.** `EOR3` = 2x `vpxor` (AVX-512: `vpternlogq 0x96`). `BCAX(a,b,c) = a^(b&~c)` =
  `vpandn; vpxor` (`vpternlogq 0xB4`). `RAX1(a,b) = a ^ rol64(b,1)` = `vpaddq b,b; vpsrlq 63;
  vpor; vpxor` (AVX-512: `vprolq` + xor). `XAR` = xor + rotate (4 uops AVX2, 2 AVX-512).
- **SM4.** Same granularity on both sides: `SM4E` <-> `vsm4rnds4`, `SM4EKEY` <-> `vsm4key4`
  (4 rounds per instruction) [VERIFY lane/byte order]. Without the x86 extension, build the
  S-box from GFNI (`gf2p8affineqb` + `gf2p8affineinvqb`), never from tables.
- **SM3.** ARM's SM3SS1/TT1A/TT1B/TT2A/TT2B are small partial-round steps (5-10 uops each
  with vector rotates emulated by shifts); `vsm3rnds2` is coarser, so it is reachable only by
  group matching in T2. SM3PARTW1/W2 vs `vsm3msg1/msg2`: similar, not identical [VERIFY].
  Low priority outside China-market crypto stacks.

### 8.4 CRC32 and PMULL

- **CRC32C** (`crc32c{b,h,w,x}`) <-> SSE4.2 `crc32`: same polynomial, same reflected
  convention, 1:1.
- **CRC32 (IEEE 0x04C11DB7: zlib, gzip, PNG, zip, xz) has no x86 instruction.** Lower each
  `crc32x` to a PCLMUL Barrett step (2 `vpclmulqdq` + xors, ~6 uops); keep the accumulator in
  an XMM register across a chain in T2 to avoid GPR<->XMM transfers. Expect ~0.5 byte/cycle
  on a serial chain versus ~2.7 byte/cycle on native ARM: a real, unavoidable regression for
  byte-serial CRC loops (the best fix is thunking libz's `crc32`, 9.4). `crc32b` may use a
  table (CRC is not secret-dependent).
- **PMULL/PMULL2** (64x64->128) <-> `vpclmulqdq` imm 0x00 / 0x11: 1:1, so GHASH/GCM and
  CRC-folding code runs at native speed. The 8-bit polynomial PMULL.8B is a rare slow path.
- RNDR/RNDRRS <-> `rdrand`/`rdseed`.

### 8.5 Fusion priority list

Must have in T1 (adjacent-pair peepholes): AESE+AESMC, AESD+AESIMC, SHA256H+SHA256H2.
T2: AES cross-round key fusion, SHA layout cancellation, CRC accumulator domain.
Later: SHA-512 and SM3 group matching.

### 8.6 Availability matrix to encode in the feature layer

For every guest crypto instruction keep three lowerings: best extension (SHA512/SM4/VAES),
generic vector (AVX2 + GFNI/PCLMUL), and a table-free scalar fallback. Advertise the guest
HWCAP whenever the generic lowering is at least as fast as the software fallback the guest
library would otherwise run (true for SHA-512 via `rorx`, SHA-3, SM4 via GFNI; measure SM3).

### 8.7 Timing-channel preservation (usually forgotten)

Guest crypto code assumes its instructions are data-independent-time (PSTATE.DIT, or just
convention). A translator can silently break that. Rules:
- never lower CSEL/CSET/CSINC/CCMP or flag materialization to host branches;
- never lower AES/SM4/GHASH/SHA instructions to secret-indexed tables;
- avoid host instructions with data-dependent timing in those lowerings (`pdep/pext` on
  Zen 1/2 are microcoded and data-dependent; `div`);
- the trap-based FP speculation (6.1) is exempt: FP timing is not a DIT guarantee.
PSTATE.DIT itself is stored and reported; the host equivalent (Intel DOITM) is an MSR the
kernel controls [VERIFY], so rox cannot strengthen the host, only avoid weakening the guest.

---------------------------------------------------------------------------------------------

## 9. Linux user-mode ABI

### 9.1 Shape of the layer

- Both sides are LP64 little-endian with the same alignment rules and (mostly) the same
  asm-generic UAPI, and guest VA == host VA. So **the default action for a syscall is
  "renumber and pass through"**; the work is an explicit deny-list of differences. This is
  far less than a 32-on-64 or cross-endian translator needs, and it is why translated Mesa
  or the NVIDIA aarch64 userspace can drive the host kernel driver without thunks.
- Fast path: SVC -> inline register shuffle (x8->rax, x0-x5 -> rdi,rsi,rdx,r10,r8,r9) ->
  host `syscall` inside a **safe-syscall stub** (QEMU's technique: the stub checks the
  pending-signal flag immediately before the `syscall` instruction, and the host signal
  handler rewinds the PC if it interrupted the stub before the instruction; this closes the
  lost-wakeup race for blocking calls). Return value convention (-errno) and errno values
  are identical on both sides.
- Runtime structure: core runtime freestanding (`no_std`, raw syscalls, own allocator, no
  host libc in the process) for control over signals, threads, TLS and address space. Guest
  threads are real host threads created with raw `clone` so tids, `CLONE_CHILD_CLEARTID`,
  robust lists and PI futexes are the kernel's own. If host-library thunking (9.4) is
  enabled, the process must instead host glibc and create threads with pthreads; decide at
  process start. Do not try to mix the two models.

### 9.2 The deny-list (pitfalls, roughly by how often they bite)

| Area                 | Difference                                                                       |
|----------------------|----------------------------------------------------------------------------------|
| Syscall numbers      | arm64 has only the generic table: no `open/stat/fork/pipe/dup2/poll/select/epoll_wait/...`; map to `openat/newfstatat/clone/...` |
| **open flags**       | `O_DIRECTORY/O_NOFOLLOW/O_DIRECT/O_LARGEFILE` have *different values* (arm64 040000/0100000/0200000/0400000 vs x86 0200000/0400000/040000/0100000). Translate in open*, `fcntl(F_GETFL/F_SETFL)`, `openat2`, and anywhere flags are echoed back |
| `struct stat`        | different field order/sizes (128 vs 144 bytes); `statx` is identical              |
| **`epoll_event`**    | packed (12 bytes) on x86-64, naturally aligned (16) on arm64: convert arrays in `epoll_ctl/epoll_pwait/epoll_pwait2` |
| `clone`              | argument order differs: arm64 `(flags, stack, ptid, tls, ctid)`, x86-64 `(flags, stack, ptid, ctid, tls)`; `clone3` struct is common |
| Signals              | frames, `ucontext`, `sigcontext` records, `sigaltstack` sizes (MINSIGSTKSZ 5120+ vs 2048), no `sa_restorer` use on arm64 (vDSO trampoline) |
| `mmap/mprotect`      | `PROT_BTI`, `PROT_MTE` (arm only), `MAP_32BIT` (x86 only); address policy is ours  |
| prctl / arch_prctl   | `PR_SVE_*`, `PR_SME_*`, `PR_PAC_*`, `PR_SET_TAGGED_ADDR_CTRL`, `PR_MTE_*` are emulated; x86 `arch_prctl` is never exposed |
| ptrace / regsets     | `NT_PRSTATUS` = `user_pt_regs`, `NT_ARM_*`; needs tracer/tracee cooperation (below) |
| **seccomp**          | guest filters test `AUDIT_ARCH_AARCH64` and arm64 numbers: they cannot be installed in the host kernel. Interpret the cBPF program at rox's syscall entry (functional, not a security boundary). Browsers and container runtimes depend on this |
| **io_uring**         | submissions bypass the syscall layer. O_* flags in OPENAT SQEs and `epoll_event` in EPOLL_CTL are wrong as written. Rewrite SQEs at `io_uring_enter`; refuse SQPOLL; hide unsupported opcodes in the probe result |
| uname / identity     | `machine = "aarch64"`, `AT_PLATFORM`, `/proc/cpuinfo`, `/proc/self/{exe,maps,auxv,cmdline,stat}`, `/sys/devices/system/cpu/**` |
| perf / bpf / userfaultfd / kcmp | arch-specific payloads; pass through where layout-compatible, else ENOSYS |
| core dumps           | write an aarch64-format ELF core ourselves on fatal signals                       |

`ioctl`: pass through by default (same LP64 layouts for DRM, V4L2, ALSA, tty, sockets); keep
a small table of arch-specific exceptions. Test with a struct-layout differ generated from
kernel UAPI headers for both architectures (compile `sizeof/offsetof` probes with the
cross compiler and the host compiler and diff the output: this finds every mismatch
mechanically; do not rely on reading headers).

### 9.3 Process environment

- **exec**: register rox with `binfmt_misc` (flags `F`, `P`, `C`, `O`) so the kernel routes
  every aarch64 ELF, including `#!` interpreters and execs from children, back into rox;
  keep an internal re-exec fallback. Guest exec of an x86-64 binary just runs natively
  (useful: guest build scripts can call host tools). Setuid guests cannot be honored.
- `/proc/self/maps` must be synthesized from rox's VMA table (hide rox, show `[heap]`,
  `[stack]`, `[vdso]`): glibc (`pthread_getattr_np`), GCs, sanitizers and unwinders parse it.
- **auxv/HWCAP**: `AT_HWCAP/HWCAP2/HWCAP3` from the persona (7.1) and kept consistent with
  emulated ID registers (EL0 `mrs` of ID_AA64* is trapped and emulated by Linux; do the
  same), `/proc/cpuinfo` "Features", and MIDR sysfs. `AT_PAGESZ=4096`, correct
  `AT_MINSIGSTKSZ`, `AT_RANDOM`, `AT_SYSINFO_EHDR`.
- **vDSO**: ship a tiny synthetic aarch64 vDSO image. It must contain
  `__kernel_rt_sigreturn` with the exact `mov x8,#139; svc #0` bytes (unwinders and
  debuggers pattern-match them) and `__kernel_clock_gettime/gettimeofday/clock_getres`
  implemented as a reserved trap encoding that the translator turns into a direct call of
  the *host* vDSO. `clock_gettime` then costs ~25 ns instead of a full syscall path.
- **Counters**: EL0 reads of CNTVCT_EL0/CNTFRQ_EL0 are common (runtimes, benchmarks):
  `rdtsc` scaled by `mulx`+shift to an advertised 1 GHz CNTFRQ (ARMv8.6 style).
- **DC ZVA**: advertise 64-byte blocks (glibc's fast paths assume 64) and lower to two
  aligned 32-byte zero stores.
- **rseq**: return ENOSYS. The kernel aborts critical sections by rewriting the *host* PC,
  which cannot be mapped to guest critical sections that the guest arms with a plain store.
  glibc and tcmalloc fall back cleanly. Provide a fast `getcpu` instead.
- **futex**: pass-through (identity addresses, real tids). Robust lists work unmodified.
- **Signals**: one host handler for everything. Synchronous faults are converted
  immediately via recovery maps; asynchronous ones are queued and delivered at safepoints
  (5.4). Host handlers are installed without SA_RESTART; guest SA_RESTART is implemented by
  rewinding the guest PC to the SVC. Build exact frames: `siginfo`, `ucontext`, and the
  `__reserved` record chain (`fpsimd_context`, `esr_context` with a synthesized ESR whose
  WnR bit comes from the host page-fault error code, `sve_context`, `za_context`,
  `extra_context`). Runtimes read these (write-vs-read fault classification) and modify PC
  and registers before `rt_sigreturn`. Reserve one RT signal for kicks and hide it.
- **fork/vfork**: host `fork` (the code cache is COW-shared for free); emulate vfork as
  fork. Keep the number of host VMAs and populated page tables small, since fork cost
  scales with them; spawn-heavy workloads (configure scripts, make) are a benchmark.
- **ASLR** is rox's job. The low-address policy for code (2.4) reduces code ASLR entropy to
  about 18 bits; document it and offer `--aslr=full` (disables imm32 tricks).
- **ptrace**: provide a built-in gdbstub first (cheap, covers "debug my guest program").
  Real guest-visible ptrace (strace/gdb running *as guests*) needs a rox-to-rox protocol
  and is late-phase work.

### 9.4 Host library thunking

Because 64-bit layouts match, thunking is an *optimization* here, not a compatibility
requirement. Rank targets by (time spent in library) x (call granularity):

- **Level 0, inside the translator**: mem*/str* (via FEAT_MOPS and, for the NEON versions,
  entry-point replacement keyed by DSO build-id + symbol), `crc32` in libz. No ABI surface,
  large payoff, do early.
- **Level 1, pure-compute C APIs**: zlib/zstd/lz4/brotli, BLAS/LAPACK/FFTW, libjpeg/png
  kernels. Easy marshalling, no callbacks. libm only as an opt-in (results are not
  guaranteed bit-identical to the aarch64 libm).
- **Level 2, GPU/window-system**: Vulkan (at the loader/ICD boundary), GL/EGL, possibly
  ALSA/PipeWire clients. Needs callbacks and function-pointer returns.
- **Never**: libc, libpthread, libstdc++ (FILE, `pthread_mutex_t` is 48 bytes on aarch64 and
  40 on x86-64, locale, TLS and unwinder state are not shareable).

Mechanism: a guest-side stub DSO with the real SONAME whose functions are a reserved
trap encoding + thunk id; host-side marshalling generated from headers (libclang) with
annotations, FEX-style. Marshalling rules that differ between AAPCS64 and SysV x86-64:

| Topic                    | AAPCS64                              | SysV x86-64                              |
|--------------------------|--------------------------------------|------------------------------------------|
| Integer arg registers    | x0-x7 (8)                            | rdi,rsi,rdx,rcx,r8,r9 (6): args 7-8 spill |
| FP/vector arg registers  | v0-v7                                | xmm0-xmm7                                |
| Struct > 16 bytes by value | pointer to caller's copy           | copied onto the stack                    |
| Small structs            | x-regs; HFA/HVA (<= 4 FP members) in v-regs | per-eightbyte INTEGER/SSE classes |
| Large struct return      | buffer address in **x8**             | hidden first argument in rdi (shifts args), returned in rax |
| Variadic                 | anonymous args in regs then stack    | same, plus `al` = number of vector regs  |
| `va_list`                | 5-field struct                       | 1-element array of a 4-field struct      |
| `long double`            | IEEE binary128                       | x87 80-bit: **do not thunk**             |
| `char`                   | unsigned                             | signed (semantics only, not layout)      |

Around every host call: spill guest registers living in SysV caller-saved host registers
(all XMM, rsi, rdi, r8-r11), switch MXCSR to the host default (re-mask invalid), save upper
YMM/ZMM state if SVE state is live and `vzeroupper`, copy `errno` where the API uses it.
Callbacks need JIT-generated host-callable trampolines per (guest function pointer,
signature) and must work on host-created threads (attach a `CpuState` on demand); returned
host function pointers (`vkGetInstanceProcAddr`, `glXGetProcAddress`) must be wrapped as
guest-callable stubs. No `longjmp` or C++ exceptions across the boundary. Verify the host
library's SONAME/symbol versions against the headers the thunks were generated from.

---------------------------------------------------------------------------------------------

## 10. System mode

### 10.1 Two executors behind one vCPU abstraction

| Executor | Where the DBT runs | Guest memory access | Expected speed |
|----------|--------------------|---------------------|----------------|
| **S: softmmu** | ordinary host process/thread per vCPU | inline software TLB (~7 uops + 2 loads + branch per access) | 2-3x faster than QEMU TCG; 30-50% of rox user mode |
| **V: virtualization-assisted (Captive-style)** | inside an x86-64 VM (KVM/WHP/HVF), ring 0 "unikernel" runtime | plain x86 memory operands; x86 page tables shadow the guest's stage-1 tables | close to rox user mode |

S is the portable fallback (no hypervisor, CI, restricted hosts) and the first thing to boot
a kernel with. V is the performance design. Architectural consequence to accept on day one:
**the DBT core (decoder, T1/T2, code cache, runtime) must be `no_std` + `alloc` behind a
small platform trait** (map/protect memory, take faults, time, cross-CPU kicks), because the
same code runs as a Linux user-mode library, in a softmmu process, and on bare metal in
ring 0 of a VM. Retrofitting this later is a rewrite.

### 10.2 The first-order problem with V that is easy to overlook: VA width

An AArch64 guest has **two 48-bit regions** (TTBR0: `0..2^48`, TTBR1: top 2^48) = 49 bits of
VA. x86-64 4-level paging has 48 bits *total* (two 47-bit halves). A VA_BITS=48 arm64 Linux
uses all four 47-bit "quarters" (user low and user high near 2^48; kernel linear map at
`0xffff_0000...` and vmalloc/kimage at `0xffff_8000...`). Identity mapping of guest VA to VM
VA is therefore impossible on a 4-level host. Options:

1. **LA57 hosts** (5-level paging; Intel server since Ice Lake, AMD Zen 4+ [VERIFY]; *not*
   the dev machine): both guest regions map at identity (`0xffff_xxxx...` is canonical in a
   57-bit space), runtime in an unused slice. Zero per-access cost. Requires the hypervisor
   to expose LA57 to the VM.
2. **4-level host, guest kernel built with VA_BITS <= 47** (4K/39-bit, as Android GKI uses,
   or 16K/47-bit): identity, zero cost. Ship/recommend such a kernel config as the "fast"
   guest; this is the practical fast path on client CPUs.
3. **4-level host, generic VA_BITS=48 guest**: separate shadow roots for the EL0 view and
   the EL1 view, each folding its 48-bit region with `sext48(va)` (2 flag-free uops per
   access with BMI2 `shlx/sarx`). EL1 access to user memory is not mapped in the EL1 view:
   handle uaccess through helpers (advertise FEAT_MOPS so the kernel's usercopy is a few
   CPY* instructions = one helper call each; LDTR/STTR get an explicit software check).
   Still far cheaper than a software TLB, but measure before promising numbers.
State clearly in user-facing docs which mode a given host+guest combination gets.
[VERIFY how Captive handled this; I recall its ARMv8 support but not the details.]

### 10.3 V-mode design

- **Shadow page tables are a TLB, not a mirror.** ARM requires TLBI after changing a live
  mapping, so there is no need to write-protect guest page tables: fill shadow PTEs lazily
  in the in-VM `#PF` handler (walk guest stage-1, install the x86 PTE, ~200-400 cycles, no
  VM exit), and drop them on guest TLBI (`invlpg`/`invpcid`). TLBI...IS variants broadcast
  via in-VM IPIs.
- **ASID -> PCID.** Keep an LRU of shadow roots keyed by (TTBR0/ASID, TCR, SCTLR.M, view);
  guest context switch = `mov cr3` with PCID and no flush. Global (nG=0) kernel mappings live
  in a shared upper subtree linked into every root, so they are populated once. VMID is
  irrelevant until EL2 is emulated (not planned initially; PSCI via an HVC/SMC conduit).
- **EL0 in ring 3, EL1 (and the runtime) in ring 0, one shadow tree per address space.**
  EL0-accessible pages get U=1, kernel-only pages U=0, so the CPU enforces the guest's
  user/kernel split and protects the runtime from translated EL0 code. Guest `svc` is a host
  `syscall` into the runtime's entry stub; `eret` to EL0 is `sysretq`/`iretq`.
  - **ARM PAN maps onto x86 SMAP** almost exactly (ring 0 touching U=1 pages faults unless
    EFLAGS.AC): guest `msr pan` -> `stac`/`clac`. AC is outside the lahf/sahf byte, so it
    does not collide with the NZCV convention.
  - Execute permissions (UXN/PXN) are checked at translation time, not by NX.
  - AF/dirty: fill on first access sets AF; map read-only first and upgrade on write to
    maintain dirty state (HAFDBS semantics if advertised).
  - Translated EL1 code can scribble on the runtime (same ring). That breaks the emulation,
    not the host: **EPT is the security boundary**, which is a genuine advantage over an
    in-process softmmu JIT.
- **Keep hot device paths inside the VM**: GICv3 CPU interface (ICC_* system registers),
  distributor/redistributor state, generic timer (CNTV/CNTP via LAPIC TSC-deadline),
  `cntvct_el0` (inline scaled `rdtsc`), SGIs (x2APIC IPIs). WFI = `hlt`. VM exits are then
  limited to real device I/O, which virtio batches. This also keeps V usable under nested
  virtualization (the dev machine), where each exit is an order of magnitude dearer.
- Interrupt delivery: host interrupt in the VM -> mark pending -> safepoint request (5.4)
  -> guest exception entry at an instruction boundary. Exception entry/return, system
  register side effects, and MMIO instruction emulation are runtime calls, not exits.
- Cheap exceptions are a second dividend: FP invalid traps (6.1), first-fault fixups,
  SMC and poll faults cost ~100-300 cycles in-VM instead of 1-5 us signals.

### 10.4 S-mode design (softmmu)

- Per-vCPU direct-mapped TLB with separate read/write/exec tags and a host addend (QEMU
  layout is fine), 1-2k entries plus a small victim TLB; **keep 4 ASID-tagged TLB sets** so a
  guest context switch is a pointer swap instead of a flush. Inline fast path, out-of-line
  slow path with page walk, MMIO dispatch and cross-page handling.
- T2 can amortize: one TLB check per (base register, page) per region, hoisted checks for
  SP-relative accesses, and combined checks for LDP/STP.
- Everything else (GIC, timer, PSCI, devices) is shared with V through the platform trait.

### 10.5 Hypervisor-neutral boundary

Define the least common denominator and code only to it:
`create VM; map GPA slots backed by host memory; create vCPUs with full x86-64 register
access; run until exit {hypercall/IO port, MMIO/EPT fault, HLT, shutdown}; inject or
in-kernel-deliver interrupts; read TSC frequency`. KVM, WHP and Hypervisor.framework (Intel)
all provide this. Differences to isolate in the shim: in-kernel LAPIC (KVM yes, WHP yes via
APIC emulation mode, HVF limited [VERIFY]) -> otherwise a paravirtual timer/IPI hypercall;
ioeventfd/irqfd (KVM only) -> otherwise a userspace exit plus an injection call; exit cost.
The in-VM runtime never talks to the hypervisor directly except through a ~10-call
paravirtual interface (console, device kick, shutdown, memory balloon, clock).
Intel-Mac HVF is the lowest-priority backend (shrinking platform).

### 10.6 Machine and device model

- **Mimic QEMU's `virt` machine** (same memory map, same DT bindings: PL011, PL031, GICv3,
  virtio-mmio and/or generic ECAM PCIe, PSCI, fw_cfg only if UEFI is wanted). Then existing
  kernels, initramfs images, EDK2/U-Boot builds and, crucially, **QEMU itself as a
  differential reference** work unchanged. Generate the DTB with `vm-fdt`. Start with direct
  kernel boot (Image + DTB + initrd, EL1, MMU off).
- **GICv3**: distributor, per-CPU redistributors, system-register CPU interface. Skip the
  ITS; for MSI use GICv3 MBI ranges (SPI-backed MSIs, supported by Linux) or stay on
  virtio-mmio first. No EL2, no GIC virtualization interface initially.
- **Devices: reuse through vhost-user rather than writing device models.** rox implements
  the virtio transport and a vhost-user front end (rust-vmm `vhost`, `virtio-queue`,
  `vm-memory` with memfd-backed RAM); backends come from the ecosystem: virtiofsd,
  qemu-storage-daemon (qcow2 and friends) or SPDK for block, passt for user-mode
  networking, rust-vmm `vhost-device-*` (rng, sound, input, gpu, vsock), crosvm/QEMU GPU
  backends. On non-Linux hosts provide in-process implementations behind the same
  `VirtioDevice` trait (block, net, console, rng first).
- QEMU can also expose its PCI device models out of process over vfio-user [VERIFY
  maturity]; treat that as an optional bridge for exotic devices, not a foundation.
  Do not link QEMU into rox (unstable internal APIs, GPL coupling).
- Design snapshot/restore of `CpuState` + device state early: "booted to login prompt"
  snapshots are the fixtures for system-mode differential tests and benchmarks.

### 10.7 What a typical design gets wrong in system mode

- Treating softmmu as the design and virtualization as an optimization; the core must be
  freestanding from the start to ever run in a VM.
- Assuming guest VA fits host VA.
- Putting the interrupt controller and timer in the host process (an exit per interrupt
  acknowledge and per timer reprogram).
- Flushing all translations/TLBs on every guest context switch.
- Emulating `cntvct_el0`, `mrs tpidr_el0`, `msr daif` and friends through helper calls;
  they are among the hottest instructions in kernel code and must be inline.

---------------------------------------------------------------------------------------------

## 11. Verification and performance methodology

### 11.1 Oracles, in order of authority

1. **Real hardware traces** (RISU-style): random instruction sequences executed on real
   cores (Graviton 2/3/4 for N1/V1/V2, a Cortex-A76 board, Apple Silicon under Linux, an
   SVE2/SME2 phone-class core when needed), recording register/flag/FPSR/memory deltas.
   Check the traces into the repo so CI on x86 needs no ARM machine. Hardware is the
   arbiter for NaN payloads, FPSR bits, and anything CONSTRAINED UNPREDICTABLE.
2. **The machine-readable architecture** (AARCHMRS JSON for encodings/features; ASL
   pseudocode via ASLi/ASLRef, or the Sail ARM model, which compiles to a C emulator and
   feeds Isla for symbolic execution). Use it to *generate* the decoder and to cross-check
   T0. [VERIFY licensing of the pseudocode-bearing packages before generating shipped code
   from them; the BSD-licensed JSON release may not include ASL.]
3. **QEMU** (present on the dev machine): a convenient second opinion and the system-mode
   lockstep partner (same `virt` machine, compare CPU state per block via TCG plugin or
   gdbstub to find the first divergence when a kernel fails to boot). Not ground truth.
4. **Self-consistency: T0 vs T1 vs T2** on identical inputs; cheapest, always on.

### 11.2 Techniques specific enough to schedule

- **Exhaustive decode test**: all 2^32 instruction words, rox decoder vs spec-derived
  decoder (class, operands, UNDEFINED-ness per feature set). ~2 core-minutes. Possible only
  because the guest is fixed-width; it eliminates an entire bug class permanently.
- **Exhaustive value tests where the domain is small**: every f32 input for unary FP ops
  (FRECPE, FRSQRTE, FCVT*, FRINT*, FSQRT: 2^32 cases each), all f16 pairs for half-precision
  binary ops (2^32), all 16-bit lane pairs for 8/16-bit NEON ops, all NZCV x condition
  combinations, all immediates of bitfield/logical-immediate encodings.
- **Tier-differential fuzzing**: random valid blocks, then random CFGs with bounded loops,
  random initial state, memory confined to a scratch arena. Compare T0/T1/T2 final state,
  memory, flags and fault reports. Add *random unmapped pages* (tests recovery maps),
  *random asynchronous signals* (tests safepoints), *random IC IVAU* (tests invalidation),
  and *random subsets of T2 passes* with "optimization fuel" for automatic bisection.
- **SMT equivalence for templates and rewrite rules** (Alive2-style): ARM semantics from
  Sail/Isla, x86 semantics for the emitted subset, prove equality of the mapped state
  including the declared flag kind/polarity. Practical for integer and integer-SIMD; use
  exhaustive/randomized testing for FP.
- **FP conformance**: Berkeley TestFloat against SoftFloat built with its ARM
  specialization (default NaN, tininess-before-rounding); this is also the engine behind
  T0 and the trap handler.
- **Memory-model litmus tests**: herdtools7 `diy7`/`litmus7` generate AArch64 litmus
  binaries; run them under rox for millions of iterations and assert that no outcome
  forbidden by the ARM model appears (STLR/LDAR Dekker, exclusives, LSE, mixed sizes).
- **Translator fuzzing for memory safety**: coverage-guided fuzzing of decoder/T1/T2 with
  arbitrary bytes; the translator consumes untrusted input by definition.
- **ABI layout differ** (9.2) for syscall/ioctl structs; **kselftest arm64** (signal frames,
  FP/SVE/SME state, hwcap, tags) run as guests; LTP; glibc, musl libc-test, Go, OpenJDK
  jtreg tier1, V8 and CPython suites as system-level stressors; kvm-unit-tests (arm64) and
  in-guest LTP/stress-ng for system mode.
- **Latency/throughput unit tests for templates**: a nanoBench-style harness asserting that,
  e.g., a translated FADD chain runs at host `vaddsd` latency and a translated
  `ldr; add; str` at the expected uop count. Catches false dependencies, domain crossings
  and accidental flag saves that functional tests cannot see.

### 11.3 Measuring "% of native" honestly

- Definition: **same source, same compiler and version, equivalent flags, built for aarch64
  and run under rox, versus built for x86-64 and run natively on the same machine.** Report
  `t_native / t_rox` per benchmark and the geomean. Report two native baselines: generic
  (`-O2`, x86-64-v3 vs armv8.2-a) and "best native" (`-march=native`), because native AVX2/
  AVX-512 vectorization is something a NEON binary cannot have.
- Report cold (empty cache), warm (persistent cache) and steady state separately, and
  include translation time and memory overhead (RSS, code-cache bytes per guest byte).
- Never present "rox on a fast x86 vs native on a slower ARM box" as percent-of-native;
  label cross-machine numbers as such. Never use QEMU as the only baseline.
- Hygiene: bare-metal Linux for published numbers (WSL2/Hyper-V adds noise and may hide
  PMU counters [VERIFY `perf stat` on the dev box]); pin to P-cores and separately to
  E-cores; fixed governor; >= 5 runs with confidence intervals; verify outputs.
- Workloads: SPEC CPU 2017 (and 2006 for comparability with the literature); LLVM
  test-suite; Geekbench aarch64 Linux build (third-party binary, real-world codegen);
  compile workloads (clang/gcc/rustc: big code footprint, cold code, process spawning);
  interpreters (pyperformance: indirect-branch stress); guest JITs (Node/V8 Octane or
  JetStream, OpenJDK DaCapo/Renaissance, LuaJIT: SMC + signals + compile latency); Go
  (goroutine switches, async preemption); crypto (`openssl speed`); codecs with hand-written
  NEON (dav1d, x264, libjpeg-turbo); ML inference (XNNPACK, llama.cpp: dotprod/i8mm);
  string/JSON (simdjson, ripgrep: movemask idioms); databases and servers (redis, nginx,
  pgbench: syscalls, epoll, atomics, STLR policy); BLAS/FFTW/NPB.
  System mode: boot time, in-guest kernel build, fio, iperf, hackbench, lmbench.
- Always-on instrumentation: perf jitdump/perf-map output from day one; host counters per
  run (uops retired per guest instruction, branch and indirect mispredicts, DSB vs MITE uops,
  L1I/ITLB misses, `machine_clears.smc`, `assists.fp`); rox-internal counters (RAS pairing
  hit rate, indirect lookup misses, FP/TBI/first-fault trap counts, STLR drains, tier-up
  latency, cache hit rate). A nightly dashboard of these is worth more than any single
  benchmark number.

---------------------------------------------------------------------------------------------

## 12. Hidden performance killers and structural advantages (ARM -> x86 specifically)

### 12.1 Killers, roughly by expected impact

1. **Host flag clobbering** between a guest compare and its consumer (and by translator
   glue). Mirror image of the x86-guest problem; section 3.
2. **Register deficit** (31 -> 14-15 GPRs, 32 -> 16 vectors), aggravated because the ARM
   compiler already *spent* its 31 registers: constants and addresses hoisted into registers
   (ARM immediates are small) occupy host registers for nothing. T2 should **de-hoist**:
   treat guest registers holding known constants/addresses as immediates or displacement
   operands again.
3. **Indirect control flow**: returns without RAS pairing, shared dispatcher jumps,
   interpreter `br` dispatch. Sections 5.2-5.3.
4. **Front-end pressure from code expansion**: 1.5-2x bytes, long encodings (disp32 state
   accesses, VEX/EVEX, REX2), uop-cache and L1I/ITLB misses. Keep hot code dense and
   contiguous, cold paths out of line, huge pages, and measure DSB coverage.
5. **x86 self-modifying-code machine clears**: any store near code that is in the pipeline
   flushes it. Never put writable data (counters, IBTC entries, patchable literals) on the
   same pages as hot code, batch chain patches, and watch `machine_clears.smc`.
6. **64-bit address materialization** (ADRP/BL constants). Section 2.4.
7. **NEON idioms that emulate x86 instructions the ARM side lacks**: movemask (`shrn`/`addv`
   sequences), popcount (`cnt+addv`), SAD, remainder (`sdiv+msub`), ctz (`rbit+clz`). Each is
   3-6 guest instructions that should become 1 host instruction; without fusion each guest
   instruction becomes 2-5 host uops instead.
8. **NEON operations with no AVX2 form**: 8-bit shifts/multiplies, signed variable shifts,
   multi-table TBL, 32/64-bit saturation, rounding/narrowing saturation, RBIT/CNT.
9. **FP fixups**: FMAX/FMIN (3 uops), FMAXNM, unsigned and ties-away conversions, scalar
   upper-bit zeroing, estimates; and **denormal microcode assists** (6.4).
10. **STLR as `xchg`** for plain release stores (4.5) and LL/SC loops when LSE is not used.
11. **Split locks** (4.4): rare but catastrophic (10 ms stalls or SIGBUS).
12. **Multi-effect instructions**: LDP/STP with writeback, pre/post-index, bitfield moves,
    CSINC/CSNEG, CCMP: each is 2-4 host uops. Prologue/epilogue-heavy code feels this.
13. **TBI in tagged processes** (Android, HWASan): +0.3-0.5 uops per access (4.2).
14. **Trap latency**: FP speculation traps, guest runtimes that use SIGSEGV deliberately
    (JVM safepoint polls and null checks, Wasm bounds traps, Go preemption signals). Budget
    <= 3 us per synchronous guest signal on Linux; in V-mode exceptions are ~50x cheaper.
15. **Spin-wait calibration**: `yield` is a NOP on Arm cores and guests use `isb` as a short
    pause; x86 `pause` is ~40-140 cycles depending on uarch [VERIFY]. Mapping `yield` to
    `pause` stretches every spin loop by one or two orders of magnitude and changes lock
    behaviour. Map `yield` to nothing; pick the `isb`-in-a-loop mapping by measurement.
16. **Hot system-register reads**: `mrs tpidr_el0` (every TLS access), `cntvct_el0`, FPCR/
    FPSR. Must be one inline load or `rdtsc` sequence, never a helper call.
17. **Helper-call overhead**: all XMM registers are caller-saved in SysV. Use a custom
    preserve-everything convention (assembly stubs) for hot helpers; keep T1 templates
    helper-free for everything in the top 99.9% of dynamic instructions.
18. Hybrid hosts: E-cores have no uop cache and split 256-bit ops; tune for P-cores but
    measure both. AMD vs Intel differences (`pext/pdep` on Zen 1/2, masked stores, gathers).

### 12.2 Advantages of this direction

1. **TSO host**: no barriers for ordinary accesses; no hardware TSO switch needed (Rosetta 2
   needed one in the other direction). LSE atomics map 1:1 onto `lock`-prefixed forms.
2. **Fixed-width, aligned guest instructions**: trivial decode, exhaustive decoder testing,
   sound static code discovery (real AOT), cheap lookahead for flag liveness, no overlapping
   instructions.
3. **Architected I-cache maintenance**: SMC detection is free (5.5).
4. **Few flag producers, no PF/AF**, and CMP conditions map 1:1 onto x86 condition codes.
5. **x86 addressing modes and memory operands** are a superset of AArch64's; `lea` gives
   flag-free 3-operand arithmetic; imm32 everywhere; RMW forms absorb spills.
6. **Host page size (4K) never exceeds the guest's.**
7. **Same LP64 little-endian data model and generic Linux UAPI**: pass-through syscalls and
   ioctls; identical FP formats, rounding modes and FMA; W-register zero-extension equals
   x86 32-bit semantics; VEX.128 upper-zeroing equals the V/Z register rule.
8. **x86 has things ARM code emulates laboriously** (`pmovmskb`, `popcnt`, `pext/pdep`,
   `psadbw`, `pcmpestri`, `rep movsb`, `idiv` remainder): idiom fusion can make translated
   code *shorter* than the original in those kernels.
9. **Clean guest ISA**: no x87, no segments, no partial-register or partial-flag semantics,
   no trapping FP in practice. The semantic surface is a fraction of an x86 guest's.
10. **Host mechanisms with no ARM-host analogue**: a segment base as a free base register
    (non-identity mode, shadow dispatch map), unmasked SSE exceptions as a free NaN/invalid
    detector, SMAP for PAN, PCID for ASIDs, LAPIC/TSC-deadline for guest timers.
11. Wide, deep modern x86 cores (large ROB, strong indirect predictors, memory renaming)
    absorb the residual uop expansion when the front end is not the bottleneck.

---------------------------------------------------------------------------------------------

## 13. Roadmap and risks

Assumes 3-5 senior engineers; durations are aggressive. Host baseline for everything:
**x86-64-v3 + AES-NI + PCLMUL** (Haswell/Zen 1 or newer). Do not support pre-AVX2 hosts: it
buys VEX everywhere, BMI2 flag-free shifts, FMA, and removes a whole matrix of fallbacks.

| Phase | Scope | Exit criteria (all measurable) |
|-------|-------|--------------------------------|
| **P0 Foundations** (3-5 wk) | Spec-generated decoder; semantics DSL; T0 for integer + scalar FP + core NEON; ELF loader, minimal syscalls; differential harness vs QEMU and Sail; perf/jitdump plumbing | Exhaustive 2^32 decode agreement; T0 clean on 10^8 RISU-style instruction executions vs QEMU and on golden traces from >= 1 real ARM machine; static hello-world and CoreMark run under T0 |
| **P1 T1 user mode** (8-10 wk) | Template JIT, static register map, flag liveness + pair fusion, chaining, shadow-map dispatch, call/ret pairing, precise faults, signals, threads, futex, safe-syscall, syscall deny-list, LSE, dynamic glibc binaries | bash, coreutils, python3, gcc run; LTP syscalls pass rate >= qemu-user's; T0-vs-T1 fuzz clean for 24 h; CoreMark/SPECint-like >= 50% of native; >= 3x qemu-aarch64 geomean; T1 throughput >= 5 M guest insns/s/core |
| **P2 Fidelity + breadth** (6-8 wk) | Full NEON, crypto fusions, strict FP machinery (unmasked-invalid traps, adaptive rewrite), MOPS + level-0 thunks, guest JITs (IC IVAU path), Go/JVM/Node, persistent cache for T1, vDSO, binfmt_misc | TestFloat (ARM specialization) clean incl. NaN and flags; exhaustive f32 unary tests pass; `openssl speed` AES-GCM and SHA-256 >= 85% of native; Octane under Node correct; DaCapo subset and `go build std` pass; litmus7 suite shows no forbidden outcome; warm start of a large binary <= 1.3x native |
| **P3 T2 + AOT** (10-14 wk) | SSA region compiler, regalloc, flag rematerialization, idiom fusion, recovery maps, background compile, profile-guided indirect inlining, whole-binary AOT into the cache | Steady-state <= 1.30 host uops per guest instruction (SPECint-like geomean, bare metal); >= 70% of native integer and >= 75% FP on the AVX2 dev machine; three-way fuzz clean for 72 h with random pass subsets; zero regressions on P1/P2 suites |
| **P4 System mode** (10-14 wk) | S: softmmu, GICv3, timers, PSCI, virtio-mmio + vhost-user, SMP, snapshot. V: in-VM runtime, shadow paging, PCID, ring split, PAN/SMAP, KVM then WHP | S boots Debian arm64 (4 vCPUs) to login in <= 0.5x QEMU-TCG time; in-guest kernel build >= 2x QEMU-TCG (S) and >= 5x (V); kvm-unit-tests gic/timer/psci pass; 24 h in-guest LTP + stress-ng stable; V runs on KVM (incl. nested) and WHP |
| **P5 Extensions** (ongoing) | SVE/SVE2 (VL 128/256/512), SME functional, AVX-512/AVX10 and APX backends, level-1/2 thunks (zlib, BLAS, Vulkan), gdbstub then ptrace, HVF, MTE/PAuth/BTI opt-in modes, non-identity mode | kselftest arm64 fp/sve/sme suites pass; RISU SVE traces from Graviton clean; SVE OpenBLAS/x264 correct; APX backend <= 1.15 uops/insn when hardware exists; Vulkan demo via thunks |

Dev-machine notes: Arrow Lake under WSL2 gives AVX2 + GFNI + VAES + SHA512/SM3/SM4 +
VNNI-INT8 but no AVX-512/APX/AMX/LA57/LAM. That makes it a good worst-case target for
P0-P3. For P4 it means V-mode's zero-cost path needs a VA_BITS<=47 guest kernel (10.2) and
all exits are nested. Arrange CI hosts early: Zen 4/5 (AVX-512, AMD behaviours), a Xeon
SPR+ (AMX, LA57), an older Haswell/Skylake (no GFNI/VAES/SHA-NI: generic lowerings), and a
Nova Lake-class machine for APX/AVX10.2 when available [VERIFY availability].

### Ranked risks

1. **Expectation risk on "99%".** Not attainable in general; a best-in-class result
   (75-85% geomean) will read as failure unless the metric is redefined now (expansion
   ratio, per-class budgets, honest methodology).
2. **T2 correctness** (recovery maps x flags x regalloc x idioms). Mitigate with three-way
   differential fuzzing from the first commit, SMT-checked rewrite rules, per-pass kill
   switches and optimization fuel.
3. **FP strategy** (unmasked-invalid traps): trap storms, host-library interaction, Windows
   SEH cost. Mitigate with adaptive per-site rewrite, global masked fallback, V-mode cheap
   exceptions; keep `--fp-exact` and `--fp-fast` as explicit modes.
4. **Runtime async-safety** (signals x threads x translator locks x fork): the classic
   user-mode-emulator bug farm. Freestanding core, explicit lock hierarchy, handlers that
   only enqueue, safe-syscall stub, Go and JVM suites as stressors.
5. **Memory-model corner cases** (STLR/LDAR lazy barrier, LL/SC ABA, split locks).
   Conservative defaults first (`xchg`), litmus-driven validation before each relaxation.
6. **Address-space constraints**: 47-bit host VA, low-address code policy vs ASLR, TBI,
   and in V-mode the 49-bit guest vs 48-bit host problem. `GuestPtr` discipline and a
   working non-identity mode are the insurance.
7. **Linux ABI long tail** (ioctl, /proc, seccomp, io_uring, ptrace, containers). Layout
   differ + LTP + real applications; binfmt_misc with a static binary for container use.
8. **Persistent cache**: stale or poisoned cache means silently wrong code. Content hashes,
   versioned keys, ownership checks, a one-flag kill switch, and "run with cache disabled"
   in CI.
9. **Host diversity**: Intel vs AMD instruction costs and semantics (`rcpps`, `pdep`,
   masked stores, gathers), P/E cores, kernel features (FSGSBASE, split-lock policy, shadow
   stacks), WSL2 quirks. Capability layer + per-uarch cost tables (uops.info) + multi-host
   CI.
10. **Scope**: user mode + system mode x three hypervisors + SVE2/SME + thunks is several
    products. Gate phases; SME, HVF and ptrace last.
11. **Licensing/dependencies**: ARM pseudocode licence for generated code, Sail model
    terms, no GPL QEMU code in-tree (use Berkeley SoftFloat 3e, BSD) [VERIFY].
12. **Rust specifics**: `no_std` core, `panic=abort`, no unwinding through JIT frames,
    hand-written assembly stubs for entry/exit/helpers (custom conventions are unstable in
    Rust), careful `unsafe` boundaries around the code cache and signal handlers.
13. **Speculative side channels**: in user mode and S-mode the guest shares an address
    space with rox; V-mode has a hardware boundary. Document the threat model.

---------------------------------------------------------------------------------------------

## Appendix A. Defaults and knobs

| Topic | Default | Knob / alternative |
|-------|---------|--------------------|
| Flags across indirect edges | strict (flags parked in AX across lookups, `jrcxz` return check) | `abi-flags` (assume dead across BL/BLR/RET) |
| CCMP lowering | branchless operand-select | branchy (timing-unsafe) |
| NaN/invalid handling | unmasked-invalid trap + adaptive rewrite | `--fp-exact` (adds FMA/QC/tininess checks), `--fp-fast` |
| FRECPE/FRSQRTE | exact ARM tables | `--fp-fast-estimates` |
| Denormals | exact (may hit host assists) | `--fp-daz` per application |
| STLR | `xchg` (P1) -> lazy release barrier (P3) | always-`xchg` |
| LL/SC | cmpxchg-based + idiom fusion | `--strict-llsc` |
| TBI | speculate untagged, fault-driven switch | start tagged |
| Address space | identity, code below 2 GiB | `--aslr=full`, non-identity (`gs:`) mode |
| CPU persona | host-dependent (7.1); no SVE on AVX2 hosts; no PAuth/BTI/MTE/LSE2/SME | `--cpu=max`, per-feature flags |
| SMC | IC IVAU + kernel-mediated invalidation | paranoid write-protect mode |
| rseq | ENOSYS | - |
| System-mode executor | V if a hypervisor is available, else S | force S |

## Appendix B. Workspace sketch

```
rox-spec      build-time: AARCHMRS -> decoder tables, feature model, sysreg tables
rox-decode    no_std: Inst enum, exhaustive-tested decoder
rox-sem       no_std: semantics DSL -> T0 interpreter, T2 lifter, SMT model export
rox-softfloat no_std: ARM-specialized softfloat (T0, trap handler)
rox-asm       no_std: table-driven x86-64 encoder (legacy/VEX/EVEX/REX2/APX), relocations
rox-t1        no_std: templates, flag liveness, pair fusion, fault side tables
rox-t2        no_std: SSA IR, passes, selector, regalloc (regalloc2), recovery maps
rox-cache     code cache, chaining, shadow map/IBTC, invalidation, persistent format
rox-rt        no_std: CpuState, entry/exit stubs (asm), safepoints, helpers, platform trait
rox-linux     user mode: loader, VMA allocator, syscalls, signals, vDSO, /proc, thunks
rox-sys       system mode: MMU (softmmu + shadow), exceptions, sysregs, GICv3, timer, PSCI
rox-vmrt      bare-metal runtime for V mode (ring 0, IDT, paging, APIC, paravirt calls)
rox-hv        host shims: KVM, WHP, HVF behind one trait
rox-dev       virtio transports, vhost-user front end, in-process devices (rust-vmm)
rox-test      RISU-style generator/replayer, tier-differential fuzzer, litmus runner, benches
```

## Appendix C. Things to verify before relying on them

- APX/AVX10.2 availability (Nova Lake, Diamond Rapids, AMD plans) and whether AVX10.2
  guarantees 512-bit on client parts; encoder support in any third-party assembler used.
- AVX10.2 `vminmax*`, saturating `vcvtt*2*s`, `vucomx*` exact semantics vs FMAX/FMIN/
  FMAXNM, FCVTZ*, FCMP EQ; AVX-512DQ `vrange*` zero/NaN behaviour.
- x86 FMA NaN-priority table vs ARM FPProcessNaNs3; `vdpbf16ps` vs BFDOT (EBF=0).
- x86 SHA512/SM3/SM4 operand layouts vs the ARM instructions; AMD support for them.
- Linux: LAM modes supported, UAI status, user IBT status, user shadow-stack opt-in
  mechanics, split-lock policy defaults, FSGSBASE on all target kernels, `PR_SET_MM`
  permissions, glibc MOPS/SVE ifunc selection order and MIDR checks, outline-atomics
  defaults per toolchain/distro.
- Memory renaming conditions per uarch (which base registers/displacements qualify).
- `pause` latency and denormal-assist behaviour on Arrow Lake P/E cores and Zen 4/5.
- Whether Rosetta 2 and current FEX pair CALL/RET exactly as described; how Captive
  handled 48-bit AArch64 guest regions on 4-level hosts.
- ARM architectural details asserted from memory: LDP fault behaviour (no register update),
  partial STP writes on fault, FEAT_LSE2 atomicity scope, FCMGE/FCMGT signalling on quiet
  NaN, CCMN-as-CMP-negated-immediate equivalence, TBI and instruction addresses.
- HVF (Intel) in-kernel APIC support; WHP APIC emulation modes; vfio-user maturity in QEMU.
- `perf` hardware counters under WSL2 on the dev machine; nested-KVM exit costs.
- Licensing of AARCHMRS pseudocode and Sail ARM for generated code.
