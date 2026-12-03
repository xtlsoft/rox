# 06 — CPU persona, FP, NEON, SVE/SVE2, SME, crypto

Detail and rationale: [research memo](../research/design-memo.md) §6–§8.

## 1. Host tiers and detection

| Tier | Requires | Examples |
|------|----------|----------|
| **v3** (minimum) | x86-64-v3 (AVX2, FMA, BMI1/2, LZCNT, MOVBE, F16C) + AES-NI + PCLMULQDQ | Haswell+, Zen 1+ |
| v3+ | + SHA-NI, GFNI, VAES, VPCLMULQDQ, AVX-VNNI(-INT8/16), AVX-IFMA, AVX-NE-CONVERT, SHA512, SM3, SM4 | the dev box (Arrow Lake) |
| v4 | AVX-512 F/BW/DQ/VL (+VBMI/VBMI2/BITALG/VPOPCNTDQ/FP16/BF16) | Zen 4/5, Xeon SPR+ |
| avx10.2 | AVX10.2 (`VMINMAX*`, saturating converts, `vucomx*`) | Nova Lake, Diamond Rapids (not shipping as of 2026-11) |
| apx | APX (independent of the vector tier) | same |
| amx | AMX-TILE/INT8/BF16(/FP16/COMPLEX/TF32) | Xeon SPR+ |

Detection uses **raw CPUID + XGETBV**, never `/proc/cpuinfo` or `is_x86_feature_detected!`
alone. The dev box's 6.6 kernel hides sha512/sm3/sm4/avx_ifma in `/proc/cpuinfo` even though
CPUID reports them. AMX additionally needs `arch_prctl(ARCH_REQ_XCOMP_PERM)`.

## 2. The CPU persona is a product decision

The features rox advertises (HWCAPs, ID registers, `/proc/cpuinfo`, MIDR) **steer which code
paths guest libraries pick**. `-cpu max` thinking is a performance bug. A single `Persona` value
drives the auxv, EL0 `MRS` of ID registers, `/proc/cpuinfo`, `/sys/devices/system/cpu`, and
decoder gating in `--strict-features` mode.

| Host | Persona | SVE |
|------|---------|-----|
| AVX2 (v3/v3+) | Neoverse-N1-like v8.2+: LSE, LRCPC, DotProd, I8MM, crypto (AES/PMULL/SHA1/SHA2/SHA3/SHA512/SM3/SM4), CRC32, RDM, FlagM, JSCVT, **MOPS** | **off**; opt-in SVE2 at VL=128 for binaries that require SVE |
| AVX-512VL / AVX10 | V1/V2-like: the above + SVE2 (+BF16, FP16) | on, **VL=256** (EVEX.256 + k-masks + 32 regs); VL=512 opt-in |
| + AMX | as above | SME still off by default |

* Never advertised by default: PAuth, BTI, GCS, MTE, LSE2, SME. Every instruction is still
  *implemented*, so binaries built with a high `-march` run. Only the advertisement is selective.
  `--cpu=max` exists for testing.
* **MOPS** makes glibc's memcpy/memset become `CPYP/CPYM/CPYE`/`SETP…`, which rox lowers to
  host-tuned routines (`rep movsb` with FSRM, or AVX2/AVX-512 loops).
* MIDR is chosen deliberately, because glibc and BLAS libraries pick routines by MIDR.
* `DC ZVA` advertises 64-byte blocks (glibc's assumption) and is lowered to two 32-byte zero
  stores. `CNTFRQ` is advertised as 1 GHz, and `CNTVCT` is `rdtsc` scaled with `mulx`+shift,
  inline.
* `yield` → nothing (x86 `pause` costs 40–140 cycles and would stretch every spin loop).
  `isb` inside spin loops is mapped by measurement.
* FP16 is advertised only where it's needed (SVE requires it) on hosts without AVX512-FP16, so
  dispatched libraries pick FP32 kernels.

## 3. FP: strict by default, paying only when something exceptional happens

### 3.1 Unmasked invalid-operation exception

Almost every Arm/x86 FP divergence happens on inputs that raise IEEE *invalid* on x86: default-NaN
generation (Arm sign 0, x86 sign 1), SNaN operands, min/max with NaN, out-of-range or NaN
float→int conversion, and `inf*0` in FRECPS/FRSQRTS.

> **Translated code runs with MXCSR.IM = 0** (invalid unmasked, all other exceptions masked).
> The fast path is the bare host instruction with zero fix-up code. A trap (`#XM` → SIGFPE, or an
> in-VM exception in V mode) emulates that one guest instruction with `rox-softfloat`, sets
> FPSR.IOC and resumes. Per-site counters retranslate storming sites with inline fix-ups, and the
> rewrite is saved in the persistent profile. If a process still storms, rox falls back globally
> to masked mode with inline post-checks.

* Propagating a *quiet* NaN raises nothing, so NaN-poisoned data stays on the fast path. Only the
  generation of a NaN traps.
* The canonical storm is a vec3 stored in a vec4 whose pad lane computes `0/0` on every
  normalise. The per-site threshold is small (4–16) and the storm path gets its own benchmark.
* MXCSR is restored to the host default around calls into host code (thunks, FP helpers).
* **Never commute FP operands**: src1 is the Arm first operand. With that rule, QNaN propagation
  already matches. For FMA, pick the 132/213/231 form whose host NaN priority matches Arm's (to be
  verified against the SDM table).
* The NaN sign is not cosmetic. It prints as `nan` vs `-nan`, and NaN-boxing runtimes built for
  arm64 assume the arm64 canonical pattern. That is why strict is the default.

### 3.2 FPCR/FPSR

* RMode ↔ MXCSR.RC. **The encodings differ**: Arm 01 = +∞, 10 = −∞; x86 01 = −∞, 10 = +∞.
  FZ ↔ FTZ+DAZ. Both are dynamic host state: `msr fpcr` recomputes MXCSR and skips `ldmxcsr` when
  the bits haven't changed.
* DN, AH/FIZ/NEP (FEAT_AFP), FZ16, VL and PSTATE.SM/ZA are **translation-context bits**
  (01 §3). FEAT_AFP is Arm adopting x86 behaviour, so it maps 1:1 but is low priority.
* FPSR cumulative flags are **accumulated by MXCSR natively**. `mrs fpsr` maps IE/ZE/OE/UE/PE to
  IOC/DZC/OFC/UFC/IXC and ORs in the slow-path bits. Documented deviations, fixed only in
  `--fp-exact`: tininess before vs after rounding (UFC and FZ edge), IDC, and QC (NEON saturation
  tracking costs about 3 uops per op, so it's enabled only when an FPSR read with a live bit 27
  exists).
* Signalling compares (`fcmpe`, vector FCMGE/FCMGT) use quiet host predicates, so NaN-laden
  arrays don't trap. IOC is set in the unordered cold path.

### 3.3 Per-operation notes (AVX2 unless stated)

| AArch64 | Fast path | uops |
|---|---|---|
| FADD/FSUB/FMUL/FDIV/FSQRT, FMA family | VEX scalar/packed, operand order preserved; FMA3 | 1 |
| FMAX/FMIN | `vmaxsd t,a,b; vmaxsd d,b,a; vandpd` (min: `vorpd`); NaN operands trap | 3 |
| FMAXNM/FMINNM | same form; NaN-heavy sites get a blend form (~8) | 3 |
| … with AVX-512DQ / AVX10.2 | `vrangesd` / `vminmaxsd` (semantics still to be verified) | 1 |
| FCVTZS | `vcvttsd2si`; NaN or out of range traps and saturates | 1 |
| FCVTZU w / x | 64-bit convert + range check / split at 2^63; AVX-512 `vcvttsd2usi`, AVX10.2 saturating forms | 3 / 7 |
| FCVTNS/MS/PS, FRINT* | `vroundsd imm` (+ convert); FCVTAS/FRINTA (ties away) ~6 | 1–2 |
| FJCVTZS (JSCVT) | `vcvttsd2si r64`, low 32 bits if in range, else a helper | 2–3 |
| FRECPS/FRSQRTS | `vfnmadd` against 2.0/3.0 (fused on Arm too) | 1–2 |
| **FRECPE/FRSQRTE/URECPE** | **exact Arm estimate computed** (truncate to 9 bits, midpoint, divide, round to 8 bits); only 256/512 table cases, verified exhaustively. `rcpps` differs between Intel and AMD | ~8 |
| FP16 | AVX512-FP16 natively; else F16C widen → binary32 → narrow (correctly rounded, since 24 ≥ 2·11+2); FMA via binary64 | 3–5 |
| BF16 BFDOT/BFMMLA/BFCVT | match to `vdpbf16ps` needs checking against EBF=0 semantics; dev box: float emulation (~10) | — |

**Denormal assists are a hidden cliff.** Arm cores process subnormals at full speed, while Intel
takes microcode assists of 100+ cycles. rox can't silently set DAZ/FTZ, so it detects
(`assists.fp` counter, sampling), reports, and offers `--fp-daz` per application.

## 4. NEON lowering highlights

* Most integer NEON maps 1:1 onto VEX.128: add/sub/min/max/abs/avg, saturating 8/16-bit ops,
  immediate shifts, logic, pack/unpack, `vpalignr` for EXT, `vpshufb` for REV.
* TBL/TBX: `vpaddusb idx, 0x70` + `vpshufb` for one table (out-of-range indices give 0). Two to
  four tables use `vpshufb` + blend chains on AVX2 and `vpermi2b` on AVX-512VBMI.
* **GFNI** (`vgf2p8affineqb`): per-byte shifts and rotates, `RBIT` (vector and scalar), 8-bit
  shifts.
* USHL/SSHL with signed per-lane counts: recognise `neg; ushl` as a right shift, otherwise shift
  both ways and blend (6–8). 8/16-bit variable shifts have no AVX2 form.
* SQRDMULH.16 = `vpmulhrsw` + fix-up. SQDMULH/SQRDMULH.32 (the core of TFLite) need about 10 uops
  and get hand-tuned sequences.
* SDOT/UDOT/USDOT → **AVX-VNNI-INT8 `vpdpbssd/vpdpbuud`**, AVX-VNNI `vpdpbusd` (int8 ML is 1:1 on
  the dev box).
* **Idiom fusion pays more here than anywhere.** AArch64 spends 3–6 instructions emulating x86
  primitives: movemask (`shrn #4` / `addv` patterns → `vpmovmskb`), `cnt+addv` → `popcnt`,
  `uabdl+uaddlv` → `vpsadbw`, `sdiv+msub` remainder, `rbit+clz` → `tzcnt`. String, JSON, UTF-8
  and hash-table probing kernels are dominated by these.
* Later: **SLP widening** of independent 128-bit ops into 256/512-bit host ops.

## 5. SVE / SVE2

* VL is fixed per process (a translation-context bit) and set by the persona (§2).
  `PR_SVE_SET_VL` is honoured within the supported set, and `AT_MINSIGSTKSZ` grows with VL.
* **Predicates**: the IR types each predicate value by its producer's element size and keeps it
  element-indexed in a k-register, converting only on a mismatched use (`kmov; pext; kmov`).
  Inside a loop, the producer and consumer use the same size, so T2 never converts. On AVX2,
  predicates are vector masks; merging is `vpblendvb`, zeroing is `vpand`, and 32/64-bit masked
  memory uses `vpmaskmov*`.
* AVX-512 is close to 1:1: `/m` is merge-masking, `/z` is zero-masking, `movprfx` folds, COMPACT →
  `vpcompress*`, BRKA/BRKB/PFIRST/PNEXT → `kmov` + BMI1, CNTP → `kmov; popcnt`.
* `whilelo p, i, n; b.first` loops branch on the integer compare (`cmp; jb`), and NZCV from the
  predicate is never materialised.
* **LDFF1/LDNF1 need no fast-path code.** They are emitted as an ordinary masked load on a site
  marked first-fault tolerant. The handler performs the element-wise semantics and computes FFR.
* Gathers → `vpgather*`, chosen per host because Downfall/GDS-mitigated parts are slow. Scatters
  are AVX-512 only; on AVX2 they're scalarised. FADDA is a serial chain.
* SVE2: MATCH/NMATCH → `vpcmpestrm` (the same per-128-bit shape), HISTCNT ~ `vpconflict`,
  SVE2-AES/SM4/PMULL on wide vectors → VAES/`vsm4*`/VPCLMULQDQ. BitPerm (BDEP/BEXT) is not
  advertised.

## 6. SME (compatibility feature, off by default)

* Who uses it: hand-written matrix kernels that dispatch on HWCAP2_SME. If SME isn't advertised,
  they use NEON/SVE kernels, which translate better on hosts without a matching tile engine.
* PSTATE.SM/ZA are context bits. SMSTART/SMSTOP behave as architected. ZA lives in memory.
  Streaming VL is 512 only on AVX-512 hosts.
* Lowering: FMOPA.s at SVL=512 is 16 × (`vbroadcastss` + `vfmadd231ps zmm`), the same work a
  native AVX-512 rank-1 update does.
* **AMX mapping, partial**: at SVL=512 each ZA.S tile is 16 rows × 64 B, exactly one AMX tile.
  Integer SMOPA/UMOPA/SUMOPA/USMOPA (int8 → int32, 4-way) are exactly
  `tdpbssd/tdpbuud/tdpbsud/tdpbusd` with K = one dword group. BFMOPA → `tdpbf16ps` only if the
  rounding conventions match (still to be verified). FMOPA f32/f64 has **no** exact AMX
  equivalent. AMX tiles act as a *cache* of in-memory ZA with dirty tracking per T2 region.
  This is a late optimisation for int8 kernels on Xeon. For matrix-heavy apps, thunking
  BLAS/NN libraries is the better lever.

## 7. Crypto

| Arm | x86 | Notes |
|---|---|---|
| `AESE v,k` | `vpxor` + `vaesenclast v, zero` | AESE = SubBytes(ShiftRows(v⊕k)) |
| `AESE; AESMC` | `vpxor` + `vaesenc v, zero` | T2 reassociates each round's ⊕k into the previous `aesenc` key operand, giving **1 uop/round, as native** |
| `AESMC` alone | `vaesdeclast zero` + `vaesenc zero` | SubBytes/ShiftRows cancel |
| `AESD; AESIMC` / `AESIMC` | `vpxor` + `vaesdec v, zero` / `vaesimc` | |
| several independent AES streams | VAES ymm/zmm packing | can beat the Arm binary |
| `PMULL/PMULL2 .1Q` | `vpclmulqdq 0x00 / 0x11` | `.8H` via GFNI/pclmul tricks |
| `SHA256H + SHA256H2` (always paired) | 2 × `sha256rnds2` + `vshufps` layout conversion; the shuffles cancel across rounds via generic shuffle folding | `SHA256SU0` ≡ `sha256msg1`; SU1 ≈ `palignr`/`paddd` + `sha256msg2` |
| `SHA1*` | `sha1rnds4`/`sha1nexte`/`sha1msg1/2` + shuffles | |
| `SHA512*` | `vsha512rnds2/msg1/msg2` (present on the dev box); otherwise a `rorx` baseline | layouts still to be verified |
| `SM3*`, `SM4E/EKEY` | `vsm3*`, `vsm4rnds4/key4`; otherwise GFNI | |
| `EOR3`, `BCAX`, `RAX1`, `XAR` | `vpternlogq`, `vprolq` (AVX-512); 2–3 ops on AVX2 | |
| `CRC32C*` | `crc32` | 1:1 |
| `CRC32*` (IEEE) | **no x86 instruction**: PCLMUL Barrett (~6 ops); T2 folds CRC loops with VPCLMULQDQ | a real regression vs Arm |
| `RNDR/RNDRRS` | `rdrand/rdseed` (+ NZCV per Arm) | |

**Preserve timing properties.** Never lower crypto to table lookups or CSEL/CCMP to branches.
Constant-time guest code must stay constant-time.
