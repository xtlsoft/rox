# SME foundation and the spec-pinned SME2/SME2.1/SME2.3 subset (programmable SVL up to 512 bits)

Status: **complete FEAT_SME1 instruction surface plus the complete FEAT_SME2 base
instruction set and a spec-pinned FEAT_SME2p1, FEAT_SME2p3, FEAT_SME_MOP4 and
FEAT_SME_F8F16/F8F32 subset, with a programmable SVL; the `sme`/`sme2`/`max` personas advertise
the FEAT_SME2 base set through HWCAP2_SME2, the matching optional HWCAP2 bits, the
ID_AA64PFR1_EL1.SME = 2/ID_AA64SMFR0_EL1.SMEver = 1 images and an EZT0-enabled SMCR reset
(section 4).  HWCAP2_SME2P1 stays clear because only a subset of SME2.1 is implemented.**
rox implements every allocated SME1 instruction plus the optional FEAT_SME_I16I64,
FEAT_SME_F64F64, FEAT_SME_B16F32 and FEAT_SME_F32F32 forms: streaming mode, SVCR and ZA as real
architectural state, data movement between Z and ZA, `ADDHA/ADDVA`, all eight signed/unsigned
integer outer products (`SMOPA/UMOPA/SMOPS/UMOPS` and the mixed-sign
`SUMOPA/USMOPA/SUMOPS/USMOPS`), the integer, floating-point and bf16-widening outer products,
whole-ZA-row `LDR/STR`, the ZA tile-slice `LD1/ST1` forms and the quadword
`MOVA`/`LD1Q`/`ST1Q` forms. SMCR_EL1/SMCR_EL3 and SVCR are modelled with MRS/MSR, FA64
gates the streaming-mode Advanced SIMD surface, and ZA/ZT0 plus the streaming SVE context are
carried in the arm64 rt_sigframe.

The SME2/SME2p1/SME2p3 subset added by this wave is `LDR ZT0`, `STR ZT0`, `ZERO {ZT0}`,
the two scalar `MOVT` encodings (decoded, but executed as UNDEFINED because the architecture
makes them Non-debug-state-only and rox has no Debug-state model), FEAT_SME_LUTv2's vector
`MOVT`, the consecutive and FEAT_SME2p1 strided `LUTI2`/`LUTI4` groups, the FEAT_SME_LUTv2
four-register 8-bit two-source `LUTI4`, the two-way 16-bit-source integer outer products
(`SMOPA/UMOPA/SMOPS/UMOPS <ZAda>.S, <Pn>/M, <Pm>/M, <Zn>.H, <Zm>.H`), the multi-vector
`MOVA`/`MOVAZ` array and tile groups (two and four registers, plus the single-register
`MOVAZ`), the FEAT_SME2p3 `LUTI6` table forms and the FEAT_SME_MOP4 integer quarter-tile
2-way and 4-way outer products. The memory side now also covers every FEAT_SME2
predicate-as-counter multi-vector form: consecutive and strided `LD1B/H/W/D`,
`LDNT1B/H/W/D`, `ST1B/H/W/D` and `STNT1B/H/W/D` with two or four destination registers,
scalar and `MUL VL` immediate addressing. The FP side adds the non-widening
`FMOPA/FMOPS <ZAda>.H` (FEAT_SME_F16F16) and `BFMOPA/BFMOPS <ZAda>.H` (FEAT_SME_B16B16)
forms, the FEAT_SME_F16F32 widening `FMOPA/FMOPS <ZAda>.S, ..., <Zn>.H, <Zm>.H`, the
FEAT_SME_F8F16/F8F32 FP8 widening outer products and the complete floating-point/bf16/FP8
FEAT_SME_MOP4 quarter-tile classes (`FMOP4A/S`, `BFMOP4A/S`, including the non-widening
FP16/bf16 forms, the FP16/bf16 widening forms and the FP8 2-way/4-way forms). ZT0 access is
gated by `SMCR_EL1.EZT0 && SMCR_EL3.EZT0`; the loader's SME2 persona projection sets both
bits in its reset value (`SMCR_RESET_SME2`, section 4), so a linux-user guest can use the
ZT0/table instructions immediately, while a bare `CpuState::new()` keeps EZT0 clear. The
SME2 multi-vector arithmetic wave implements the
Z-register `ADD`, min/max (`SMAX`/`SMIN`/`UMAX`/`UMIN`, `FMAX`/`FMIN`/`FMAXNM`/
`FMINNM` and their BF16 forms), `SQDMULH`, `SRSHL`/`URSHL` and
`SCLAMP`/`UCLAMP`/`FCLAMP` groups, plus the ZA-array `ADD/SUB`, `FADD/FSUB` and
`BFADD/BFSUB` groups, in the "multiple and single", "multiple vectors" and one-source-group
source shapes, including the FEAT_SME_F16F16 and FEAT_SME_B16B16 element sizes, and the
Z-register conversion groups: `FCVT`/`FCVTN` (narrowing and widening), `BFCVT`/`BFCVTN`,
`SQCVT`/`UQCVT`/`SQCVTU` and their `SQCVTN`/`UQCVTN`/`SQCVTUN` interleaved forms, plus
`SCVTF`/`UCVTF`, `FCVTZS`/`FCVTZU` and `FRINT{A,N,P,M}` in the two- and four-register
shapes. The permute/select wave adds the multi-vector Z-register `SEL` (a
predicate-as-counter conditional select), the `ZIP`/`UZP` interleave/concatenate groups (two
and four registers, 8-bit to 64-bit elements and the 128-bit `.Q` form whose two-register
shape needs SVL >= 256 bits and four-register shape SVL >= 512 bits, below which the
instruction is UNDEFINED), the `SUNPK`/`UUNPK` sign/zero-extending unpack groups in the
two- and four-register classes, and the six saturating rounding shift-right-narrow families
(`SQRSHR`/`SQRSHRN`, `SQRSHRU`/`SQRSHRUN` and `UQRSHR`/`UQRSHRN`) in the
two-register, four-register and four-way interleaved shapes. The mixed-sign long-long wave
adds `SUMLALL` (signed 8-bit `Zn` by unsigned 8-bit `Zm`) and `USMLALL` (the opposite)
with 32-bit ZA destinations, in the multiple-and-single, one-ZA-vector (USMLALL only),
multiple-vectors (USMLALL only) and indexed shapes. The vertical dot-product wave adds the
FP16-to-FP32 `FVDOT` and BF16 `BFVDOT` forms: two-register first source, indexed halfword
pair from a single register, two ZA.S single-vector groups. The bitwise wave adds the
32-bit `BMOPA`/`BMOPS` XNOR-population-count outer products: `BitCount(NOT(Zn XOR Zm))`
added to or subtracted from each element whose row and column predicates are active. The multiply/accumulate wave adds the ZA-array FMLA/FMLS (FEAT_SME_F16F16 .H and the
.S/.D forms) and the FEAT_SME_B16B16 BFMLA/BFMLS forms in both the "multiple and single
vector" and "multiple vectors" shapes. The dot-product wave adds the non-indexed
`SDOT`/`UDOT`/`SUDOT`/`USDOT` 2-way and 4-way groups (including the FEAT_SME_I16I64
.H-to-.D form of `SDOT`/`UDOT`), the 2-way FP16 and 2-way/4-way FP8 `FDOT` forms and
`BFDOT`, in the single-vector-group and multiple-vectors shapes. The by-element (indexed)
dot-product wave adds the `SDOT`/`UDOT`/`SUDOT`/`USDOT` forms (4-way .B to .S, 2-way .H
to .S and the FEAT_SME_I16I64 4-way .H to .D, VGx2 and VGx4) and the vertical
`SVDOT`/`UVDOT`/`SUVDOT`/`USVDOT` families (4-way .B to .S, 2-way .H to .S and 4-way
.H to .D), each taking one indexed `Zm` register rather than a second source group. The
same wave adds the by-element FP classes: the 2-way FP16-to-FP32 `FDOT` and `BFDOT`
(index 0-3), the 4-way FP8-to-FP32 `FDOT` (index 0-3) and the 2-way FP8-to-FP16 `FDOT`
(index 0-7), each in the VGx2 and VGx4 shapes with the index applied inside every 128-bit
source segment. The
widening multiply-accumulate wave adds the complete non-indexed "long" classes:
`SMLAL`/`SMLSL`/`UMLAL`/`UMLSL` and the FP16-to-FP32/BFloat16-to-FP32
`FMLAL`/`FMLSL`/`BFMLAL`/`BFMLSL` forms, each in the single-vector, "multiple and single
vector" and "multiple vectors" shapes with VGx2/VGx4 source groups, plus their by-element
(indexed) forms with the 0..7 element index inside every 128-bit source segment. The
long-long wave adds `SMLALL`/`SMLSLL`/`UMLALL`/`UMLSLL`: 8-bit products widened into 32-bit
ZA elements and 16-bit products widened into 64-bit ZA elements, in the single-,
multiple-and-single- and multiple-vectors shapes, plus their by-element single/VGx2/VGx4
forms (index 0..15 for the 8-bit class, 0..7 for the 16-bit class). The by-element
non-widening wave adds the indexed `FMLA`/`FMLS` families (FEAT_SME2 .S, FEAT_SME_F64F64
.D and the FEAT_SME_F16F16 .H form) and the FEAT_SME_B16B16 `BFMLA`/`BFMLS` .H form in
the VGx2 and VGx4 shapes, with the element index applied inside every 128-bit source
segment. The FEAT_SME_F8F16 FP8 wave adds the FP8-to-FP16 `FMLAL` forms: the one-,
two- and four-vector "multiple and single vector" shapes, the "multiple vectors" shape and
the by-element one/VGx2/VGx4 shapes, each taking eight-bit sources and writing half-precision
ZA with `FPMR.F8S1`/`F8S2`, `FPMR.LSCALE` and `FPMR.OSM`. The 2025-12 tables define no
FP8 multiply-subtract, so there is no FP8 `FMLSL`. With the by-element FP/BF16/FP8
dot products in place, every allocated FEAT_SME2 by-element dot-product class is
implemented; only the reserved selector combinations stay `Op::Unallocated` and are
documented in section 6.

The surface is pinned by unit tests in `rox-state`, `rox-a64` and `rox-interp`, by an
encoding audit that assembles 3780 forms with binutils 2.42, hand-encodes 12 vector `MOVT`
words and the spec-pinned SME2p1/SME2p3/MOP4/FP/dot, arithmetic, widening and by-element
multiply-accumulate rows from clang 18.1.3, llvm-mc 19 and the Arm ARM 2025-12 diagrams
(`crates/rox-difftest/tests/sme_encoding_audit.rs`), and by a
freestanding qemu 8.2.2 differential guest (`crates/rox-difftest/tests/sme_differential.rs`)
that runs at SVL = 512 bits (`-cpu max,sme=on,sme-default-vector-length=64`). qemu 8.2.2
implements the SME1 instructions below and the differential passes byte for byte, except for
the 8-bit-source 32-bit-ZA integer outer products, where qemu 8.2.2 has a layout bug documented
in section 5; qemu builds without SME skip the differential with a note rather than failing.
qemu 8.2.2 has no SME2 support at all, so the SME2 words are pinned by the Arm ARM 2025-12
pseudocode and unit tests, not differentially. `sme_linux_smoke.rs` adds a glibc/kernel-style
discovery test: it walks AT_HWCAP2, reads the ID registers, changes SMCR_EL1 and observes SVL
through CNTB in streaming mode. The advertisement audit is pinned separately:
`sme2_base_instruction_families_all_decode` in `rox-a64` holds one assembled word for each of
the 17 FEAT_SME2 base instruction families (section 6), so a class that regresses to
`Op::Unallocated` fails the test before the HWCAP2_SME2 projection, the ID images and this
document can move.

## 1. State layout

`rox-state::CpuState` carries the SME control registers and ID images; existing
offsets up to `zt0` are unchanged.

| offset | field | bytes | meaning |
|--------|-------|-------|---------|
| 9568 | `zcr_el1` | 4 | `ZCR_EL1.LEN`, non-streaming VL = (LEN + 1) * 128 |
| 9572 | `svcr` | 4 | `SVCR_EL1` image: bit 0 PSTATE.SM, bit 1 PSTATE.ZA |
| 9576 | `svl_bits` | 4 | effective streaming vector length (128, 256 or 512) |
| 9600 | `za` | 4096 | ZA: 64 rows x 64 bytes, row-major |
| 13696 | `zt0` | 64 | ZT0 (FEAT_SME2 table register), addressed by the SME2 subset |
| 13760 | `smcr_el1` | 4 | LEN 3:0, EZT0 30, FA64 31 |
| 13764 | `smcr_el3` | 4 | same layout; its LEN also bounds EL1's SVL |
| 13768 | `id_aa64smfr0_el1` | 8 | SME feature image projected from the persona |
| 13776 | `id_aa64pfr1_el1` | 8 | ID_AA64PFR1 image; SME field bits 27:24 |
| 13784 | end | | `size_of::<CpuState>()` = 13824, 64-byte aligned |

Constants: `SME_MAX_SVL_BITS = 512`, `SME_MAX_SVL_BYTES = 64`, `ZA_ROW_BYTES = 64`,
`ZA_ROWS = 64`, `ZA_BYTES = 4096`, `ZT0_BITS = 512`, `ZT0_BYTES = 64`,
`SVCR_SM = 1 << 0`, `SVCR_ZA = 1 << 1`, `SVCR_MASK = SVCR_SM | SVCR_ZA`,
`SMCR_LEN_MASK = 0xf`, `SMCR_EZT0 = 1 << 30`, `SMCR_FA64 = 1 << 31` and
`SMCR_RESET = 3 | SMCR_FA64` (SVL 512 with FA64 enabled).

ZA is the architectural square whose width and height are each SVL **in bytes** (Arm's own
description; at SVL = 256 bits the square is 32 x 32 bytes). At the 512-bit maximum that is
64 x 64 bytes = 4096 bytes, which is the storage above. rox keeps the full 64 x 64 allocation
when SVL is narrowed; only the top-left SVL x SVL bytes are architecturally visible, and every
tile/slice accessor uses the effective length. Do not confuse it with an SVL-bits-per-side bit
matrix: the byte square is what `LD1B {ZA0H.B[...]}` addresses, one ZA row being one SVL-bit
vector.

ZT0 is 512 bits (64 bytes) of SME2 lookup-table storage. This wave makes it reachable from
guest code through `LDR/STR ZT0`, `ZERO {ZT0}`, the two scalar `MOVT` encodings (decoded,
but UNDEFINED in execution) and FEAT_SME_LUTv2's vector `MOVT`; `LUTI2`/`LUTI4` consume it
as a table. Access requires both EZT0 enable bits (`CheckSMEZT0Enabled()`); `LDR/STR ZT0`,
`ZERO {ZT0}` and the scalar `MOVT` forms do not require PSTATE.SM or PSTATE.ZA, while the
vector `MOVT` and the LUTI forms are streaming-only.

The lifecycle is still architecturally pinned and the Linux signal ABI has a zt_context:
`ResetSMEState()` clears ZT0 when PSTATE.ZA is enabled and makes it UNKNOWN when ZA is
disabled, exactly as it does for ZA. rox models UNKNOWN as zero, so `write_svcr` clears ZT0 on
any PSTATE.ZA transition and leaves it alone when a write does not change ZA. qemu 8.2.2 has no
SME2 support at all, so this contract is pinned by the Arm pseudocode and `rox-state` unit
tests, not differentially.

Accessors:

* `svl_bits()` / `svl_bytes()` report the effective streaming length computed from
  `min(SMCR_EL1.LEN, SMCR_EL3.LEN)`: requests above the 512-bit maximum clamp to 512 and a
  384-bit request rounds down to 256, matching `ImplementedSMEVectorLength()`. The supported
  set is 128, 256 and 512.
* `streaming()` / `za_enabled()` report PSTATE.SM / PSTATE.ZA; `svcr()` returns the 64-bit
  `SVCR_EL1` image.
* `write_svcr(value, mask)` applies the architectural side effects described below.
* `smcr_el1()`/`smcr_el3()` return the raw register images; `set_smcr_el1()`/`set_smcr_el3()`
  store them and recompute `svl_bits`. A narrowing SVL while streaming zeroes the Z/P/FFR
  storage above the new length (the QEMU choice); widening keeps the old values (the other
  CONSTRAINED UNPREDICTABLE choice).
* `set_svl_bits(bits)` selects an implemented SVL directly (used by rt_sigreturn); 384 and
  values above 512 are rejected with `VlError`.
* `fa64_enabled()` is `IsFullA64Enabled()`: FA64 in both SMCR_EL1 and SMCR_EL3.
  `ezt0_enabled()` mirrors `CheckSMEZT0Enabled()`: both SMCR_EL1.EZT0 and SMCR_EL3.EZT0 must
  be set, and every SME2 ZT0/table instruction traps as UNDEFINED otherwise.
* `sme_supported()` reports whether an SME ID image is projected.
  `set_sme2_persona(enabled)` is the loader projection: `ID_AA64PFR1_EL1.SME` = 2,
  `ID_AA64SMFR0_EL1` = `ID_AA64SMFR0_SME2_IMPLEMENTED` and EZT0 set in both SMCRs (while
  preserving a caller-selected LEN). `set_sme_persona(enabled)` remains the legacy SME1-only
  image (`SME` = 1, SMEver = 0) for callers that model an SME1 core; it does not touch the
  SMCRs.
* `vl_bits()` returns `svl_bits()` while PSTATE.SM is set and the `ZCR_EL1` length
  otherwise. This is what makes SVE instructions already implemented in rox execute at the
  streaming length without a second code path; non-streaming behaviour is untouched.
* `za` is a `ZaArray` with `row`/`row_mut`, `byte`/`set_byte`, `clear` and
  `clear_mask` (the `ZERO` mask mapping).
* `zt0` is a `Zt0` with `byte`/`set_byte` and `clear`; the SME2 ZT0/table instructions and
  the Linux zt_context read and write its 64 bytes.

### SVCR and PSTATE.SM / PSTATE.ZA

`SVCR_EL1` (S3_3_C4_C2_2) bit 0 is PSTATE.SM, bit 1 is PSTATE.ZA. `SMSTART`/`SMSTOP`
are the `MSR SVCRSM|SVCRZA|SVCRSMZA, #imm` aliases: the operand selects which bits change and
`start` selects imm = 1 / 0.  T0 also decodes the plain `MRS`/`MSR SVCR_EL1` forms, which
go through the same `write_svcr(value, SVCR_MASK)` path, so the aliases and the sysreg cannot
diverge.

* A 0 -> 1 or 1 -> 0 change of PSTATE.SM makes Z0-Z31, P0-P15 and FFR UNKNOWN. rox models
  UNKNOWN as zero, which is what qemu 8.2.2 produces and what the architecture permits.
* A change of PSTATE.ZA makes ZA and ZT0 UNKNOWN; rox models that as zero.
* A write that does not change a bit has no side effect, so a repeated `SMSTART ZA` preserves
  ZA and ZT0 and a repeated `SMSTART SM` preserves Z/P/FFR.
* PSTATE.SM does not touch ZA or ZT0, and PSTATE.ZA does not touch Z/P/FFR.

These choices were checked against qemu 8.2.2: setting a Z register and then executing
`SMSTART` leaves zeros, and writing ZA, executing `SMSTOP ZA; SMSTART ZA` and reading it back
also leaves zeros, while a repeated `SMSTART ZA` preserves it.

### SMCR_EL1/SMCR_EL3 and FA64

`SMCR_EL1` and `SMCR_EL3` are S3_0_C1_C2_6 and S3_6_C1_C2_6 with the `SMCR_ELx` field
layout: LEN bits 3:0, EZT0 bit 30 and FA64 bit 31; bits 8:4 are RAZ and the upper half is RES0.
T0 implements MRS/MSR for both, while `SMCR_EL2` is named but not exposed at EL0.  The
generic `SMCR_RESET` sets LEN = 3 and FA64 = 1, the Linux-like state the kernel programs
before EL0 (the architectural reset value is UNKNOWN), with EZT0 clear so the ZT0 enable gate
is independently testable.  The loader projects `SMCR_RESET_SME2` (`SMCR_RESET | SMCR_EZT0`)
for the SME personas, so a linux-user guest starts with SVL = 512, FA64 and ZT0 access
enabled; a bare `CpuState::new()` still starts EZT0-clear.

The effective SVL is `ImplementedSMEVectorLength(min(SMCR_EL1.LEN, SMCR_EL3.LEN))`: clamp to
512 bits and round a non-power-of-two down, so LEN 0 -> 128, 1 -> 256, 2 -> 256 (384 rounds
down), 3..15 -> 512.  MRS reports the raw LEN field, not the effective length.  A narrowing SVL
while streaming clears the upper Z/P/FFR storage; widening keeps it.  `SMCR_EL1` writes do not
disturb ZA or ZT0.

`IsFullA64Enabled()` is `SMCR_EL1.FA64 && SMCR_EL3.FA64` because rox models EL3 as present.
With FA64 clear and PSTATE.SM set, every `Op::Simd` AdvSIMD data-processing instruction is
UNDEFINED except the forms the Arm pseudocode guards with `CheckFPEnabled()` instead of
`CheckFPAdvSIMDEnabled()`: `SMOV`/`UMOV` of element zero, scalar
`FMULX/FRECPS/FRSQRTS` and scalar `FRECPE/FRSQRTE/FRECPX`.  Scalar floating-point
instructions, SIMD&FP `LDR/STR/LDP/STP` (and the literal/register/unscaled forms), all SVE
instructions and every SME instruction stay legal; `FJCVTZS`, vector AdvSIMD, the structure
`LD1/ST1/LD2/...` loads and crypto are UNDEFINED.  This is the same allow-list as qemu 8.2.2's
`target/arm/tcg/sme-fa64.decode` (verified instruction by instruction with binutils 2.42), and
`tests::streaming_mode_traps_advsimd_without_fa64` pins both sides.  PSTATE.ZA alone never
restricts AdvSIMD/FP.  rox decodes no non-streaming-only SVE instruction (`ADDPL`, `ADR` and
the SVE crypto groups are unallocated), so `CheckNonStreamingSVEEnabled()` has no rox site.

## 2. ZA tile mapping

For an element size of `2^esz` bytes (esz = 0..3 for B/H/S/D):

* there are `2^esz` tiles, numbered `ZA0..ZA(2^esz - 1)`;
* each tile has `64 / 2^esz` slices;
* tile `T`, slice `N` maps to ZA row `T + N * 2^esz` (the tiles are interleaved);
* a **horizontal** (H) slice is one complete ZA row: element `e` is at column `e * 2^esz`;
* a **vertical** (V) slice is a column: element `e` is in ZA row `T + e * 2^esz` at the
  slice's byte column;
* the slice index is `(Ws + offs) mod (64 / 2^esz)`, where `Ws` is the selection register
  (W12-W15, encoded in bits 14:13) and `offs` is the encoded immediate
  (0..`2^(4-esz) - 1`, in the low `4-esz` bits of the ZA immediate).

Predicates use the same byte-lane rule as SVE: element `e` of size `2^esz` bytes is active
iff bit `e << esz` of `Pg` is set. While PSTATE.SM is set the predicate is SVL bits wide
(64 bits), so `PTRUE P0.B` activates all 64 byte lanes.

The quadword forms extend the same mapping to `esz = 4` (16-byte elements): sixteen tiles,
four slices each, tile `T` slice `N` at ZA row `T + 16N`. Because the encoded immediate
only has four bits, it holds the tile number and the slice index comes from `Ws mod 4`; the
`[Ws, offs]` offset is architecturally zero.

The `.D` forms (`MOVA`, `LD1D`, `ST1D`, `ADDHA/ADDVA .D`, the 16-bit-source outer
products and `FMOPA/FMOPS .D`) address all eight `.D` tiles: the encoded ZA tile number is
three bits, and tile `T` slice `N` starts at row `T + 8N`. An over-tight decoder mask
that only admits `ZA0-ZA3` misses the upper four tiles; `sme_addha_addva` and the encoding
audit cover all eight.

This mapping (including the quadword extension) is what qemu 8.2.2 uses for the
`MOVA`/`LD1`/`ST1`/`LDR`/`STR` families and what the Arm Learn "ZA storage"
description implies; the differential guest exercises H and V slices at several element sizes.

## 3. Instructions and Ops

| mnemonic | encoding notes | `rox-a64::Op` |
|----------|----------------|----------------|
| `SMSTART` / `SMSTOP` (no operand, `SM`, `ZA`) | `0xD503407F` + field in 10:9 + start in bit 8 | `SmeSvcr { sm, za, start }` |
| `ZERO {<mask>}` | `0xC0080000` + imm8, requires PSTATE.ZA | `SmeZero { mask }` |
| `MOVA <ZAda>.<T>[Ws, offs], Pg/M, Zn.<T>` | `0xC0000000` group, bit 16 = 0, V in bit 15 | `SmeMova { to_vec: false, .. }` |
| `MOVA Zd.<T>, Pg/M, <ZAda>.<T>[Ws, offs]` | bits 21:17 = `00001`, bit 16 = 0 | `SmeMova { to_vec: true, .. }` |
| `LD1B/H/W/D {<ZAt>.<T>[Ws, offs]}, Pg/Z, [Xn, Xm, LSL #log2(T)]` | `0xE0000000` group, bit 24 = 0 | `SmeLdSt1 { store: false, .. }` |
| `ST1B/H/W/D {<ZAt>.<T>[Ws, offs]}, Pg, [Xn, Xm, LSL #log2(T)]` | same group, bit 21 = 1 | `SmeLdSt1 { store: true, .. }` |
| `SMOPA/UMOPA/SMOPS/UMOPS <ZAda>.S, Pn/M, Pm/M, Zn.B, Zm.B` | `0xA0800000` group; bit 24 = unsigned Zn, bit 21 = unsigned Zm, bit 4 = subtract | `SmeOuterInt { size: B, .. }` |
| `SUMOPA/USMOPA/SUMOPS/USMOPS <ZAda>.S, Pn/M, Pm/M, Zn.B, Zm.B` | same group, mixed signedness | `SmeOuterInt { size: B, unsigned_n != unsigned_m, .. }` |
| `SMOPA/UMOPA/SMOPS/UMOPS/SUMOPA/USMOPA/SUMOPS/USMOPS <ZAda>.D, Pn/M, Pm/M, Zn.H, Zm.H` | `0xA0C00000` group (FEAT_SME_I16I64) | `SmeOuterInt { size: H, .. }` |
| `ADDHA/ADDVA <ZAda>.S, Pn/M, Pm/M, Zn.S` | `0xC0900000` group, bit 16 = ADDVA, tile bits 1:0 | `SmeAddVec { size: S, .. }` |
| `ADDHA/ADDVA <ZAda>.D, Pn/M, Pm/M, Zn.D` | `0xC0D00000` group (FEAT_SME_I16I64), tile bits 2:0 | `SmeAddVec { size: D, .. }` |
| `FMOPA/FMOPS <ZAda>.S, Pn/M, Pm/M, Zn.S, Zm.S` | `0x80800000` group, bit 4 = FMOPS | `SmeOuterFp { size: S, .. }` |
| `FMOPA/FMOPS <ZAda>.D, Pn/M, Pm/M, Zn.D, Zm.D` | `0x80C00000` group (FEAT_SME_F64F64) | `SmeOuterFp { size: D, .. }` |
| `BFMOPA/BFMOPS <ZAda>.S, Pn/M, Pm/M, Zn.H, Zm.H` | `0x81800000` group (FEAT_SME widening bf16), bit 4 = BFMOPS | `SmeOuterBf { sub, .. }` |
| `FMOPA/FMOPS <ZAda>.H, Pn/M, Pm/M, Zn.H, Zm.H` | `0x81800008` (FEAT_SME_F16F16), bit 4 = FMOPS | `SmeOuterFp2 { kind: F16F16, .. }` |
| `BFMOPA/BFMOPS <ZAda>.H, Pn/M, Pm/M, Zn.H, Zm.H` | `0x81a00008` (FEAT_SME_B16B16), bit 4 = BFMOPS | `SmeOuterFp2 { kind: Bf16B16, .. }` |
| `FMOPA/FMOPS <ZAda>.S, Pn/M, Pm/M, Zn.H, Zm.H` | `0x81a00000` (FEAT_SME_F16F32), bit 4 = FMOPS | `SmeOuterFp2 { kind: F16F32, .. }` |
| `FMOPA <ZAda>.H, Pn/M, Pm/M, Zn.B, Zm.B` | `0x80a00008` (FEAT_SME_F8F16), accumulating only | `SmeOuterFp2 { kind: F8F16, .. }` |
| `FMOPA <ZAda>.S, Pn/M, Pm/M, Zn.B, Zm.B` | `0x80a00000` (FEAT_SME_F8F32), accumulating only | `SmeOuterFp2 { kind: F8F32, .. }` |
| `FMOP4A/S`, `BFMOP4A/S` (FP32/FP64/FP16/bf16/FP8) | `0x80000000`/`0x80200000`/`0x81000000`/`0x81200000`/`0x80c00008` groups, bits 3:2 class, bit 4 subtract | `SmeOuter4Fp { kind, .. }` |
| `MOVA <ZAt><h|v>.Q[Ws, 0], Pg/M, Zn.Q` | `0xC0C10000` group, bit 16 = 1 | `SmeMovaQ { to_vec: false, .. }` |
| `MOVA Zd.Q, Pg/M, <ZAt><h|v>.Q[Ws, 0]` | `0xC0C30000` group, bits 21:17 = `00001` | `SmeMovaQ { to_vec: true, .. }` |
| `LDR ZA[Wv, offs], [Xn, #imm, MUL VL]` | `0xE1000000` group | `SmeZaMem { store: false, .. }` |
| `STR ZA[Wv, offs], [Xn, #imm, MUL VL]` | `0xE1200000` group | `SmeZaMem { store: true, .. }` |
| `LD1B/H/W/D`, `LDNT1B/H/W/D`, `ST1B/H/W/D`, `STNT1B/H/W/D` with `PN8-PN15`, two/four consecutive or strided registers | `0xA0000000` (contiguous) / `0xA1000000` (strided) groups; bit 22 selects immediate addressing, bit 21 the store, bit 15 the four-register group, bit 0/3 the non-temporal bit | `SveLdStConsecutive { stride, nontemporal, .. }` |
| `LD1Q {<ZAt>.<T>[Ws, 0]}, Pg/Z, [Xn, Xm, LSL #4]` | `0xE1C00000` group, bit 24 = 1 | `SmeLdStQ { store: false, .. }` |
| `ST1Q {<ZAt>.<T>[Ws, 0]}, Pg, [Xn, Xm, LSL #4]` | `0xE1E00000` group, bit 21 = 1 | `SmeLdStQ { store: true, .. }` |
| `LDR ZT0, [Xn|SP]` | `0xE11F8000` group, Rn in bits 9:5, no offset operand | `SmeZt0Mem { store: false, .. }` |
| `STR ZT0, [Xn|SP]` | `0xE13F8000` group, Rn in bits 9:5 | `SmeZt0Mem { store: true, .. }` |
| `ZERO {ZT0}` | fixed `0xC0480001` | `SmeZt0Zero` |
| `MOVT ZT0[offs], Xt` | `0xC04E03E0` base, off3 in 14:12 (offs/8), Rt in 4:0; debug-only | `SmeZt0MovtScalar { to_gpr: false, .. }` |
| `MOVT Xt, ZT0[offs]` | `0xC04C03E0` base, same fields; debug-only | `SmeZt0MovtScalar { to_gpr: true, .. }` |
| `MOVT ZT0{[offs, MUL VL]}, Zt` | `0xC04F03E0` base, off2 in 13:12 (FEAT_SME_LUTv2) | `SmeZt0MovtVector { off, zt }` |
| `LUTI2` single / 2 / 4 registers | `0xC0CC0000` (single) or `0xC08C0000` (group), `opc2` and the index field select the form | `SmeLuti { lut4: false, nreg, .. }` |
| `LUTI2` strided 2 / 4 registers | `0xC09C0000` group, bit 14 = 1 selects two registers (dstride 8), bit 15 = 1 four (dstride 4) | `SmeLuti { dstride: 8/4, .. }` |
| `LUTI4` single / 2 / 4 registers | `0xC0CA0000` (single) or `0xC08A0000` (group); four-register only H/S | `SmeLuti { lut4: true, nreg, .. }` |
| `LUTI4` strided 2 / 4 registers | `0xC09A0000` group; the four-register form is H only | `SmeLuti { lut4: true, dstride: 8/4, .. }` |
| `LUTI4 {Zd1.B-Zd4.B}, ZT0, {Zn1-Zn2}` | `0xC08B0000` (consecutive) or `0xC09B0000` (strided) (FEAT_SME_LUTv2) | `SmeLuti { two_source: true, nreg: 4, .. }` |
| `MOVA/MOVAZ` array 2 / 4 registers | `0xC0040000`/ `0xC0060000` space, bit 11 = array, bit 10 = four registers, bit 9 = MOVAZ | `SmeMovaMulti { array: true, .. }` |
| `MOVA/MOVAZ` tile 2 / 4 registers, `MOVAZ` single | same space, bit 11 = 0; the size is in 23:22 and the tile/offset in 8:5 | `SmeMovaMulti { array: false, .. }` |
| `LUTI6` table single / four registers | `0xC0C84000` (single), `0xC08A0000` (four consecutive), `0xC09A0000` (four strided) (FEAT_SME2p3) | `SmeLuti6Table { nreg, dstride, .. }` |
| `SMOP4A/S`, `UMOP4A/S`, `SUMOP4A/S`, `USMOP4A/S` | `0x80004000`/ `0xA0C00000` groups, bit 24/21 unsigned, bit 4 subtract (FEAT_SME_MOP4) | `SmeOuter4 { .. }` |
| `BMOPA/BMOPS <ZAda>.S, Pn/M, Pm/M, Zn.S, Zm.S` | `0x80800000` group with bit 23 set, bits 22:21 = `00`, bit 4 = subtract, bit 3 fixed 1, bit 2 fixed 0, tile in 1:0 | `Sme2Bmop { sub, .. }` |
| `ADD { <Zdn1>.<T>-<Zdn2>.<T> }, { <Zdn1>.<T>-<Zdn2>.<T> }, <Zm>.<T>` | `0xC120A300` (two registers) / `0xC120AB00` (four), bits 23:22 size, 19:16 Zm | `Sme2VecArith { multi: false, .. }` |
| `ADD ZA.<T>[<Wv>, <offs>, VGxN], { <Zn...> }` | `0xC1A01C10`/`0xC1A11C10` (S), `0xC1E01C10`/`0xC1E11C10` (D), `0xC1A41C10` (H), `0xC1E41C10` (BF16) | `Sme2ZaArith { form: Group, .. }` |
| `SUB` / `FADD` / `FSUB` / `BFADD` / `BFSUB` ZA array vectors | same family, bits 4:3 select the operation and bit 18 the half/BF16 size | `Sme2ZaArith { op, bf16, .. }` |
| `ADD/SUB ZA.<T>[<Wv>, <offs>, VGxN], { <Zn...> }, <Zm>` | `0xC1201810` family, bit 23 = 0, bit 20 = VGx4 | `Sme2ZaArith { form: Single, .. }` |
| `ADD/SUB ZA.<T>[<Wv>, <offs>, VGxN], { <Zn...> }, { <Zm...> }` | `0xC1A01810` family, bit 23 = 1, bit 20 = VGx4 | `Sme2ZaArith { form: Multi, .. }` |
| `SMAX/SMIN/UMAX/UMIN FMAX/FMIN/FMAXNM/FMINNM SQDMULH SRSHL/URSHL` multi-vector | `0xC120A000` (two registers)/`0xC120A800` (four) single-source shape, `0xC120B000`/`0xC120B800` group shape; bits 10:5 plus bit 0 are the opcode, bits 4:1 (or 4:2) Zdn | `Sme2VecArith { op, .. }` |
| `SCLAMP/UCLAMP { <Zd...> }, <Zn>, <Zm>` | `0xC120C400` (two)/`0xC120CC00` (four), bit 0 selects unsigned | `Sme2Clamp { op: SClamp/UClamp, .. }` |
| `FCLAMP { <Zd...> }, <Zn>, <Zm>` | `0xC120C000` (two)/`0xC120C800` (four); size code `00` is the BF16 `BFCLAMP` | `Sme2Clamp { op: FClamp, .. }` |
| `SEL { <Zd...> }, <PNv>, { <Zn...> }, { <Zm...> }` | `0xC1200000` space, bit 21 set and bits 15:13 = `100`; bit 16 clear is the two-register class (Zm in 20:17, Zn in 9:6, Zd in 4:1) and set the four-register class (Zm in 20:18, Zn in 9:7, Zd in 4:2); PNv in 12:10 selects PN8-PN15 | `Sme2Sel { .. }` |
| `ZIP { <Zd...> }, <Zn>, <Zm>` / `ZIP { <Zd...> }, { <Zn...> }` | `0xC120D000` space, bit 21 set; two registers is bits 15:11 = `11010` with the 128-bit selector in bit 10 and full five-bit Zm/Zn, four registers is bits 20:17 = `1011` with the 128-bit selector in bit 16 and bits 15:10 = `111000` | `Sme2Permute { op: Zip, .. }` |
| `UZP { <Zd...> }, <Zn>, <Zm>` / `UZP { <Zd...> }, { <Zn...> }` | the same encodings with bit 0 (two registers) or bit 1 (four registers) set | `Sme2Permute { op: Uzp, .. }` |
| `SUNPK { <Zd...> }, <Zn>.<Tb>` / `SUNPK { <Zd...> }, { <Zn...>.<Tb> }` | `0xC120E000` space, bit 21 set, bits 15:10 = `111000`; bit 0 clear is two registers (bits 20:16 = `00101`, five-bit Zn) and set is four registers (bits 20:16 = `10101`, two-register Zn group); size code `00` is reserved | `Sme2Unpack { unsigned: false, .. }` |
| `UUNPK { <Zd...> }, <Zn>.<Tb>` / `UUNPK { <Zd...> }, { <Zn...>.<Tb> }` | the same encodings with bit 0 set | `Sme2Unpack { unsigned: true, .. }` |
| `SQRSHR/UQRSHR/SQRSHRU { <Zd...> }, { <Zn...> }, #<const>` and the `N` forms | two registers: bits 23:22 = `11`, bits 15:10 = `110101`, bit 20 = signed-to-unsigned, bit 5 = unsigned source, imm4 in 19:16; four registers: bits 15:11 = `11011`, N in bit 10, bit 6 = signed-to-unsigned, bit 5 = unsigned source, tsize in 23:22 and imm5 in 20:16 | `Sme2Rshr { op, .. }` |
| `FMLA/FMLS ZA.<T>[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>` | `0xC1221800` (S)/`0xC1621800` (D) precision code 110, `0xC1221C00` (H) code 111 with size bit clear; bit 20 = VGx4, bit 3 = FMLS, Zm in 19:16, Zn base/2 in 9:6 | `Sme2ZaMla { op: Fmla/Fmls, .. }` |
| `BFMLA/BFMLS ZA.H[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.H` | `0xC1621C00`/`0xC1621C08`, precision code 111 with size bit set (FEAT_SME_B16B16) | `Sme2ZaMla { op: BfMla/BfMls, .. }` |
| `FMLA/FMLS ZA.<T>[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.<T>[<index>]` | bits 23:22 select the class: `00` .H (bit 12 set, bits 5:4 the FMLA/FMLS/BFMLA/BFMLS selector), `01` .S (bit 12 clear, bits 5:3 = 000/010) and `11` .D (bits 12:11 clear, bit 5 clear, bit 4 subtract); bit 15 = VGx4, index in bits 11:10 (+ bit 3 for .H, bit 10 only for .D), Zn/2 in bits 9:6 | `Sme2ZaMlaIndexed { .. }` |
| `FMLA/FMLS ZA.<T>[<Wv>, <offs>{, VGxN}], { <Zn...> }, { <Zm...> }` | `0xC1A21800` (S)/`0xC1E21800` (D) with bit 23 set, `0xC1A21008` (H)/`0xC1E21008` (BF16) precision code 100; bit 16 = VGx4, group bases in Zm 19:17/20:18 and Zn 9:6/9:7 | `Sme2ZaMla { multi: true, .. }` |
| `FCVT/FCVTN <Zd>.H, { <Zn1>.S-<Zn2>.S }` | `0xC120E000` group, bit 5 = FCVTN, source base in 9:6 | `Sme2Cvt { op: FCvt/FCvtN, .. }` |
| `BFCVT/BFCVTN <Zd>.H, { <Zn1>.S-<Zn2>.S }` | `0xC160E000` group, same field layout | `Sme2Cvt { op: BfCvt/BfCvtN, .. }` |
| `SQCVT/UQCVT <Zd>.H, { <Zn1>.S-<Zn2>.S }` | `0xC123E000` group, bit 5 = unsigned | `Sme2Cvt { op: SqCvt/UqCvt, .. }` |
| `SQCVTU <Zd>.H, { <Zn1>.S-<Zn2>.S }` | `0xC163E000` | `Sme2Cvt { op: SqCvtU, .. }` |
| `SQCVT/UQCVT/SQCVTU` four registers, `.B` from `.S` | `0xC133E000`/`0xC133E020`/`0xC173E000`, source base in 9:7 | `Sme2Cvt { nsrc: 4, .. }` |
| `SQCVTN/UQCVTN/SQCVTUN` four registers (interleaved) | same operation bytes with bit 6 set | `Sme2Cvt { op: *N/*UN, .. }` |
| `SQCVT/UQCVT/SQCVTU` four registers, `.H` from `.D` | `0xC1B3E000`/`0xC1B3E020`/`0xC1F3E000`, bit 23 set | `Sme2Cvt { from: D, .. }` |
| `SCVTF/UCVTF { <Zd...> }, { <Zn...> }` | `0xC122E000` (two)/`0xC132E000` (four), bit 5 = unsigned | `Sme2Cvt { op: SCvtF/UCvtF, .. }` |
| `FCVTZS/FCVTZU { <Zd...> }, { <Zn...> }` | `0xC121E000` (two)/`0xC131E000` (four), bit 5 = unsigned | `Sme2Cvt { op: FCvtZs/FCvtZu, .. }` |
| `FRINTN/FRINTP/FRINTM/FRINTA { <Zd...> }, { <Zn...> }` | `0xC1A8E000`/`0xC1A9E000`/`0xC1AAE000`/`0xC1ACE000` (two), `0xC1B8E000`-`0xC1BCE000` (four) | `Sme2Cvt { op: Frint*, .. }` |
| `FCVT { <Zd1>.S-<Zd2>.S }, <Zn>.H` | `0xC1A0E000`, source in 9:5, destination base in 4:1, bit 0 = FCVTL selector (clear) | `Sme2Cvt { op: FCvtWiden, .. }` |
| `SMOPA/UMOPA/SMOPS/UMOPS <ZAda>.S, Pn/M, Pm/M, Zn.H, Zm.H` | `0xA0800008` group, bit 3 = 1 selects the 2-way 16-bit form, bit 24 = unsigned, bit 4 = subtract | `SmeOuterInt2 { unsigned, sub, .. }` |
| `SDOT/UDOT/SUDOT/USDOT ZA.<T>[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>` | `0xC1` group, bits 12:10 = `101`, bit 22 selects .S/.D or the 2-way class, bits 4:3 the signedness/class | `Sme2Dot { op: S/U/SU/US, .. }` |
| `SDOT/UDOT ZA.<T>[<Wv>, <offs>{, VGxN}], { <Zn...> }, { <Zm...> }` | bit 23 set, bits 12:10 = `101`, bits 5:3 the class (2-way, 4-way or USDOT) | `Sme2Dot { multi: true, .. }` |
| `FDOT ZA.S[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.H` | bits 12:10 = `100`, class `00` in bits 4:3 (single) or bits 5:4 (group) | `Sme2Dot { op: F, .. }` |
| `BFDOT ZA.S[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.H` | bits 12:10 = `100`, class `10` (single) or `01` (group) | `Sme2Dot { op: Bf, .. }` |
| `FDOT ZA.H/ZA.S[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.B` | bits 12:10 = `100`, FP8 class `01`/`11` (single) or `10`/`11` (group) | `Sme2Dot { op: F8, .. }` |
| `SDOT/UDOT/SUDOT/USDOT ZA.<T>[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.<Ts>[<index>]` | bit 21 clear, bit 20 set, bit 12 set; bit 15 = VGx4, bits 5:3 the class (100/110/111/101 for .B, 000/010 for 2-way .H) and bit 23 the 4-way .H-to-.D class | `Sme2DotIndexed { vertical: false, .. }` |
| `SVDOT/UVDOT/SUVDOT/USVDOT ZA.<T>[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.<Ts>[<index>]` | bit 21 clear, bit 20 set, bit 12 clear; bit 15 = VGx4 selects the 4-way .B class and clear selects the 2-way .H vertical class; bit 23 set with bit 11 set is the vertical 4-way .H-to-.D class | `Sme2DotIndexed { vertical: true, .. }` |
| `FDOT ZA.S[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.H[<index>]` | bit 21 clear, bit 20 set, bits 23:20 = `0101`, bit 12 set and bits 5:3 = `001`; bit 15 = VGx4, the 0-3 index is bits 11:10 and the VGx4 Zn field (bits 9:7) requires bit 6 clear | `Sme2DotIndexed { op: F, vertical: false, .. }` |
| `BFDOT ZA.S[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.H[<index>]` | the same space with bits 5:3 = `011` | `Sme2DotIndexed { op: Bf, vertical: false, .. }` |
| `FVDOT ZA.S[<Wv>, <offs>{, VGx2}], { <Zn1>.H-<Zn2>.H }, <Zm>.H[<index>]` | `0xC1500000` group, bits 23:20 = `0101`, bit 12 clear, bits 11:10 the pair index, bits 9:6 Zn/2, bit 4 clear, bit 3 set; bits 2:0 the offset | `Sme2Fvdot { bf16: false, .. }` |
| `BFVDOT ZA.S[<Wv>, <offs>{, VGx2}], { <Zn1>.H-<Zn2>.H }, <Zm>.H[<index>]` | the same encoding with bit 4 set | `Sme2Fvdot { bf16: true, .. }` |
| `FDOT ZA.H[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.B[<index>]` | FEAT_SME_F8F16: VGx2 has bits 23:20 = `1101`, bit 12 clear and bits 5:4 = `10`; VGx4 has bits 23:20 = `0001`, bit 12 set, bit 6 set and bits 5:4 clear; the 0-7 index is bits 11:10 plus bit 3 | `Sme2DotIndexed { op: F8, dest: H, vertical: false, .. }` |
| `FDOT ZA.S[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.B[<index>]` | FEAT_SME_F8F32: bits 23:20 = `0101` with bit 12 clear, bits 5:3 = `111` (VGx2) or `001` with bit 6 clear (VGx4); the 0-3 index is bits 11:10 | `Sme2DotIndexed { op: F8, dest: S, vertical: false, .. }` |
| `SMLAL/SMLSL/UMLAL/UMLSL ZA.S[<Wv>, <offs1>:<offs2>{, VGxN}], { <Zn...> }, <Zm>`/`{ <Zm...> }` | 0xC1 prefix, bit 21 set, bits 12:11 = `01`, bit 15 clear; bit 22 set, bits 4:3 select SMLAL/SMLSL/UMLAL/UMLSL, bit 10 selects the single shape, bit 23 the multiple-vectors shape, bit 20 VGx4 | `Sme2WidenMac { dest: S, src: H, .. }` |
| `FMLAL/FMLSL/BFMLAL/BFMLSL ZA.S[<Wv>, <offs1>:<offs2>{, VGxN}], { <Zn...> }, <Zm>`/`{ <Zm...> }` | the same layout with bit 22 clear; bits 4:3 select FMLAL/FMLSL/BFMLAL/BFMLSL | `Sme2WidenMac { op: F/Bf, .. }` |
| `SMLAL/SMLSL/UMLAL/UMLSL`/`FMLAL/FMLSL/BFMLAL/BFMLSL ZA.S[<Wv>, <offs1>:<offs2>{, VGxN}], { <Zn...> }, <Zm>.H[<index>]` | bit 21 clear, bit 12 set, bits 23:22 = `10` (FP) / `11` (integer); bit 20 selects the single shape, bit 15 VGx4 (groups) or the top index bit (single), bits 11:10 and bit 2 the remaining index bits | `Sme2WidenMac { indexed: true, .. }` |
| `FMLAL ZA.H[<Wv>, <offs1>:<offs2>{, VGxN}], { <Zn...> }, <Zm>.B` | FEAT_SME_F8F16: the ZA.H destination selector is bit 20 (one vector), bit 2 (two/four vectors) or bit 5 (multiple vectors); only opcode 00 is allocated | `Sme2WidenMac { op: Fmlal8, .. }` |
| `FMLAL ZA.H[<Wv>, <offs1>:<offs2>{, VGxN}], { <Zn...> }, <Zm>.B[<index>]` | one-vector: bits 23:20 = `1100` with bit 12 clear and the index in bits 15, 11:10 and 3; groups: bits 23:20 = `1001` with bit 12 set, bit 15 = VGx4, bits 5:4 = `11`/`10` and the index in bits 11:10 and 3:2 | `Sme2WidenMac { op: Fmlal8, indexed: true, .. }` |
| `SMLALL/SMLSLL/UMLALL/UMLSLL ZA.<T>[<Wv>, <offs1>:<offs4>{, VGxN}], { <Zn...> }, <Zm>.<Tb>`/`{ <Zm...> }` | bit 11 clear, bits 12:10 = `001` (single) or `000` (groups); bit 22 selects ZA.S from .B or ZA.D from .H, bits 4:3 the unsigned/subtract selectors, bit 20 VGx4 and bit 0 the offset (times four) in the group shapes | `Sme2WidenMac { wide 4, .. }` |
| `SUMLALL`/`USMLALL ZA.S[<Wv>, <offs1>:<offs4>{, VGxN}], { <Zn...> }, <Zm>.B`/`{ <Zm...> }` | the mixed-sign long-long forms: the same layout with bit 2 set and bit 22 clear; bit 4 selects signed-Zn/unsigned-Zm (SUMLALL) or the opposite (USMLALL), and only USMLALL allocates the one-ZA-vector and multiple-vectors shapes | `Sme2WidenMac { op: SuMlall/UsMlall, .. }` |
| `SUMLALL`/`USMLALL ZA.S[<Wv>, <offs1>:<offs4>{, VGxN}], { <Zn...> }, <Zm>.B[<index>]` | the mixed-sign indexed forms: bit 20 sets the group shapes with bit 5 as the mixed marker, while the one-ZA-vector shape uses bit 2; bit 4 selects the signed source | `Sme2WidenMac { op: SuMlall/UsMlall, indexed: true, .. }` |
| `SMLALL/SMLSLL/UMLALL/UMLSLL ZA.<T>[<Wv>, <offs1>:<offs4>{, VGxN}], { <Zn...> }, <Zm>.<Tb>[<index>]` | the by-element long-long classes: bits 23:22 = `00` (8-to-32) or bits 23:20 = `1000`/`1001` (16-to-64); bit 20 selects the single shape, bit 15 VGx4 (groups) or the top index bit (single), and the remaining index bits sit in bits 12:10 (8-to-32 single), 11:10 plus 2:1 (groups) or 11:10 (16-to-64 single) | `Sme2WidenMac { indexed: true, .. }` |

That is the complete FEAT_SME instruction list plus the SME2/SME2p1/SME2p3 subset above,
the multi-vector `SEL`/`ZIP`/`UZP` permute and select classes, the
`SUNPK`/`UUNPK` unpack classes, the `*RSHR*` saturating rounding narrowing classes and the
mixed-sign `SUMLALL`/`USMLALL` long-long classes, the `FVDOT`/`BFVDOT` vertical dot
products and the `BMOPA`/`BMOPS` bitwise outer products,
the complete FEAT_SME2 multi-vector memory group (consecutive and strided
`LD1`/`LDNT1`/`ST1`/`STNT1`), the complete optional FP/BF/FP8 outer-product and MOP4
classes, the non-indexed multi-vector dot products (the 2-way and 4-way integer
groups, `FDOT` and `BFDOT`), the by-element (indexed) integer dot products (the
horizontal and vertical `SDOT`/`UDOT`/`SUDOT`/`USDOT` and
`SVDOT`/`UVDOT`/`SUVDOT`/`USVDOT` families), the by-element FP/BF16/FP8
`FDOT`/`BFDOT` classes (the VGx2/VGx4 indexed dot products), the `FVDOT`/`BFVDOT` vertical
dot products, the multi-vector
arithmetic, conversion and widening families in both their non-indexed and by-element
shapes, the by-element non-widening `FMLA`/`FMLS`/`BFMLA`/`BFMLS` classes and the
FEAT_SME_F8F16 FP8-to-FP16 `FMLAL` classes. Every allocated FEAT_SME2 by-element
dot-product class is therefore implemented; what remains unallocated in this space are the
reserved selector combinations (the FMLA `opc2` 101 slot, a VGx4 half/bf16 or
FP8-to-FP32 group with the reserved bit 6 set, and an FP8-to-FP16 VGx2 word with bit 4 set).
They decode as `Op::Unallocated`; `sme2_remainder_stays_unallocated` in `rox-a64` and
the encoding audit pin the boundary. SVE2.3 `LUTI6` has only the 8-bit and 16-bit vector
forms (and the 8-bit SME2p3 table forms); the Arm ARM 2025-12 defines no 32- or 64-bit
`LUTI6`, so no such encoding is implemented or reserved here.

The scalar `MOVT` forms deserve a note: the Arm ARM 2025-12 marks them UNDEFINED in Non-debug
state and its decode pseudocode tests `Halted()`. rox decodes them so the encoding audit covers
the words, but executes them as UNDEFINED because there is no Debug-state model. The vector
`MOVT` is FEAT_SME_LUTv2 (not base SME2) and is the only executable `MOVT` form; binutils 2.42
cannot assemble it, so the audit hand-encodes its 12 words from the 2025-12 bit diagram.

Note that the quadword forms are **FEAT_SME**, not SME2: binutils 2.42 assembles them with
`-march=armv8-a+sme` and qemu 8.2.2 implements them, so the earlier foundation's note that
they were SME2 was wrong. The SME1 encodings were produced with binutils 2.42
(`-march=armv8-a+sme`, `+sme-i16i64` for the 64-bit forms, `+sme-f64f64` for the
double-precision forms); the SME2 ZT0/LUTI/2-way words use `-march=armv9.2-a+sme2`, and the
12 vector `MOVT` words are hand-encoded from the Arm ARM 2025-12 bit diagram. The disassembler
reproduces the assembler spellings (binutils prints `MOVA` as the `mov` alias; rox keeps the
architectural `mova` mnemonic).

Execution semantics:

* `SMSTART/SMSTOP` never trap (SME is present in this build) and apply `write_svcr`.
* `ZERO` requires PSTATE.ZA = 1; otherwise it is UNDEFINED. It does not require streaming
  mode.
* `MOVA` requires PSTATE.SM = 1 and PSTATE.ZA = 1; otherwise it is UNDEFINED.
  Vector-to-tile writes active elements and merges inactive ones with the old ZA;
  tile-to-vector writes active lanes and merges inactive lanes with the old destination Z
  register (`Pg/M`).
* `LD1` requires SM and ZA. It stages every active element before committing, zeroes inactive
  elements (`Pg/Z`) and leaves ZA unchanged if a load faults.
* `ST1` requires SM and ZA. It probes every active element before writing any, and stores only
  active elements.
* The address is `Xn + (Xm << log2(element size))`; `Xm == XZR` (encoded as register 31) is
  the no-register form and `Xn == SP` is the stack-pointer form.
* `ADDHA/ADDVA` require SM and ZA. ADDHA adds `Zn[c]` to ZA element `(r, c)` for every
  active row `r` (predicate bit `r * element_bytes`) and active column `c` (bit
  `c * element_bytes`); ADDVA adds `Zn[r]` instead. Results wrap at the element width. The
  `.D` form uses all eight `.D` tiles.
* The integer outer products require SM and ZA. Destination element `(r, c)` accumulates the
  four products `sum(k=0..3) Zn[r*4+k] * Zm[c*4+k]` (subtracts for the `*OPS` forms), where
  term `k` is active only when *both* predicate bits `(r*4+k) * source_bytes` and
  `(c*4+k) * source_bytes` are set. The predicate is therefore per source element, not one
  bit per destination row or column. Each source has its own signedness: bit 24 selects
  unsigned `Zn`, bit 21 unsigned `Zm`, so `SMOPA` is 00, `UMOPA` 11, `SUMOPA` 01
  (signed by unsigned) and `USMOPA` 10. Byte sources write the 32-bit ZA tile at row
  `zad + 4r`; halfword sources write the 64-bit tile at row `zad + 8r`.
* `FMOPA/FMOPS` require SM and ZA. ZA element `(r, c)` becomes
  `Zn[r] * Zm[c] + ZA[r][c]` with a single fused rounding step; predicate bit
  `r * element_bytes` selects rows and `c * element_bytes` selects columns (one bit per
  destination element, unlike the integer forms). FMOPS flips the sign bit of `Zn` before the
  multiply. The operation uses FPCR's rounding mode, flush-to-zero and default-NaN controls,
  and does **not** update the cumulative FPSR flags. (qemu 8.2.2's helper comment claims it
  forces a default NaN, but its code passes the real `float_status`; newer qemu dropped the
  forced default-NaN mode, and rox follows FPCR.DN.)
* `BFMOPA/BFMOPS` require SM and ZA. This is the FEAT_SME widening form (the non-widening
  `.H` form is SME2). Destination element `(r, c)` of the 32-bit tile is a two-way dot
  product: `BFDotAdd(ZA[r][c], Zn[2r], Zn[2r+1], Zm[2c], Zm[2c+1], FPCR)`. The row and column
  predicates are per 16-bit source element (element `2r+k` uses predicate bit `(2r+k)*2`);
  an inactive source element becomes +0.0 and the destination is written only when
  `(row0 && col0) || (row1 && col1)`. BFMOPS negates the row elements. BFDotAdd follows the
  standard (EBF=0) BFloat16 rules: each product is rounded to odd, the two products are summed,
  and only then is the accumulator added, all with fixed flush-to-zero, default NaN and
  overflow to infinity; FPSR is not updated. `sme_bfmopa_widening_dot_products` pins the
  two-step round-to-odd result `0x40000001` and the qemu differential reproduces it byte for
  byte.
* `LDR/STR ZT0` require both EZT0 bits but **not** PSTATE.SM or PSTATE.ZA. They move the
  whole 64-byte table register with no offset operand; a store probes all 64 bytes before
  writing and a load stages them before committing, so a fault leaves ZT0 and memory unchanged.
  rox's memory abstraction does not expose the architectural alignment-enforcement switch, so
  the 16-byte alignment check is not applied (the same choice as the SVE contiguous loads).
* `ZERO {ZT0}` requires both EZT0 bits and no other state; it zeroes all 512 bits.
* The scalar `MOVT` forms are UNDEFINED in execution (Non-debug state only). The vector
  `MOVT ZT0{[offs, MUL VL]}, Zt` requires streaming mode and EZT0. It copies the low SVL bits
  of `Zt` into slot `offs MOD (512 / SVL)`; `offs == 0` first zeroes the whole table, while a
  non-zero `offs` preserves the slots it does not address.
* `LUTI2`/`LUTI4` require streaming mode and EZT0. ZT0 is sixteen little-endian 32-bit table
  entries. For destination register `r` and element `e`,
  `base = (segment * nreg + r) * elements`, the index is the `isize`-bit field (`isize` 2 for
  LUTI2, 4 for LUTI4) at bit `(base + e) * isize` of `Zn`, and the destination element is the
  low `esize` bits of `table[index]`. `segment = imm MOD (esize / (isize * nreg))`, with
  `esize` in bits. The consecutive group is `Z[d] .. Z[d+nreg-1]` (aligned to `nreg`); the
  FEAT_SME2p1 strided groups use `Z[d + r*dstride]` with `dstride` 8 for two registers and 4
  for four, and their destination base is `D:00:Zd` (four) or `D:0:Zd` (two). The
  FEAT_SME_LUTv2 four-register 8-bit form takes its 4-bit indices from two concatenated
  source vectors (`Zn`, `Zn+1`), has no segment selector, and uses
  `base = r * elements`.
* The multi-vector `MOVA`/`MOVAZ` array forms move whole ZA rows: with SVL bytes there are
  `SVL/8` vector groups, a two-register group strides by half of them and a four-register
  group by a quarter, and the selected row is `(Wv + off) MOD (SVL/8/nreg)`. The tile forms
  move a rounded group of consecutive slices: the first slice is
  `((Ws - Ws MOD nreg) + off) MOD (SVL/esize)`, each later register uses the next slice, and
  the destination group is aligned to `nreg`. `MOVAZ` additionally zeroes the source array
  rows or tile slices after the read; the single-register `MOVAZ` form is unpredicated and
  covers the 128-bit `.Q` slice as well.
* The FEAT_SME2p3 `LUTI6` table forms require streaming mode and EZT0. ZT0 is 64 byte
  entries; the single form reads 6-bit indices from the bottom three quarters of one source
  vector and the four-register form from three concatenated source vectors, one quarter of the
  index stream per destination. Destinations are consecutive or strided by four. Unlike the
  vector `LUTI6` there is no minimum SVL for the table forms.
* The two-way integer outer products require SM and ZA. Destination element `(r, c)` of the
  32-bit tile accumulates `sum(k=0..1) Zn[2r+k] * Zm[2c+k]` (subtracts for `*OPS`), and term
  `k` is active only when both predicates set the 16-bit source-element bits
  `(2r+k) * 2` and `(2c+k) * 2`. The form has one unsigned flag (no mixed-signedness
  variant). Results use the same `zad + 4r` row layout as the four-way 8-bit form.
* The FEAT_SME2 multi-vector memory groups require streaming mode and take a
  predicate-as-counter governing predicate `PN8`-`PN15`; the mask is
  `CounterToPredicate(PN[15:0])` expanded over `nreg * VL` bits. Memory is contiguous over
  `nreg * VL` bytes for the immediate form (`Xn + imm * nreg * VL`) and over `nreg * VL`
  elements from `Xn + Xm * esize` for the scalar form. The consecutive groups write
  `Zt .. Zt+nreg-1`; the strided groups write `Zt, Zt+stride, ...` with stride 8 (two
  registers) or 4 (four). Inactive elements read zero and stores only touch active elements;
  `LDNT1`/`STNT1` differ only by the non-temporal memory hint.
* The optional non-widening outer products (`FMOPA/FMOPS .H` and `BFMOPA/BFMOPS .H`) apply
  one FPMulAdd_ZA/BFMulAdd_ZA per destination element, with one predicate bit per element.
  The FEAT_SME_F16F32 widening form is a two-way binary16 dot product with one predicate bit
  per 16-bit source element; an inactive source element is +0.0 and the destination is
  written only when at least one pair is active. The FEAT_SME_F8F16/F8F32 forms take their
  two/four FP8 source elements from `FPMR.F8S1/F8S2` and use the same pair-activity rule
  (2-way) or "any pair active" rule (4-way); the sum is downscaled by `FPMR.LSCALE` and
  `FPMR.OSM` selects saturating overflow. All of these use FPCR's rounding mode and
  flush-to-zero with DN forced and do not update FPSR.
* The FEAT_SME_MOP4 floating-point/bf16/FP8 quarter-tile classes use the same quarter-tile
  geometry as the integer forms: `dim = (SVL/2)/esize` and the four quarter tiles are the
  four `dim x dim` blocks of the `2*dim x 2*dim` ZA tile. They are unpredicated. The
  non-widening classes apply one FPMulAdd_ZA (FP16/FP32/FP64) or BFMulAdd_ZA (bf16); the
  widening classes apply FPDotAdd_ZA (FP16), BFDotAdd (bf16) or the FP8 2-/4-way dot; the
  `*S` forms negate the row source elements before the operation.
* The FEAT_SME_MOP4 integer quarter-tile outer products require SM and ZA and are
  unpredicated. Each 32- or 64-bit ZA tile is split into four quarter tiles of
  `dim x dim` elements, where `dim = (SVL/2)/esize`. For quarter `(row_hv, col_hv)` the
  source vectors are `Zn + (nreg_n-1)*col_hv` and `Zm + (nreg_m-1)*row_hv`, and each
  destination element is the 2-way or 4-way dot product of `count` source elements
  (`count` 2 for the 16-bit 2-way form, 4 for the byte/halfword 4-way forms). The signedness
  flags are independent (SMOP4/UMOP4/SUMOP4/USMOP4), the subtract forms wrap at the
  destination width, and the 64-bit form requires FEAT_SME_I16I64.
* The FEAT_SME2 multi-vector Z-register `ADD` requires streaming mode only (not PSTATE.ZA).
  It computes `Z[dn+r] = Z[dn+r] + Z[m]` for every element of the two- or four-register
  group, wrapping at the element width, and stages all results before writing so an aliasing
  `Zm` sees the old values.
* The FEAT_SME2 ZA-array multiply-accumulate "multiple and single vector" forms require SM
  and ZA. The destination vectors are `vec = (Wv + offs) MOD (SVL/8/nreg)`, advancing by
  `SVL/8/nreg` for each member; member `r` multiplies `Z[(Zn + r) MOD 32]` by the single
  `Zm` register (or, in the "multiple vectors" shape, by `Z[(Zm + r) MOD 32]`) and
  accumulates into its ZA vector. FMLA/FMLS use one fused rounding step
  (FMLS negates the first source before it) under the FPCR controls, with no FPSR update.
  BFMLA/BFMLS use the FEAT_B16B16 non-widening BFloat16 multiply-add: the exact binary32
  product is added to the accumulator and narrowed to BFloat16 with one architectural
  rounding (the existing `bf16_mul_add_za` helper).
* The by-element (indexed) non-widening `FMLA`/`FMLS` forms require SM and ZA. Member r
  of the VGx2/VGx4 group takes its first source from `Z[(Zn + r) MOD 32]`, and **every**
  destination element of the 128-bit source segment uses the same `Zm` element,
  `s = (e - e MOD (128/esize)) + index` (index 0-7 for .H, 0-3 for .S, 0-1 for .D); the
  products are accumulated into ZA vector `(Wv + offs) MOD (SVL/8/nreg) + r * SVL/8/nreg`.
  FMLA/FMLS use one fused rounding step (FMLS negates the first source before it) and
  BFMLA/BFMLS use the non-widening BFloat16 rules, exactly as their non-indexed
  counterparts, with no FPSR update.
* The FEAT_SME_F8F16 FP8-to-FP16 `FMLAL` forms require SM and ZA, and also
  `CheckFPMREnabled()` (rox models FPMR as always enabled, so it never traps). Member r of
  the group multiplies the 8-bit sources
  `Z[(Zn + r) MOD 32][2e + i]` and `Zm[2e + i]` (or, for the by-element form,
  `Zm[2 * segmentbase + index]` with a four-bit index inside every 128-bit segment) and
  applies `FP8MulAddFP{16}`: the two E4M3/E5M2 sources are up-converted, the product is
  scaled by 2^-FPMR.LSCALE[3:0] and added to the half-precision accumulator with one
  rounding (FPMR.OSM selects saturating overflow). The destination rows walk
  `(Wv + offs) MOD (SVL/8/nreg)` with `wide = 2` rows per member. The 2025-12 tables
  define no FP8 `FMLSL`, so no subtract form is decoded.
* The FEAT_SME2 min/max, `SQDMULH` and `SRSHL`/`URSHL` forms share the destructive
  Z-register shape: the two- or four-register destination group is also the first source and
  the second source is either one register or a group. `SMAX`/`SMIN`/`UMAX`/`UMIN` compare
  signed or unsigned integers, `FMAX`/`FMIN` are the IEEE maximum/minimum operations,
  `FMAXNM`/`FMINNM` the maximum/minimum-number operations, and the `00` size code selects
  the BF16 forms. `SQDMULH` saturates the doubled product shifted right by the element
  width, and `SRSHL`/`URSHL` shift by the signed element of the second source, rounding on
  right shifts. All of them stage every result before writing and require only streaming
  mode.
* The FEAT_SME2 multi-vector conversions require streaming mode only (not PSTATE.ZA). The
  narrowing forms write one destination register from a two- or four-register source group:
  element `e` of source register `r` lands at destination element `r * elements + e`
  (`FCVT`, `BFCVT`, `SQCVT`, `UQCVT`, `SQCVTU`) or `e * nsrc + r`
  (`FCVTN`, `BFCVTN`, `SQCVTN`, `UQCVTN`, `SQCVTUN`), where
  `elements = VL / source_bits`. `FCVT`/`FCVTN`/`BFCVT`/`BFCVTN` use the FPCR rounding
  and flush-to-zero controls and accumulate FPSR flags like their SVE counterparts;
  `SQCVT`/`SQCVTN` saturate to the signed destination width, `UQCVT`/`UQCVTN` to the
  unsigned width and `SQCVTU`/`SQCVTUN` saturate a signed source into an unsigned destination.
  The same-size group forms (`SCVTF`, `UCVTF`, `FCVTZS`, `FCVTZU`, `FRINT{A,N,P,M}`)
  convert elementwise across matching two- or four-register groups, and the widening `FCVT`
  splits its doubled result across the two destination registers. Every member is staged
  before any register is written.
* The FEAT_SME2 non-indexed multi-vector integer dot products require SM and ZA and are
  unpredicated. Destination element `e` (32 or 64 bits) of array vector `vec` accumulates
  `sum(i = 0..count-1) Zn[r][count*e + i] * Zm[count*e + i]`, where
  `count = dest_bytes / source_bytes` is four for the .B-to-.S and .H-to-.D forms and two
  for the 2-way .H-to-.S form. The sources are interpreted per the operation
  (`SDOT`/`UDOT` both signed or both unsigned, `SUDOT` signed by unsigned, `USDOT`
  unsigned by signed) and the sum wraps at the destination width. The single-vector-group
  shape uses `Zm` for every member; the multiple-vectors shape uses `Z[(zm + r) MOD 32]`.
  Destination vector `r` is `(Wv + offs) MOD (SVL/8/nreg) + r * (SVL/8/nreg)`. `SUDOT`
  has no multiple-vectors form and `USDOT` has one.
* The FEAT_SME2 by-element (indexed) integer dot products also require SM and ZA and are
  unpredicated. The single source `Zm` supplies one element group per 128-bit segment,
  selected by `index`: group base `s = (e - e MOD (128/dest_bits)) + index`, where
  `index` is 0..3 for the 8-bit and 2-way .H classes and 0..1 for the 4-way .H-to-.D
  class. The horizontal forms accumulate
  `sum(i = 0..count-1) Z[zn+r][count*e + i] * Zm[count*s + i]`; the vertical
  `SVDOT`/`UVDOT`/`SUVDOT`/`USVDOT` families accumulate
  `sum(i = 0..count-1) Z[zn+i][count*e + r] * Zm[count*s + i]`, so each register of the
  Zn group contributes one element of the same dot product. `count` is four for .B to .S
  and .H to .D and two for 2-way .H to .S, and the signedness classes match the
  non-indexed forms (`SUDOT`/`SUVDOT` signed by unsigned, `USDOT`/`USVDOT` unsigned
  by signed). Destination vector `r` walks `(Wv + offs) MOD (SVL/8/nreg) + r *
  (SVL/8/nreg)` and the sum wraps at the destination width. The .H-to-.D classes are
  FEAT_SME_I16I64; the vertical families exist only as VGx4 for the 4-way .B and
  .H-to-.D classes and as VGx2 for the 2-way .H class.
* The FEAT_SME2 by-element (indexed) FP, BFloat16 and FP8 dot products also require SM
  and ZA and are unpredicated. Member `r` of the VGx2/VGx4 group multiplies
  `Z[(zn + r) MOD 32]` by the single `Zm`, walking the destination rows
  `(Wv + offs) MOD (SVL/8/nreg)` with a stride of `SVL/8/nreg`. The indexed source group is
  `s = (e - e MOD (128/dest_bits)) + index` inside every 128-bit segment, exactly as for the
  indexed integer classes, and every destination element of a segment uses that same group:
  `FDOT` (2-way, FP16 to FP32) and `BFDOT` take a 0-3 index and apply `FPDotAdd_ZA` /
  `BFDotAdd` to the two 16-bit elements at `2s` and `2s+1`; the FP8 `FDOT` classes take
  the 0-7 (2-way to .H) or 0-3 (4-way to .S) index and call `FP8DotAddFP` with
  `FPMR.F8S1`/`F8S2`, `FPMR.LSCALE` and `FPMR.OSM`. The forms do not update FPSR.
* The FEAT_SME2 FP and BFloat16 dot products also require SM and ZA and are unpredicated.
  `FDOT` (2-way, FP16 to FP32) consumes two 16-bit source elements per 32-bit ZA element
  and applies `FPDotAdd_ZA` (the exact two-product sum is rounded once, then added to the
  accumulator); `BFDOT` applies `BFDotAdd` to two packed BFloat16 pairs. The FP8 forms
  consume one 16-bit source element (two FP8 bytes) per 16-bit ZA element (`FDOT ZA.H`,
  the 2-way FEAT_SME_F8F16 form) or one 32-bit source element (four FP8 bytes) per 32-bit
  ZA element (`FDOT ZA.S`, the 4-way FEAT_SME_F8F32 form) and call `FP8DotAddFP` with
  `FPMR.F8S1`/`F8S2` selecting the source formats and `FPMR.LSCALE`/`OSM` the scaling
  and saturating-overflow behaviour. None of these update FPSR.
* `SCLAMP`/`UCLAMP` clamp each destination member between the two source registers with
  signed or unsigned integer comparison (`Min(Max(Zn, Zd), Zm)`); `FCLAMP` uses the
  floating-point maximum-number and minimum-number operations, and the `00` size code is
  the BF16 `BFCLAMP` form. They are unpredicated, require only streaming mode, and stage the
  destination group before writing.
* The FEAT_SME2 ZA-array arithmetic forms require SM and ZA. The destination array vectors
  are `vec = (Wv_value + offs) MOD (SVL/8/nreg)`, where `Wv` is the runtime value of
  W8-W11 and `offs` the 3-bit immediate, and `vec` advances by `SVL/8/nreg` for each
  source vector. `Group` forms accumulate into ZA (`ZA = ZA <op> Zm`, used by
  `FADD/FSUB/BFADD/BFSUB` and the ADD/SUB accumulate forms), `Single` forms compute
  `Z[(n+r) MOD 32] <op> Zm`, and `Multi` forms compute `Z[n+r] <op> Z[m+r]`. Integer
  forms wrap at the element width. `FADD/FSUB` use `FPAdd_ZA` (FPCR rounding,
  flush-to-zero and default-NaN controls, no FPSR update); the BF16 forms widen exactly to
  binary32, round the sum to odd and narrow with the FPCR rounding mode so the result has
  one architectural rounding.
* `LDR/STR ZA` require PSTATE.ZA but **not** streaming mode. They move one complete ZA row:
  the row is `(Wv + imm) mod (SVL / 8)` and the address is `Xn + imm * (SVL / 8)` bytes
  (the assembler's `#imm, MUL VL` operand, which must equal the ZA operand's `offs`), so
  `LDR ZA[W12, 0], [X0]` reads ZA0H.B and `LDR ZA[W13, 2], [X3, #2, MUL VL]` reads ZA row
  15 from `X3 + 2 * SVL/8`. A load stages the row before committing it and a store probes it
  before writing, so a fault leaves both ZA and memory unchanged.
* `MOVA .Q` and `LD1Q/ST1Q` require SM and ZA. A quadword element is 16 bytes; there are
  sixteen tiles, each with four slices, so the encoded immediate is the tile number `0..15`
  rather than an offset and the slice index is `Ws mod 4` with the `[Ws, 0]` offset fixed
  at zero. Tile `T`, slice `N` starts at ZA row `T + 16N`; element `e` of a horizontal
  slice is the 16 bytes at column `16e`, and a vertical slice has element `e` in row
  `T + 16e` at column `16N`. Predicate bit `16e` selects element `e`; `LD1Q` zeroes
  inactive elements and `MOVA` merges them. The address is `Xn + (Xm << 4)`.

## 4. HWCAP and personas

The SME decoder is not gated on `Persona.sme` (the same policy as SVE/NEON: decode is a
property of the implementation, HWCAP is the advertisement).  `sme_persona()` in
`rox-linux-user` is the Linux-user persona that advertises the implemented surface:
baseline plus SVE2 plus the complete FEAT_SME2 base set.  `hwcap()` projects these bits for
every persona with the `sme` flag (the `sme`, `sme2` and `max` names):

| AT_HWCAP2 bit | name | why rox sets it |
|---------------|------|-----------------|
| 23 | `HWCAP2_SME` | FEAT_SME1, complete SME1 instruction surface |
| 24 | `HWCAP2_SME_I16I64` | `SMOPA/UMOPA/SMOPS/UMOPS/... .D`, 64-bit `ADDHA/ADDVA` |
| 25 | `HWCAP2_SME_F64F64` | `FMOPA/FMOPS .D` |
| 26 | `HWCAP2_SME_I8I32` | the 8-bit-source 32-bit-ZA integer outer products and long-long forms |
| 27 | `HWCAP2_SME_F16F32` | `FMOPA/FMOPS .S, ..., .H` widening |
| 28 | `HWCAP2_SME_B16F32` | `BFMOPA/BFMOPS .S` (FEAT_SME widening bf16) |
| 29 | `HWCAP2_SME_F32F32` | `FMOPA/FMOPS .S` |
| 30 | `HWCAP2_SME_FA64` | SMCR_EL1/EL3.FA64 and the streaming allow-list are implemented |
| 37 | `HWCAP2_SME2` | the complete FEAT_SME2 base instruction set decodes and executes |
| 39 | `HWCAP2_SME_I16I32` | the 2-way 16-bit-source 32-bit-ZA outer products |
| 40 | `HWCAP2_SME_BI32I32` | `BMOPA`/`BMOPS` |
| 41 | `HWCAP2_SME_B16B16` | `BFMOPA/BFMOPS .H` |
| 42 | `HWCAP2_SME_F16F16` | `FMOPA/FMOPS .H` |

`HWCAP_SVE` (bit 22 of AT_HWCAP) is set too because SME implies SVE.  `HWCAP2_SME2P1` (38)
stays clear: rox implements several SME2.1 forms (the strided `LUTI` groups,
`MOVA/MOVAZ`) but not the complete surface, so the bit would over-promise.  The baseline,
`sve` and `sve2` personas keep every SME bit clear; `sme`, `sme2` and `max` carry the
whole group.  The `sme2` name is an explicit alias for `sme` because rox's SME
implementation is now the FEAT_SME2 set rather than an SME1-only projection.

The advertisement is backed by the audit in section 6: rox decodes and executes every base
FEAT_SME2 class (the 2025-12 multi-vector memory, `MOVA`/`MOVAZ`, `LUTI2`/`LUTI4`/`LUTI6`,
ZT0, the 2-way outer products, the optional FP/BF/FP8 outer products and MOP4, the
multi-vector arithmetic/conversion/widening families, the integer/FP/BF16/FP8 dot products,
`SEL`, `ZIP`/`UZP`, `SUNPK`/`UUNPK`, the `*RSHR*` narrowing classes,
`SUMLALL`/`USMLALL`, `FVDOT`/`BFVDOT` and `BMOPA`/`BMOPS`).  The HWCAP2 feature bits
above are exactly the optional groups rox executes, and the ID images below name the same
set.

The loader writes the matching ID images onto the initial `CpuState`:

* `ID_AA64PFR1_EL1.SME` = 2 (FEAT_SME2).
* `ID_AA64SMFR0_EL1` = `0x91f1_5fff_0000_0000`: SMEver = 1 (56), LUTv2 (60), FA64 (63),
  I16I64 = 0b1111 (55:52), F64F64 (48), I16I32 = 0b0101 (47:44), BI32I32 (33), B16B16 (43),
  F16F16 (42), F8F16 (41), F8F32 (40), I8I32 = 0b1111 (39:36), F16F32 (35), B16F32 (34) and
  F32F32 (32).  `LUT6` (61) stays clear because FEAT_SME2p3 is not advertised as a whole.
* `SMCR_EL1`/`SMCR_EL3` start at `SMCR_RESET_SME2` = LEN = 3, FA64 = 1 and EZT0 = 1, so
  the process starts at SVL = 512 with full A64 in streaming mode and with ZT0 usable from
  the first instruction.  This is the loader's reset projection for the SME personas; a bare
  `CpuState::new()` keeps `SMCR_RESET` (EZT0 clear) so the ZT0 enable gate remains
  independently testable, and `set_sme_persona` keeps its legacy SME1-only image for callers
  that model an SME1 core (`set_sme2_persona` is the complete projection).

`AT_HWCAP2`, `/proc/cpuinfo` Features and the ID registers are projected from the same
persona, so a guest that checks any of them sees the same SME2 set.  `/proc/cpuinfo` names
the upper HWCAP2 half too (`sme2`, `sme_i16i32`, `sme_bi32i32`, `sme_b16b16`,
`sme_f16f16`), matching the kernel's `hwcap2_str`.

MRS/MSR of `SMCR_EL1`, `SMCR_EL3`, `SVCR`, `ZCR_EL1` and both ID registers is implemented
in T0.  `sme_linux_smoke.rs` is the glibc/kernel-style smoke test: it walks the initial
auxv for AT_HWCAP2, checks the bits above, reads the ID registers, reads/writes SMCR_EL1,
observes SVL 256 and 512 through CNTB while streaming, and round-trips ZA through MOVA.

Remaining tier caveat: T1 and T2 have helper paths for the SME1 Ops and for every SME system
register (`SMCR_EL1`/`SMCR_EL3`, `SVCR`, `ZCR_EL1`, the two ID images), but the SME2 Ops
(ZT0/LUTI, the multi-vector memory, arithmetic, conversion and dot-product groups) are not in
their helper lists, so those blocks fall back to T0.  The HWCAP bit describes what rox as a
whole can execute, and T0 is always available as the fallback.  The T1/T2 process context
also projects the same `hwcap`/`hwcap2` pair into `/proc/cpuinfo`.  The CLI selects the
persona with `--persona=<baseline|sve|sve2|sme|sme2|max>` (or `ROX_PERSONA`); baseline is
the default and `sme2` is an alias for `sme`.

## 5. Tests

* `cargo test -p rox-state`: the 13824-byte layout offsets (including `smcr_el1`/`smcr_el3`
  and the ID images), the SMCR LEN clamp table (128/256/256/512, LEN 4..15 -> 512), the
  SMCR_EL3 SVL bound and two-register FA64 gate, narrowing/widening Z/P storage, the legacy
  SME1 projection, the SME2 projection (including the `SMEver`/`LUTv2`/`I16I32`/`BI32I32`/
  `B16B16`/`F16F16`/`F8F16`/`F8F32` field positions, the `ID_AA64SMFR0_SME2_IMPLEMENTED`
  image and the `SMCR_RESET_SME2` EZT0 bits), SVCR transition side effects (including
  idempotent writes), the ZA row/mask helpers, ZT0's reset/transition behaviour and the
  streaming `vl_bits()`.
* `cargo test -p rox-a64`: `sme_smstart_and_smstop`, `sme_zero_masks`,
  `sme_mova_tile_and_vector_forms`, `sme_ld1_st1_za_forms`, `sme_addha_addva` (including
  the upper four `.D` tiles), `sme_integer_outer_products`,
  `sme_bf16_widening_outer_products`, `sme_floating_point_outer_products`,
  `sme_ldr_str_za_and_quadword_forms`, `sme2_zt0_table_and_lookup_forms`,
  `sme2_two_way_outer_products`, `sme2_remainder_stays_unallocated`,
  `sme2p1_multi_vector_mova_and_movaz`, `sme2p1_strided_luti_and_lutv2`,
  `sme2p3_luti6_table_and_mop4`, `sme2_strided_memory_and_optional_fp_groups`,
  `sme2_multi_vector_arithmetic_decode`, `sme2_multi_vector_minmax_and_clamp_decode`,
  `sme2_multi_vector_conversion_decode`, `sme2_za_multiply_accumulate_decode`,
  `sme2_indexed_za_multiply_accumulate_decode`, `sme2_f8f16_fp8_multiply_accumulate_decode`,
  `sme2_dot_product_decode`, `sme2_indexed_dot_product_decode`,
  `sme2_indexed_fp_dot_product_decode`, `sme2_base_instruction_families_all_decode`
  (one assembled word per FEAT_SME2 base family, asserted to stay allocated) and
  `sme_decode_does_not_change_sve`, plus the
  disassembly
  spellings in `renders_sme_foundation`, `renders_sme2_multi_vector_arithmetic`,
  `renders_sme2_multi_vector_minmax_and_clamp`, `renders_sme2_multi_vector_conversion`,
  `renders_sme2_za_multiply_accumulate`, `renders_sme2_indexed_za_multiply_accumulate`,
  `renders_sme2_f8f16_multiply_accumulate`, `renders_sme2_dot_products` and
  `renders_sme2_indexed_dot_products`.
* `cargo test -p rox-interp sme_tests`: SVCR transitions and UNDEFINED cases, `ZERO` masks,
  horizontal and vertical `MOVA` merges at every element size, selection-register/offset
  addressing, `LD1` zeroing (including the trailing inactive elements of a vertical slice),
  `LD1`/`ST1` scaled addressing, fault staging, `ST1` probe-before-write, and SVE
  predicate width while streaming. The outer-product tests cover the architectural 32-bit tile
  layout (`T + 4N`), per-source-element predicate gating, signed versus unsigned products, the
  four mixed-signedness combinations at both widths, wrapping subtraction, the 64-bit
  FEAT_SME_I16I64 form, all eight `.D` ADDHA/ADDVA tiles, the bf16 widening dot product
  (including its per-16-bit-element predicates, the "no active pair" merge rule and the
  round-to-odd accumulation) and the SM/ZA UNDEFINED cases. `sme2_multi_vector_add_z_registers`
  and `sme2_multi_vector_za_add_sub` cover the arithmetic groups at SVL 512, 256 and 128
  bits: the Z-register destructive group with its staged aliasing rule, the three ZA-array
  source shapes and their `(Wv + offs) MOD SVL/8/nreg` row walk, wrapping integer
  subtraction and the FP16/bf16/double-precision results. The min/max/shift/clamp test covers
  the signed/unsigned and NaN-aware floating-point comparisons, `SQDMULH` saturation, the
  rounding right shift of `SRSHL`/`URSHL`, and the signed, unsigned, floating-point and
  BF16 clamps. `sme2_multi_vector_conversions` covers the narrowing conversion packing
  (consecutive and interleaved, including the four-register byte narrows and the
  doubleword-source halfword narrows), the saturating signed/unsigned/signed-to-unsigned
  results, the same-size `SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU`/`FRINT` groups and the widening
  `FCVT` split, all at SVL 512, 256 and 128 bits. `sme2_za_multiply_accumulate` covers the
  FMLA/FMLS and BFMLA/BFMLS destination-vector walk in both the single-Zm and Zm-group
  shapes, the fused and BFloat16 rounded multiply-adds, the four-register VGx4 group and
  the SM/ZA UNDEFINED cases at the same three vector lengths.
  `sme2_indexed_za_multiply_accumulate` covers the by-element forms at those lengths: the
  .S, .H and .D classes plus BFMLA, the per-128-bit-segment `Zm` element selection (with
  deliberately garbage neighbouring elements and a segment-varying value), the
  vector-select-register plus offset row walk, the VGx2 and VGx4 groups and the SM/ZA
  UNDEFINED cases. `sme2_f8f16_multiply_accumulate` covers the FP8-to-FP16 FMLAL forms at
  the same three vector lengths: the E4M3 one-vector shape (both rows of the double-vector
  group and a non-zero selection offset), the by-element segment-local index, the VGx2 and
  VGx4 single-Zm and Zm-group shapes, the `FPMR.LSCALE` product scaling and the SM/ZA
  UNDEFINED cases. `sme2_multi_vector_dot_products`
  covers the integer 4-way .B-to-.S, 2-way .H-to-.S and 4-way .H-to-.D forms (single and
  multiple vectors, VGx2 and VGx4, signed/unsigned/mixed and wrapping), the
  vector-select-register plus offset destination walk, and the FP16 `FDOT`, `BFDOT`, FP8
  2-way .B-to-.H and 4-way .B-to-.S results (including `FPMR.F8S1`/`F8S2` E4M3 selection)
  at SVL 512, 256 and 128 bits. `sme2_indexed_dot_products` covers the by-element forms
  at the same three vector lengths: the horizontal 4-way .B, 2-way .H and 4-way .H-to-.D
  classes with VGx2 and VGx4, the vertical `SVDOT`/`UVDOT`/`SUVDOT`/`USVDOT` families,
  the 0..3 (0..1 for .H-to-.D) index group selection inside every 128-bit segment, the
  deliberate garbage in the unindexed groups, the vector-select-register plus offset
  destination walk, signed/unsigned/mixed wrap and the SM/ZA UNDEFINED cases.
  `sme2_indexed_fp_dot_products` covers the by-element FP/BF16/FP8 dot products at the same
  three lengths: the 2-way FP16 `FDOT` and `BFDOT` (VGx2 and VGx4, every member row), the
  two-bit and three-bit segment-local index selection with garbage in the unindexed groups,
  the 2-way FP8-to-FP16 and 4-way FP8-to-FP32 `FDOT` forms with the FPMR E4M3 selection,
  the vector-select-register plus offset row walk and the SM/ZA UNDEFINED cases.
  `sme2_widening_multiply_accumulate_long` covers the SMLAL/SMLSL/UMLAL/UMLSL single-,
  "multiple and single vector" and "multiple vectors" shapes and the FP16/BFloat16
  FMLAL/FMLSL/BFMLAL/BFMLSL fused widening forms, their by-element single/VGx2/VGx4
  forms, the double-vector group row walk (including the vector-select register and offset
  alignment), the signed/unsigned and subtracting products, the 8-to-32 and 16-to-64
  long-long groups (including their by-element forms) and the SM/ZA UNDEFINED cases at
  SVL 512, 256 and 128 bits. The
  ZA-memory and quadword tests
  cover the `MUL VL` row/address arithmetic, non-streaming `LDR/STR ZA`, fault staging for
  both directions, both quadword slice orientations, predicate zeroing and merging, and the
  16-byte scaled address. The SMCR/SVCR sysreg tests pin MRS/MSR round trips, the EL3 SVL
  bound, the SVCR side effects and the ID-register reads, and
  `streaming_mode_traps_advsimd_without_fa64` pins the FA64 allow-list (scalar FP, SIMD&FP
  LDR, element-zero SMOV/UMOV and scalar estimates legal; vector AdvSIMD, structure loads and
  FJCVTZS UNDEFINED) and its removal when both SMCRs enable FA64. The SME2 tests cover ZT0
  load/store/zero including fault staging and the two-register EZT0 gate, the vector MOVT
  slot/zeroing behaviour at SVL 512 and 256, the debug-only scalar MOVT UNDEFINED contract,
  LUTI2 single/two-register and LUTI4 single/two/four-register semantics (including segment
  selection and packed 2-bit/4-bit indices), and the two-way integer outer product's
  per-source-element predicates, signed versus unsigned interpretation and subtract form.
  The SME2p1/SME2p3/MOP4 tests cover the multi-vector `MOVA`/`MOVAZ` array and tile groups
  (including the rounding of the slice group, the zeroing direction and the quadword
  `MOVAZ`), the strided LUTI2/LUTI4 destination strides, the FEAT_SME_LUTv2 two-source
  8-bit form, the LUTI6 table single/four-register index streams and the MOP4 integer 2-way
  and 4-way quarter-tile layouts (signed, unsigned, mixed and subtract). The newer entries
  cover the strided multi-vector loads/stores and the contiguous non-temporal forms, and the
  optional FP/BF/FP8 outer products and MOP4 classes at SVL 512, 256 and 128: F16F16/B16B16,
  the F16F32 and FP8 two-way/4-way dot products, the per-source-element predicate merge
  rules, the FPMR E4M3 selection, the F32/F64 non-widening and subtracting MOP4 forms, and
  the SM/ZA UNDEFINED cases.
* `cargo test -p rox-linux-user --lib`: the loader test projects AT_HWCAP2 and the ID
  registers from `sme_persona()`, walks the initial auxv, asserts that HWCAP2_SME2 and the
  whole SME2-only group are set (also for `Persona::MAX`) while HWCAP2_SME2P1 stays clear,
  that `SMEver` = 1 and `PFR1.SME` = 2, and that `SMCR_EL1`/`SMCR_EL3.EZT0` start set; the
  persona integration test checks the all-or-nothing split across every
  `PERSONA_NAMES` value, and the procfs test checks that `/proc/cpuinfo` names `sme2`
  and the other upper HWCAP2 bits; the signal tests deliver
  SIGUSR1 during streaming at SVL = 512 with a full ZA/ZT0 pattern, check the on-stack
  sve/za/zt records and their `SVE_SIG_FLAG_SM`/VL fields, then clobber SVCR, the SVL, Z/P/FFR,
  ZA and ZT0 and verify `rt_sigreturn` restores all of them (plus the header-only and
  malformed-record rejection cases).
* `cargo test -p rox-cli --test persona`: the getauxval/MRS/procfs probe runs under T0,
  T1 and T2 for every persona and prints HWCAP2_SME2 (bit 37), `PFR1.SME`, `SMFR0.SMEver`,
  `SMCR_EL1.EZT0` and whether `/proc/cpuinfo` Features contains the `sme2` token.  The
  `sme`, `sme2` and `max` expected lines are `sme2=1 pfr1sme=2 smfr0sme=1 ezt0=1 ci_sme2=1`;
  every non-SME line keeps them all zero, so auxv, MRS and procfs agree in all three
  dispatchers.
* `cargo test -p rox-difftest --test sme_linux_smoke`: the glibc/kernel-style freestanding
  guest described in section 4; it skips when the cross toolchain is missing.
* `cargo test -p rox-difftest --test sme_encoding_audit`: assembles 3780 forms with binutils
  2.42 (every SME1 `MOVA`/`LD1`/`ST1` tile/offset/selection-register combination, every `.D`
  tile, all eight integer signedness mixes at both widths, `BFMOPA/BFMOPS`, both
  `FMOPA/FMOPS` widths, `ADDHA/ADDVA`, `LDR/STR ZA`, `ZERO`, `SMSTART/SMSTOP`; plus
  `LDR/STR ZT0`, `ZERO {ZT0}`, all scalar MOVT offsets, every LUTI2/LUTI4 consecutive
  destination form, the two-way outer products, the non-indexed integer `SDOT/UDOT/SUDOT/USDOT`
  classes and the FP16/BFloat16 `FDOT`/`BFDOT` classes, every by-element integer
  `SDOT/UDOT/SUDOT/USDOT` and `SVDOT/UVDOT/SUVDOT/USVDOT` class at every index value,
  and the complete FEAT_SME2
  multi-vector memory matrix: contiguous and strided, `LD1`/`LDNT1`/`ST1`/`STNT1`, two/four
  registers, all four element sizes, scalar and `MUL VL` addressing, `PN8`-`PN15`),
  hand-encodes 12 vector MOVT words from the Arm ARM 2025-12 bit diagram and pins the further
  SME2p1/SME2p3/MOP4/FP/dot rows (multi-vector MOVA/MOVAZ, strided LUTI2/LUTI4, the LUTv2
  two-source 8-bit form, LUTI6 table single/four, the integer MOP4 classes, the
  F16F16/B16B16/F16F32/F8F16/F8F32 outer products, the FP/BF/FP8 MOP4 classes, the FP8
  `FDOT` forms that binutils 2.42 cannot assemble, the by-element integer dot-product rows,
  the by-element FP16/BFloat16 and FP8 `FDOT`/`BFDOT` rows (the FP8 words hand-encoded, the
  FDOT/BFDOT words also assembled by binutils), the by-element FMLA/FMLS rows and the
  FEAT_SME_F8F16 `FMLAL` rows) from clang 18.1.3, llvm-mc 19 and the 2025-12 tables. Each
  word must decode to the exact expected `Op`. It also asserts the documented remainder words
  (including the reserved indexed FP dot selectors) stay `Op::Unallocated`. It skips with a
  note when the cross assembler is missing.
* `cargo test -p rox-difftest --test sme_differential`: one freestanding guest dumped from
  qemu at `-cpu max,sme=on,sme-default-vector-length=64` and from rox; stdout and exit status
  must match byte for byte (33152 bytes). The guest covers SMSTART clearing Z, `ZERO {ZA}`,
  H and V `MOVA`, `LD1B` and `ST1B` out of ZA, repeated `SMSTART ZA`,
  `ZERO {ZA1.H}`, the 64-bit integer outer products (FEAT_SME_I16I64), the four
  `SUMOPA/USMOPA/SUMOPS/USMOPS .D` mixes with a partial predicate, `BFMOPA/BFMOPS` with
  partial predicates and a round-to-odd accumulation, `FMOPA/FMOPS` at both widths,
  `ADDHA/ADDVA` at both widths including the `.D` tiles 5 and 7, `LDR/STR ZA`, and
  `MOVA .Q`/`LD1Q`/`ST1Q` including a ZA-to-Z-to-ZA round trip. qemu 8.2.2 has no SME2
  translation, so the guest contains no SME2 instruction; the SME2 subset is pinned only by
  the unit tests and the encoding audit.

### qemu 8.2.2 discrepancies

qemu's vertical ZA tile-slice load helper only clears the elements before and between active
predicate elements; it leaves the elements *after* the last active element unchanged. Arm's
`LD1B` pseudocode writes `Zeros(esize)` for every inactive element, so rox zeros the whole
slice. `sme_ld1_vertical_zeroes_trailing_inactive_elements` pins the architectural behaviour,
and the differential guest only uses vertical `MOVA` and an all-active horizontal `LD1B`, so
it is unaffected. Do not copy qemu's trailing-element behaviour.

qemu 8.2.2's `do_imopa` drives every 8-bit-source 32-bit-ZA outer product through a
`uint64_t *` view of the destination tile. Because `tile_vslice_index` strides by
`sizeof(ARMVectorReg)` *elements*, that makes a 32-bit tile row land every eight ZA rows
instead of every four (and the column arithmetic is wrong the same way), so qemu writes only
half the tile at the wrong offsets; its `SMOPA/UMOPA/SMOPS/UMOPS/SUMOPA/USMOPA/SUMOPS/USMOPS
... .S` results do not match the architecture. qemu 9.0 split the helper into `do_imopa_s`
(a `uint32_t *` view, correct) and `do_imopa_d`, so this is a fixed qemu bug. rox
implements the architectural `T + 4N` layout and pins it with unit tests; the 8-bit-source
forms are deliberately absent from the differential guest. The 16-bit-source 64-bit-ZA forms
(`... .D`) use the natural eight-row stride and are correct in qemu 8.2.2, so
`SUMOPA/USMOPA` and the plain `SMOPA/UMOPA .D` forms are compared byte for byte.
`BFMOPA/BFMOPS` and `FMOPA/FMOPS` also match.

## 6. Known gaps

* The implemented SME2 multi-vector permute/select groups are `SEL` (two and four
  registers) and `ZIP`/`UZP` (two and four registers, 8-bit to 64-bit and 128-bit elements),
  including the SVL-dependent UNDEFINED rule of the 128-bit forms, and the
  `SUNPK`/`UUNPK` two- and four-register unpack classes, the six
  `SQRSHR`/`SQRSHRN`/`SQRSHRU`/`SQRSHRUN`/`UQRSHR`/`UQRSHRN` saturating rounding
  shift-right-narrow families (two-register, four-register and interleaved), and the mixed-sign
  `SUMLALL`/`USMLALL` long-long forms (multiple-and-single, one-ZA-vector and multiple-vectors
  for USMLALL, plus the indexed shapes), the `FVDOT`/`BFVDOT` vertical dot products and the
  32-bit `BMOPA`/`BMOPS` XNOR-population-count outer products. The implemented
  SME2 multi-vector arithmetic groups are the Z-register `ADD`, min/max,
  `SQDMULH`, `SRSHL`/`URSHL` and clamp families, the ZA-array
  `ADD`/`SUB`/`FADD`/`FSUB`/`BFADD`/`BFSUB` forms, the Z-register conversion
  groups (`FCVT`/`FCVTN`, `BFCVT`/`BFCVTN`, `SQCVT`/`UQCVT`/`SQCVTU` with the
  interleaved variants, `SCVTF`/`UCVTF`, `FCVTZS`/`FCVTZU` and `FRINT{A,N,P,M}`) and the
  FMLA/FMLS/BFMLA/BFMLS "multiple and single vector" and "multiple vectors" forms, plus
  the non-indexed multi-vector dot products (the 2-way and 4-way integer
  `SDOT/UDOT/SUDOT/USDOT` classes, the FP16 and FP8 `FDOT` classes and `BFDOT`) in the
  single-vector-group and multiple-vectors shapes, plus the by-element (indexed) integer
  dot products: the horizontal `SDOT/UDOT/SUDOT/USDOT` classes and the vertical
  `SVDOT/UVDOT/SUVDOT/USVDOT` families in every VGx2/VGx4 class, plus the non-indexed
  widening long classes (`SMLAL`/`SMLSL`/`UMLAL`/`UMLSL` and
  `FMLAL`/`FMLSL`/`BFMLAL`/`BFMLSL`) in the single-, multiple-and-single- and
  multiple-vectors shapes, their by-element forms in the single-, VGx2 and VGx4 shapes,
  and the long-long `SMLALL`/`SMLSLL`/`UMLALL`/`UMLSLL` 8-to-32 and 16-to-64 classes in
  the same three shapes, including their by-element forms, plus the by-element non-widening
  `FMLA`/`FMLS` (FEAT_SME2 .S, FEAT_SME_F16F16 .H and FEAT_SME_F64F64 .D) and
  `BFMLA`/`BFMLS` .H forms in the VGx2 and VGx4 shapes, and the FEAT_SME_F8F16
  FP8-to-FP16 `FMLAL` forms in the one-, two-, four- and multiple-vector shapes and their
  by-element shapes (the only FP8 class the 2025-12 tables define; there is no FP8
  `FMLSL`), plus the by-element FP16/BFloat16/FP8 `FDOT`/`BFDOT` classes (2-way FP16 and
  bf16, 2-way FP8-to-FP16 and 4-way FP8-to-FP32, VGx2 and VGx4). With those, every allocated
  FEAT_SME2 by-element dot-product class in the 2025-12 tables is implemented; only the
  reserved selector combinations (the `opc2` 101 FMLA slot, a VGx4 half/bf16 or FP8-to-FP32
  group with bit 6 set and an FP8-to-FP16 VGx2 word with bit 4 set) still decode as
  `Op::Unallocated` (pinned by `sme2_remainder_stays_unallocated` and the audit). qemu
  8.2.2 contains no SME2
  translation at all, so none of the implemented SME2 subset can be differentially verified;
  binutils 2.42 can assemble the FEAT_SME2 multi-vector memory groups but not the optional
  FP/BF/FP8 outer products, MOP4 or SME2p1/SME2p3 forms, which are pinned by clang 18.1.3
  words and the 2025-12 tables. The quadword forms are FEAT_SME, not SME2, and are
  implemented and verified.
* ZT0 is now observable from guest code (`LDR/STR ZT0`, `ZERO {ZT0}`, vector `MOVT`, and as
  the `LUTI2`/`LUTI4` table). The two scalar `MOVT` encodings are decoded but execute as
  UNDEFINED because the Arm ARM 2025-12 defines them only for Debug state, which rox does not
  model. `ResetSMEState()` still pins the ZA transition lifecycle (`sme_reset_state` and
  `za_transition_resets_zt0_and_sm_does_not`), and the Linux zt_context still carries the
  64 bytes. Differential verification is impossible because qemu 8.2.2 has no SME2.
* `HWCAP2_SME2P1` (38) stays clear. The instruction side of the SME2.1 audit is not
  complete: rox implements the strided `LUTI2`/`LUTI4` groups, the multi-vector
  `MOVA`/`MOVAZ` forms and several other spec-pinned SME2.1 words, but not the complete
  FEAT_SME2p1 surface, so advertising the bit would over-promise.  `HWCAP2_SME2` and the
  complete base SME2 group are advertised (section 4).
* T1/T2 have helper paths for the SME1 Ops and for every SME system register, but not for the
  SME2 Ops; those blocks report unsupported and fall back to T0 (their wildcard diagnostic
  arms already cover appended Op variants). T0 is the full-memory reference implementation and
  the fallback the CLI already uses for unsupported blocks, so the advertised HWCAP does not
  depend on JIT coverage.  Both dispatchers project the same HWCAP pair into their process
  context so `/proc/cpuinfo` agrees with the auxv.
* The CLI selects the persona with `--persona=<baseline|sve|sve2|sme|sme2|max>` (or
  `ROX_PERSONA`) and defaults to `baseline`; `sme_persona()` / `RunOptions::with_persona()` is
  the library API.  `sme2` is an explicit alias for `sme`; both project the same FEAT_SME2
  persona.

* `CpuState` keeps the V and Z register files separate (a pre-existing SVE/AdvSIMD design
  choice), so FA64 AdvSIMD executed in streaming mode reads/writes V, not the low 128 bits of
  Z. SME's own `MOVA/LD1/ST1` and the streaming SVE paths use Z. A future wave should alias
  V to `Z[0..15]`; the streaming trap rules themselves are complete.
* `write_svcr` models `ResetSVEState()` for Z/P/FFR (on an SM transition) and
  `ResetSMEState()` for ZA/ZT0 (on a ZA transition), but does not reset FPSR to
  `0x0800_009f` or clear FPMR; FPMR is not modelled. qemu 8.2.2 has its own divergence here
  (it writes the value into FPCR), so this is pinned architecturally rather than
  differentially.
* `SMCR_EL1.EZT0`/`SMCR_EL3.EZT0` gate every SME2 ZT0/table instruction through
  `ezt0_enabled()`.  The generic `SMCR_RESET` keeps them clear and the loader's SME2
  projection sets them through `SMCR_RESET_SME2` (section 4).
* The ZA array stays inline in `CpuState` (the full 4 KiB 64 x 64 allocation regardless of the
  effective SVL) plus the 64-byte ZT0 table. A many-thread design may want an allocation, as
  `docs/design/06` suggests; the accessors isolate that change.
* `SMCR_EL2` is named but not exposed (rox has no EL2 model), and `SMCR_EL1`/`SMCR_EL3` are
  reachable from EL0 because linux-user has no privilege check for system registers.

### The FEAT_SME2 advertisement audit

`HWCAP2_SME2` promises the FEAT_SME2 base instruction set, so the boundary is "every 2025-12
A64 SME instruction gated on FEAT_SME2 alone". The audit compared that index and its decode
tables against rox's decoder: the waves above cover the rest of the base set (the multi-vector
memory, `MOVA`/`MOVAZ`, `LUTI2`/`LUTI4`, ZT0, 2-way outer products, optional FP/BF/FP8
outer products and MOP4, multi-vector arithmetic/conversion/widening/min-max/clamp, and the
integer/FP/BF16/FP8 dot products and their by-element forms, `SEL`, `ZIP`/`UZP`,
`SUNPK`/`UUNPK`, the `*RSHR*` narrowing classes, `SUMLALL`/`USMLALL`, the
`FVDOT`/`BFVDOT` vertical dot products and `BMOPA`/`BMOPS`): **no base FEAT_SME2 class
decodes as `Op::Unallocated` any more.** The 17 families the audit originally listed are all
allocated, and `sme2_base_instruction_families_all_decode` in `rox-a64` pins one assembled
word per family so a regression is caught before the advertisement moves.

The advertisement is now on: `HWCAP2_SME2`, the matching SME2-only HWCAP2 feature bits,
`ID_AA64PFR1_EL1.SME` = 2, `ID_AA64SMFR0_EL1.SMEver` = 1, the optional ID fields and the
EZT0-enabled `SMCR_RESET_SME2` all land for the `sme`/`sme2`/`max` personas
(section 4).  `HWCAP2_SME2P1` stays clear because only a subset of FEAT_SME2p1 is
implemented.

The optional FP8 vertical dot products were the last FEAT_SME2 optional gap and are now
implemented too: `FVDOT ZA.H` (FEAT_SME_F8F16, the two-group FP8-to-FP16 form with the
three-bit `i3h:i3l` index) and `FVDOTB`/`FVDOTT ZA.S` (FEAT_SME_F8F32, the four-group
FP8-to-FP32 forms with bit 4 selecting bottom/top and the `i2h:i2l` index).  Both use
`FP8DotAddFP` with `FPMR.LSCALE`, are pinned by llvm-mc 19 words and multi-SVL execution
tests, and the 0xD-group split on bit 12 keeps the existing FP8 `FDOT` classes intact.  With
them, every allocated FEAT_SME2 optional class rox claims has an `Op` and executes.

The two scalar `MOVT` encodings are decoded but execute as UNDEFINED because the Arm ARM
2025-12 defines them only in Debug state, which rox does not model; that is an intentional
contract, not a missing class.

What the audit means for the loader: no `SMCR_EL1` field is missing (LEN, EZT0 and FA64 are
the complete 2025-12 field set and all three are modelled); `rox-state` names the
`ID_AA64SMFR0_EL1` `SMEver`/`LUTv2`/`I16I32`/`BI32I32`/`B16B16`/`F16F16`/`F8F16`/
`F8F32` fields and `ID_AA64SMFR0_SME2_IMPLEMENTED` is the image the loader now projects.
`ID_AA64PFR1_EL1.SME` = 2, `SMEver` = 1, the reset SMCRs set EZT0 and `HWCAP2_SME2` is
now set; all of them are one projection (`set_sme2_persona`) so they cannot diverge.

## 7. References

* `docs/SVE.md` for the SVE register file, predicates, ZCR and the non-streaming contract.
* Arm Learn, "ZA storage": ZA is a square whose sides are SVL in bytes.
* Arm Architecture Reference Manual for A-profile, FEAT_SME: `SMSTART/SMSTOP`, `ZERO`,
  `MOVA`, `LD1/ST1` (ZA), `SMOPA/UMOPA/SMOPS/UMOPS`,
  `SUMOPA/USMOPA/SUMOPS/USMOPS`, `FMOPA/FMOPS`, `BFMOPA/BFMOPS`, `ADDHA/ADDVA`,
  `LDR/STR` (ZA), `SVCR_EL1`, `SMCR_EL1/SMCR_EL3`, `IsFullA64Enabled()`,
  `CheckFPAdvSIMDEnabled()`, `ImplementedSMEVectorLength()`, and the
  `ResetSMEState()`/`BFDotAdd()` helpers.  The local pseudocode dump used for the streaming
  allow-list and the SVL clamp is `target/arm/isa.txt` / `target/arm/sp_*.html`.
* Linux UAPI `arch/arm64/include/uapi/asm/sigcontext.h` and
  `arch/arm64/kernel/signal.c` `setup_sigframe_layout()`/`preserve_za_context()`/
  `restore_za_context()` for the fpsimd/sve/za/zt record layout and `extra_context`; Linux
  `arch/arm64/tools/sysreg` for the `SMCR_ELx`, `SVCR` and `ID_AA64SMFR0_EL1` field
  positions; `arch/arm64/include/uapi/asm/hwcap.h` for the HWCAP2_SME_* bits.
* Arm Architecture Reference Manual for A-profile, DDI0602 2025-12, SME instructions
  `LDR (table)`, `STR (table)`, `ZERO (table)`, `MOVT (scalar to table)`,
  `MOVT (table to scalar)`, `MOVT (vector to table)`, `LUTI2 (single/two registers/four
  registers, consecutive and strided)`, `LUTI4 (single/two registers/four registers,
  16-bit and 32-bit, consecutive and strided), `SEL (multi-vector conditional select)`,
  `ZIP (two/four registers)`, `UZP (two/four registers)`, `SUNPK`, `UUNPK`,
  `SQRSHR`/`SQRSHRN`/`SQRSHRU`/`SQRSHRUN`/`UQRSHR`/`UQRSHRN`, `SUMLALL`, `USMLALL`,`, `LUTI4 (four registers, 8-bit)`,
  `LUTI6 (table, single/four registers)`, `MOVA/MOVAZ (array/tile, two and four
  registers)`, `SMOPA/UMOPA/SMOPS/UMOPS (2-way)`, `SMOP4A/S`/`UMOP4A/S`/
  `SUMOP4A/S`/`USMOP4A/S`, the consecutive and strided `LD1B/H/W/D`/`ST1B/H/W/D`
  register groups, `LDNT1`/`STNT1`, `FMOPA/FMOPS` (non-widening .H, F16F32 and FP8
  widening), `BFMOPA/BFMOPS` (non-widening .H) and `FMOP4A/S`/`BFMOP4A/S` (all
  FP/BF/FP8 classes), `SDOT/UDOT/SUDOT/USDOT` (2-way and 4-way, multiple and single
  vector / multiple vectors, and by indexed element), `FDOT` (2-way FP16 to FP32, 2-way
  FP8 to FP16 and 4-way FP8 to FP32), `BFDOT` (multiple and single vector / multiple
  vectors, and by indexed element), the vertical `FVDOT`/`BFVDOT` forms and the
  `BMOPA`/`BMOPS` XNOR-population-count outer products; the shared
  `CheckSMEZT0Enabled()`, `CheckFPMREnabled()`, `FPMulAdd_ZA()`, `BFMulAdd_ZA()`,
  `FPDotAdd_ZA()`, `BFDotAdd()` and `FP8DotAddFP()` helpers, `FPMR` (F8S1/F8S2, LSCALE,
  OSM), the by-element `SDOT`/`UDOT`/`SUDOT`/`USDOT` pages, the vertical
  `SVDOT`/`UVDOT`/`SUVDOT`/`USVDOT` pages, the by-element (multiple and indexed
  vector) `FMLA`/`FMLS`/`BFMLA`/`BFMLS` pages and the FEAT_SME_F8F16
  `FMLAL` (multiple and single vector, multiple vectors and multiple and indexed vector,
  FP8 to FP16) pages. rox's decode/exec comments cite the same pages.
* qemu 8.2.2 `target/arm/tcg/sme-fa64.decode` for the streaming-mode allow-list,
  `target/arm/tcg/translate-sme.c`, `sme_helper.c` and `vec_helper.c` (`bfdotadd`),
  used to cross-check the tile-slice address arithmetic, the SVCR side effects, the FA64
  traps and the BFloat16 numerical behaviour.

