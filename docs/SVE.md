# SVE foundation (VL = 128..2048)

Status: **T0 subset at every architectural vector length, with two integer extension waves, a
multi-VL wave, an SVE2 permute/memory wave, an SVE2 integer/predicate wave, an SVE
floating-point wave and a final SVE2 surface wave.** The register
file is allocated for the maximum 2048 bits; `ZCR_EL1.LEN` selects the length in effect and
defaults to 256 bits. This document is the reference for the SVE state, decode and execution
contract landed by the SVE foundation work, the SVE2 integer waves, the multi-VL wave, the SVE2
permute/memory wave, the final integer/predicate wave and the final SVE2 surface wave. It also
lists exactly what is *not* implemented so a later wave can extend the subset without
re-litigating the existing choices.

The permute/memory wave adds the vector ZIP/UZP/TRN permutes and the predicate-register
ZIP/UZP/TRN forms, BSL/EOR3/BCAX, REV/REVB/REVH/REVW, the sign-extending `LD1SB/SH/SW`
contiguous loads, `LD1RB/RH/RW/RD` and `LD1RQ*` broadcasts, `LD2/LD3/LD4` and
`ST2/ST3/ST4` structure accesses, vector-index gather/scatter, and `LDFF1*`/`LDNF1*`
first-fault/non-fault loads. TBL was already single/two-register; SVE2 has no larger table or
TBX form.

The integer/predicate wave adds the dot products (`SDOT/UDOT` vectors and indexed, the
`FEAT_I8MM` `SUDOT/USDOT` indexed forms), `MATCH/NMATCH` (`.B`/`.H`), `HISTCNT`
(`.S`/`.D`), `HISTSEG` (`.B`), `COMPACT` (`.S`/`.D`), and the SVE1 predicate surface:
`CNTP`, `INCP`, `PFIRST`, `PNEXT`, `BRKA/BRKB` and the predicate logical group
`AND/ORR/EOR/BIC/ORN` plus its `SEL` form (with `NOT` and `MOV` as decode-time aliases).

The floating-point wave adds the whole predicated and unpredicated SVE FP arithmetic surface
(`FADD/FSUB/FMUL/FDIV`, `FABS/FNEG`, `FMIN/FMAX/FMINNM/FMAXNM`, `FABD/FMULX`, the eight
fused multiply-add forms, `FSQRT`, the eight `FRINT*` variants, `FCVT` between the two
implemented formats, both directions of `FCVTZS/FCVTZU/SCVTF/UCVTF`), the predicate-writing
compares (`FCMEQ/NE/GT/GE/LT/LE`, `FACGE/FACGT`, `FCMUO` and every `#0.0` form), the
complex `FCADD/FCMLA` rotations, the reciprocal estimates and steps
(`FRECPE/FRSQRTE/FRECPS/FRSQRTS`), `FDUP/FCPY` and full FPSR/FPCR participation.

The FP16 wave adds IEEE binary16 to `rox-softfloat` and the whole 16-bit half of the SVE FP
surface: `H`-sized predicated and unpredicated arithmetic, `FABS/FNEG/FSQRT/FRINT*`,
compares, the fused multiply-add family, `FCADD/FCMLA` vectors, `FDUP/FCPY`, the integer
conversions, and every precision conversion (`FCVT` between H and S, H and D, S and D,
`BFCVT/BFCVTNT`, `FCVTNT/FCVTLT` for H<->S and S<->D, and `FCVTX`). It also adds the
remaining floating-point group: `FADDA`, `FTMAD`, `FEXPA`, `FTSSEL`, `FTSMUL`,
`FLOGB`, `FCMLA` by element, `ADCLB/ADCLT` and `SQRDMLAH/SQRDMLSH`.

The final SVE2 surface wave adds the widening half-precision multiply-add long forms
(`FMLALB/FMLALT/FMLSLB/FMLSLT`, vector and indexed), the floating-point dot and matrix family
(`FDOT` 2-way FP16, `BFDOT`, `BFMMLA`, and the non-widening `FMMLA .S/.D` plus the
widening H-to-S `FMMLA`), the SVE1 predicate-break forms
(`BRKPA/BRKPB/BRKN/BRKNS`), the integer and floating-point reductions to scalar
(`SADDV/UADDV`, `ANDV/ORV/EORV`, `SMAXV/SMINV/UMAXV/UMINV`,
`FMAXV/FMINV/FMAXNMV/FMINNMV`), the SVE2 pairwise add-and-accumulate long forms
(`SADALP/UADALP`), the non-temporal contiguous family (`LDNT1/STNT1` B/H/W/D) and the
`PRFB/PRFH/PRFW/PRFD` prefetch hints.

The FEAT_SVE2 rounding wave adds the predicated `SRSHR` and unpredicated `SRSRA` rounding
shifts and the mixed bottom-plus-top widening `SADDLBT/SSUBLBT`; the HWCAP-final wave adds
the remaining `SSUBLTB` twin. The 2026-11 HWCAP-final wave closes the last 11 forms: indexed
`MUL`, indexed `MLA/MLS`, indexed `SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH`, `SQRDCMLAH`
(vector and indexed) and the FEAT_I8MM `SMMLA/UMMLA/USMMLA` matrix family. A fresh audit of
the same 277 representative forms now decodes all of them with the expected mnemonic, so
HWCAP2_SVE2 is advertised for the SVE persona (section 6).

The FAMINMAX + SVE2p1 quadword wave adds `FAMAX/FAMIN .H/.S/.D` (operation codes
14/15 of the predicated floating-point group) and the first `FEAT_SVE2p1` forms that a
local assembler can produce: `DUPQ .B/.H/.S/.D` (indexed), `EXTQ .B` and
`ZIPQ1/ZIPQ2/UZPQ1/UZPQ2 .B/.H/.S/.D`, plus the quadword reductions
`ADDQV/ANDQV/EORQV/ORQV`, `SMAXQV/SMINQV/UMAXQV/UMINQV` and
`FADDQV/FMAXQV/FMINQV/FMAXNMQV/FMINNMQV`. binutils 2.42 has no `FEAT_SVE2p1` or
`FEAT_FAMINMAX` extension at all (its `-march` parser only knows `sve2`/`sme2` and
gates the `DUPQ`/`EXTQ` table entries on a feature bit it never enables), so these
encodings are pinned with LLVM 18.1.3 (`-march=armv9.4-a+sve2p1` and
`-march=armv9.4-a+sve2p1+faminmax`) and the Arm ARM 2025-12 encoding diagrams. qemu 8.2.2
raises SIGILL for all fifteen forms, so the execution semantics are pinned from the Arm
pseudocode (`FPAbsMax/FPAbsMin`, the `DUPQ`/`EXTQ`/`ZIPQ*/`UZPQ*` operations) and the
multi-VL unit tests rather than a differential guest; qemu master does implement both
families, so a later qemu can add the differential coverage.

Still out of scope: SME (section 6 and [`SME.md`](SME.md)) and any T1/T2
translation of the SVE Ops. The FEAT_FP8 groups (`FDOT` 2-way and 4-way, the
`FMLALB`/`FMLALT`/`FMLALL*` multiply-add classes and the conversions) execute with a
writable FPMR, so E5M2 and E4M3, LSCALE/LSCALE2/NSCALE and OSC/OSM are live. The indexed
`FMLALB`/`FMLALT`/`FMLALL*` forms read the first source byte from the container byte
selected by the encoding and the second source byte from the indexed element of the
corresponding 128-bit segment; the two bytes are independent (section 4). The complete
`FEAT_SVE2p1` surface and the complete `FEAT_SVE2p2` surface (`FRINT32X/Z`,
`FRINT64X/Z`, `COMPACT .B/.H`, `FIRSTP/LASTP`, `EXPAND`, `REVD /Z`, every unary /Z
class, the /Z sign/zero extensions, `FSQRT`/`BFCVT`/`FCVTZS`/`FCVTZU` and the top
conversions `FCVTNT`/`FCVTLT`/`BFCVTNT`), `FSCALE`, SVE `FRECPX` merging and /Z,
`FCVTX`/`FCVTXNT`/`FLOGB` /Z, `FCVTNB` and the complete FEAT_SVE_B16B16 non-widening
BFloat16 arithmetic group are in.
The SVE2.3 `LUTI6` 8- and 16-bit forms are implemented from the Arm ARM 2025-12 diagrams
(LLVM 18/19 cannot assemble them), with their architectural minimum vector lengths
enforced at execution. `FCVTXN` does not exist in SVE, so it is rejected rather than
implemented. The predicated `FCMP/FCMPE` forms named by earlier plans do **not exist** as
SVE encodings: the SVE predicate-writing comparisons are `FCM<cc>` (including `FCMUO` and
the `#0.0` forms), which are implemented; `FCMP/FCMPE` remain the scalar compare
instructions. HWCAP2_SVE2, HWCAP2_SVE2P1, **HWCAP_SVE2P2** (AT_HWCAP bit 41; HWCAP2 bit 41 is
HWCAP2_SME_B16B16), **HWCAP2_SVE_B16B16** (bit 45) and the complete FEAT_FP8/FPMR group
(HWCAP2_FPMR and HWCAP2_F8CVT/F8FMA/F8DP4/F8DP2/F8E4M3/F8E5M2) are advertised for the SVE2
personas (`sve2`, `sme`/`sme2` and `max`); the SVE crypto personas also advertise
HWCAP2_SVEAES, HWCAP2_SVEPMULL and the upper-half HWCAP_SVE_AES2 bit, and `Persona::MAX`
advertises HWCAP2_BF16/HWCAP2_SVEBF16.  The baseline and `sve` keep every SVE2-only bit
clear. See section 6 for the audit and the gate evidence.

## 1. State

`rox-state::CpuState` stores the SVE register file at the architectural maximum; every
consumer addresses fields with `offset_of!`:

| offset | field | bytes | meaning |
|--------|-------|-------|---------|
| 832  | `z[32]` | 8192 | Z0-Z31, 2048 bits each, 32 little-endian `u64` words |
| 9024 | `p[16]` | 512 | P0-P15, 256 bits each, one bit per byte lane |
| 9536 | `ffr` | 32 | first-fault register, up to 256 bits |
| 9568 | `zcr_el1` | 4 | `ZCR_EL1.LEN`; VL = (LEN + 1) * 128, reset LEN = 1 |
| 9572 | `svcr` | 4 | `SVCR_EL1`: PSTATE.SM bit 0, PSTATE.ZA bit 1 (SME) |
| 9576 | `svl_bits` | 4 | streaming vector length, fixed at 512 (SME) |
| 9600 | `za` | 4096 | ZA: 64 rows x 64 bytes at SVL = 512 (SME) |

The whole struct stays 64-byte aligned (13696 bytes) and `offsetof`/`sizeof` are asserted by
`rox_state::tests::layout_is_stable`. `ZReg` is 256 bytes and `PReg` (predicate and FFR
storage) is 32 bytes; both are 32-byte aligned. The SME fields are documented in
[`SME.md`](SME.md); they exist but HWCAP_SME is not advertised and SVE non-streaming
behaviour is unchanged. While PSTATE.SM is set, `CpuState::vl_bits()` reports the SVL so the
existing SVE execution paths run at streaming length.

Constants: `VL_MIN_BITS = 128`, `VL_MAX_BITS = 2048`, `VL_STEP_BITS = 128`,
`VL_BITS = 256` and `VL_BYTES = 32` (the default VL, kept as the linux-user compatibility
view), `ZREG_BYTES = 256`, `PREG_BYTES = 32`, `PREG_MAX_BITS = 256`,
`PREG_BITS = 32` (default-VL predicate width), `PREG_MASK = 0xffff_ffff` (low-word
compatibility mask), `ZREGS = 32` and `PREGS = 16`.

### Vector length

* `CpuState::vl_bits()` (alias `vl()`) returns `(ZCR_EL1.LEN + 1) * 128` and
  `vl_bytes()` returns that divided by 8. `pred_bits()` is `vl_bytes()`, and
  `sve_elements(size)` is `vl_bytes() / size.bytes()`.
* `CpuState::set_zcr_el1(value)` accepts every architectural LEN 0..15 (128..2048 bits) and
  stores LEN; upper bits are RES0.
* `CpuState::set_vl_bits(bits)` and `set_vl_bytes(bytes)` are the checked entry points for
  a loader `ROX_SVE_VL` setting or a `PR_SVE_SET_VL` implementation: they reject values
  outside `VL_MIN_BITS..=VL_MAX_BITS` or not a multiple of 128 with
  `VlError { requested_bits }` and leave the state unchanged. `clamp_zcr_el1` no longer
  rejects anything because every architectural length is implemented.
* Reset state: `ffr` is all ones in all 256 storage bits, `p[..] = 0`, `z[..] = 0`,
  `ZCR_EL1.LEN = 1` (256 bits).
* Predicate accessors are available in two views. `pr(r)`/`set_pr(r, u32)` read and write
  the low 32 predicate bits and are the compatibility view used by the pre-multi-VL tests;
  `pred(r)`/`set_pred(r, PReg)`, `pred_bit`/`set_pred_bit` and `ffr_pred`/`set_ffr_pred`
  expose all `VL / 8` visible bits. All writes and reads mask to the current VL.

The register is tracked for MRS/MSR visibility only; there is no EL1 sysreg write path yet
(section 6).

### FPMR

FEAT_FP8's `FPMR` (`3,3,4,4,2`) is writable through `MSR FPMR, Xt` / `MRS Xt, FPMR`;
`rox-interp::exec_system` implements both arms. `rox-state` has no FPMR field and is
outside this wave's edit scope, so the register occupies
the five existing `CpuState::_reserved` bytes (offset 307): the 13696-byte layout, the reset
image (all zero) and the `offsetof`/`sizeof` assertions are unchanged, and `rox-interp::fpmr`
is the only code that interprets the bytes. Bits 37:32 (LSCALE2), 31:24 (NSCALE), 22:16
(LSCALE), 15 (OSC), 14 (OSM) and 8:0 (F8D/F8S2/F8S1) are implemented; bits 23 and 13:9 are
RES0 and discarded on a write.

| field | bits | meaning |
|-------|------|---------|
| `F8S1` | 2:0 | first FP8 source format: 000 E5M2, 001 E4M3 |
| `F8S2` | 5:3 | second FP8 source format |
| `F8D` | 8:6 | FP8 destination format |
| `OSM` | 14 | saturating overflow for the FP8 dot/multiply-add forms |
| `OSC` | 15 | down-convert overflow selects the format maximum instead of infinity |
| `LSCALE` | 22:16 | `2^-LSCALE` applied to the first source of FP8 up-converts and to the product sum of FP8 dot/multiply-add |
| `NSCALE` | 31:24 | signed `2^NSCALE` applied by the FP8 down-convert |
| `LSCALE2` | 37:32 | like LSCALE, for the second source of `F2CVT`/`BF2CVT` |

Any F8S1/F8S2/F8D value other than 000/001 is `FP8Type_UNSUPPORTED`: an up-convert treats
it as a signalling NaN, a down-convert returns `0xff` with Invalid Operation. At H
destinations `LSCALE`/`LSCALE2` use bits 3:0 and `NSCALE` is the signed 5-bit field; at S
destinations they use the full 6/8 bits.

### Predicate bit model

A predicate register has one bit per **byte lane** of a Z register, so element `e` of element
size `T` is active iff bit `e * (T / 8)` is set. This is the Arm `PredicateElement()` rule
and it is why predicates must be built at the same element size they are consumed at. Bit
positions depend only on the element size; the current VL decides how many of them are visible:

| size | active bit positions at VL = 256 | at VL = 2048 |
|------|----------------------------------|--------------|
| B | 0, 1, 2, ... 31 | 0, 1, 2, ... 255 |
| H | 0, 2, 4, ... 30 | 0, 2, 4, ... 254 |
| S | 0, 4, 8, ... 28 | 0, 4, 8, ... 252 |
| D | 0, 8, 16, 24 | 0, 8, 16, ... 248 |

Consequences pinned by tests and by the qemu differential guests:

* `ptrue p0.s, vl4` sets bits 0, 4, 8 and 12; a following `st1b {z0.b}, p0` stores bytes
  0, 4, 8 and 12, not bytes 0-3.
* `whilelt p0.s, x0, x1` produces the same byte-lane layout.
* `ptest p0, p1.b` compares every visible byte-lane bit (32 at the default VL, 256 at VL =
  2048); the `.b` suffix is the only architectural form.
* `PTRUE ..., all`, `CNTB/CNTH/CNTW/CNTD`, `INCB/...`, `WHILE*` and all lane loops use
  `vl_bits()`/`vl_bytes()`, so the same instruction text produces 16, 32, 64, 128 or 256
  active byte lanes.

## 2. Op contract

Appended `rox-a64::Op` variants (existing variants unchanged):

| Op | architectural form |
|----|--------------------|
| `SvePredicate { zdn, pg, zm, size, op }` | `ADD/SUB/AND/ORR/EOR Zdn.T, Pg/M, Zdn.T, Zm.T` |
| `SveArith { zd, zn, zm, size, sub }` | `ADD/SUB Zdn.T, Zn.T, Zm.T` (unpredicated) |
| `SveSel { zdn, pg, zn, zm, size }` | `SEL Zdn.T, Pg, Zn.T, Zm.T` |
| `SveMovPred { zdn, pg, zm, size }` | `MOV Zdn.T, Pg/M, Zm.T` (SEL with Zm == Zdn) |
| `SveMovprfx { zdn, zm }` | `MOVPRFX Zdn, Zm` |
| `SveMovprfxPred { zdn, pg, zm, size }` | `MOVPRFX Zdn.T, Pg/Z, Zm.T` |
| `SveMovprfxMerge { zdn, pg, zm, size }` | `MOVPRFX Zdn.T, Pg/M, Zm.T` |
| `SveDupScalar { zdn, rn, size }` | `DUP Zdn.T, Rn` (`Wn` for B/H/S, `Xn` for D) |
| `SveCnt { zdn, pg, zm, size, merging }` | `CNT Zdn.T, Pg/M|Z, Zm.T` |
| `SveCountScalar { rd, size, pattern, mul }` | `CNTB/CNTH/CNTW/CNTD Xd, pattern{, MUL #n}` |
| `SveIncDecScalar { rd, size, dec, pattern, mul }` | `INCB/INCH/INCW/INCD`, `DEC*` scalar |
| `SveIncDecVector { zdn, size, dec, pattern, mul }` | `INCH/INCW/INCD`, `DECH/DECW/DECD` vector |
| `SveIndex { zd, size, first, second }` | `INDEX Zdn.T, <first>, <second>` |
| `SveAddSubImm { zdn, imm, shift8, size, sub }` | `ADD/SUB Zdn.T, Zdn.T, #imm{, LSL #8}` |
| `SveWhile { pd, rn, rm, size, unsigned, or_equal, is_64 }` | `WHILELT/WHILELE/WHILELO/WHILELS` |
| `SvePtest { pg, pn, size }` | `PTEST Pg, Pn.B` |
| `SveRdffr { pd }` / `SveRdffrPred { pd, pg }` | `RDFFR Pd.B` / `RDFFR Pd.B, Pg/Z` |
| `SveWrffr { pn }` / `SveSetffr` | `WRFFR Pn.B` / `SETFFR` |
| `SvePtrue { pd, size, pattern }` / `SvePfalse { pd }` | `PTRUE Pd.T, pattern` / `PFALSE Pd.B` |
| `SveLdSt { zt, pg, rn, msize, esize, addr, store }` | `LD1B/H/W/D` and `ST1B/H/W/D` |
| `Sve2PredBinary { zdn, pg, zm, size, op }` | `SMAX/SMIN/UMAX/UMIN/MUL/SABD/UABD/SRHADD/SHADD/UHADD Zdn.T, Pg/M, Zdn.T, Zm.T` |
| `Sve2PredSat { zdn, pg, zm, size, unsigned, sub }` | `SQADD/UQADD/SQSUB/UQSUB Zdn.T, Pg/M, Zdn.T, Zm.T` |
| `Sve2PredUnary { zdn, pg, zn, size, op, merging }` | `ABS/NEG/CLS/CLZ/CNOT/NOT/RBIT/SQABS/SQNEG/URECPE/URSQRTE Zd.T, Pg/M|Z, Zn.T` |
| `Sve2PredShift { zdn, pg, size, shift, kind }` | `LSL/LSR/ASR Zdn.T, Pg/M, Zdn.T, #shift` |
| `Sve2ShiftImm { zd, zn, size, shift, kind }` | `LSL/LSR/ASR Zd.T, Zn.T, #shift` |
| `Sve2ShiftInsert { zd, zn, size, shift, left }` | `SRI/SLI Zd.T, Zn.T, #shift` |
| `Sve2PredShiftRound { zdn, pg, size, shift }` | `SRSHR Zdn.T, Pg/M, Zdn.T, #shift` |
| `Sve2ShiftRoundAcc { zda, zn, size, shift }` | `SRSRA Zda.T, Zn.T, #shift` |
| `Sve2MulH { zd, zn, zm, size, rounding }` | `SQDMULH/SQRDMULH Zd.T, Zn.T, Zm.T` (unpredicated) |
| `Sve2PredShiftReg { zdn, pg, zm, size, kind }` | `ASR/LSR/LSL Zdn.T, Pg/M, Zdn.T, Zm.T` (vector shift) |
| `SveCmp { pd, pg, zn, zm, size, kind }` | `CMPEQ/CMPGT/CMPGE Pd.T, Pg/Z, Zn.T, Zm.T` |
| `SveTbl { zd, zn, zm, size, count }` | `TBL Zd.T, {Zn.T[, Zn+1.T]}, Zm.T` |
| `SveCmpImm { pd, pg, zn, imm, size, kind }` | `CMPEQ/CMPNE/CMPGT/CMPGE/CMPLT/CMPLE Pd.T, Pg/Z, Zn.T, #imm5` |
| `Sve2MinMaxImm { zdn, imm, size, op }` | `SMAX/SMIN/UMAX/UMIN Zdn.T, Zdn.T, #imm8` |
| `Sve2Mla { zdn, pg, zn, zm, size, sub }` | `MLA/MLS Zdn.T, Pg/M, Zn.T, Zm.T` |
| `Sve2Mad { zdn, pg, zm, za, size }` | `MAD Zdn.T, Pg/M, Zm.T, Za.T` |
| `Sve2Wide { zd, zn, zm, size, top, op }` | widening `SADDLB/T`, `SADDLBT`, `UADDLB/T`, `SSUBLB/T`, `SSUBLBT`, `SSUBLTB`, `USUBLB/T`, `SABDLB/T`, `UABDLB/T`, `SMULLB/T`, `UMULLB/T`, `SQDMULLB/T` |
| `Sve2WideAcc { zdn, zn, zm, size, top, sub }` | `SQDMLALB/T`, `SQDMLSLB/T` |
| `Sve2ShiftLong { zd, zn, size, top, shift, unsigned }` | `SSHLLB/T`, `USHLLB/T` |
| `Sve2ShiftNarrow { zd, zn, size, top, shift, op }` | `SHRNB/T`, `SQSHRNB/T`, `SQSHRUNB/T`, `UQSHRNB/T`, `SQRSHRNB/T`, `UQRSHRNB/T`, `SQRSHRUNB/T` |
| `Sve2Xtn { zd, zn, size, top, op }` | `SQXTNB/T`, `SQXTUNB/T`, `UQXTNB/T` |
| `Sve2Extend { zdn, pg, zn, size, unsigned }` | `SXTB/UXTB/SXTH/UXTH/SXTW/UXTW Zdn.T, Pg/M, Zn.T` |
| `SvePermute { zd, zn, zm, size, kind }` | `ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 Zd.T, Zn.T, Zm.T` (unpredicated) |
| `SvePPermute { pd, pn, pm, kind }` | `ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 Pd.B, Pn.B, Pm.B` |
| `SveDupQ { zd, zn, size, index }` | `DUPQ Zd.T, Zn.T[index]` (FEAT_SVE2p1, segment-local broadcast) |
| `SveExtQ { zdn, zm, imm }` | `EXTQ Zdn.B, Zdn.B, Zm.B, #imm` (FEAT_SVE2p1) |
| `SveQuadPermute { zd, zn, zm, size, kind }` | `ZIPQ1/ZIPQ2/UZPQ1/UZPQ2 Zd.T, Zn.T, Zm.T` (FEAT_SVE2p1) |
| `SveBitwise { zdn, zm, zk, op }` | `BSL/EOR3/BCAX Zdn.D, Zdn.D, Zm.D, Zk.D` |
| `SveRev { zd, zn, size }` | `REV Zd.T, Zn.T` (unpredicated) |
| `SveRevElem { zdn, pg, zm, size, unit, merging }` | `REVB/REVH/REVW Zd.T, Pg/M|Z, Zm.T` |
| `SveLd1r { zt, pg, rn, msize, imm, quad }` | `LD1RB/RH/RW/RD`, `LD1RQB/RQH/RQW/RQD` |
| `SveLdStMulti { zt, pg, rn, msize, nregs, addr, store }` | `LD2/LD3/LD4`, `ST2/ST3/ST4` |
| `SveGather { zt, pg, rn, zm, msize, esize, store, signed, index_signed }` | `LD1B/H/W/D`, `LD1SB/SH/SW`, `ST1B/H/W/D` gather/scatter |
| `SveLdFf { zt, pg, rn, rm, imm, msize, esize, signed, first_fault }` | `LDFF1*`, `LDNF1*` |
| `SveDot { zda, zn, zm, size, kind, index }` | `SDOT/UDOT` vector and indexed, `SUDOT/USDOT` indexed |
| `SveMatch { pd, pg, zn, zm, size, negate }` | `MATCH/NMATCH Pd.T, Pg/Z, Zn.T, Zm.T` |
| `SveHistcnt { zd, pg, zn, zm, size }` | `HISTCNT Zd.T, Pg/Z, Zn.T, Zm.T` |
| `SveHistseg { zd, zn, zm }` | `HISTSEG Zd.B, Zn.B, Zm.B` |
| `SveCompact { zd, pg, zn, size }` | `COMPACT Zd.T, Pg, Zn.T` |
| `SvePredLogic { pd, pg, pn, pm, op }` | `AND/ORR/EOR/BIC/ORN Pd.B, Pg/Z, Pn.B, Pm.B` |
| `SvePredSel { pd, pg, pn, pm }` | `SEL Pd.B, Pg, Pn.B, Pm.B` |
| `SveCntp { rd, pg, pn, size }` | `CNTP Xd, Pg, Pn.T` |
| `SveIncp { rd, pn, size }` | `INCP Xdn, Pn.T` |
| `SvePfirst { pdn, pg }` | `PFIRST Pdn.B, Pg, Pdn.B` |
| `SvePnext { pdn, pv, size }` | `PNEXT Pdn.T, Pv, Pdn.T` |
| `SveBrk { pd, pg, pn, merging, before }` | `BRKA/BRKB Pd.B, Pg/M|Z, Pn.B` |
| `SveFpBinary { zdn, pg, zm, size, op }` | `FADD/FSUB/FMUL/FDIV/FMAX/FMIN/FMAXNM/FMINNM/FABD/FMULX` and the FEAT_FAMINMAX `FAMAX/FAMIN` `Zdn.T, Pg/M, Zdn.T, Zm.T` |
| `SveFpUnary { zdn, pg, zn, size, src_size, op, merging }` | `FABS/FNEG/FSQRT/FRINT*/FCVT*/FCVTZS/FCVTZU/SCVTF/UCVTF Zd.T, Pg/M|Z, Zn.T` |
| `SveFpScale { zdn, pg, zm, size }` | `FSCALE Zdn.T, Pg/M, Zdn.T, Zm.T` |
| `SveFp8Dot { zda, zn, zm, index }` | `FDOT Zda.H, Zn.B, Zm.B` (FEAT_FP8DOT2) |
| `SveFp8DotF32 { zda, zn, zm, index }` | `FDOT Zda.S, Zn.B, Zm.B` (FEAT_FP8DOT4) |
| `SveFp8Mla { zda, zn, zm, size, offset, index }` | `FMLALB/FMLALT Zda.H, Zn.B, Zm.B` and `FMLALLBB/BT/TB/TT Zda.S, Zn.B, Zm.B` (FEAT_FP8FMA) |
| `SveFp8Up { zd, zn, kind }` / `SveFp8Down { zd, zn, kind }` | `F1CVT/F2CVT/BF1CVT/BF2CVT`, `FCVTN/FCVTNB/FCVTNT/BFCVTN` (FEAT_FP8) |
| `SveFpRoundInt { zd, pg, zn, size, intsize, fpcr_rounding, merging }` | `FRINT32Z/32X/64Z/64X Zd.T, Pg/M|Z, Zn.T` (FEAT_SVE2p2) |
| `SveFpFma { zdn, pg, zm, za, size, op }` | `FMLA/FMLS/FNMLA/FNMLS Zdn.T, Pg/M, Zn.T, Zm.T` and `FMAD/FMSB/FNMAD/FNMSB Zdn.T, Pg/M, Zm.T, Za.T` |
| `SveFpArith { zd, zn, zm, size, op }` | unpredicated `FADD/FSUB/FMUL Zd.T, Zn.T, Zm.T` |
| `SveFpCompare { pd, pg, zn, zm, size, kind, zero }` | `FCMEQ/NE/GT/GE/LT/LE`, `FACGE/FACGT`, `FCMUO` and their `#0.0` forms |
| `SveFpCadd { zdn, pg, zm, size, rot270 }` | `FCADD Zdn.T, Pg/M, Zdn.T, Zm.T, #90`/`#270` |
| `SveFpCmla { zdn, pg, zn, zm, size, rot }` | `FCMLA Zdn.T, Pg/M, Zn.T, Zm.T, #0`/`#90`/`#180`/`#270` |
| `SveFpEstimate { zd, zn, size, rsqrt }` | `FRECPE/FRSQRTE Zd.T, Zn.T` |
| `SveFpStep { zd, zn, zm, size, rsqrt }` | `FRECPS/FRSQRTS Zd.T, Zn.T, Zm.T` |
| `SveFpDupImm { zd, imm8, size }` | `FDUP Zd.T, #imm8` (assembled as `fmov`) |
| `SveFpCpyImm { zdn, pg, imm8, size }` | `FCPY Zdn.T, Pg/M, #imm8` (assembled as `fmov`) |
| `SveFpMlaLong { zda, zn, zm, top, index, sub }` | `FMLALB/T`, `FMLSLB/T` `<Zda>.S, <Zn>.H, <Zm>.H` and indexed |
| `SveFpDot { zda, zn, zm, index, kind }` | `FDOT` 2-way FP16 and `BFDOT`, vector and indexed |
| `SveBfmmla { zda, zn, zm }` | `BFMMLA <Zda>.S, <Zn>.H, <Zm>.H` |
| `SveFmmla { zda, zn, zm, kind }` | `FMMLA` non-widening `.S`/`.D` and widening H-to-S |
| `SveBrkProp { pd, pg, pn, pm, before }` | `BRKPA/BRKPB Pd.B, Pg/Z, Pn.B, Pm.B` |
| `SveBrkn { pdm, pg, pn, setflags }` | `BRKN/BRKNS Pdm.B, Pg/Z, Pn.B, Pdm.B` |
| `SveReduce { vd, pg, zn, size, op }` | `SADDV/UADDV`, `ANDV/ORV/EORV`, `SMAXV/SMINV/UMAXV/UMINV` |
| `SveFpReduce { vd, pg, zn, size, op }` | `FMAXV/FMINV/FMAXNMV/FMINNMV` |
| `SveQuadReduce { vd, pg, zn, size, op }` | `ADDQV/ANDQV/EORQV/ORQV`, `SMAXQV/SMINQV/UMAXQV/UMINQV` (FEAT_SVE2p1) |
| `SveFpQuadReduce { vd, pg, zn, size, op }` | `FADDQV/FMAXQV/FMINQV/FMAXNMQV/FMINNMQV` (FEAT_SVE2p1) |
| `Sve2AddLongPair { zda, pg, zn, size, unsigned }` | `SADALP/UADALP Zda.T, Pg/M, Zn.Tb` |
| `SveLdnt1 { zt, pg, rn, msize, addr, store }` | `LDNT1B/H/W/D`, `STNT1B/H/W/D` |
| `SvePrf { prfop, pg, rn, msize, addr }` | `PRFB/PRFH/PRFW/PRFD` |
| `SveExpand { zd, pg, zn, size }` | `EXPAND Zd.T, Pg, Zn.T` (FEAT_SVE2p2) |
| `SveLuti6 { zd, zn, zm, size, index }` | `LUTI6 Zd.T, {Zn1.T, Zn2.T}, Zm{[index]}` (FEAT_SVE2p3) |

Supporting types: `SveSize` (B/H/S/D with `bits()`, `bytes()`, `log2_bytes()`, `suffix()`,
`widen()` and `narrow()`), `SvePredOp`, `SvePermuteKind` (ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2),
`SveQuadPermuteKind` (ZIPQ1/ZIPQ2/UZPQ1/UZPQ2),
`SveBitwiseOp` (BSL/EOR3/BCAX), `SvePattern` (ALL, POW2, VL1..VL256, MUL3/MUL4, raw
`#uimm5`), `SveAddr` (`MulVl(i8)` or `Scalar { rm }`), `SveIndexOperand` (`Imm(i8)` or `Reg`),
`SveDotKind` (Signed/Unsigned/SignedByUnsigned/UnsignedBySigned),
`SveFpDotKind` (F16/Bf16), `SveFmmlaKind` (F32/F64/F16ToF32),
`SveReduceOp` (SAdd/UAdd/And/Orr/Eor/SMax/SMin/UMax/UMin),
`SveFpReduceOp` (Max/Min/MaxNm/MinNm), `SveFpQuadReduceOp` (Add/Max/Min/MaxNm/MinNm),
`SvePredLogicOp` (And/Orr/Eor/Bic/Orn),
`Sve2IntOp` (SMAX/SMIN/UMAX/UMIN/MUL/SABD/UABD/SRHADD/SHADD/UHADD/SHSUB/UHSUB/URHADD),
`Sve2MinMaxOp` (SMAX/SMIN/UMAX/UMIN for the immediate form), `Sve2WideOp`,
`Sve2NarrowOp`, `Sve2XtnOp`, `Sve2UnaryOp` (ABS/NEG/CLS/CLZ/CNOT/NOT/RBIT/SQABS/SQNEG/URECPE/URSQRTE), `SveCmpKind`
(EQ/NE/GT/GE/LT/LE), `Sve2ShiftKind` (LSL/LSR/ASR), `SveFpBinaryOp`
(ADD/SUB/MUL/DIV/MAX/MIN/MAXNM/MINNM/ABD/MULX/ABSMAX/ABSMIN), `SveFpUnaryOp`
(ABS/NEG/SQRT/RINTN/RINTP/RINTM/RINTZ/RINTA/RINTX/RINTI/CVTSFROMD/CVTDFROMS/CVTZS/CVTZU/SCVTF/UCVTF),
`SveFpFmaOp` (MLA/MLS/NMLA/NMLS/MAD/MSB/NMAD/NMSB) and `SveFpCmpKind`
(EQ/NE/GT/GE/LT/LE/ABSGE/ABSGT/UO).

For `SveFpUnary` the `size` field is the *encoded* element size, which for the two `FCVT`
directions is the wider format; the operation itself names the destination format.
`src_size` is `Some` only for the cross-size `SCVTF/UCVTF` pairs, where the source width is
encoded independently of the destination width. `SveFpCompare` stores `zm = 31` for the
`#0.0` forms, which have no second source register.

For the long (widening/narrowing) forms, `size` in the `Op` is the *source* element size for
the widening forms and `Sve2ShiftLong`, and the *destination* element size for
`Sve2ShiftNarrow` and `Sve2Xtn`; the other side is always twice as wide. `top` is the encoded
`B`/`T` suffix.

`SysReg::ZCR_EL1` (`3,3,4,5,0`) was added for MRS/MSR decoding.

The multi-VL wave added no Op variants: every listed operation now executes at
`CpuState::vl_bits()` rather than a compile-time 256. The Op payloads are unchanged, so
decode and disassembly are unaffected; only the T0 loops, predicate masks, scalar
`CNT*`/`INC*`/`DEC*` counts and `MUL VL` address scaling consult the current length.

## 3. Decoding

`decode_sve` runs *after* all existing scalar, FP and NEON families (and after the
`Op::Simd` class check), so it cannot change an existing decode. It matches only the ten
LD1/ST1 opcodes, the specific predicated/integer opcode groups and the predicate instruction
groups; every other word in the SVE holes falls through to `Op::Unallocated`. Unit tests
assert that representative NEON words still decode to `Op::Simd`.

Groups implemented:

* Predicated integer arithmetic/logic: `0x04` group, three-bit Pg (P0-P7), merging only.
* Unpredicated `ADD/SUB Zdn.T, Zn.T, Zm.T` (the vector form gcc emits for a fully active
  loop body).
* `CNT`: the same group with bit 13 set; all four element sizes.
* `SEL`/`MOV Zdn.T, Pg/M, Zm.T`: `0x0520` group, four-bit Pg (P0-P15). The MOV alias is
  recognised when the inactive source equals Zdn, which is exactly how the assembler encodes
  and disassembles it.
* `MOVPRFX` (unpredicated, `Pg/Z` and `Pg/M`), `DUP` (scalar), `ADD/SUB` immediate.
* Scalar `CNT*`/`INC*`/`DEC*` with all patterns and `MUL #n` (`n - 1` in bits 19:16).
* `INDEX` in all four operand shapes (immediate/immediate, register/register, register/immediate,
  immediate/register). Bits 10 and 11 flag the operand kind; the same 5-bit fields carry either
  a register number or a signed `-16..15` immediate.
* Vector `INCH/INCW/INCD` and `DECH/DECW/DECD`: pattern at 9:5, `MUL #n` at 19:16 and bit 10
  for decrement. There is **no byte-sized vector form** (the encoding is UNDEFINED and decodes as
  `Unallocated`; `INCB/DECB` exist only as scalar aliases).
* `WHILE*`, `PTEST`, `RDFFR` (both forms), `WRFFR`, `SETFFR`, `PTRUE`, `PFALSE`.
* `LD1B/H/W/D {Zt.T}, Pg/Z, [Xn, #imm, MUL VL]` and `[Xn, Xm, LSL #log2(msize)]`;
  `ST1B/H/W/D {Zt.T}, Pg, ...` with the same addressing forms.

Integer subset added by the SVE2 wave (decoded by `decode_sve2`, after every previously
implemented SVE1 family so no existing word changes classification). It mixes FEAT_SVE forms
that were still unallocated here with the first FEAT_SVE2 additions:

* Predicated binary `SMAX/SMIN/UMAX/UMIN/MUL/SABD/UABD` (FEAT_SVE), `SRHADD` and
  `SQADD/UQADD` (FEAT_SVE2), plus unary `ABS/NEG` (FEAT_SVE). These keep the SVE1
  `0x04` predicated layout (bits 23:22 element size, 21:16 operation, 15:13 group, 12:10
  Pg) but use opcodes the previous decoder rejected (`SMAX` is `0x04080000` +
  size/Pg/Zm/Zdn, `SQADD` is in the `0x4418_8000` group with bit 30 set). Only the
  architectural merging form exists for these instructions; there is no `Pg/Z` encoding
  for them.
* Predicated immediate shifts `LSL/LSR/ASR` (FEAT_SVE) use the architectural `tszh`
  field in bits 23:22 and `tszl:imm3` in bits 9:5. The 7-bit `tsize:imm3` value encodes
  the shift as `esize + shift` for LSL and `2*esize - shift` for LSR/ASR. `tsize == 0`
  is reserved.
* Unpredicated `LSL/LSR/ASR` (FEAT_SVE) and `SRI/SLI` (FEAT_SVE2) put `tszh` in bits
  23:22 and `tszl:imm3` in bits 20:16, with fixed bits 15:10 selecting the operation. They
  are non-destructive (read Zn, write Zd); SRI/SLI additionally read the old Zd.
* `SRSHR` reuses the predicated shift layout with the fixed opcode `0x040C_8000` (bits
  21:16 = `001100`) and the same `tszh`/`tszl:imm3` fields, but no LSL/LSR sibling. The
  destination is the source (`Zdn`) and the shift uses the right-shift encoding
  `2*esize - value`. `SRSRA` is the unpredicated accumulating form at `0x4500_E800`
  (bits 15:10 = `111010`): Zda in 4:0, Zn in 9:5, `tszh` in 23:22 and `tszl:imm3` in
  20:16, again with `2*esize - shift`.
* `SHADD/UHADD` (`0x4410_8000`/`0x4411_8000`) join the `0x44` SVE2 predicated-binary
  group, and `SQSUB/UQSUB` (`0x441A_8000`/`0x441B_8000`) join the saturating group. They keep
  the same size/Pg/Zm/Zdn fields and merging semantics as SMAX/SQADD.
* `SQABS/SQNEG` (`0x4408_A000`/`0x4409_A000`) use the SVE2 predicated-unary layout: size in
  23:22, Pg in 12:10, Zn in 9:5 and Zdn in 4:0. They are destructive and merge inactive lanes.
* `SQDMULH/SQRDMULH` are **unpredicated** (`0x0420_7000`/`0x0420_7400`): Zd in 4:0, Zn in
  9:5, Zm in 20:16, size in 23:22 and bit 10 selecting the rounding form. There is no
  predicated SVE encoding of these two instructions (the assembler rejects `Pg/M`).
* Vector shifts by register (`ASR/LSR/LSL Zdn.T, Pg/M, Zdn.T, Zm.T`) reuse the predicated
  `0x04` layout with opcodes `0x0410_8000`/`0x0411_8000`/`0x0413_8000`; Pg is three bits and
  Zm supplies the shift amount at the element width.
* Predicate-writing compares `CMPEQ/CMPGT/CMPGE` live in the `0x24` group. Pd is four bits
  (P0-P15) and Pg three bits (P0-P7); Zm is in 20:16, Zn in 9:5, size in 23:22, bits 15:13
  select EQ/GT/GE and bit 4 is the GT/GE discriminator. `CMLT`/`CMLE` have no separate
  encoding: the assembler emits CMPGT/CMPGE with the sources swapped, so they decode to the
  same `Gt`/`Ge` operation with the encoded operand order.
* `TBL` has a single-register form (FEAT_SVE, `0x0520_3000`) and a two-register form
  (FEAT_SVE2, `0x0520_2800`). Size is in 23:22, Zd in 4:0, Zn in 9:5 and the index Zm in
  20:16; bits 13:11 distinguish the register-list shape. Neither form is predicated. SVE has
  **no TBX**: out-of-range indices always write zero, and there is no destination merge.

The second SVE2 integer wave adds the remaining high-value integer families and decodes them
after every previously implemented family:

* Compare with immediate, including the compare-with-zero forms: `CMPEQ/CMPNE/CMPGT/CMPGE/
  CMPLT/CMPLE Pd.T, Pg/Z, Zn.T, #simm5` in the `0x25` group. Bits 15:13 select the relation
  (`000` GE/GT, `001` LT/LE, `100` EQ/NE) and bit 4 the strict form, so all six conditions
  have their own encoding; the signed 5-bit immediate sits in 20:16, which makes `#0` (the
  assembler's `cmpgt p0.b, p1/z, z2.b, #0`) simply the immediate zero. Bit 21 must be clear:
  `CNTP` lives in the same field space when it is set.
* Unpredicated min/max with an 8-bit immediate: `SMAX/SMIN/UMAX/UMIN Zdn.T, Zdn.T, #imm8` in
  the `0x2528_C000` group. Bits 21:16 select the operation (SMAX `0x28`, UMAX `0x29`, SMIN
  `0x2A`, UMIN `0x2B`), bits 12:5 hold the immediate and bits 4:0 the single vector operand,
  which is also the destination. This is the only unpredicated encoding the architecture has for
  the family — there is no unpredicated register form.
* `SHSUB/UHSUB/URHADD` join the `Shadd/Uhadd/Srhadd` group (`0x4412_8000`, `0x4413_8000`,
  `0x4415_8000`), keeping the same size/Pg/Zm/Zdn fields and the merging form.
* `MLA/MLS Zdn.T, Pg/M, Zn.T, Zm.T` use the SVE1 predicated layout with bits 15:13 = `010`
  (`0x0400_4000`) and `011` (`0x0400_6000`); Zn is in 9:5 and Zm in 20:16. `MAD Zdn.T, Pg/M,
  Zm.T, Za.T` is the asymmetric three-source form at `0x0400_C000`: the multiplier is in 20:16,
  the addend in 9:5, and the destination is also the multiplicand.
* The long families share the `0x45` group (the accumulating `SQDMLAL/SQDMLSL` are in `0x44`).
  In all of them the `size` field names the *destination* element width and the other operand is
  half as wide, so a widening `size` of B and a narrowing `size` of D are unallocated:
  - widening arithmetic and multiplies (`0x4500_0000` SADDL, `0x0800` UADDL, `0x1000` SSUBL,
    `0x1800` USUBL, `0x3000` SABDL, `0x3800` UABDL, `0x6000` SQDMULL, `0x7000` SMULL,
    `0x7800` UMULL) with Zm in 20:16, Zn in 9:5 and the `B`/`T` suffix at bit 10;
  - the accumulating `SQDMLAL` (`0x4400_6000`) and `SQDMLSL` (`0x4400_6800`), same layout;
  - `SSHLLB/T` and `USHLLB/T` (`0x4500_A000`/`0x4500_A800`), whose 8-bit `tsz` field in
    23:16 is the *source* element width plus the shift (8, 16 or 64 plus 0..esize-1);
  - narrowing shifts (`0x0000` SQSHRUN, `0x0800` SQRSHRUN, `0x1000` SHRN, `0x2000` SQSHRN,
    `0x2800` SQRSHRN, `0x3000` UQSHRN, `0x3800` UQRSHRN), whose `tsz` field in 23:16 encodes
    both the source width and the shift: 40..47 is B from H with `shift = 48 - tsz`, 48..63 is H
    from S with `64 - tsz`, 96..127 is S from D with `128 - tsz`;
  - the saturating narrowing extracts `SQXTN` (`0x4000`), `UQXTN` (`0x4800`) and `SQXTUN`
    (`0x5000`), whose `tsz` field pins the destination width (40, 48 or 96).

  In every case bit 10 is the `B`/`T` selector. `B` (bottom) and `T` (top) select the bottom or
  top *half of each element* viewed at the wider width — source element `2 * i` or `2 * i + 1`
  for a destination element `i` — not the bottom or top half of the register.
  The mixed `SADDLBT` (`0x4500_8000`), `SSUBLBT` (`0x4500_8800`, bit 10 clear) and
  `SSUBLTB` (`0x4500_8800`, bit 10 set) forms keep the widening layout. `SADDLBT` and
  `SSUBLBT` read the even (bottom) element of Zn and the odd (top) element of Zm;
  `SSUBLTB` reads the odd element of Zn and the even element of Zm.
* `SXTB/UXTB/SXTH/UXTH/SXTW/UXTW Zdn.T, Pg/M, Zn.T` live at `0x0410_A000`..`0x0415_A000`:
  the destination size is in 23:22, Pg in 12:10, Zn in 9:5, Zdn in 4:0 and bits 21:16 select
  sign or zero extension (the source is always the half-width element). A destination size of B
  is unallocated.

The floating-point wave adds `decode_sve_fp`, which runs *before* every other SVE family
because the FP groups are disjoint from the integer groups and are matched by exact keys:

* Every mask was derived from the assembler (binutils 2.42) by assembling register and size
  variants of each form and keeping only the bits that never varied, so a key match cannot
  depend on an assumed field layout.
* Predicated binary `FADD/FSUB/FMUL/FDIV/FMAX/FMIN/FMAXNM/FMINNM/FABD/FMULX Zdn.T, Pg/M, Zdn.T,
  Zm.T`: bits 15:13 = `100`, the operation at 20:16 (0 add, 1 sub, 2 mul, 4 maxnm, 5 minnm,
  6 max, 7 min, 8 abd, 10 fmulx, 13 div), `Pg` at 12:10, `Zm` at 9:5 and `Zdn` at 4:0.
  The instruction is destructive, so the first source *is* the destination and the assembler
  rejects any other register there.
* Predicated unary `FABS/FNEG/FSQRT/FRINT*/FCVTZS/FCVTZU/SCVTF/UCVTF Zdn.T, Pg/M, Zn.T`: bits
  15:13 = `101`, the operation at 20:16, `Pg` at 12:10, `Zn` at 9:5 and `Zdn` at 4:0.
  `FABS` and `FNEG` live in the `0x04` group; everything else is in `0x65`. The four
  integer conversions repeat the element size in bits 18:17, so an encoding whose repeated size
  disagrees with bits 23:22 is unallocated rather than a different instruction.
* `FCVT` between the two implemented formats is the same unary layout with the operation at
  20:16 (8 `H` from `S`, 9 `S` from `H`, 10 `S` from `D`, 11 `D` from `S`) and
  the *wide* element size at 23:22. Only the two S/D pairs are implemented: `H` is rejected by
  the size gate below.
* Fused multiply-add: bit 21 set, `Zm` at 20:16 and bits 15:13 selecting the variant
  (000 fmla, 001 fmls, 010 fnmla, 011 fnmls, 100 fmad, 101 fmsb, 110 fnmad, 111 fnmsb). The two
  sub-families swap the meaning of the register fields: the FMLA forms put the multiplier in
  20:16 and the second multiplicand in 9:5, while the FMAD forms put the addend in 20:16 and the
  multiplier in 9:5 (binutils and qemu agree on this asymmetry).
* Unpredicated `FADD/FSUB/FMUL Zd.T, Zn.T, Zm.T`: key `0x6500_0000` with bits 15:10 =
  `000000`/`000100`/`001000`, `Zm` at 20:16, `Zn` at 9:5 and `Zd` at 4:0.
* Reciprocal estimates `FRECPE/FRSQRTE Zd.T, Zn.T` (`0x650E_3000`/`0x650F_3000`) and steps
  `FRECPS/FRSQRTS Zd.T, Zn.T, Zm.T` (`0x6500_1800`/`0x6500_1C00`).
* Compares: `Zm` at 20:16, the relation at 15:13 plus bit 4 (which turns GE into GT, EQ into
  NE and FACGE into FACGT: 010 GE/GT, 011 EQ/NE, 110 UO/FACGE, 111 unallocated/FACGT), `Pg`
  at 12:10, `Zn` at 9:5 and the four-bit `Pd` at 3:0. The `#0.0` forms keep `Zn` at 9:5
  but move the relation into bits 20:16 and have no `Zm`. `CMLT/CMLE` have no encoding of
  their own: the assembler emits `FCMGT/FCMGE` with the sources swapped, exactly as for the
  integer compares.
* Complex `FCADD Zdn.T, Pg/M, Zdn.T, Zm.T, #90|#270`: `0x6480_0000` with the rotation at bit
  16, `Zm` at 9:5 and the destination (also the first source) at 4:0. `FCMLA Zdn.T, Pg/M,
  Zn.T, Zm.T, #0|#90|#180|#270` is `0x6400_0000` with the rotation at 14:13, `Zm` at 20:16
  and a separate `Zn` at 9:5; only those four rotation values are allocated.
* `FDUP Zd.T, #imm8` (`0x2539_C000`) and `FCPY Zdn.T, Pg/M, #imm8` (`0x0510_C000`),
  with the 8-bit floating-point immediate at 12:5 and (for FCPY) the predicate at 18:16. Both
  are what the assembler emits for `fmov` with a floating-point immediate.
* Every family above accepts the `H` element size, because `rox-softfloat` now has binary16.
  `B` is never an SVE floating-point element size: the only size-00 encodings are the fixed-size
  `FCVTX` (double to single, round-to-odd), `FLOGB` (whose element size is in bits 18:17) and
  `ADCLB` (whose size field is `00` for the single form and `01` for the double form), all
  matched before the generic `size_bits == 0` rejection.
* The FP16 wave extends the same function with the odd-half conversions
  (`FCVTNT Zd.H, Pg/M, Zn.S` / `FCVTLT Zd.S, Pg/M, Zn.H` and the S<->D pair), `BFCVT`
  (H<-S, RNE) / `BFCVTNT`, `FCVT` H<->S and H<->D, `FADDA` (`0x6518_2000` with the scalar
  destination at 4:0 and `Zm` at 9:5), `FTMAD` (`0x6510_8000` with `imm3` at 18:16),
  `FEXPA` (`0x0420_B800`), `FTSSEL` (`0x0420_B000`, `Zm` at 20:16), `FTSMUL`
  (`0x6500_0C00`), `FLOGB`, `FCMLA` by element (H at `0x64A0_1000` with a two-bit index
  at 20:19 and a three-bit `Zm`; S at `0x64E0_1000` with a one-bit index at 20 and a
  four-bit `Zm`; no double form), `SQRDMLAH/SQRDMLSH` by vector (`0x4400_7000`, bit 10
  selects subtract) and `ADCLB/ADCLT` (`0x4500_D000`, bit 10 selects the top half). `FCVTXN`
  is not an SVE instruction and is rejected.

The permute/memory wave adds a new `decode_sve_permute`+`decode_sve_mem2` pair, matched before
the original contiguous decoder because several of its encodings share the `0xA4/0xE4` opcode
space:

* Vector `ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 Zd.T, Zn.T, Zm.T` use the `0x0520_60xx`..`0x0520_74xx`
  group with the element size in bits 23:22. There is **no predicated vector form**: the
  architecture defines no `Pg` operand for ZIP/UZP/TRN, so a predicated spelling is not
  available and only the predicate-register permutes use a predicate operand.
* `ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 Pd.B, Pn.B, Pm.B` use `0x0520_40xx` + `op << 10` with
  four-bit Pn/Pm/Pd fields; the `.B` suffix is the only architectural one.
* `BSL/EOR3/BCAX` are unpredicated, `.D`-only and destructive: the encoding carries
  `Zdn` (first source and destination), `Zm` and `Zk`, and the assembler/disassembler
  spelling repeats Zdn as operand 2 (`bsl z5.d, z5.d, z1.d, z3.d`). BCAX is the variant with
  bit 22 set.
* `REV Zd.T, Zn.T` is unpredicated and covers all four element sizes; bits 20:16 are the fixed
  `0b11000` opcode bits that distinguish it from `DUP` (which shares `0x0520_3800`).
  `REVB/REVH/REVW` are predicated (`Pg/M`) and fixed to `.H`/`.S`/`.D`.
* TBL already covers the full architectural table surface: one or two registers. SVE2 has no
  three/four-register TBL and no TBX encoding at all (`TBX` is an Advanced SIMD instruction).
* The sign-extending contiguous loads `LD1SB/SH/SW {Zt.S/D}, Pg/Z, [Xn, ...]` use new
  `0xA520/0xA500/0xA5A0/0xA580/0xA480` keys with the existing `MUL VL`/scalar-register
  addressing modes. `SveLdSt` gained a `signed` flag; stores cannot be signed and are
  rejected when the signed key is combined with the store bit.
* `LD1RB/RH/RW/RD` and `LD1RQB/RQH/RQW/RQD` use eight fixed keys with a 6-bit immediate at
  21:16; the byte offset is `imm * msize` for LD1R and `imm * 16` for the quadword forms.
* `LD2/LD3/LD4` and `ST2/ST3/ST4` have `msz` in bits 24:23, register-count-minus-one in
  22:21, a signed 4-bit immediate in 19:16 (in units of `nregs * VL`) and mode bits 15:13 =
  `111` (immediate) or `110`/load, `011`/store (scalar register). Bit 20 is set only by the
  immediate store form. The decoder claims these before the single-register `ST1` decoder,
  which otherwise misreads `ST2B` as `ST1B {Zt.H}`.
* Vector-index gather/scatter uses a 25-entry fixed-key table over
  `0x8400_0000`..`0xE5C0_A000`. The 32-bit index forms carry `UXTW`/`SXTW` (bit 26) and a
  `.S` destination/source; the 64-bit forms carry a `.D` one. The immediate and
  vector-plus-immediate gather classes are not implemented.
* `LDFF1*` takes a scalar index register (mode `011`) and `LDNF1*` a signed `MUL VL`
  immediate (mode `101`, with bit 20 fixed set and the 4-bit immediate in 19:16). Both decode
  through the same fixed-key tables and reject the unallocated size/sign combinations.

`ADD Zdn.B, Zdn.B, #imm, LSL #8` is rejected as `Unallocated` (UNDEFINED for byte
elements), matching the assembler.

The integer/predicate wave decodes the remaining families in the same post-SVE1 slots:

* `SDOT/UDOT` live in the `0x44` group with bit 23 set; bits 23:21 select the shape:
  `100`/`110` are the unpredicated vector forms accumulating into `.S` (from `.B`) and
  `.D` (from `.H`), `101`/`111` the indexed forms. The indexed forms reuse the `Zm`
  bits for a group index above a narrowed register field (`Z0-Z7` for `.S`, `Z0-Z15` for
  `.D`): `i2` at 20:19 resp. `i1` at bit 20. Bits 12:10 encode the sign combination —
  `000` signed, `001` unsigned, `110` `USDOT` (unsigned by signed) and `111` `SUDOT`
  (signed by unsigned); the mixed forms exist only for `.S` and only indexed. Bits 15:13 are
  fixed zero. Note that the `SDOT/UDOT` encodings themselves are FEAT_SVE and `SUDOT/USDOT`
  are FEAT_I8MM; both are decoded here because the SVE2 personas imply them.
* `MATCH/NMATCH Pd.T, Pg/Z, Zn.T, Zm.T` sit at `0x4520_8000` with bit 22 selecting `.B` or
  `.H` and bit 4 the negated form; `Pg` is three bits and both sources are five.
* `HISTCNT Zd.T, Pg/Z, Zn.T, Zm.T` is the `0x45A0_C000` key with bit 22 selecting `.S` or
  `.D` (bit 23 is fixed set); `HISTSEG Zd.B, Zn.B, Zm.B` is the unpredicated
  `0x4520_A000` key (bits 15:10 = `101000`).
* `COMPACT Zd.T, Pg, Zn.T` is `0x0521_8000` (bits 21:16 = `100001`, bits 15:13 = `100`).
  Only the word/doubleword classes are FEAT_SVE; the byte/halfword classes are FEAT_SVE2p2 and
  decode as `Unallocated`. The `REVB/REVH/REVW` key was tightened to include the opcode bits
  20:16 (`00100`/`00101`/`00110`), which previously left those bits free and would have made
  `COMPACT` decode as a reverse.
* `CNTP Xd, Pg, Pn.T` is `0x2520_8000` with bit 21 set and bits 15:14 = `10`; `Pg` and
  `Pn` are four bits wide. `INCP Xdn, Pn.T` is `0x252C_8800`. `PFIRST` is the `.B`-only
  `0x2558_C000` key (`Pg` three bits at 7:5). `PNEXT Pdn.T, Pv, Pdn.T` is
  `0x2519_C400` with the element size at 23:22 and `Pv` four bits at 8:5. `BRKA/BRKB` are
  `0x2510_4000`/`0x2590_4000` (bit 23 selects the before/after form) with bit 4 the `M`
  qualifier.
* The predicate logical group (`.B` only) requires bits 31:24 = `0x25`, bits 22:20 zero and
  bits 15:14 = `01`. Bit 23 selects the ORR family, bit 9 the EOR/SEL family and bit 4 inverts
  the second source (or selects the `SEL` form); `Pd`/`Pg`/`Pn`/`Pm` are all four bits.
  Because bit 23 is an opcode bit, this group is deliberately not gated on the 23:22 size
  field. The two spare combinations (`ORR`+`EOR` and `ORR`+`EOR`+`SEL`) stay
  `Unallocated`. `NOT` is the `EOR` encoding with `Pm == Pg` and `MOV` is the
  `AND`/`ORR` encoding with `Pn == Pm` (the plain two-operand `MOV` additionally has
  `Pg == Pn`), matching what the assembler emits.

The final SVE2 surface wave adds these decode groups:

* `FMLALB/FMLALT/FMLSLB/FMLSLT` live at the vector key `0x64A0_8000` (bit 13 subtract,
  bit 10 top) and the indexed key `0x64A0_4000` (three-bit `Zm` plus `i3h:i3l` in 20:19
  and bit 11). Only the `.S`-from-`.H` shape exists; there is no `.D`-from-`.S` form.
* `FDOT` (2-way FP16 to S) and `BFDOT` share the `0x64` group: bit 22 selects BF16, the
  vector forms fix 15:10 = `100000` and the indexed forms `010000` with a two-bit pair
  index in 20:19 above a `Z0-Z7` register field. `BFMMLA` fixes 15:10 = `111001` with
  bit 22 and bit 21 clear, while `FMMLA` sets bit 21 and uses bit 22 (with bits 23:22) to
  select the H-to-S widening form, `.S` non-widening or `.D` non-widening.
* `BRKPA/BRKPB` are `0x2500_C000` with the second source in 19:16 and bit 4 selecting the
  before form; `BRKN/BRKNS` are `0x2518_4000`/`0x2558_4000` with the destination and
  fourth operand sharing `Pdm` and bit 22 selecting the flag-setting form.
* The reductions fix bits 15:13 = `001`. Integer reductions are the `0x0400_2000` key with
  the operation in 21:16 (`SADDV/UADDV` reserve size 11; `ANDV/ORV/EORV` are `1A/18/19`,
  the signed/unsigned min/max are `08/0A/09/0B`). Floating-point reductions are the
  `0x6500_2000` key with `04`..`07` for MAXNM/MINNM/MAX/MIN and size 00 reserved.
  `SADALP/UADALP` are `0x4404_A000` with the destination size in 23:22 (00 reserved) and
  bit 16 as the unsigned selector.
* `LDNT1/STNT1` single-register forms reuse the LD1/ST1 layout but place the access size in
  bits 24:23 and use bit 21 = 0 to separate them from the consecutive-register `LD2/LD3/LD4`
  family. Loads use mode `111` (immediate, bit 20 clear) or `110` (scalar), stores
  `111` (immediate, bit 20 set) or `011` (scalar).
* `PRF*` immediate forms have the `0x85` high byte, bits 23:22 = `11`, an imm6 in 21:16
  and the access size in 14:13; the register forms have the `0x84` high byte, the access
  size in 24:23, bits 22:21 = 00 and mode `110`. Bit 21 is what keeps them from stealing the
  vector-plus-scalar gathers.

The FEAT_FAMINMAX + SVE2p1 quadword wave adds one decoder, `decode_sve2p1_quad`, which runs
*after* every previously implemented family (appended to the `decode_sve` chain), so no
existing word changes classification:

* `FAMAX/FAMIN` use the two leftover operation codes of the predicated FP binary group:
  bits 21:16 = `001110` (FAMAX) / `001111` (FAMIN), bits 15:13 = `100`, Pg in 12:10, Zm in
  9:5 and Zdn in 4:0. The key is `0x650E_8000` with mask `0xFF3E_FC00`; size bits 23:22
  must be 01/10/11 (size 00 stays `Unallocated`, which is the architectural UNDEFINED
  case). No new mask was needed: the existing size gate and binary-operation match simply
  gained the two codes.
* `DUPQ Zd.T, Zn.T[index]` is `0x0520_2400` with mask `0xFFE0_FC00`. Bits 19:16 are the
  four-bit `tsz` field and bit 20 is its `i1` extension, so the five-bit field encodes both
  the element size (the lowest set bit: 1 B, 2 H, 4 S, 8 D) and the in-segment element index
  above it. `tsz == 0` is UNDEFINED and decodes as `Unallocated`; every other value decodes
  to `size` and `index = i1:tsz >> (lowest_set_bit + 1)`, which is exactly the Arm
  decode. Zd is in 4:0 and Zn in 9:5, so the instruction is not destructive.
* `EXTQ Zdn.B, Zdn.B, Zm.B, #imm` is `0x0560_2400` with mask `0xFFF0_FC00`. It is
  destructive: Zdn (also the first source) is in 4:0 and Zm in 9:5, and the four-bit
  immediate in 19:16 is the byte index inside each source segment. The `.B` suffix is the
  only allocated one, so the byte element size is implicit.
* The quadword reductions reuse the `0x0400_2000` (integer) and `0x6400_A000`
  (floating-point) reduction keys with the operation in bits 21:16, size in 23:22, Pg in
  12:10, Zn in 9:5 and the 128-bit SIMD&FP destination Vd in 4:0. Their operation codes are
  the ones no scalar reduction uses: integer `0x05` ADDQV, `0x0C` SMAXQV, `0x0D` UMAXQV,
  `0x0E` SMINQV, `0x0F` UMINQV, `0x1C` ORQV, `0x1D` EORQV and `0x1E` ANDQV; floating
  point `0x10` FADDQV, `0x14` FMAXNMQV, `0x15` FMINNMQV, `0x16` FMAXQV and `0x17`
  FMINQV. The floating-point forms reserve size 00 (B is not an FP element size); the
  integer forms accept all four sizes.
* `ZIPQ1/ZIPQ2/UZPQ1/UZPQ2` are `0x4400_E000` with mask `0xFF20_F000`: bits 23:22 are the
  usual element size, bits 15:12 are `1110`, bit 11 selects `UZP` and bit 10 the upper half.
  All four element sizes are allocated, so the decoder maps the two-bit selector to
  `SveQuadPermuteKind`.

These encodings were assembled with LLVM 18.1.3 rather than binutils: binutils 2.42 has no
`FEAT_SVE2p1`/`FEAT_FAMINMAX` extension name (`-march=armv9.4-a+sve2p1` is rejected;
`strings` shows only `sve2`/`sme2`), and its `DUPQ`/`EXTQ` opcode-table entries are gated
on a feature bit the driver never sets, so it prints "selected processor does not support"
for every one of the fifteen forms. The LLVM words agree bit for bit with the Arm ARM
2025-12 encoding diagrams above.

The FP8/FPMR and SVE2.2/2.3 completion wave adds:

* `FCVTNB Zd.B, {Zn1.S-Zn2.S}` is the bits 11:10 = 01 class of the FP8 narrowing group that
  previously fell through as unallocated (00 FCVTN, 01 FCVTNB, 10 BFCVTN, 11 FCVTNT). Its
  destination is the even byte of each 16-bit pair with the odd byte zero; FCVTNT keeps the
  odd byte and leaves the even byte unchanged.
* `EXPAND Zd.T, Pg, Zn.T` (FEAT_SVE2p2) is `0000 0101 size 110001100 Pg Zn Zd`, matched in
  `decode_sve2p2`. The active destination elements receive consecutive source elements and
  every inactive destination element is zero.
* SVE `FRECPX` has two classes: the FEAT_SVE merging word `0110 0101 size 001100 101`
  (`0x650c_a000` key) and the FEAT_SVE2p2 zeroing word `0110 0100 size 011011 100`
  (`0x641b_8000` key).
* The fixed-size FP unary forms now decode their FEAT_SVE2p2 zeroing classes:
  `FCVTX` (`0x641a_c000`), `FCVTXNT` (`0x6402_a000`) and `FLOGB` (`0x641e_8000`, with the
  element size in bits 14:13 and size 00 rejected).
* `LUTI6` (FEAT_SVE2p3 in the 2025-12 architecture) is decoded by a new final
  `decode_sve2p3` stage: the 8-bit form is `0100 0101 001 Zm 101011 Zn Zd` and the 16-bit
  form is `0100 0101 i1 11 Zm 101011 Zn Zd`. LLVM 18 and 19 do not know `sve2p3`, so the
  words are pinned from the Arm ARM 2025-12 diagrams. The instruction is UNDEFINED below
  VL 256 (8-bit) or VL 512 (16-bit); the check is at execution because decode does not see
  the live vector length. The 2025-12 architecture defines only the .B and .H vector forms
  (plus the separate FEAT_SME2p3 8-bit table forms); there is no 32- or 64-bit LUTI6
  encoding, so no such word is decoded or reserved.
* The remaining FEAT_SVE2p2 /Z forms are decoded from the Arm ARM 2025-12 diagrams:
  - `SXTB/UXTB/SXTH/UXTH/SXTW/UXTW /Z` is `0000 0100 size 000 opc 101` with `opc` at
    18:16 (`000`/`001` B, `010`/`011` H, `100`/`101` W and bit 16 the
    unsigned selector). The merging class sets bits 21:19 to `010`; both classes require
    the destination to be wider than the encoded source, so SXTH .H and SXTW .S are
    unallocated (e.g. `0x0440a8c5` is SXTB .H /Z).
  - `FSQRT /Z` is `0110 0100 size 011 011 101` (e.g. `0x645ba020`) and `BFCVT /Z`
    is `0110 0100 10 0110 101 10` (`0x649ac020`), next to the already-decoded
    `FRECPX /Z`.
  - `FCVTZS/FCVTZU /Z` has one fixed word per source/destination width pair:
    `0x645e_c000`/`0x645e_e000` (H<-H), `0x645f_8000`/`0x645f_a000` (S<-H),
    `0x645f_c000`/`0x645f_e000` (D<-H), `0x649f_8000`/`0x649f_a000` (S<-S),
    `0x64df_8000`/`0x64df_a000` (D<-S), `0x64de_8000`/`0x64de_a000` (S<-D) and
    `0x64df_c000`/`0x64df_e000` (D<-D), where the arrow points from the integer
    destination to the floating-point source. The merging class keeps the previous 14 words
    (`0x655a_a000` .. `0x65df_a000`), so both classes now decode every width pair.
  - The top conversions `FCVTNT /Z` (`0x6480a000` S->H, `0x64c2a000` D->S),
    `FCVTLT /Z` (`0x6481a000` H->S, `0x64c3a000` S->D) and `BFCVTNT /Z`
    (`0x6482a000`) share the zeroing words with bits 21:16 = `00000x`.
* FEAT_SVE_B16B16 uses element size 00 in the existing floating-point groups:
  `BFADD/BFSUB/BFMUL/BFMAXNM/BFMINNM/BFMAX/BFMIN` are the binary predicated opcodes
  `000000`..`000111` (e.g. `0x65008020` BFADD, `0x65018062` BFSUB) and
  `BFMLA/BFMLS` are the FMLA group with bits 15:13 = `000`/`001`
  (`0x65220020`/`0x65222020`). There is no indexed non-widening form (LLVM rejects
  `bfmla z0.h, p0/m, z1.h, z2.h[imm]`); the indexed BFloat16 instructions are the
  widening `BFMLALB/T`/`BFMLSLB/T` already decoded in the `0x64` group.

There is no predicated SVE `FCMP/FCMPE` encoding: the SVE predicate-writing comparisons are
`FCM<cc>` (including the zero forms), decoded in the FP group above.

## 4. Execution (T0)

`rox-interp::sve` implements every variant above at `CpuState::vl_bits()`:

* Unpredicated ADD/SUB writes every element, wrapping at the element width.
* Predicated arithmetic/logic merges inactive elements; `SEL` picks Zn for active and Zm for
  inactive; MOV keeps inactive elements; MOVPRFX `/Z` zeroes inactive elements and `/M`
  keeps them. MOVPRFX is its architectural copy, so the required `movprfx; <destructive op>`
  pairing produces the fused result (covered by `movprfx_sequence_matches_a_fused_prefix`).
* `DUP` broadcasts the scalar to every element, truncating to the element width.
* `CNT` stores the population count of each active element at that element's width.
* `CNT*`/`INC*`/`DEC*` compute `pattern.count(size, vl_bits()) * mul` and write the
  GPR; the vector forms use the same count at the current VL.
* `ADD/SUB` immediate applies to every element with modular arithmetic at the element width.
* `INDEX` computes `first + e * second` in 128-bit arithmetic and truncates each result to the
  element width. Scalar operands are the low element-width bits of the register, interpreted as
  signed values (matching the pseudocode's `X[n, esize]`).
* Vector `INC*`/`DEC*` compute `count = PatternCount(pattern, esize) * mul` and add or subtract
  it to **every** element; the pattern affects the count, not which lanes are written.
* `WHILE*` follows the pseudocode literally: `rn` increments once per element and wraps at
  the operand width, the condition is sticky, and the predicate is the resulting prefix. This
  matters for `WHILELS/WHILELE` with `rm == UINT_MAX`, where the result is all-true (the
  architecture calls this case out). The instruction also sets NZCV through `PredTest(Ones,
  result, esize)`: N is the first element's bit, Z is "predicate empty", C is NOT the last
  element's bit, V is 0.
* `PTEST` sets NZCV through the architectural `PredTest` helpers `FirstActive`,
  `NoneActive` and `LastActive`.
* `RDFFR` copies FFR (optionally AND-ed with Pg); `WRFFR` stores Pn into FFR. WRFFR's
  non-monotonic case is architecturally UNKNOWN; T0 stores the operand deterministically.
* `LD1*` zeroes inactive destination elements (`Pg/Z`), stages the whole destination vector
  and commits only after every active element has been read, so a fault leaves Z unchanged.
  `ST1*` writes active elements only and probes every active element before writing.
* Loads/stores accept SP as the base register and allow unaligned addresses.

Every lane loop in the module derives its element count from
`elements(state, size) = state.vl_bytes() / size.bytes()`, builds predicate prefixes in a
256-bit `PReg` with byte-lane bit indices, and scales `MUL VL` addressing by
`state.vl_bytes()`. The widening, narrowing and `TBL` table sizes all follow the same count,
so no family needs a per-VL special case: the long forms read source element `2 * i`/`2 * i + 1`
for destination element `i` and the destination has exactly half as many elements as the
source at every VL.

Integer subset added by the SVE2 wave (same module, shared `rox-sem` helpers):

* `SMAX/SMIN/UMAX/UMIN` compare at the element width; `MUL` keeps the low element bits;
  `SABD/UABD` return `Abs(a - b)` as an unsigned magnitude (for SABD the `INT_MIN` vs
  `INT_MAX` case yields the full `2^esize - 1`, not a wrapped negative); `SRHADD` is the
  signed `(a + b + 1) >> 1`. All merge inactive elements.
* `SQADD/UQADD` saturate at the signed/unsigned element range. SVE uses the architectural
  `SignedSat`/`UnsignedSat` helpers, which **do not update FPSR.QC** (unlike Advanced SIMD
  saturating instructions); the qemu differential guest stores FPSR after the saturating ops
  and both engines report the same value (zero in the guest).
* `ABS/NEG` wrap the most-negative element to itself (two's-complement negation of
  `INT_MIN`), matching the pseudocode's truncation. They merge inactive elements.
* Immediate shifts use the same `tsize:imm3` decode as the architectural pseudocode:
  LSL is `value - esize`, LSR/ASR are `2*esize - value`; LSR fills zeros and ASR replicates
  the sign. Predicated forms shift Zdn in place and merge inactive elements; unpredicated
  forms write every element of Zd.
* `SRI` keeps the top `esize - shift` bits of the old Zd and inserts the zero-filled shifted
  Zn at the bottom; `SLI` keeps the bottom `shift` bits (zero when `shift == 0`) and inserts
  the shifted Zn at the top. `SRI #esize` is the identity; `SLI #0` writes Zn.
* `SRSHR/SRSRA` sign-extend the source element, add `1 << (shift - 1)`, arithmetic-shift
  right by `shift` and truncate back to the element width, exactly the architectural
  `(signed + half_ulp) >> shift` with the shift in `1..=esize`. SRSHR shifts `Zdn` in place
  and merges inactive elements; SRSRA is unpredicated and adds the rounded value to `Zda`
  with wrapping (non-saturating) element arithmetic.
* `SADDLBT/SSUBLBT/SSUBLTB` sign-extend half-selected elements to double width and add
  resp. subtract them. `SADDLBT` and `SSUBLBT` take the even element of Zn and the odd
  element of Zm; `SSUBLTB` takes the odd element of Zn and the even element of Zm.
* `SQSUB/UQSUB` saturate the difference at the signed/unsigned element range, and
  `SHADD/UHADD` compute `(a + b) >> 1` with an arithmetic resp. logical shift. None of them
  updates FPSR (the signed forms cannot overflow before the shift).
* `SQABS/SQNEG` saturate the result: `INT_MIN` becomes `INT_MAX` (the non-saturating
  `ABS/NEG` still wrap it to itself).
* `SQDMULH/SQRDMULH` compute `SignedSat((2 * a * b [+ 2^(esize-1)]) >> esize)`. The `i128`
  intermediate covers the full D-width product; `INT_MIN * INT_MIN` is the only saturation
  case and becomes `INT_MAX`. The rounding constant is added before the arithmetic shift, so
  ties round toward positive infinity exactly as the architecture specifies.
* Vector shifts use the full element value of Zm as the amount. For `LSL/LSR` an amount at or
  beyond the element width produces zero; for `ASR` it replicates the sign bit. Inactive
  elements merge.
* `CMPEQ/CMPGT/CMPGE` write a predicate, not a vector: active elements set their byte-lane
  bit when the signed (or equality) comparison holds, and **inactive elements are zeroed**
  (`Pg/Z`). Comparisons are signed, except that `CMPEQ` is bit equality.
* `TBL` writes every destination element; an index outside the one- or two-register table
  yields zero. Table registers are consecutive modulo 32, matching the encoding the assembler
  emits for a wrapping list such as `{z31.b, z0.b}`. There is no TBX merge behaviour.

Second SVE2 integer wave semantics:

* `CMPEQ/CMPNE/CMPGT/CMPGE/CMPLT/CMPLE #imm` sign-extend the 5-bit immediate to the element
  width, compare raw bits for equality and signed values for the four ordering relations, and
  **zero the inactive destination bits** (`Pg/Z`), exactly like the register forms.
* `SMAX/SMIN/UMAX/UMIN #imm` compare each element with the immediate — sign-extended for the
  signed forms, zero-extended for the unsigned ones — and write the larger/smaller value to every
  element. There is no predicate and no merge.
* `SHSUB` forms `signed(a) - signed(b)` in one extra bit and shifts it right arithmetically, so
  the result is the floor of the exact half-difference; `UHSUB` does the same over the unsigned
  operands, which is why `(0 - 255) >> 1` is `-128` rather than a wrapped positive value.
  `URHADD` is `(a + b + 1) >> 1` over the unsigned operands. All three merge inactive elements
  and none of them can saturate.
* `MLA/MLS` keep the low element bits of `Zn * Zm` and add or subtract it from Zdn, wrapping;
  `MAD` computes `Za + Zdn * Zm` with the same wrapping. All three merge inactive elements.
* The widening forms read source element `2 * i` (B) or `2 * i + 1` (T) for destination element
  `i` and write every destination element: sign- or zero-extending add/subtract, absolute
  difference, the low half of the wide product, and the saturating doubling multiply
  `SignedSat(2 * a * b, 2 * esize)`. `SQDMLAL/SQDMLSL` accumulate that saturated doubling
  product into the destination with `SignedSat` at the wide width.
* `SSHLL/USHLL` widen the selected half of each source element and shift it left; every bit of
  the destination element is written (there is no merge).
* The narrowing forms view the destination at the *source* element width. `SHRN` shifts the raw
  source element logically and truncates, `SQSHRN/SQRSHRN` saturate the signed shifted value into
  the destination signed range, `SQSHRUN/SQRSHRUN` into the unsigned range (negatives clamp to
  zero) and `UQSHRN/UQRSHRN` cap the unsigned shifted value at the destination maximum. The
  rounding variants add `1 << (shift - 1)` before the arithmetic shift, so ties round toward
  positive infinity, and a shift of the full source width is valid.
* The `B` form of a narrowing instruction writes the *zero-extended* narrow result into the
  bottom half of each element, clearing the top half. The `T` form writes the result into the top
  half and **leaves the bottom half unchanged** (a merge into the old destination). This asymmetry
  is what qemu 8.2 does and the qemu differential pins it byte for byte.
* `SQXTN` saturates the signed source element into the destination signed range, `SQXTUN` into
  the unsigned range and `UQXTN` caps the unsigned value at the destination maximum, with the same
  B/`T` destination layout as the narrowing shifts.
* `SXTB/UXTB`, `SXTH/UXTH` and `SXTW/UXTW` extend the low half of each active element back to
  the element width and merge inactive elements.
* SVE integer saturation never touches `FPSR.QC`; the differential guest reads `FPSR` after the
  whole integer block (including the new saturating forms) and both engines report zero.

Permute/memory wave semantics (all at the live VL):

* `ZIP1` interleaves the bottom halves of Zn and Zm, `ZIP2` the top halves; `UZP1/UZP2`
  concatenate the even/odd elements of both sources and `TRN1/TRN2` interleave their
  even/odd elements. The predicate permutes apply the same index mapping to the `VL/8`
  predicate bits, then write Pd masked to the live predicate width.
* `BSL` is `(Zdn & Zk) | (Zm & ~Zk)`, `EOR3` is `Zdn ^ Zm ^ Zk` and `BCAX` is
  `Zdn ^ (Zm & ~Zk)`, evaluated on the full 64-bit lanes of the `.D` encoding.
* `REV` reverses the element order of the whole vector; `REVB` byte-swaps each active
  halfword, `REVH` swaps the halfwords inside each active word and `REVW` swaps the words
  inside each active doubleword. All three merge inactive elements.
* `LD1R*` reads one element (or one 16-byte quadword for `LD1RQ*`) only when at least one
  element is active, then broadcasts it to the active lanes and zeroes the inactive ones. The
  address is `Xn + imm * msize` (or `+ imm * 16`).
* `LD2/LD3/LD4` interleave `nregs` consecutive registers, wrapping the register list modulo
  32; inactive elements zero **all** destination registers. The immediate offset is
  `imm * nregs * VL`, and the scalar offset is `Xm << log2(msize)`. A load stages every
  destination register and commits only after all reads succeed, so a fault leaves Z unchanged;
  a store probes every active address before writing, so a fault cannot leave a partial
  architectural store behind.
* Gather/scatter forms use the low `esize` bits of each index lane (zero- or sign-extended
  for the 32-bit `UXTW`/`SXTW` forms) as a byte offset from `Xn`. Loads zero inactive
  lanes, zero- or sign-extend the memory element to `esize` and stage the destination; stores
  probe then write the low `msize` bytes of each active lane.
* `LDFF1*` performs a faulting access for the first active element and non-faulting accesses
  afterwards. A suppressed fault stops the sequence, zeroes the faulted and later destination
  lanes and clears the FFR byte-lane bits from the faulting element onward; the destination is
  committed with the successfully loaded lanes. A fault on the *first* active element is a real
  translation fault. `LDNF1*` uses non-faulting accesses for every element, never traps and
  clears FFR the same way. Inactive elements are zeroed and do not access memory.

FEAT_FAMINMAX and SVE2p1 quadword semantics (all at the live VL):

* `FAMAX/FAMIN` are `FPAbsMax`/`FPAbsMin` from the Arm pseudocode. The two operands are
  compared by absolute value and the winning *absolute* value is written, so the result's
  sign bit is always clear; on an exact tie (including `+0` and `-0`, which both become
  `+0`) the second operand wins. NaNs follow `FPProcessNaNs`: the first signalling NaN
  (operand order) wins over a quiet NaN and is quieted with Invalid Operation raised, a lone
  quiet NaN propagates with its original sign and payload, and `FPCR.DN` replaces either with
  the positive default NaN. `FPCR.{FZ,FZ16}` are ignored for this pair, so denormal inputs and
  results are never flushed and never raise IDC, and no rounding or other exception occurs.
  Inactive elements merge.
* `DUPQ` broadcasts element `index` of each 128-bit source segment to every element of the
  corresponding destination segment; the index is segment-local, so the same slot is
  selected in every segment and nothing ever crosses a segment boundary.
* `EXTQ` builds, for each 128-bit segment, the 32-byte concatenation of the first source
  segment (low) and the second source segment (high) and copies the 16-byte window starting
  at byte `imm`. Because `imm` is a byte index in 0..15, the window always lies inside the
  pair: `#0` leaves the first source unchanged, `#15` gives the last byte of the first
  segment followed by the first fifteen bytes of the second.
* The quadword reductions write element `e` of the 128-bit destination with the reduction
  of element `e` of every 128-bit source segment, applying the predicate at the absolute
  lane index `s * elements_per_segment + e`. Integer ADDQV/ORQV/EORQV start from zero,
  ANDQV from all-ones and the min/max forms from the signed or unsigned extreme, so a
  position with no active lane returns that identity. The floating-point forms use the
  recursive pairwise `FPReduce` tree with `+0.0` (FADDQV), `-infinity` (FMAXQV),
  `+infinity` (FMINQV) and the default NaN (the two max/min-number forms) for inactive
  lanes, and OR their exceptions into FPSR. The 128-bit result goes to `Vd` and to the low
  128 bits of the same Z register, with the upper Z lanes cleared, matching the existing
  reduction contract.
* `ZIPQ1/ZIPQ2` interleave the low/high half of each source segment pair-wise;
  `UZPQ1/UZPQ2` concatenate the even/odd elements of the first segment then the second.
  Both are the byte-granular `ZIP`/`UZP` index mapping applied per segment, so the half
  selection wraps at 128 bits instead of at the vector length.

Integer/predicate wave semantics (all at the live VL):

* `SDOT/UDOT` accumulate destructively into `zda`: the vector form pairs group `4*e + i`
  of both sources, the indexed form takes the second group from the same 128-bit segment as
  `e` (`segmentbase + index`, where `segmentbase = e - e % (128 / esize)`). The four
  products are widened with the selected sign combination and added modulo the accumulator
  width; `SUDOT` multiplies a signed `Zn` by an unsigned `Zm` and `USDOT` the reverse.
* `MATCH/NMATCH` search the 128-bit segment of `Zm` that contains element `e` (not the
  whole vector), set the destination bit when any element matches (resp. none does), zero the
  inactive bits and set NZCV through the architectural `PredTest()`.
* `HISTCNT` writes, for each active `e`, the number of active elements `i <= e` whose
  `Zm[i]` equals `Zn[e]`; inactive destination elements are zero. `HISTSEG` counts, for
  each byte, the matching bytes of the corresponding 128-bit segment of `Zm` (all sixteen
  bytes are considered, and the instruction is unpredicated).
* `COMPACT` copies the active elements to consecutive low elements and zeroes the rest.
* `CNTP` counts elements active in both `Pg` and `Pn`; `INCP` adds the number of true
  elements of `Pn` to `Xdn` with 64-bit wraparound.
* `PFIRST` copies the old `Pdn` and sets the first element that `Pg` activates (leaving the
  other bits alone), then sets NZCV through `PredTest(Pg, result, B)`. `PNEXT` computes
  `LastActiveElement(old Pdn) + 1`, skips elements that `Pv` does not activate, and writes a
  predicate with only that element set (or an empty predicate); it also sets NZCV.
* `BRKA` sets active bits up to and including the first true element of `Pn` and clears the
  rest; `BRKB` excludes that element. The `/M` form passes the inactive bits of the old
  `Pd` through, `/Z` clears them. Neither form touches the flags.
* The predicate logical group zeroes the inactive destination bits; `SEL` takes active bits
  from `Pn` and inactive bits from `Pm`. `NOT` and `MOV` execute as the aliases their
  encodings name.

Floating-point wave semantics (all at the live VL):

* `FADD/FSUB/FMUL/FDIV/FMAX/FMIN/FMAXNM/FMINNM/FABD/FMULX` are destructive and merging:
  active elements compute `Zdn op Zm` and inactive elements keep the old destination. Every
  lane goes through `rox-softfloat`, so FPCR.RMode, FPCR.FZ and FPCR.DN behave exactly as they
  do on the scalar FP and AdvSIMD paths, and the exception flags are OR-ed into FPSR at the
  AArch64 bit positions. QC is never set by a floating-point operation.
* `FABD` is `Abs(a - b)` with a single rounding: the subtraction supplies the NaN and
  infinity behaviour, so a quiet NaN propagates its payload, a signalling NaN is quieted and
  raises Invalid Operation, and `inf - inf` produces the default NaN. (Returning the default
  NaN for every NaN input is wrong: qemu propagates, and the differential pins it.)
* `FMIN/FMAX` propagate NaN operands (signalling NaNs first), `FMINNM/FMAXNM` return the
  numeric operand when exactly one is a quiet NaN, and the zero cases follow the architecture
  (`fmax(+0, -0)` is `+0`, `fmin(+0, -0)` is `-0`).
* `FABS` and `FNEG` are pure sign-bit operations that preserve NaN payloads and raise
  nothing. `FSQRT`, the eight `FRINT*` variants and the conversions all round through the
  softfloat core: `FRINTN/P/M/Z/A` never raise Inexact, `FRINTX/FRINTI` follow FPCR.RMode and
  raise Inexact when the input is not integral.
* `FCVTZS/FCVTZU` round toward zero, saturate into the signed/unsigned element range and raise
  Invalid Operation for a NaN or an out-of-range value; `SCVTF/UCVTF` raise Inexact when the
  integer does not fit exactly.
* `FCVT` between `S` and `D` is a *wide-slot* conversion, not a packed one: the encoded
  element size is the wider format, the predicate is evaluated at that width, and the narrower
  value lives in the low half of each wide slot. The narrowing form converts wide element `e`
  into narrow element `2e` and clears narrow element `2e + 1`; the widening form reads
  narrow element `2e` into wide element `e`. That is what qemu and real hardware do, and
  `sve_fp_tracks_every_vector_length` pins the layout at every length.
* The compare group writes a predicate, never a vector: an element sets its byte-lane bit when
  the governing predicate is active *and* the relation holds, every other destination bit is
  zeroed (Pg/Z), and no NZCV flags are written. The comparisons are the quiet FP compares, so
  only a signalling NaN raises Invalid Operation; `FCMUO` is true when either operand is a NaN
  and `FACGE/FACGT` compare the magnitudes.
* `FMLA/FMLS/FNMLA/FNMLS` compute `Zdn ± Zn*Zm` with the scalar FNMADD/FNMSUB negation
  pattern, and `FMAD/FMSB/FNMAD/FNMSB` compute `±Za ± Zdn*Zm`. All eight merge inactive
  elements and are single-rounding fused operations.
* `FCADD` is `(a - d, b + c)` for `#90` and `(a + d, b - c)` for `#270`, evaluated per
  active element with both halves of the pair read as sources and inactive elements merged; the
  predicate is *per element*, so an odd-only predicate writes only the imaginary lane.
* `FCMLA (vectors)` is one fused multiply-add per element, not a full complex product: the
  rotation selects which half of the `Zn` pair is the multiplicand and which half of the
  `Zm` pair multiplies it (rot 0 uses `Zn.real * Zm`, rot 90 uses
  `i * Zn.imag * Zm`, and the 180/270 forms negate those), so a complex multiply is the sum
  of the `#0` and `#90` forms. That matches qemu's SVE helper and qemu's AdvSIMD FCMLA
  element for element; the differential guest exercises all four rotations and the per-element
  predicate rule. Like `FCADD` it is merging and reads both halves of each pair.
* `FRECPE/FRSQRTE` are the softfloat estimates (8-bit accuracy, not correctly rounded).
  `FRECPS` is `2.0 - a*b` and `FRSQRTS` is `(3.0 - a*b) / 2.0`, both with the multiply
  fused; an infinity multiplied by a zero is treated as a zero product, giving exactly 2.0 or
  1.5 with no Invalid Operation, which the differential pins.
* `FDUP/FCPY` expand the 8-bit immediate with the architectural VFPExpandImm rule (the same
  helper the scalar `FMOV` uses) and either write every element or merge inactive ones.

Half precision and the remaining FP group (all at the live VL):

* Half precision lives in `rox-softfloat::F16`, built on the same integer core as F32/F64, so
  its rounding, NaN, infinity and subnormal rules are identical and every SVE `H` lane is
  correctly rounded. `FPCR.FZ16` (bit 19), not `FPCR.FZ`, controls half-precision flushing:
  `FpEnv` carries both bits and `Format::F16` selects FZ16 for input flushing (IDC) and for
  tiny-result flushing (UFC). There is no FRECPE/FRSQRTE for binary16 in the architecture, so
  `F16` deliberately has no estimate methods and the H-sized estimate encodings stay
  unallocated. FCVT between any two of the three formats is exact when widening and correctly
  rounded when narrowing.
* `FCVT` accepts H<->S, H<->D and S<->D. The encoded element size is the wider format and the
  narrowing forms write narrow element `2e` and clear `2e + 1`. `FCVTNT` writes only the
  odd element `2e + 1` of each wide slot and `FCVTLT` reads only that odd element, which is
  the pairing BF16/FP16 packing code uses. `FCVTX` is the fixed D-to-S round-to-odd
  conversion: `RoundingMode::Odd` truncates and then forces the low bit when the result is
  inexact, raising Inexact (and Underflow for a tiny truncated value), with the Arm
  overflow-to-max-finite rule. `FCVTXN` does not exist in SVE and stays unallocated.
* `BFCVT/BFCVTNT` convert binary32 to BFloat16 with round-to-nearest-even. The softfloat core
  models BF16 as an 8/7 interchange format (`Format::BF16`), so NaN quieting, overflow and
  subnormal behaviour come from the shared rounding path. The architecture defines the
  instruction as RNE only, so FPCR.RMode is ignored; qemu 8.2 passes the dynamic rounding mode
  through instead, which the differential does not exercise because both sides run RNE.
* `FADDA` accumulates through the scalar register in ascending element order, one rounding per
  element. It is the only ordered floating-point reduction implemented.
* `FTMAD` computes `Zn * |Zm| + coefficient` with one fused rounding, selecting the 16-entry
  coefficient table by `imm3` and by the sign of Zm (the +8 half of the table). `FEXPA`
  rebuilds a value from the architectural exponential table and the source exponent (5/5 bits
  for H, 6/8 for S, 6/11 for D); `FTSSEL` substitutes 1.0 when selector bit 0 is set and
  flips the sign for bit 1; `FTSMUL` squares the first source and takes the sign from the
  second source's bit 0, keeping a NaN result's own sign. All four are unpredicated.
* `FLOGB` writes the base-2 logarithm of the magnitude as a signed integer of the element
  size: the unbiased exponent for normals, `-bias - clz(fraction)` for subnormals, the
  integer maximum for infinity, and the integer minimum with Invalid Operation for NaN and
  zero (and for a subnormal flushed by FPCR.FZ/FZ16, which also raises IDC).
* `FCMLA` by element is unpredicated and performs one fused multiply-add per element. The
  index addresses a pair inside each 128-bit segment, not the whole vector, and only H and S
  are allocated (there is no double form). As with `FCMLA` vectors, a full complex product is
  the sum of the `#0` and `#90` forms.
* `ADCLB/ADCLT` are the complex add-with-carry forms: the single form adds the low 32-bit half
  of each 64-bit group to the selected half of Zn plus bit 0 of the following element of Zm,
  then writes the full 33-bit result back into the group; the double form does the same on
  64-bit elements inside each 128-bit pair. Their size field is `00` for S and `01` for D,
  not the usual `10`/`11`, so they are decoded before the generic size gate.
* `SQRDMLAH/SQRDMLSH` treat the elements as signed two's-complement integers, compute
  `A + Round(±2*N*M)` at high half with saturation, and set FPSR.QC when any lane saturates.
  qemu 8.2 discards the saturation flag for the SVE forms, so the differential clears FPSR
  before its exception blocks; the architectural QC behaviour is pinned by
  `sve_sqrdmlah_saturates_and_sets_qc`.
* The fused multiply-add NaN priority was corrected in this wave: a fused operation's NaNs are
  ordered (addend, multiplicand, multiplier), so a NaN addend wins over a NaN product, and
  `inf * 0` with a quiet NaN addend is Invalid Operation with the default NaN. This also
  applies to the scalar FMADD/FMSUB/FNMADD/FNMSUB path.

The final SVE2 surface wave executes as follows:

* `FMLALB/T` and `FMLSLB/T` widen the selected half of each source pair exactly to single
  precision and perform one fused multiply-add; the `S` forms negate the first source first.
  The indexed forms select one half per 128-bit segment (`2 * segmentbase + index`).
* `FDOT` computes the fused two-way sum of products and then adds the accumulator (one
  rounding for the dot, one for the accumulate). `BFDOT/BFMMLA` use the non-EBF16 model:
  unfused products, round-to-odd intermediate sums, flush-to-zero and default NaN, with no
  FPSR update. `FMMLA .S/.D` rounds each product, the pair sum and the accumulator add;
  the widening H-to-S form uses two fused 2-way pair sums. `FMMLA .D` is UNDEFINED below
  VL 256 and T0 raises `Trap::Undefined` rather than executing on a partial segment.
* `BRKPA/BRKPB` apply the architecture's `LastActive` gate on the first source and include
  (PA) or exclude (PB) the first active true element of the second source; `BRKN/BRKNS`
  preserve `Pdm` only when the gate holds and zero it otherwise, with `BRKNS` setting NZCV
  through `PredTest` over the whole predicate.
* Reductions use the architectural identities for inactive lanes and write the SIMD&FP scalar
  destination. `SADDV/UADDV` write 64 bits; the others write one element. Because
  `CpuState` keeps the V and Z views separate, T0 publishes the scalar result into both (the
  low 128 bits of Z, with the architectural upper Z bits zeroed). Floating-point reductions
  use the recursive pairwise tree with `±Inf` as the inactive identity, so NaN propagation and
  `-0` ordering match qemu. `SADALP/UADALP` truncate each half-width pair sum to the
  destination width and wrap the accumulation.
* `LDNT1/STNT1` share the `LD1/ST1` execution path (loads zero inactive elements and stage
  the whole destination; stores probe before writing), differing only in the non-temporal
  hint. `PRF*` is a no-op hint in T0: it never faults and never changes architectural state.

FEAT_FP8/FPMR execution (all at the live VL):

* `F1CVT/F2CVT` read the low byte of every 16-bit element, decode it as E5M2 or E4M3 from
  FPMR.F8S1 resp. F8S2, multiply the value by `2^-LSCALE` (`2^-LSCALE2` for the second
  source, low four bits at H destinations) and round once to binary16. `BF1CVT/BF2CVT`
  round once to BFloat16 with the same scale. Every finite E5M2/E4M3 value is exact in
  binary16/32, so an unscaled conversion raises nothing; a scaled subnormal result raises
  Underflow with Inexact and a scaled overflow raises Overflow with Inexact. The source NaN
  becomes the destination default NaN (with Invalid Operation for an E5M2 signalling NaN or
  any E4M3 NaN), infinity keeps its sign, and zero keeps its sign. An unsupported
  F8S1/F8S2 field behaves as a signalling NaN.
* `FCVTN/FCVTNB/FCVTNT/BFCVTN` convert binary16/BFloat16 pairs or binary32 pairs to the FP8
  format selected by FPMR.F8D, multiply the value by `2^NSCALE` (signed 5 bits from a
  half-precision source, signed 8 bits from a single-precision source) and follow
  `FPConvertFP8`/FP8Round exactly: round to nearest even, flush is disabled, Underflow is
  detected before rounding and raised with Inexact, and overflow raises Overflow with
  Inexact. FPMR.OSC selects the overflow result: zero produces the format's infinity
  encoding and one produces the maximum normal. E4M3 has no infinity, so its "infinity"
  encoding is the all-ones NaN pattern `0x7f` and its maximum normal is `0x7e`; the E5M2
  infinity is `0x7c` and its maximum normal `0x7b`. A NaN source produces the destination
  default NaN with Invalid Operation only for a signalling source; an infinity source is
  mapped by OSC without an exception. `FCVTNB` writes the even bytes of each 32-bit group
  and zeroes the odd bytes, `FCVTNT` writes the odd bytes and leaves the even bytes
  unchanged, and FCVTN/BFCVTN interleave the two sources.
* `FDOT` (2-way binary16 and 4-way binary32), `FMLALB/FMLALT` and
  `FMLALLBB/BT/TB/TT` decode their two byte sources with F8S1/F8S2, compute the exact
  products, scale the sum of products by `2^-LSCALE` (low four bits at a binary16
  destination, all seven at binary32) and add the binary16/binary32 addend in a common
  fixed-point exponent before one RNE rounding. The addend is not scaled. The vector forms
  read the same container byte from both sources (offset 0/1 for the 16-bit FMLALB/T
  containers and 0..3 for the 32-bit FMLALL containers). The indexed forms are asymmetric:
  the first source still reads the container byte selected by the encoding, while the second
  source reads the element at `index` inside the corresponding 128-bit segment, so the two
  bytes are independent. `FDOT`'s indexed forms index the 16-bit pair (2-way) or the 32-bit
  group (4-way) within each segment. The accumulator
  aligns at most 100 bits below the largest term with a sticky bit below that, so the full
  binary32/E5M2 exponent spread fits an `i128` without losing ties. FPMR.OSM selects
  saturation to the destination maximum on overflow instead of infinity. These instructions
  run `FP8DotAddFP`/`FP8MulAddFP` with `fpexc = FALSE`: NaN operands (including E4M3's
  signalling all-ones byte) and zero-times-infinity produce the default NaN, and overflow,
  underflow or inexact results do not update FPSR.
* `EXPAND` copies consecutive source elements to the active destination elements in
  increasing element order and zeroes every inactive destination element; it is independent
  of FPMR and runs at every VL.
* `LUTI6` builds the 512-bit (8-bit form) or 1024-bit (16-bit form) table from the low
  256 or 512 bits of `Zn` followed by the same bits of `Zn+1` (wrapping modulo 32), reads
  six-bit indices from the bottom three quarters of `Zm`, and selects one 8- or 16-bit
  element. Both forms hold 32 elements per table register and 64 indexed elements in total.
  The 16-bit form's `i1` starts its index window at element `elements * i1`.  An execution at VL below 256 (8-bit) or 512 (16-bit)
  is UNDEFINED, matching the architecture's minimum-length requirement.
* `FRECPX` copies the sign, inverts the exponent field and zeroes the fraction; a zero
  exponent (zero or denormal) becomes the largest exponent below infinity. NaN inputs go
  through `FPProcessNaN` (quieting, FPCR.DN and Invalid Operation for a signalling NaN).
  The /Z class zeroes inactive destination elements. `FCVTX`/`FCVTXNT` and `FLOGB` gained
  their FEAT_SVE2p2 /Z classes: FCVTX writes only the even half element, FCVTXNT only the
  odd one (and zeroes the rest under /Z), and FLOGB's /Z form zeroes inactive elements while
  its merging form retains them.

The completed FEAT_SVE2p2 /Z class and FEAT_SVE_B16B16 execute at every VL:

* `SXTB/UXTB/SXTH/UXTH/SXTW/UXTW` extend the low `source` bits (B, H or W as encoded by
  the opcode, not necessarily `size.narrow()`) and sign- or zero-extend them to the
  destination width. The /Z class zeroes inactive elements; the merging class keeps them.
  This also fixes the earlier merging decode, which had inferred the source width from the
  destination and therefore executed SXTH .S / SXTW .D as .H-to-.S / .S-to-.D extensions.
* `FCVTZS/FCVTZU` encode the floating-point source width and the integer destination
  width independently. The architectural element is the larger of the two: the source
  occupies the low bits of the container, `FPToFixed` rounds toward zero with saturation,
  and the integer result is sign- or zero-extended back into the container
  (`Extend{esize}(res, unsigned)`). The /Z class zeroes inactive containers. The
  `FSQRT`, `BFCVT` and top-conversion /Z forms reuse the existing unary paths and zero
  their inactive elements.
* FEAT_SVE_B16B16 evaluates each operation on the exact BFloat16 operands and rounds once to
  BFloat16. ADD/SUB/MUL and BFMLA/BFMLS evaluate in binary32 with round-to-odd and then
  narrow with the real FPCR rounding mode, which is the double-rounding-safe composition for
  a format eight bits narrower than binary32; MAX/MIN/MAXNM/MINNM select between the exact
  operands. `FPCR.FZ` flushes BFloat16 subnormals, `FPCR.DN` produces the default NaN,
  a signalling NaN raises Invalid Operation, overflow raises Overflow with Inexact (to
  infinity under RNE/R+ and to the maximum finite under RZ/R- where the sign demands), and
  a tiny inexact result raises Underflow with Inexact. Inactive lanes merge. Exception
  flags accumulate in FPSR exactly once per element.

## 5. Tests

* `crates/rox-a64/src/decode.rs`: encoding tests for every family, rejection tests, and a
  NEON-unaffected test. The SVE2 cases pin the assembler words for every new op, the
  `tsize:imm3` shift decoding and the reserved `tsize == 0` rejection. The second wave adds
  `sve_compare_with_immediate_and_zero`, `sve2_unpredicated_minmax_immediate`,
  `sve2_halving_subtract_and_multiply_add`, `sve2_long_arithmetic_and_multiplies`,
  `sve2_long_shifts` (including the unallocated byte-destination widening and D-destination
  narrowing forms) and `sve2_extend_narrow`.
* `crates/rox-a64/src/disasm.rs`: rendering tests for every new variant.
* `crates/rox-state/src/lib.rs`: FFR/P/Z reset, lane round trips at every width and at the
  maximum VL, every ZCR_EL1.LEN value 0..15, `set_vl_bits` range/step rejection, full-width
  predicate and FFR masking at 2048 and 128 bits, and the layout table (9600 bytes, 256-byte
  ZReg, 32-byte PReg).
* `crates/rox-sem/src/lib.rs`: `sve_signed`, `sve_sat_add`, `sve_sat_sub`,
  `sve_sat_abs`, `sve_sat_neg`, `sve_hadd`, `sve_dmulh`, `sve_abs_diff`, `sve_rhadd`
  and `lane_mask` boundary tests (signed/unsigned saturation, the `INT_MIN`/`INT_MAX`
  difference, negative rounding and the D doubling-multiply saturation).
* `crates/rox-interp/src/sve_tests.rs`: hand-encoded vectors for every Op, active/inactive
  lanes at all four widths, SEL/MOV/MOVPRFX merging and zeroing, DUP, CNT, all scalar patterns,
  ADD/SUB immediate, signed/unsigned WHILE boundaries at 32 and 64 bits (including wraparound),
  PTEST flag images, FFR accessors, PTRUE/PFALSE patterns, LD1/ST1 tail masking, immediate and
  register addressing, widening LD1B, SP base and a fault-atomicity test. The SVE2 tests add
  signed/unsigned max/min boundaries with inactive-lane merging, wrapping MUL at every width,
  SABD/UABD at `INT_MIN`/`INT_MAX`, signed SRHADD rounding, `ABS/NEG` of the minimum
  element, SQADD/UQADD saturation at both ends plus the `FPSR`-unchanged check, predicated
  shift boundaries (LSL `esize-1`, LSR/ASR `esize`) and merge, and unpredicated
  LSL/LSR/ASR/SRI/SLI including `SLI #0`, `SRI #esize`, and D `SLI #63`. The second wave adds
  `sve_compare_with_immediate_boundaries` (all six relations, a signed immediate and inactive-bit
  zeroing), `sve2_minmax_immediate_boundaries`, `sve2_halving_subtract_and_rounding_hadd`,
  `sve2_mla_mls_mad_merge_and_wrap`, `sve2_widening_long_forms_bottom_and_top`,
  `sve2_shift_left_long_bottom_and_top`, `sve2_narrowing_shift_layout_and_saturation`
  (B zeroing, T merge, sign/unsigned saturation and rounding of a negative value),
  `sve2_narrowing_extract_layout_and_saturation` and `sve2_extend_narrow_merge`. The later wave
  adds hand-encoded tests for SQSUB/UQSUB and SHADD/UHADD boundaries and merging, SQABS/SQNEG
  at `INT_MIN`, SQDMULH/SQRDMULH at every width (including the D rounding boundary), variable
  shifts with amounts 0, `esize-1`, `esize` and larger at B/H/S/D, every compare kind with a
  partial governing predicate and zeroed inactive bits, the CMLT/CMLE swapped-source aliases,
  and TBL single/two-register tables at every size including out-of-range indices and the
  `{Z31, Z0}` wraparound. The multi-VL wave adds `sve_ops_track_every_vector_length`
  (PTRUE, ADD immediate, INDEX, WHILELT, `MUL VL` LD1B and TBL at 128/256/512/1024/2048),
  `sve2_long_forms_track_every_vector_length` (SADDLB and SHRNB halves) and
  `sve2_narrowing_extracts_track_every_vector_length` (UQXTNB/T lane layout and saturation at
  every length). Each test also checks that the lane just past the current VL is untouched.
  The final surface wave adds `sve_fmlal_and_fmlsl_widen_and_accumulate`,
  `sve_fp_dot_and_matrix_forms`, `sve_brkpa_brkpb_brkn_brkns`,
  `sve_integer_and_fp_reductions` and `sve_nontemporal_load_store_and_prefetch` (including a
  wild-address prefetch and the VL-scaled immediate store). The FEAT_SVE2 rounding wave adds
  `sve2_rounding_shift_right_rounds_and_merges`, `sve2_rounding_shift_accumulate_adds_and_wraps`,
  `sve2_bottom_top_widening_add_and_subtract` and
  `sve2_rounding_shifts_and_bottom_top_forms_track_every_vector_length`, plus the
  binutils-encoded `sve2_rounding_shifts_and_bottom_top_widening` decode test in rox-a64.
* `crates/rox-difftest/tests/sve_differential.rs`: six guests compared byte for byte against
  qemu at VL=256 (stdout and exit status), plus the multi-VL sweeps described after the list.
  The final surface wave adds four generated multi-VL guests
  (`sve2_fp_mla_long`, `sve2_fp_matrix`, `sve-reduce`, `sve-nontemporal`), all compared at
  128/256/512/1024/2048. `FDOT` and the widening `FMMLA` are absent from the qemu guests
  because qemu 8.2 does not implement FEAT_SVE2p1 / FEAT_SVE_F16F32MM; those forms are pinned
  by hand-encoded unit tests instead. The rounding wave adds the `sve2-rounding-bt` guest
  (SRSHR at all four widths plus a masked merging block, SRSRA at all four widths, and
  SADDLBT/SSUBLBT for each destination width), compared at 128/256/512/1024/2048, and the
  hosted `glibc_sve2_ifunc_smoke_matches_under_rox_and_qemu` test: a program built with
  `-march=armv8-a+sve2` whose own IFUNC resolver reads `AT_HWCAP2` must select the SRSHR
  kernel under both engines once HWCAP2_SVE2 is advertised. Both runs are pinned to VL=512
  (the kernel moves eight 64-bit values in one vector), must report `ifunc=1`, and must return
  the same checksum.
  1. a hand-written freestanding guest: a `whilelt` tail-masked `add` loop plus
     pattern/FFR/PTEST/CNT/MOVPRFX/LD1B exercises, assembled with `-march=armv8-a+sve`;
  2. a compiler-generated guest: a plain C `c[i] = a[i] + b[i]` loop compiled at
     `-O3 -march=armv8-a+sve`, which gcc vectorises to `cntw`, `whilelo`, `ld1w`,
     unpredicated `add` and `st1w`;
  3. a hand-encoded `INDEX` + vector `INC/DEC` guest covering every operand shape and the
     H/S/D pattern/mul forms;
  4. a hosted guest that calls the real glibc `memcpy` on a 1 MiB buffer and an overlapping
     `memmove`, then prints two 64-bit hashes. The test compares rox against three qemu CPU
     models, which select three different glibc implementations at VL=256: `max` (MOPS,
     `cpyfp/cpyfm/cpyfe`), `neoverse-v1` (`__memcpy_sve`, single-register `LD1B`/`ST1B`)
     and `a64fx` (`__memcpy_a64fx`, the eight-way unrolled single-register loop). rox's SVE
     persona does not advertise MOPS, so its glibc resolves to `__memcpy_sve`; all four runs
     must produce identical hashes.
  5. a hand-written SVE2 integer guest assembled with `-march=armv8-a+sve2`. For each of
     B/H/S/D it runs the whole integer subset with a partial predicate (SMAX/SMIN/UMAX/UMIN/
     MUL/SABD/UABD/SRHADD/SHADD/UHADD/SHSUB/UHSUB/URHADD, `UQADD`/`UQSUB` all-active,
     ABS/NEG/SQABS/SQNEG with an `INDEX`-seeded destination, LSL/LSR/ASR/SRI/SLI at the
     element-width boundaries, unpredicated SQDMULH/SQRDMULH, vector shifts by register, all five
     register-compare mnemonics including the CMLT/CMLE aliases, single/two-register TBL, the
     six compare-with-immediate/zero forms with `#0`, `#-5`, `#7`, `#-16` and `#15`, the
     four `SMAX/SMIN/UMAX/UMIN` immediate forms, `MLA/MLS/MAD` and `SXTB/UXTB`-family
     extension), dumping 58 vectors at B and 60 at H/S/D plus FPSR. On top of that it runs every long form
     at each (source, destination) pair: the widening arithmetic/multiply/accumulate forms with
     both B and T, `SSHLL/USHLL` at the bottom, middle and top of the shift range, the seven
     narrowing shift mnemonics at shifts 1, 2 and the full source width with the destination
     pre-seeded so the B zeroing and T merge are both visible, and the three narrowing extracts
     with both halves. The data covers `INT_MIN`/`INT_MAX`, unsigned saturation, signed
     rounding, shift amounts at and beyond the element width, table out-of-range indices and
     two-register table wraparound: 484 dump blocks, 15496 bytes at VL=256, must match qemu
     exactly. Each block stores `cntb` bytes and advances by `cntb`, so the guest runs at
     every vector length; the expected length is derived from the generated block count
     (`blocks * VL + 8`), so it cannot drift away from the guest.
  6. a compiler-generated SVE2 guest: a plain C max-then-multiply loop at
     `-O3 -march=armv8-a+sve2` that gcc vectorises to `whilelo`, `ld1w`, `smax`,
     `mul` and `st1w`.

Two additional gates sweep all five architectural lengths. They assemble a freestanding guest
once and run it under qemu with `sve-default-vector-length` 16, 32, 64, 128 and 256 bytes, then
run the same ELF through T0 with `CpuState::set_vl_bits` selecting the same VL:

7. `vl_agnostic_guest_matches_qemu_at_every_vector_length` uses a purpose-built guest whose
   header records `cntb`/`cntw`/`cntd` and an `INCW` scalar result, followed by
   VL-sized blocks for PTRUE patterns, WHILELT/WHILELE, PTEST flags, FFR, INDEX, INC/DEC,
   ADD/SUB immediate, SEL, MOVPRFX, `MUL VL` addressing, TBL and SMAX/MUL. It also calls
   `prctl(PR_SVE_SET_VL, cntb)` inside the guest, so the prctl path is exercised even though
   the state selection in this harness is direct.
8. `sve2_integer_guest_matches_qemu_at_every_vector_length` runs the full SVE2 integer guest
   from item 5 at 128/256/512/1024 bits. At 2048 it runs a variant without `UQXTN`: qemu
   8.2.2 writes zero for both UQXTNB and UQXTNT at VL=2048 (SQXTN and SQXTUN stay correct),
   which is a qemu bug, not the architecture. rox's architectural UQXTN behaviour at 2048 is
   pinned by `sve2_narrowing_extracts_track_every_vector_length` in rox-interp instead.

The FP16 wave adds two more test surfaces:

* `crates/rox-softfloat/src/tests.rs`: exhaustive classification over all 65536 binary16
  encodings, widening/round-trip exactness for every finite value, a standalone
  binary64-to-binary16 rounding reference that checks every narrowing mode, random
  add/sub/mul/div/sqrt against binary64 reference results with the overflow, underflow and
  inexact flags, plus hand-picked NaN/infinity/subnormal/rounding boundaries, FZ16-versus-FZ
  separation and the BF16 and round-to-odd conversion paths.
* `crates/rox-difftest/tests/sve_differential.rs`:
  `sve_fp16_and_remaining_group_matches_qemu_at_every_vector_length` assembles one
  freestanding guest with `-march=armv8-a+sve2+bf16` and compares it byte for byte against
  qemu at 128/256/512/1024/2048 bits. It covers every `H`-sized arithmetic, unary, compare,
  FMA, complex and integer-conversion form; FCVT in all six directions; BFCVT/BFCVTNT,
  FCVTNT/FCVTLT and FCVTX; the FDUP/FCPY half immediates; FADDA (all three sizes),
  FTMAD (all eight immediates), FEXPA/FTSSEL/FTSMUL/FLOGB (H/S/D), FCMLA by element (all four
  indices and rotations, H and S), SQRDMLAH/SQRDMLSH (H/S/D) and ADCLB/ADCLT (S/D); and
  sixteen single-lane exception blocks plus the FPCR.FZ16 result-flush block, each dumping
  the vector and the resulting FPSR. The guest writes 123 vector-sized blocks and 19 FPSR
  words, so the expected length follows the live VL.
* `crates/rox-interp/src/sve_tests.rs`: hand-encoded tests pin the H-sized arithmetic and
  NaN/flush behaviour, FMLA/compare, BFCVT/BFCVTNT rounding and odd-half layout, FCVTX
  round-to-odd, FLOGB's integer edge cases and FZ16 interaction, FADDA's element order,
  FTMAD's coefficient selection, the FEXPA/FTSSEL tables, SQRDMLAH saturation with FPSR.QC,
  and the ADCLB/ADCLT carry layout.

The FEAT_FAMINMAX + SVE2p1 quadword wave adds:

* `crates/rox-a64/src/decode.rs`: `sve2p1_quad_permutes_and_faminmax` pins the LLVM
  18.1.3 (+faminmax/+sve2p1) words for all three FAMAX/FAMIN sizes, DUPQ at every size and
  in-segment index, EXTQ at immediates 0/1/7/15, all four quadword permutes at every size,
  the `tsz == 0` DUPQ rejection and the size-00 FAMAX/FAMIN rejection.
* `crates/rox-a64/src/disasm.rs`: `renders_sve2p1_quad_and_faminmax` pins the preferred
  spelling, including `famin z0.h, p0/m, z0.h, z1.h`, `dupq z0.s, z1.s[1]`,
  `extq z7.b, z7.b, z8.b, #7` and `uzpq2 z0.d, z1.d, z2.d`.
* `crates/rox-interp/src/sve_tests.rs`: `sve_fp_abs_minmax_compares_magnitudes` covers the
  magnitude selection, the tie rule, the cleared sign of `-0`, infinities, merging, quiet
  and signalling NaN handling with IOC, FPCR.DN, the absence of IDC under FPCR.FZ with a
  subnormal operand, and H/S/D selection; `sve2p1_quad_permutes_are_segment_local` pins
  DUPQ's segment-local broadcast at .B and .D, EXTQ's 32-byte pair window for every
  immediate 0..15, and the exact ZIPQ/UZPQ lane layout at .S where a byte-granular ZIP would
  differ; `sve2p1_quad_ops_track_every_vector_length` repeats DUPQ, EXTQ and ZIPQ1 at
  128/256/512/1024/2048 bits and checks the lane just past the live VL.
  The reduction slice adds `sve2p1_quad_reductions` in rox-a64 (all 13 encodings, the
  floating-point size-00 rejection and the unchanged SADDV decoding),
  `renders_sve2p1_quad_reductions`, `sve2p1_quad_reductions_reduce_across_segments`
  (ADDQV/ANDQV/UMAXQV/SMAXQV/UMINQV identities and merges, FADDQV, FMAXQV's `-infinity`
  identity and FMAXNMQV's default NaN, plus the cleared upper Z lanes) and
  `sve2p1_quad_reductions_track_every_vector_length` (ADDQV .B and FADDQV .H at all five
  lengths). No differential guest exists for these forms either: qemu 8.2.2 raises SIGILL
  for all of them.

The completed SVE2.1 wave adds one test block per slice, all on LLVM 18.1.3 words and the
Arm ARM 2025-12 pseudocode (qemu 8.2.2 raises SIGILL for every form):

* `sve2p1_clamp_permute_narrow_and_bfmlsl`, `renders_sve2p1_clamp_permute_narrow_and_bfmlsl`
  and `sve2p1_clamp_and_revd`, `sve2p1_cvtn_interleaves_and_saturates`,
  `sve2p1_pair_narrowing_shifts` and `sve2p1_tblq_psel_and_bfmlsl`: SCLAMP/UCLAMP/FCLAMP,
  REVD, the three pair converts, the three pair narrowing shifts,
  segment-local TBLQ/TBXQ, PSEL and the vector/indexed BFMLSLB/T.
* `sve2p1_pmov_and_pext`, `renders_sve2p1_pmov_and_pext`, `sve2p1_pmov_moves_bit_planes`
  and `sve2p1_pext_extracts_counter_portions`: both PMOV directions at every size and the
  one/two-destination PEXT portions, including the counter complement and stride rules.
* `sve2p1_predicate_counter_forms`, `renders_sve2p1_predicate_counter_forms` and
  `sve2p1_ptrue_cntp_and_while_counters`: PTRUE/CNTP counter values, and the WHILE pair and
  counter prefixes/suffixes with PredCountTest NZCV.
* `sve2p1_quad_structure_accesses`, `renders_sve2p1_quad_structure_accesses` and
  `sve2p1_quad_structure_loads_and_stores`: LD2Q-LD4Q/ST2Q-ST4Q at both addressing modes,
  including the register wrap and inactive-lane zeroing.
* `sve2p1_consecutive_register_ld1_st1` (decode, disassemble and execute): the 2/4-register
  `LD1B/H/W/D`/`ST1B/H/W/D` forms with the PN counter mask and a 300-element live prefix.
* `sve2p1_q_element_and_gather_forms` and `renders_sve2p1_q_element_and_gather_forms`:
  `LD1W/LD1D/ST1W/ST1D` .Q and the vector-base `LD1Q/ST1Q` gather/scatter.
* `sve2p1_two_way_dot_products` (decode, disassemble and execute) plus
  `sve2p1_full_surface_encoding_audit`: the two-way SDOT/UDOT vector/indexed forms and the
  99-word encoding audit covering every SVE2.1 class.

The permute/memory wave adds:

* `crates/rox-a64/src/decode.rs`: `sve2_permute_and_memory` pins the assembler words for the
  vector and predicate permutes, BSL/EOR3/BCAX, REV/REVB/REVH/REVW, the sign-extending
  contiguous loads, LD1R/LD1RQ, LD2-4/ST2-4, gather/scatter and LDFF1/LDNF1.
* `crates/rox-a64/src/disasm.rs`: `renders_sve2_permute_and_memory` pins the disassembly
  spelling for the same families.
* `crates/rox-interp/src/sve_tests.rs`: `sve2_vector_permutes`, `sve2_predicate_permutes_and_rev`,
  `sve2_bitwise_ternary`, `sve2_structure_loads_and_stores`, `sve2_ld1r_and_quad_replicate`,
  `sve2_gather_and_scatter`, `sve2_sign_extending_contiguous_loads` and
  `sve2_first_fault_and_non_fault_loads`. The last one covers a first-fault boundary against a
  `FlatMemory` end (successfully loaded lanes, FFR prefix, zeroed faulted lanes), a real fault
  on the first active element, and the non-fault suppression path.
* `crates/rox-difftest/tests/sve_differential.rs`: the new
  `sve2_permute_memory_guest_matches_qemu_at_every_vector_length` guest runs every family
  above (87 VL-sized dump blocks) and compares rox byte for byte against qemu at 128, 256, 512,
  1024 and 2048 bits. The guest covers vector and predicate permutes at all sizes, the bitwise
  ternary group, REV/REVB/REVH/REVW, sign-extending contiguous loads, all eight broadcast
  forms, LD2/LD3/LD4 and ST2/ST3/ST4 (including an immediate-offset form), gather/scatter with
  UXTW, SXTW and 64-bit indices, and successful LDFF1/LDNF1 loads (including the FFR dump).
  Faulting first-fault/non-fault paths are pinned by the rox-interp unit test instead of the
  freestanding guest, because the guest syscall harness does not service `mmap`.

The integer/predicate wave adds:

* `crates/rox-a64/src/decode.rs`: `sve_dot_products` (every vector/indexed shape, the two
  mixed-sign forms and the unallocated combinations), `sve2_match_hist_and_compact` (including
  the `.B`/`.H` `COMPACT` rejection and the tightened `REV` mask) and `sve_predicate_ops`
  (`CNTP` at three sizes, `INCP`, `PFIRST`, `PNEXT`, `BRKA/BRKB` with both qualifiers, the
  whole logical group, the `MOV`/`NOT` aliases and the two spare logical opcodes).
* `crates/rox-a64/src/disasm.rs`: `renders_sve_dot_products`, `renders_sve2_match_hist_and_compact`
  and `renders_sve_predicate_ops`, which pin the assembler's preferred spelling including the
  `mov p5.b, p9.b`, `mov p5.b, p3/z, p9.b` and `not p5.b, p3/z, p9.b` aliases.
* `crates/rox-interp/src/sve_tests.rs`: `sve_dot_products_vector_and_indexed` (signed and
  unsigned dot products at both accumulator widths, the segment-local indexed group, the mixed
  signs and the untouched lane past the VL), `sve_dot_indexed_doubleword_tracks_every_vector_length`
  (the architectural indexed `.D` result at 128/256/512/1024/2048), `sve2_match_and_nmatch_segments`
  (segment locality, inactive-bit zeroing, the NZCV image), `sve2_histcnt_prefix_and_predicate`,
  `sve2_histseg_segments`, `sve_compact_packs_active_elements`,
  `sve_predicate_logical_and_sel`, `sve_cntp_and_incp`, `sve_pfirst_and_pnext` and
  `sve_brka_and_brkb` (both qualifiers, partial governing predicates and an empty `Pn`).
* `crates/rox-difftest/tests/sve_differential.rs`:
  `sve2_predicate_dot_guest_matches_qemu_at_every_vector_length` runs one freestanding guest
  with 78 VL-sized dump blocks at 128/256 bits (every dot form, MATCH/NMATCH with their NZCV
  images, HISTCNT/HISTSEG, COMPACT, CNTP/INCP at all four sizes, PFIRST/PNEXT, BRKA/BRKB and the
  predicate logicals) and a second variant without the two `SDOT/UDOT Zda.D, Zm.H[imm]` blocks
  at 512/1024/2048 bits, because qemu 8.2.2 miscomputes that form's 128-bit segment index above
  a 256-bit vector length (see section 6). rox's architectural result for it at every length is
  pinned by the rox-interp multi-VL test.


The floating-point wave adds:

* `crates/rox-a64/src/decode.rs`: `sve_floating_point` pins every FP opcode class (the ten
  predicated binary operations, the ten unary forms, both `FCVT` directions, the four integer
  conversions, the eight fused multiply-add variants with their swapped field meaning, the three
  unpredicated forms, all seven register-compare relations plus the two swapped-source aliases,
  the six `#0.0` forms, all four rotations of `FCADD` and `FCMLA`, the estimates and the
  immediates), every H-sized form added by the FP16 wave, and the rejection cases: a `B`-sized
  word, an H-sized `FRECPE`/`FRECPS` (there is no half-precision estimate), a conversion whose
  repeated size contradicts bits 23:22, and the unallocated `FACGT` and FCMLA rotation
  encodings.
* `crates/rox-a64/src/disasm.rs`: `renders_sve_floating_point` pins the assembler's preferred
  spelling for the same set, including `fcvt z0.s, p1/m, z2.d` versus `fcvt z0.d, p1/m, z2.s`
  and the `fdup`/`fcpy` immediate forms.
* `crates/rox-interp/src/sve_tests.rs`: nine hand-encoded tests.
  `sve_fp_binary_arithmetic_merges` covers partial-predicate merging at S and D, the
  `FMAXNM`/`FMIN` NaN and zero rules, `FABD` payload propagation and `FMULX`;
  `sve_fp_unary_rounding_and_merging` all five fixed rounding modes, `FRINTX/FRINTI` under
  `FPCR.RMode` with the Inexact flag, `FSQRT` of a negative value and the bit-exact
  `FABS/FNEG`; `sve_fp_convert_layout_and_saturation` the wide-slot `FCVT` layout in both
  directions (including the cleared high half and the merged inactive slots), the saturating
  conversions and `SCVTF/UCVTF` at `INT_MIN`/`UINT_MAX`;
  `sve_fp_fma_family_forms` all eight fused forms and the non-destructive Zn of `FMLA`;
  `sve_fp_compare_kinds` derives its expectations from the same inputs for the seven register
  relations and the six zero forms and checks that inactive destination bits are cleared;
  `sve_fp_complex_forms` all four rotations of both complex instructions plus the per-element
  predicate rule (odd-only and even-only predicates); `sve_fp_estimates_steps_and_immediates`
  the estimates, the infinity-times-zero rule of the steps and `FDUP/FCPY`;
  `sve_fp_flags_accumulate_and_fpcr_modes` one block per exception (DZC, IOC from 0/0 and
  `inf - inf`, OFC|IXC, UFC|IXC, IXC alone, quiet versus signalling NaN), FPCR.FZ (IDC and a
  flushed result), FPCR.DN and two directed rounding modes; and
  `sve_fp_tracks_every_vector_length` sweeps 128/256/512/1024/2048 bits for a full-vector
  `FADD` and the `FCVT` slot layout, checking the lane past the live VL at each length.
* `crates/rox-difftest/tests/sve_differential.rs`:
  `sve_fp_guest_matches_qemu_at_every_vector_length` generates a freestanding guest that covers
  the whole surface above (both predicates for the binary forms, every unary operation, both
  `FCVT` directions, the four integer conversions, all eight fused forms, the unpredicated
  forms, the estimates and steps, the immediates, all nine compares with predicate dumps, every
  complex rotation plus odd-only and even-only predicates, and the same set at D) and compares
  rox against qemu byte for byte at 128, 256, 512, 1024 and 2048 bits. It also contains sixteen
  single-lane exception blocks (DZC, IOC from 0/0, `inf - inf` and `sqrt(-1)`, OFC|IXC,
  UFC|IXC, IXC alone, an out-of-range `FCVTZS`, exact and inf*0.5 cases, `inf*0` for
  `FMULX`, `-0 + -0`, a one-ulp inexact add, quiet and signalling NaN) and six FPCR blocks
  (round toward +inf, toward -inf and toward zero, flush-to-zero, default NaN and `FRINTX`/
  `FRINTI` under a directed rounding mode); each flag block activates one lane so the dumped
  FPSR is exactly that case's exception set. The block and FPSR counts come from the generator,
  so `vectors * VL + fpsr * 8` cannot drift away from the guest.
* `compiler_generated_sve_fp_loop_matches_qemu_at_vl256` compiles a plain C
  `c[i] = a[i] * b[i] + 1.5f` loop at `-O3 -march=armv8-a+sve`. gcc vectorises it to
  `fmov z2.s, #1.5` (FDUP), `ld1w`, predicated `fmul` and `fadd` and `st1w` over a
  `whilelo` tail, and rox's 160-byte result matches qemu byte for byte: an ordinary
  floating-point guest compiled for SVE now runs end to end.

The FPMR/E4M3/SVE2.2 completion wave adds:

* `crates/rox-a64/src/decode.rs`: `sve2p2_expand_and_sve2p3_luti6` pins every EXPAND size,
  both LUTI6 classes, the FRECPX merging and zeroing words, the FCVTX/FCVTXNT/FLOGB zeroing
  words, the size-00 FLOGB rejection and the FCVTNB class.
* `crates/rox-a64/src/disasm.rs`: the same test surface adds the preferred spellings
  (`expand z0.b, p0, z1.b`, `luti6 z0.h, {z2.h, z3.h}, z5[1]`, `frecpx z0.h, p0/z, z1.h`,
  `fcvtnb z0.b, {z2.s-z3.s}`) and the audit, now **108 words**, pins every new encoding
  including all four indexed FMLALL opcodes and the two indexed FMLALB/T opcodes.
* `crates/rox-interp/src/fp8.rs`: unit tests over the E4M3 table (exact up-converts,
  all-ones signalling NaN, max normal, subnormal grid, RNE tie at 464), the E4M3
  down-convert with OSC/NSCALE, LSCALE/LSCALE2 at both destination widths, and the E4M3
  dot with OSM and no FPSR update.
* `crates/rox-interp/src/sve_tests.rs`: `sve_fpmr_is_writable_and_selects_fp8_formats`
  (MSR/MRS round trip, RES0 masking, every field, F1/F2/BF1 selection),
  `sve_fp8_scaling_osc_and_nscale` (LSCALE truncation, LSCALE2, NSCALE signedness, OSC
  clamping, FCVTNB byte layout), `sve_fp8_e4m3_dot_and_osm`,
  `sve_fp8_four_way_dot_and_multiply_add_every_vl` (all four indexed FMLALL variants and
  both indexed FMLALB/T variants at every VL, with the first-source container byte and the
  second-source segment byte deliberately different so a symmetric-byte implementation
  cannot pass), `sve_fp8_e4m3_dot_and_fma_track_every_vector_length` (E4M3 4-way FDOT,
  FMLALLBB and FMLALB at every VL), `sve_expand_and_luti6` (all sizes, table wrap, VL
  minimum traps), `sve2p2_frecpx_and_fixed_zeroing_forms` (merging, /Z,
  FCVTX/FCVTXNT/FLOGB) and `sve_fp8_and_expand_track_every_vector_length`
  (128/256/512/1024/2048).

Run the differential test with:

```sh
cargo test -p rox-difftest --test sve_differential
```

qemu 8.2.2 (Ubuntu 24.04) rejects `-cpu max,sve=256` in user mode; the vector length is set
with a byte-count property instead:

```sh
qemu-aarch64 -cpu max,sve=on,sve-default-vector-length=32 guest.elf
```

That version also has no `sve2` CPU property (`Property 'max-arm-cpu.sve2' not found`);
SVE2 is already part of `max`, as the passing SVE2 guest demonstrates. The differential helper
therefore tries the explicit `max,sve=on,sve2=on,sve-default-vector-length=32` spelling first
(for newer qemu), then falls back to `max,sve=on,sve-default-vector-length=32`, then
`max,sve=256`. The multi-VL sweeps use the same property with 16, 32, 64, 128 and 256 bytes.

The shared difftest runner polls a child and collects its pipes only after exit; a guest that
writes more than a pipe buffer (the SVE2 guest dumps 123912 bytes at VL=2048) deadlocks it.
The multi-VL helper captures qemu with `std::process::Command::output`, which drains both pipes
while the child runs, so the full-byte comparison is unaffected. The rest of the differential
suite keeps using the shared runner.

The compiler-generated fixture keeps a small initialised `.data` object because the current
`rox-linux-user` loader rejects an ELF whose RW segment is bss-only (file offset past EOF is
reported as "truncated ELF file"). That is a loader-side gap unrelated to SVE.

## 6. Known gaps / unimplemented SVE and SME surface

* FEAT_SVE2 coverage now includes the integer/permute/predicate waves listed in sections
  2-4 plus the final surface wave: `FMLALB/FMLALT/FMLSLB/FMLSLT` (vector and indexed),
  `FDOT` 2-way FP16 and `BFDOT` (vector and indexed), `BFMMLA`, `FMMLA` non-widening
  `.S`/`.D` and widening H-to-S, `BRKPA/BRKPB/BRKN/BRKNS`, the integer and floating-point
  reductions (`SADDV/UADDV`, `ANDV/ORV/EORV`, `SMAXV/SMINV/UMAXV/UMINV`,
  `FMAXV/FMINV/FMAXNMV/FMINNMV`), `SADALP/UADALP`, `LDNT1/STNT1` and `PRF*`.
  `SADALV/UADALV` do not exist as A64 mnemonics (the pairwise SVE2 form is
  `SADALP/UADALP`), and there is no predicated SVE `FCMP/FCMPE`: the predicated compare
  instructions are `FCM<cc>`, which were already implemented.
  The rounding wave adds `SRSHR/SRSRA` and `SADDLBT/SSUBLBT`, and the three breadth waves
  since then add the widening multiply-accumulate long family
  (`SMLALB/T`, `SMLSLB/T`, `UMLALB/T`, `UMLSLB/T` vector forms and the mixed
  `SQDMLALBT`/`SQDMLSLBT`), `PMULLB/T`, `XAR`, the negated bitwise selects
  `BSL1N/BSL2N/NBSL`, the narrowing high-half add/subtract family
  (`ADDHNB/T`, `RADDHNB/T`, `SUBHNB/T`, `RSUBHNB/T`), `RSHRNB/T`,
  `SUQADD/USQADD`, the saturating and rounding shifts by immediate and register
  (`SQSHL`, `UQSHL`, `SQSHLU`, `SQRSHL`, `UQRSHL`, `SRSHL`, `URSHL`), the pairwise
  forms (`ADDP`, `SMAXP`, `UMAXP`, `SMINP`, `UMINP`, `FADDP`, `FMAXP`, `FMINP`,
  `FMAXNMP`, `FMINNMP`), the unpredicated `MUL` and the greater-than `WHILE`
  forms (`WHILEGE/WHILEGT/WHILEHI/WHILEHS`). The `SMMLA/UMMLA/USMMLA` matrix forms are
  FEAT_I8MM rather than FEAT_SVE2 and are now implemented, so the baseline persona's
  HWCAP2_I8MM is consistent with what T0 executes (the Advanced SIMD `SMMLA/UMMLA/USMMLA`
  forms execute too, so HWCAP_ASIMD is advertised). `FDOT` 2-way FP16 is
  FEAT_SVE2p1 (or SME2), the 8-bit FP dot/widening forms are FEAT_FP8, `FMMLA .S/.D` need
  FEAT_F32MM/F64MM and the H-to-S form needs FEAT_SVE_F16F32MM, and `BFDOT/BFMMLA/BFMLALB/T`
  need FEAT_BF16: none of those are implied by HWCAP2_SVE2. Every FEAT_BF16 form (the
  AdvSIMD conversions, `BFDOT`, `BFMMLA` and the SVE `BFMLALB/T`) executes, so
  HWCAP2_BF16 follows the persona's `bf16` flag: `Persona::MAX` sets it (and
  HWCAP2_SVEBF16 with it), while the baseline-derived SVE personas keep it clear because
  their feature set excludes the Armv8.6 optional group, not because it is missing.
* **Full FEAT_SVE2 audit (after the remaining-families wave).**
  Method: take every encoding class the 2026-03 SVE instruction index tags `FEAT_SVE2` or
  `FEAT_SVE2 || FEAT_SME` (excluding the `FEAT_SVE2p1`/`FEAT_SVE2.2`/FP8/FAMINMAX classes
  and anything gated on another feature), assemble one representative form of each with
  binutils 2.42 (`-march=armv8-a+sve2`), and decode the resulting word with `rox disasm`
  under `Persona::MAX`. Of **277** classes, **95** decoded at the original audit and **182**
  (125 mnemonics) were `Op::Unallocated`; three breadth waves then implemented 52, and this
  remaining-families wave adds the last of the base SVE2 groups:
  - indexed widening multiply/MAC long: `SMLALB/T`, `SMLSLB/T`, `UMLALB/T`,
    `UMLSLB/T`, `SMULLB/T`, `UMULLB/T`, `SQDMULLB/T`, `SQDMLALB/T`,
    `SQDMLSLB/T`, including the three-bit/two-bit element index;
  - widening word add/subtract: `SADDWB/T`, `SSUBWB/T`, `UADDWB/T`, `USUBWB/T`;
  - absolute-difference accumulate: `SABALB/T`, `UABALB/T`, `SABA`, `UABA`;
    `SBCLB/T` implements the full architectural subtract-with-carry pair;
  - `PMUL`, `SMULH`, `UMULH` and `EORBT/EORTB`;
  - the complex integer family: `CADD`, `SQCADD`, `CMLA` (vector and indexed) and
    `CDOT` (vector and indexed), including the 128-bit-segment indexed forms;
  - reversed and accumulating shifts: `SQSHLR`, `UQSHLR`, `SQRSHLR`, `UQRSHLR`,
    `SRSHLR`, `URSHLR`, `SHSUBR`, `UHSUBR`, `SQSUBR`, `UQSUBR`, `SSRA`,
    `USRA`, `URSRA` and `URSHR`;
  - `FCVTXNT`, `URECPE`, `URSQRTE`, `WHILERW` and `WHILEWR`;
  - the vector-base non-temporal `LDNT1B/H/W/D/SB/SH/SW` and `STNT1B/H/W/D` forms,
    constructive (two-source) `EXT`, `SPLICE` and `TBX`.
  The HWCAP-final wave implements the last 11 mnemonics: indexed `MUL`, indexed `MLA/MLS`,
  indexed `SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH`, `SQRDCMLAH` (vector and indexed) and the
  FEAT_I8MM `SMMLA/UMMLA/USMMLA` matrix group. Their encodings were checked with binutils
  2.42 (`-march=armv8-a+sve2+i8mm`) and qemu 8.2.2, and they run in the multi-VL differential
  guest. Two stale-corpus defects surfaced during the recount and are fixed: the SPLICE
  representative was a malformed register-list spelling (`0x05ad8020`, not a valid SPLICE
  encoding; the valid word is `0x05ac8020` for `SPLICE z0.s, p0, z0.s, z1.s`), and the TBX
  decoder mask omitted the size bits, so only the `.B` form decoded. The recount also caught
  that `SSUBLTB` (top minus bottom, `0x45828c20`) had been folded into `SSUBLBT` (bottom minus
  top) and that the disassembler named every widening absolute-difference accumulate
  `sabal*`; both are corrected.

  **HWCAP-final audit result: 277/277 forms decode with the expected mnemonic (0
  `Op::Unallocated`), across 232 distinct instruction-index paths.** A fresh recount was
  needed because the earlier 277 arithmetic was generated before the breadth waves.
* qemu 8.2.2 does not implement the reversed shifts or `SBCL`; the freestanding differential
  guest therefore omits those twelve forms (they are pinned by the rox unit tests and the Arm
  ARM operation pseudocode instead). Everything else added in this wave is compared byte for
  byte against qemu at VL = 128/256/512/1024/2048 by
  `sve2_new_families_match_qemu_at_every_vector_length`, which the HWCAP-final wave extended
  with every indexed integer multiply operand size/index, all `SQRDCMLAH` vector sizes and the
  indexed halfword/word forms, and the three `SMMLA/UMMLA/USMMLA` signedness combinations.
  `SQRDCMLAH` indexed `.S` with a nonzero index was cross-checked separately against qemu, and
  the `SMMLA` matrix layout was checked against qemu's `do_mmla_b` helper: each 128-bit segment
  is a 2x8 matrix in `Zn` (rows of eight bytes), an 8x2 column-major matrix in `Zm`, and a
  2x2 row-major matrix of 32-bit accumulators.
* HWCAP2_SVE2 is **on** for `sve_persona()` only: `persona.sve2 = true`, so AT_HWCAP2 carries
  bit 1 while the baseline persona keeps it clear. The evidence is the 277/277 decode audit
  above plus the crate, e2e and busybox gates; the loader HWCAP test and the hosted
  `glibc_sve2_ifunc_smoke_matches_under_rox_and_qemu` differential test pin the bit and prove
  that glibc's own IFUNC resolver selects the SVE2 kernel under both rox and qemu. The gate
  run for this decision was: crate tests green, `tools/e2e.sh` 39/39, `tools/busybox-e2e.sh`
  10/10. HWCAP_SVE (bit 22) remains advertised. The decoder still does not gate SVE2 opcodes on
  `Persona.sve2`; the persona bit is an advertisement, not an execution gate, matching the
  existing SVE policy.
  The same persona advertises the complete FEAT_SVE_AES2 group: HWCAP2_SVEAES (bit 2),
  HWCAP2_SVEPMULL (bit 3) and the upper-half HWCAP_SVE_AES2 bit (AT_HWCAP bit 39), gated on
  `Persona.crypto`. The SVE1 persona keeps only the AES2 bit clear (its SVE1 `AESE/AESD`
  and `PMULL/PMLAL` forms still execute), and a crypto-less persona keeps all three clear.
  `/proc/cpuinfo` prints the two HWCAP2 names (`sveaes`, `svepmull`) through the same
  projected bits.
* **HWCAP decision for the completed SVE2.1 wave: HWCAP2_SVE2P1 is advertised.** Every
  audited `FEAT_SVE2p1` class now executes: `DUPQ`, `EXTQ`,
  `ZIPQ1/ZIPQ2/UZPQ1/UZPQ2`, the integer and FP quadword reductions, `PMOV`,
  `PEXT` (one and two destinations), `PSEL`, `REVD` (merging `.Q`), `SCLAMP`,
  `UCLAMP`, `FCLAMP`, `SQCVTN/UQCVTN/SQCVTUN`,
  `SQRSHRN/UQRSHRN/SQRSHRUN`, `TBLQ/TBXQ`, `BFMLSLB/T`
  (vector and indexed), the two-way `SDOT/UDOT`, `LD2Q/LD3Q/LD4Q` and
  `ST2Q/ST3Q/ST4Q`, the 128-bit-element `LD1W/LD1D/ST1W/ST1D`, the vector-base
  `LD1Q/ST1Q`, the two- and four-register `LD1B/H/W/D`/`ST1B/H/W/D`, and the
  predicate-as-counter `PTRUE`, `CNTP` and `WHILE` (pair and counter) forms.
  `crates/rox-a64/src/disasm.rs::sve2p1_full_surface_encoding_audit` pins a
  representative encoding for every class (99 entries) and the per-family unit tests pin
  the multi-VL semantics and the Arm ARM 2025-12 pseudocode because qemu 8.2.2 raises
  SIGILL for all of them.
  Linux defines `HWCAP2_SVE2P1` as bit 36, and the loader now sets it for
  `sve_persona()` (and `MAX`) together with the existing HWCAP2_SVE2 bit. There is no
  known instruction remainder in FEAT_SVE2p1; `REVD /Z` belongs to FEAT_SVE2p2, not
  SVE2.1, and is implemented by the SVE2.2 bullet in this section.
  The FEAT_FAMINMAX forms remain unadvertised because Linux has no HWCAP bit for that
  feature. Gate evidence: crate tests green (95 rox-a64, 340 rox-interp, 28 rox-sem,
  23 rox-difftest plus the rest of that suite), `tools/e2e.sh` 45/45 and
  `tools/busybox-e2e.sh` 10/10.
* **FEAT_SVE2p2, FEAT_SVE_AES2, FEAT_BF16, FEAT_FP8 and FSCALE (this wave).** The SVE2.2
  surface now executes `FRINT32Z/FRINT32X/FRINT64Z/FRINT64X` (merging and zeroing, `.S`
  and `.D`), the zeroing (`Pg/Z`) forms of the integer, bitwise and floating-point unary
  groups (`ABS/NEG/CLS/CLZ/CNT/CNOT/NOT/RBIT/SQABS/SQNEG/URECPE/URSQRTE/REVB/REVH/REVW`
  and `FABS/FNEG/FRINT*/FCVT/SCVTF/UCVTF`), `COMPACT .B/.H`, `FIRSTP/LASTP`
  (`.B/.H/.S/.D`) and the zeroing `REVD .Q`. CLS/CLZ/CNOT/NOT/RBIT were previously
  unallocated, so their merging forms arrive with the zeroing class, and REVB/REVH/REVW
  now cover every element size at or above the reversed unit. The zeroing encodings: the
  FEAT_SVE unary group clears opcode bit 20, SQABS/SQNEG/URECPE/URSQRTE set bit 17,
  REVB/H/W and RBIT set bit 13, the FRINT family moves to `0110 0100 00 0110`
  (FRINTA/X/I at bit 16) and FCVT/SCVTF/UCVTF have one fixed word per source/destination
  pair. SCVTF/UCVTF now decode the independently encoded source width (previously only
  the equal-size pairs did), and the interpreter follows the esize container rule: the
  larger of the two widths is the element, the source integer occupies its low bits and
  the float result is zero-extended into it. The FRINT
  forms follow `FPRoundIntN`: round to the selected integral value, produce the most
  negative integer representable in the destination width (as a float) for NaN, infinity
  and out-of-range inputs, raise Invalid Operation there, and raise Inexact only when the
  rounded value differs. Encoding fields were taken from the Arm ARM 2025-12 tables: the
  merging class is `0110 0101 00 01 int64 sz U 101`, the zeroing class
  `0110 0100 00 01110 int64 1 sz U`, `FIRSTP/LASTP` are the predicate-count `opc` 001/010
  forms, `COMPACT .B/.H` is the byte/halfword class of the existing SVE1 packing word, and
  `REVD /Z` differs from `/M` only in bit 13. FEAT_SVE_AES2 adds `AESE/AESD` vector rounds
  and the indexed `AESE/AESD/AESEMC/AESDIMC` two- and four-register groups (the key index
  restarts every 512 bits and is reduced modulo 2 or 4 below that VL) plus
  `PMULL/PMLAL {Zd.Q-Zd+1.Q}, Zn.D, Zm.D`. FEAT_BF16 is now complete for SVE:
  `BFMLALB/T` (vector and indexed) joined `BFDOT/BFMMLA/BFCVT/BFCVTNT`; the multiply-add
  is a single fused binary32 operation per element. FEAT_SVE `FSCALE` is also in this
  wave: it shares the predicated binary group at opcode 001001 (the only unallocated slot
  of that group) and follows `FPScale` (`FPClampScale` plus one `FPRound` of
  `value * 2^scale`); the binary64 path multiplies by exact power-of-two chunks of at most
  1022 so the final step is the only one that rounds or flushes, and the binary16/binary32
  paths scale exactly through binary64 and round once.
  **FPMR is now writable** (`MSR/MRS FPMR`), so FP8 executes with E5M2 or E4M3 in
  F8S1/F8S2/F8D, LSCALE/LSCALE2 down-scaling, signed NSCALE up-scaling and OSC/OSM.
  Implemented: `F1CVT/F2CVT/BF1CVT/BF2CVT`, `FCVTN/FCVTNB/FCVTNT/BFCVTN`, the 2-way
  binary16 `FDOT`, the 4-way binary32 `FDOT` (FEAT_FP8DOT4) and the FEAT_FP8FMA group
  `FMLALB/FMLALT` (binary16) and `FMLALLBB/BT/TB/TT` (binary32), vector and indexed. The
  conversions follow `FP8ConvertFP`/`FPConvertFP8`/`FP8Round` exactly (both E5M2 and
  E4M3 tables, default NaN, signalling-NaN Invalid Operation, underflow before rounding,
  OSC-selected overflow, RNE). The dot and multiply-add forms follow
  `FP8DotAddFP`/`FP8MulAddFP`: the exact products and addend are accumulated in a common
  fixed-point exponent, the product sum is scaled by `2^-LSCALE` and the result is rounded
  once, so there is no intermediate rounding. The accumulator aligns at most 100 bits below
  the largest term and carries a sticky bit below that, which keeps the 253-bit exponent
  spread between a binary32 addend and an FP8 product inside an `i128` without losing RNE
  ties. OSM selects saturation to the destination maximum, and the dot/FMA forms have
  `fpexc = FALSE` (no FPSR update), matching the pseudocode. FP8 gaps: none known in the
  architecture-specific surface; the only implementation caveat is the reserved-byte
  storage for FPMR described in section 1, which does not affect the guest-visible layout.
  qemu 8.2.2 executes no FP8 instruction; LLVM 18.1.3 assembles every E5M2/BF16 word with
  `+sve2,+fp8,+fp8dot2,+fp8dot4,+fp8fma`, while the SVE2.2/2.3 forms are pinned by the
  Arm ARM 2025-12 diagrams. The **108-word**
  `sve2p2_fp8_aes2_bf16_full_surface_encoding_audit` gates every new encoding, including
  the indexed `FMLALB/T` and all four indexed `FMLALL*` words.
  HWCAP: **HWCAP2_SVE2P1** (bit 36) and **HWCAP_SVE_AES2** (AT_HWCAP bit 39) are advertised
  for the SVE2 crypto persona, together with **HWCAP2_SVEAES** (bit 2) and
  **HWCAP2_SVEPMULL** (bit 3). **HWCAP2_BF16** (bit 14) and **HWCAP2_SVEBF16** (bit 12)
  follow the `bf16` persona flag and are set for `Persona::MAX`, whose feature set includes
  the complete FEAT_BF16 surface; the SVE persona inherits a baseline feature set without
  FEAT_BF16 and keeps them clear.  **HWCAP2_FPMR** (bit 48) and the complete FEAT_FP8 group
  **HWCAP2_F8CVT** (51), **HWCAP2_F8FMA** (52), **HWCAP2_F8DP4** (53), **HWCAP2_F8DP2**
  (54), **HWCAP2_F8E4M3** (55) and **HWCAP2_F8E5M2** (56) are advertised for every SVE2
  persona (`sve2`, `sme`/`sme2` and `max`) and stay clear for baseline and `sve`.  FPMR is
  writable and selects both formats, F8CVT is the F1CVT/F2CVT/BF1CVT/BF2CVT and
  FCVTN/FCVTNB/FCVTNT/BFCVTN group, F8FMA is FMLALB/T plus FMLALLBB/BT/TB/TT (vector and
  indexed), F8DP4 is the 4-way binary32 FDOT and F8DP2 the 2-way binary16 FDOT; the loader
  test `advertised_fp8_bits_have_decodable_representatives` pins a representative decode per
  bit, the linux-user `sve_fp8_hwcap` test executes each group (the same `0x3c` byte becomes
  1.0 as E5M2 and 1.5 as E4M3), and `crates/rox-cli/tests/sve2p2_fp8.rs` reads the exact bits
  back with getauxval and `/proc/cpuinfo` under T0/T1/T2.
* **HWCAP decision for the 2023-DPISA groups: HWCAP_SVE2P2 and HWCAP2_SVE_B16B16 are
  advertised.**  Linux names AT_HWCAP bit 41 **HWCAP_SVE2P2** (HWCAP2 bit 41 is
  HWCAP2_SME_B16B16), and **HWCAP2_SVE_B16B16** is bit 45.  FEAT_SVE2p2 is now complete:
  the earlier wave already executed `FRINT32Z/32X/64Z/64X`, `COMPACT .B/.H`, `EXPAND`,
  `FIRSTP/LASTP`, `REVD /Z`, the unary integer/bitwise/FP /Z classes,
  `FCVTX/FCVTXNT /Z`, `FLOGB /Z` and the `SCVTF/UCVTF /Z` conversions, and this wave adds
  every remaining form:
  - `SXTB/SXTH/SXTW/UXTB/UXTH/UXTW /Z` (`0000 0100 size 000 opc 101`, e.g.
    `0x0440a8c5`) with the source width taken from `opc`;
  - `FSQRT /Z` (`0x645ba020`) and `BFCVT /Z` (`0x649ac020`);
  - every `FCVTZS/FCVTZU /Z` source/destination width pair (`0x645ec020`/`0x645ee020`
    for H<-H and the cross-width words listed in section 3);
  - the top conversions `FCVTNT/FCVTLT/BFCVTNT /Z` (`0x6480a020`, `0x6481a020`,
    `0x6482a020`, plus D->S and S->D).
  FEAT_SVE_B16B16 is also complete: `BFADD/BFSUB/BFMUL/BFMAX/BFMIN/BFMAXNM/BFMINNM`
  (`0x65008020`, `0x65018062`, `0x65028020`, ...) and `BFMLA/BFMLS`
  (`0x65220020`/`0x65222020`) decode and execute as non-widening BFloat16 operations with
  a single rounding; the architecture has no indexed non-widening form (the indexed BF16
  instructions are the widening `BFMLALB/T`/`BFMLSLB/T` pair already implemented).
  The positive audit in `loader.rs`
  (`advertised_sve2p2_and_b16b16_bits_have_decodable_representatives`) pins a decodable
  representative of every group, and the linux-user execution audit
  (`sve2p2_and_b16b16_advertised_forms_decode_and_execute`) executes FSQRT /Z and BFMLA.
  Both bits follow the SVE2 personas: `sve2`, `sme`/`sme2` and `max` set them, while
  baseline and `sve` keep them clear. The loader test
  `fp8_and_2023_dpisa_bits_are_advertised_only_for_sve2_personas` and the
  getauxval/procfs guest `crates/rox-cli/tests/sve2p2_fp8.rs` pin the exact mask under
  T0/T1/T2. Gate evidence: crate tests green, `tools/e2e.sh` 51/51 and
  `tools/busybox-e2e.sh` 10/10.
* HWCAP2_I8MM stays **on** and is now consistent with the implemented SVE SMMLA family:
  `SMMLA/UMMLA/USMMLA` execute and are compared against qemu at every VL. The Advanced SIMD
  I8MM forms (`SMMLA Vd.4S, Vn.16B, Vm.16B` and friends) execute as well, and HWCAP_ASIMD is
  advertised for every persona, so an IFUNC resolver that requires AdvSIMD sees a truthful
  matrix capability. HWCAP2_BF16 and HWCAP2_SVEBF16 are advertised for `Persona::MAX` now
  that the AdvSIMD BFCVT/BFDOT/BFMMLA and SVE BFMLALB/T groups execute; the baseline and the
  SVE personas inherit a feature set without FEAT_BF16 and keep both bits clear.
* qemu 8.2.2 implements `FCMLA (vectors)` as one fused multiply-add per element (the rotation
  selects which half of the first source is the multiplicand), and its AdvSIMD `FCMLA` agrees,
  so rox follows that model. A full complex multiply is the sum of the `#0` and `#90` forms;
  code that expects one `FCMLA` to compute the whole product would be wrong on qemu and on rox
  alike.
* qemu 8.2.2's `FRSQRTS` and `FRECPS` halve the result by decrementing the exponent before
  the overflow check, so a product that overflows returns `±MAX` where the architecture's
  single rounding gives `±inf`. rox computes the single-rounding result and the differential
  guest keeps the step inputs inside the range where the two agree (the Newton-Raphson
  refinement loops always are). Do not copy qemu's saturated overflow result.
* No full SME: the foundation in [`SME.md`](SME.md) provides ZA, PSTATE.SM/ZA,
  `SMSTART/SMSTOP`, `ZERO`, a small `MOVA` set and the ZA forms of `LD1/ST1` at a fixed
  SVL = 512 bits, but there are no outer products, `ADDHA/ADDVA`, `LDR/STR ZA`, quadword
  `MOVA`, SME2 instructions or a programmable SVL, and HWCAP_SME is not advertised.
* Multi-VL is plumbed through linux-user: `LoadConfig::sve_vl_bits` / `ROX_SVE_VL` set the
  initial length and `ProcessState::sve_set_vl` applies `PR_SVE_SET_VL` to the live
  `CpuState`, resolving the requested upper bound and keeping `PR_SVE_VL_INHERIT`/`_ONEXEC`
  in sync. What remains is the EL1 sysreg path: `ZCR_EL1` has a state API and MRS/MSR decode,
  but `SysOp::Msr` has no `ZCR_EL1` arm yet. The default VL stays 256 bits.
* The arm64 rt_sigframe still carries only an `fpsimd_context` and no `sve_context`. A signal
  handler that executes SVE therefore clobbers Z/P/FFR, and rt_sigreturn does not restore the
  interrupted VL. This is deliberately unchanged in this wave; adding the variable-length
  `sve_context` record (with `VL`, the live Z bytes and the predicate bytes) is the next
  linux-user follow-up.
* qemu 8.2.2 has a UQXTN bug at VL=2048: UQXTNB and UQXTNT both write zero while SQXTN and
  SQXTUN are correct and the same guest passes at 128..1024. The multi-VL differential omits
  UQXTN from the 2048 variant and pins rox's architectural result with a unit test instead;
  do not copy qemu's zero result.
* qemu 8.2.2 also miscomputes the indexed 16-bit-to-64-bit dot products (`SDOT/UDOT Zda.D,
  Zn.H, Zm.H[imm]`) above a 256-bit vector length: instead of `segmentbase + index` with
  `segmentbase = e - e % (128 / 64)`, it reuses the previous segment's index for the first
  segment of every 256-bit chunk (observed groups 1,1,3,3,3,3,7,7 at VL=512 where the
  architecture gives 1,1,3,3,5,5,7,7). The multi-VL differential omits just those two
  instructions from its 512/1024/2048 variant and the architectural result is pinned by
  `sve_dot_indexed_doubleword_tracks_every_vector_length`; do not copy qemu's groups.
* The vector-index gather/scatter, structure load/store, `LD1R`/`LD1RQ`,
  first-fault/non-fault, sign-extending contiguous, non-temporal `LDNT1/STNT1` and the
  `PRFB/PRFH/PRFW/PRFD` prefetch hints are now implemented. Still missing from the SVE memory
  surface: the scalar-plus-immediate and vector-plus-immediate gather classes, and the
  `LD1R*`/`LDFF1*` faulting differential coverage (the freestanding guest covers only mapped
  accesses because its syscall harness does not service `mmap`; the fault path is pinned by
  `sve2_first_fault_and_non_fault_loads` in rox-interp). A load or store that faults while a
  gather or structure access is in progress leaves Z unchanged and a store probes before
  writing, matching the existing contiguous contract rather than a partially committed access.
* `FEAT_SVE2p1` is implemented in full. The wave closes the surface in eight slices:
  the clamps, converts, `REVD`, `TBLQ/TBXQ`, `PSEL` and `BFMLSLB/T`; `PMOV`/`PEXT`;
  the predicate-as-counter `PTRUE`/`CNTP`/`WHILE` pair and counter forms; the
  `LD2Q-LD4Q`/`ST2Q-ST4Q` structures; the two- and four-register `LD1B/H/W/D`/
  `ST1B/H/W/D`; the `.Q` `LD1W/LD1D/ST1W/ST1D` forms and `LD1Q/ST1Q`; the two-way
  `SDOT/UDOT`; and `SQRSHRN/UQRSHRN/SQRSHRUN`. All execute at every VL and follow the Arm ARM 2025-12 pseudocode; LLVM
  18.1.3 supplies the words and qemu 8.2.2 raises SIGILL for every one of them (binutils
  2.42 has no SVE2.1 extension at all). `REVD /Z` is FEAT_SVE2p2 and is implemented by
  the SVE2.2 bullet; `HWCAP2_SVE2P1` is advertised as noted in the HWCAP bullet above.
* The 128-bit-element memory forms deserve a specific note because two of them used to be
  misdecoded: `0xa5102000` (`LD1W {Z0.Q}, P0/Z, [X0]`) was claimed by `LD1RQW`, and
  `0xe5002000` (`ST1W {Z0.Q}, P0, [Z0.D, X0]`) by `STNT1W`. `decode_sve2p1_qelement` now
  runs before `decode_sve_mem2` and pins `LD1W/LD1D/ST1W/ST1D` (.Q destination) and the
  vector-base `LD1Q/ST1Q` gather/scatter; the audit list in `disasm.rs` includes all ten
  representative words. The consecutive-register forms are the 0xA0/0xE0 encodings
  (`LD1B {Z0.B-Z1.B}, P0/Z, [X0]` is `0xa0000000`, the four-register form sets bit 15),
  not the 0xA4/0xE4 single-register space.
* No predicated `ADD/SUB` immediate form, no `ORR` zeroing predicated form (only SEL/MOV),
  and no `BIC/ORN/EON/...` predicated logicals beyond AND/ORR/EOR. The immediate
  `LSL/LSR/ASR` forms, the register-shift forms, the SVE2 binary/unary list above,
  `MLA/MLS/MAD`, the unpredicated `MUL` and the unpredicated `SMAX/SMIN/UMAX/UMIN`
  immediate forms are now covered.
* The SVE floating-point surface is complete for the implemented formats: the FEAT_SVE2
  pairwise forms `FADDP/FMAXP/FMINP/FMAXNMP/FMINNMP`, `FCVTXNT` and the integer estimate
  instructions `URECPE/URSQRTE` all execute; see the audit list above. `FAMAX/FAMIN`
  (FEAT_FAMINMAX) are implemented and pinned from the Arm pseudocode because qemu 8.2.2
  raises SIGILL for them. The FP16 widening long forms, `FDOT` (2-way and 4-way),
  `BFDOT/BFMMLA`, `FMMLA`, the FP8 FMLAL/FMLALL group and the complete SVE2.1/SVE2.2
  surface are implemented. There are no predicated `FCMP/FCMPE` SVE encodings; the
  predicated comparisons are `FCM<cc>` and the `#0.0` forms. `FCVTXN` is not an SVE
  instruction and is rejected. `COMPACT`, `CNTP`, `PFIRST/PNEXT`, `BRKA/BRKB` and
  `INCP` are not in this list. `INCS` does not exist as an A64 mnemonic (the saturating
  predicate increment is SME's `ADDSPL` family).
* **FEAT_SVE2p2/2p3/FP8 validation limits.** Binutils 2.42 only knows the AdvSIMD
  `V`-register spelling of `FRINT32/64` and rejects the `Z` form; it also rejects
  `COMPACT .B/.H` and does not know `FIRSTP/LASTP`. LLVM 18.1.3 and 19.1.1 know the SVE2
  and FEAT_FP8 encodings (19.1.1 assembles the FRECPX merging form) but have no `sve2p2` or
  `sve2p3` feature name, reject every SVE2.2 Z-register zeroing form and do not decode the
  words either. `EXPAND` and `LUTI6` therefore have no assembler at all, and the SVE2.2
  zeroing forms are taken from the Arm ARM 2025-12 bit tables and pinned by decode and
  disassembly tests; qemu 8.2.2 SIGILLs on all of them. FP8 is gated on
  `FEAT_FP8`/`FEAT_FP8DOT2`; LLVM 18.1.3 assembles the E5M2 conversion and dot words with
  `-mattr=+sve2,+fp8,+fp8dot2,+fp8dot4`, but qemu 8.2.2 executes no FP8 instruction. Both
  the E5M2 and E4M3 tables, the LSCALE/LSCALE2/NSCALE scaling, OSC/OSM, default NaN,
  signalling-NaN Invalid Operation, RNE ties, underflow and overflow are pinned by unit
  tests. `FSCALE` (predicated, FEAT_SVE) is implemented; binutils 2.42 and LLVM 18 both
  assemble it, and the all-VL tests pin the `FPScale` clamp/round behaviour including the
  minimum subnormal and overflow to infinity.
* SVE decode is not gated by `Persona.sve` (the same policy as NEON: every decoded
  instruction is executable), and the SVE2 opcodes are likewise not gated by
  `Persona.sve2`. The loader advertises HWCAP_SVE for `sve_persona()` only and HWCAP2_SVE2
  for that same persona; the baseline persona advertises neither.
* T1 and T2 do not translate any SVE Op; both report an unsupported-op name and fall back to
  T0. `rox-t1/src/compiler.rs` and `rox-t2/src/lifter.rs` each gained one wildcard match arm
  so appending Op variants does not break their exhaustive diagnostic matches.
* Only `Pg` values 0-7 are encodable for the predicated `0x04` group, the register shifts,
  the compares and the contiguous load/store forms (the architecture encodes three bits
  there); `SEL`/MOV, `PTRUE`, the `WHILE*` destination and `PTEST` use four-bit predicate
  fields, while a compare destination Pd is four bits.
* qemu 8.2.2 user mode snapshots with a 32-bit (`W`-form) `WHILELE`/`WHILELS` followed by
  an SVE memory access; the differential guest therefore uses the 64-bit form for those two
  checks. The T0 implementation follows the pseudocode and is unit-tested at both widths.

## 7. Next steps

1. Execute `MSR ZCR_EL1`/`MRS ZCR_EL1` in `rox-interp::exec_system` so EL1 guests can
   change the length, and make a VL change zero or preserve the upper Z/P bits per the
   architecture's UNKNOWN rule.
2. Add an `sve_context` record to the linux-user rt_sigframe and restore it in rt_sigreturn,
   including the VL so a handler cannot silently change the interrupted vector length.
3. Keep the 277-form FEAT_SVE2 audit and the 99-word
   `sve2p1_full_surface_encoding_audit` as release gates whenever an SVE2/SVE2.1 encoding is
   added or a decoder mask changes; HWCAP2_SVE2 and HWCAP2_SVE2P1 are advertised on the
   strength of the first audit. The 108-word SVE2.2/FP8/AES2/BF16/FSCALE audit is the
   matching gate for this wave, and the loader now advertises HWCAP_SVE_AES2,
   HWCAP2_SVEAES/SVEPMULL for the SVE crypto personas, HWCAP2_BF16/HWCAP2_SVEBF16 for
   `Persona::MAX`, and HWCAP2_FPMR/F8CVT/F8FMA/F8DP4/F8DP2/F8E4M3/F8E5M2 for every SVE2
   persona.  `FAMAX/FAMIN` is still unadvertised even though Linux now defines
   HWCAP2_FAMINMAX (bit 50); adding the bit needs the same positive audit assertion.
4. Keep the FEAT_SVE2p2 and FEAT_SVE_B16B16 positive audits
   (`advertised_sve2p2_and_b16b16_bits_have_decodable_representatives` and
   `sve2p2_and_b16b16_advertised_forms_decode_and_execute`) green now that
   **HWCAP_SVE2P2** (AT_HWCAP bit 41) and **HWCAP2_SVE_B16B16** (bit 45) are advertised.
   binutils 2.42 and LLVM 18/19 cannot assemble the /Z forms and qemu 8.2.2 SIGILLs on
   them, so they stay pinned by the Arm ARM 2025-12 encoding diagrams and the unit tests;
   add a differential guest once a reference emulator implements FEAT_SVE2p2.
5. T1/T2 support for the SVE floating-point Ops (both currently report them as unsupported and
   fall back to T0).
6. T2 lifting for the integer subset, using the same definition of predicate bit placement.
7. SME is a separate contract: see [`SME.md`](SME.md). The fixed-SVL foundation (ZA,
   PSTATE.SM/ZA, `SMSTART/SMSTOP`, `ZERO`, `MOVA`, `LD1/ST1` ZA forms) is in; outer products,
   `ADDHA/ADDVA`, `LDR/STR ZA`, quadword `MOVA`, SME2, a programmable SVL and the linux-user
   signal/header surface remain.
