# Advanced SIMD coverage and the HWCAP decision

This note records what T0 executes in the Advanced SIMD (NEON) encoding space, how that is
verified, and which HWCAP bits the baseline persona advertises. The plan and the working
agreements are [PLAN.md](PLAN.md) and [EXECUTION.md](EXECUTION.md).

## Implemented

| Encoding group | Forms |
|----------------|-------|
| three same, integer | ADD/SUB, SQADD/UQADD, SQSUB/UQSUB, SHADD/UHADD, SHSUB/UHSUB, SRHADD/URHADD, SMAX/UMAX, SMIN/UMIN, SABD/UABD, SABA/UABA, MUL, MLA/MLS, CMTST/CMEQ/CMGT/CMGE/CMHI/CMHS, ADDP, SMAXP/UMAXP/SMINP/UMINP, SQDMULH/SQRDMULH, the shift-by-register group (SSHL/USHL, SQSHL/UQSHL, SRSHL/URSHL, SQRSHL/UQRSHL), AND/BIC/ORR/ORN/EOR/BSL/BIT/BIF |
| three same, FP | FADD, FSUB, FMUL, FMULX, FDIV, FMAX, FMIN, FMAXNM, FMINNM, FMLA, FMLS, FADDP, FABD, FCMEQ, FCMGE, FCMGT, FACGE, FACGT, FRECPS, FRSQRTS at .2s/.4s/.2d, .4h/.8h and the scalar H/S/D forms |
| two register miscellaneous, integer | ABS/NEG, MVN/NOT, RBIT, REV16/REV32/REV64, CLZ/CLS, CNT, SQABS/SQNEG, SUQADD/USQADD, SADDLP/UADDLP, SADALP/UADALP, XTN/SQXTN/UQXTN/SQXTUN (and the 2 variants), the compare-against-zero family, ADDV |
| two register miscellaneous, FP | FABS, FNEG, FSQRT, FRINTN/P/M/Z/A/X/I, FRINT32Z/FRINT32X/FRINT64Z/FRINT64X, the FCMxx #0 family, FCVTNS/NU/PS/PU/MS/MU/AS/AU/ZS/ZU, SCVTF/UCVTF, FCVTN/FCVTN2/FCVTL/FCVTL2 (S<->D and H<->S), FCVTXN/FCVTXN2, FRECPX, FRECPE/FRSQRTE |
| three different | SADDL/UADDL, SADDW/UADDW, SSUBL/USUBL, SSUBW/USUBW, SABAL/UABAL, SABDL/UABDL, SMLAL/UMLAL, SMLSL/UMLSL, SMULL/UMULL, SQDMULL, SQDMLAL, SQDMLSL (all with the 2 variants), ADDHN/RADDHN, SUBHN/RSUBHN, PMULL/PMULL2 |
| three same extra | SQRDMLAH/SQRDMLSH (FEAT_RDM), vector and scalar, .4h/.8h/.2s/.4s |
| shifts by immediate | SHL, SLI, SSHR, USHR, SSRA, USRA, SRI, SRSHR, URSHR, SRSRA, URSRA, SQSHLU, SQSHL, UQSHL, SSHLL/USHLL, SHRN/RSHRN, SQSHRN/UQSHRN, SQRSHRN/UQRSHRN, SQSHRUN/SQRSHRUN (all with the 2 variants) |
| across lanes | ADDV, SMAXV/UMAXV, SMINV/UMINV, SADDLV/UADDLV, FMAXNMV/FMINNMV/FMAXV/FMINV, and the scalar ADDP |
| vector x indexed element | MUL, MLA, MLS, SQDMULH, SQRDMULH, SQRDMLAH, SQRDMLSH, SMULL, UMULL, SMLAL, UMLAL, SMLSL, UMLSL, SQDMULL, SQDMLAL, SQDMLSL; FMLA, FMLS, FMUL (binary16/32/64); FMLAL/FMLAL2/FMLSL/FMLSL2; BFDOT |
| copy | DUP (general and element), INS (general and element), SMOV/UMOV, MOVI/MVNI/ORR/BIC (immediate), FMOV (vector immediate), MOV (scalar, from a vector lane) |
| memory | LD1-LD4/ST1-ST4 single and multiple structures, LD1R/LD2R/LD3R/LD4R replicate loads |
| permute | ZIP1/ZIP2, UZP1/UZP2, TRN1/TRN2, EXT, TBL/TBX |
| optional features | FEAT_FCMA FCMLA/FCADD at .4h/.8h/.4s/.2d (vector and by element), FEAT_FRINTTS, FEAT_BF16 BFCVT/BFCVTN/BFCVTN2/BFDOT (vector and by element)/BFMMLA, FEAT_I8MM SMMLA/UMMLA/USMMLA, FEAT_DotProd SDOT/UDOT, FEAT_RDM SQRDMLAH/SQRDMLSH, the crypto group |

The scalar forms of the integer three-same, two-register miscellaneous, three different and
shift-by-immediate groups execute as well, and scalar destination writes zero the rest of the
vector register (qemu agrees: `sqadd b0, b1, b2` and `mov d0, v1.d[1]`). SQRDMLAH/SQRDMLSH
have scalar and by-element forms too, and the scalar forms follow the same zero-extension rule.

Everything floating-point goes through rox-softfloat per lane, so NaN propagation,
FPCR.DN/FZ/FZ16/RMode and the cumulative FPSR flags follow the scalar path. Integer saturation
accumulates once per instruction into FPSR.QC.

### FEAT_RDM

SQRDMLAH and SQRDMLSH live in the *three same extra* group, not the ordinary three-same group:
`0 Q U 01110 size 0 Rm 1 opcode(14:11) 1 Rn Rd`, with opcode 0 (SQRDMLAH) or 1
(SQRDMLSH), U = 1 and size 01/10 (16/32-bit elements). The by-element forms use
`0 Q U 01111 size L M Rm 1111 opcode H 0 Rn Rd` with opcode 1101 (SQRDMLAH) or 1111
(SQRDMLSH); the scalar and scalar-by-element forms set bit 28.

The result is `Sat(round(2 * n * m) + d)`, where the doubling product is rounded before the
addend is applied, and SQRDMLSH negates the product rather than subtracting a separately
rounded positive product. That distinction matters at negative ties, and it is why the
shared helper adds the rounding constant to the signed product. A saturating lane sets
FPSR.QC.

### FEAT_BF16

BFDOT (vector) is `0 Q 1 01110 01 0 Rm 1111 11 Rn Rd`; BFDOT (by element) is
`0 Q 0 01111 01 L M Rm 1111 H 0 Rn Rd` with index H:L; BFMMLA is
`0110 1110 0100 0000 1110 1100 000 Rn Rd`.

The architecture's EBF=0 rule — also what qemu 8.2.2's `bfdotadd` implements — ignores FPCR
and uses a fixed environment: round-to-odd with overflow to infinity, flush subnormal inputs
and results to zero, and the default NaN. Each bfloat16 widens exactly into binary32; the two
products are rounded separately, summed, and only then added to the accumulator. This is
deliberately *not* a fused multiply-add: a fused chain differs by one unit in the last place.
BFMMLA applies the same two-step dot product to the column-major 2x4 by 4x2 matrix product,
two bfloat16 pairs per output element. FEAT_BF16 arithmetic raises no cumulative FPSR flags.

### FEAT_FCMA at binary16

FCMLA/FCADD at .4h/.8h use the same fused-multiply-add model as .4s/.2d with FPCR.FZ16 and
binary16 rounding. The earlier blocker was an exact-zero shortcut in the binary16 FMA: a zero
multiplicand times a NaN partner returned a zero instead of propagating the NaN. The shortcut
now requires the other multiplicand to be finite, so the NaN corner matches qemu and all four
element sizes execute.

## FMMLA

There is no A64/Advanced SIMD FMMLA encoding. FEAT_F32MM and FEAT_F64MM are SVE extensions
(their ID fields live in ID_AA64ZFR0), binutils 2.42 rejects `fmmla v0.4s, v1.4s, v2.4s`
with "expected an SVE vector register", and qemu 8.2.2 has no A64 translation for it. The SVE
`FMMLA Zda.S/Zda.D` forms are implemented in the SVE slice, so there is nothing left to
enable or trap in the Advanced SIMD space.

## Verification

- `cargo test -p rox-a64 -p rox-interp -p rox-sem -p rox-difftest -p rox-linux-user`
- `crates/rox-interp/src/simd_audit.rs` pins 1112 mandatory and optional encodings produced
  by aarch64-linux-gnu-as 2.42 and asserts that every one of them executes instead of trapping.
  That test is the audit: it is the list this note describes, and it fails if a decoder
  regresses.
- `tests/guests/simd_int.c` runs 356 distinct encodings (1079 cases: three operand sets plus
  11 targeted overflow/rounding/saturation rows) through the real decoder and prints the
  destination vector and FPSR; the e2e sweep compares it with qemu-aarch64 8.2.2 byte for
  byte, so saturation, rounding, NaN and the scalar zero-extension rules are all pinned
  against the reference. The 55 new FEAT_BF16/RDM/binary16-FCMA forms and the targeted BFDOT
  overflow, round-to-odd, NaN-times-zero, BFMMLA layout and SQRDMLAH/SH saturation cases all
  match.
- The earlier `tests/guests/simd_fp.c` covers 706 floating-point cases the same way.
- `ROX_E2E_STRICT=1 ./tools/e2e.sh` (42/42: the new fixture runs through T0, T1 and T2)
- `./tools/busybox-e2e.sh` (10/10)

The differential run earned its keep: it found the CLZ/CLS polarity swap, the REV element
granularity, the signed SQDMLAL addend, the XTN source half, UQXTN's unsigned read, the ADDHN
upper-half clearing, the SHRN2/XTN2 destination half, the BFMMLA column-major register
layout, and the binary16 FCMLA NaN corner.

Two pre-existing decoding bugs surfaced while writing the audit and are fixed: the CNT decoder
ignored the U bit and silently executed MVN as a population count, and the multiple-structure
loads rejected the legal LD2/LD3/LD4 .2D forms.

## HWCAP decision

`HWCAP_ASIMD` is advertised for every persona. The mandatory Advanced SIMD surface decodes and
executes, so glibc's IFUNC selection may pick NEON string/memory kernels: the dynamic guests in
the e2e sweep run glibc's NEON memcpy/strlen paths and still match qemu.

`HWCAP_ASIMDRDM` (HWCAP bit 12) is advertised whenever the persona carries FEAT_RDM. The
baseline persona does, and SQRDMLAH/SQRDMLSH now execute in every allocated form, so the bit is
exact rather than aspirational.

`HWCAP2_BF16` (HWCAP2 bit 14) follows the persona's `bf16` flag. The baseline persona keeps
FEAT_BF16 off because it is an Armv8.6 feature, so the baseline leaves the bit clear; the MAX
persona sets it, and every form the bit promises (BFCVT/BFCVTN/BFCVTN2/BFDOT/BFMMLA) executes
exactly. The SVE persona inherits the baseline and therefore keeps it clear too.

`HWCAP2_I8MM` follows the persona's `i8mm` flag now that Advanced SIMD is visible, because
the matrix family that the bit promises (SMMLA/UMMLA/USMMLA) executes in both the Advanced SIMD
and SVE spaces.

`HWCAP_ASIMDHP`/`ASIMDFHM`/`FPHP` keep following the `fp16` flag, whose AdvSIMD surface
is complete.

### Remaining optional gaps

Nothing in the mandatory surface traps, and the optional FCMA, FRINTTS, BF16 and RDM groups
are complete. What is still missing is outside the Advanced SIMD space:

1. FMMLA: FEAT_F32MM/FEAT_F64MM are SVE-only; their SVE forms are implemented (see above).
2. FEAT_SVE2p1/FEAT_SVE2.2, FP8, FAMINMAX and the SME extension surface, as before.
