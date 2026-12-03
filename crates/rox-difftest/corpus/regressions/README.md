# Fixed differential-fuzz regressions

These minimized cases were real divergences between qemu-aarch64 8.2.2 and rox T0 when they
were committed. The owning crates have been fixed and every entry now passes, so the directory
is replayed by tools/fuzz.sh as part of the bounded gate. Do not move a case back to known-gaps
without a fresh mismatch from the harness.

Replay them with:

    cargo run -p rox-difftest --bin rox-fuzz -- \
        --corpus crates/rox-difftest/corpus/regressions

Expected result: every case passes.

## First campaign (commit de7f646)

Fixed by a68f86e (SVE unpredicated logical, CMPNE, compare-NZCV, SDIV/UDIV and scalar FP16
two-source arithmetic) and fe45d20 (the CpuState V/Z alias).

| Case | Minimized form | Former result |
|------|----------------|---------------|
| a64-fp16-fminnm-h.s | fminnm h10, h1, h1 | rox SIGILL; scalar FP16 two-source arithmetic was unallocated. |
| sve-cmpne-register.s | cmpne p6.s, p3/z, z16.s, z31.s | rox SIGILL; the register compare decoder covered only CMPEQ/CMPGT/CMPGE. |
| sve-cmpgt-immediate-nzcv.s | cmpgt p2.s, p4/z, z20.s, #-5 | qemu updated NZCV, rox left it unchanged. |
| sve-cmpeq-nzcv.s | cmpeq p6.s, p3/z, z16.s, z31.s | same missing NZCV update for the register form. |
| sve-sdiv.s | sdiv z5.s, p5/m, z5.s, z21.s | rox SIGILL; SVE SDIV was unallocated. |
| sve-udiv.s | udiv z10.s, p1/m, z10.s, z30.s | rox SIGILL; SVE UDIV was unallocated. |
| sve-vz-alias.s | ld1b {z0.b}, p7/z, [x0]; stp q0, q1, [x1, #32] | rox stored the stale V0 view instead of the low 128 bits of Z0. |

## Expanded-generator campaign

These were found by the extended profile and the long campaign. The rox-side fixes are in the
SVE compare/flags, SVE FP reduction/FRINTI, scalar FP16 conversion/FMA/FCVTXN, and Advanced SIMD
FP pairwise/FMULX/FP16-estimate paths.

| Case | Minimized form | Former result |
|------|----------------|---------------|
| a64-fp16-int-to-fp.s | scvtf h5, w15 (also ucvtf h, w/x) | rox SIGILL; scalar integer-to-FP16 conversion was unallocated. |
| a64-fp16-fp-to-int.s | fcvtzu w22, h4 (also fcvtzs/fcvtas/fcvtau/fcvtms/fcvtmu/fcvtps/fcvtpu/fcvtns/fcvtnu from h) | rox SIGILL; scalar FP16-to-integer conversion was unallocated. |
| a64-fp16-fma.s | fmadd h11, h18, h22, h22 (also fmsub/fnmadd/fnmsub h) | the scalar H FMADD/FMSUB/FNMADD/FNMSUB encodings were claimed by the vector by-element path. |
| a64-fcvtxn.s | fcvtxn s14, d28 | rox SIGILL; scalar FCVTXN (double to single, round-to-odd) was unallocated. |
| sve-fp16-fmls.s | lsl z17.s, z2.s, #26; lsl z26.h, p6/m, z26.h, z23.h; fmls z26.h, p1/m, z13.h, z17.h | the SVE FP16 FMA used softfloat's incomplete exact-zero sign rule and lost the -0 required by FPCR.RMode = round-toward-negative. |
| sve-cmp-partial-predicate-nzcv.s | cmpne p2.d, p6/z, z6.d, z21.d | PSTATE.C came from the last architectural element; PredTest must use the governing predicate Pg, not PReg::ALL. |
| sve-fp-reduce-inactive-identity.s | fminv s12, p6, z21.s | the inactive-lane identity was inverted in exec_fp_reduce (minus infinity for a minimum). |
| sve-fp-compare-ioc.s | fcmle p6.s, p0/z, z30.s, z20.s | the ordering FP compares used a quiet compare and left FPSR.IOC clear for NaN. |
| sve-frinti-inexact.s | frinti z2.h, p3/m, z13.h | FRINTI raised Inexact; only FRINTX may. |
| advsimd-fp-pairwise-sigill.s | fmaxp v24.2d, v26.2d, v28.2d (also fminp/fmaxnmp/fminnmp) | several Advanced SIMD FP pairwise forms were undecoded. |
| advsimd-fp-pairwise-value.s | fminp v6.8h, v8.8h, v23.8h | the .8h pairwise implementation did not follow the architectural adjacent-pair lane layout. |
| advsimd-fmulx-element.s | fmulx v9.8h, v13.8h, v7.h[1] | by-element FMULX was undecoded (the vector form executed). |
| advsimd-fp16-reciprocal.s | frecpe v28.8h, v10.8h | FP16 vector FRECPE/FRSQRTE was undecoded (single/double forms executed). |

## Known-gap round 2 (2026-11)

These twelve cases came from the known-gaps queue and were all fixed on the rox side; the
directory is replayed with the rest of the regressions.

| Case | Minimized form | Former result |
|------|----------------|---------------|
| a64-fmax-h.s | fmax h21, h20, h0 | simd_int's two-register-miscellaneous matcher claimed the scalar FP16 word (size 11) and executed it as an integer unary operation. |
| a64-fminnm-h.s | fminnm h31, h5, h0 | same decoder collision: the FP16 FMINNM result came from an integer lane operation. |
| a64-frsqrts-h.s | frsqrts h28, h2, h20 | FRSQRTS did a fused multiply-add and then a second rounded `* 0.5`; with FPCR.RMode = RZ the intermediate overflow rounded to max-half. Now the halving shares one rounding. |
| advsimd-fmaxv.s | fmaxv h7, v15.8h | the reduction was a left-to-right fold, so a quiet NaN met earlier survived a later signalling NaN; the architecture's Reduce() is a balanced tree. |
| advsimd-fmaxnmv.s | fmaxnmv h31, v8.8h | same reduction-order divergence for the number form. |
| advsimd-fminnmv.s | fminnmv s0, v16.4s | same reduction-order divergence for binary32. |
| advsimd-fmla-fpsr.s | fcvtn v13.4h, v13.4s; fmla v20.4s, v6.4s, v13.4s | the exact-zero shortcut did not exclude a zero multiplicand times infinity, swallowing the Invalid Operation flag. |
| sve-cmple-immediate-nzcv.s | cmple p3.h, p4/z, z31.h, #-3 | the WHILERW decoder claimed the compare-with-immediate space and the NZCV came from the wrong instruction (and wrong predicate). |
| sve-cmplt-immediate-nzcv.s | cmplt p3.h, p4/z, z8.h, #-10 | same WHILERW/CMP-immediate collision; compare-immediate requires bit 21 clear and rejects Rn = 31. |
| sve-fmla-s-zero-sign.s | fmla z25.s, p5/m, z8.s, z17.s | the SVE FP32 FMA used softfloat's exact-zero sign rule directly and produced +0 under round-toward-negative. It now uses the shared fused-multiply-add helper. |
| sve-sqrdmlah-qc.s | sqrdmlah z5.h, z12.h, z2.h[6] | rox set FPSR.QC on saturation; the SVE SQRDMLAH pseudocode saturates with SignedSat but has no QC update. |
| sve-sqrdmlsh-qc.s | sqrdmlsh z13.d, z8.d, z0.d[0] | same silent-saturation rule for the subtract form. |

## Known-gap round 3 (2026-11)

These eleven cases were the minimized representatives of the resumable 20,000-case campaign
(commit 1a3fa5f). All three roots were fixed in rox-interp, every case replays green, and the
directory is now replayed with the rest of the regressions. The rox-interp unit tests that pin
the same roots are `sve_number_reductions_use_the_default_nan_identity`,
`frsqrts_tiny_product_directed_correction_follows_the_product_sign`,
`scalar_fmulx_infinity_times_zero_keeps_the_product_sign` and
`fmulx_infinity_times_zero_keeps_the_product_sign`.

| Case | Minimized form | Former result |
|------|----------------|---------------|
| sve-fmaxnmv-h.s | fmaxnmv h24, p5, z24.h | an empty predicate returned the -Infinity identity 0xfc00 instead of the default NaN 0x7e00. |
| sve-fmaxnmv-s.s | fmaxnmv s13, p1, z14.s | same identity: 0xff800000 instead of 0x7fc00000. |
| sve-fmaxnmv-d.s | fmaxnmv d31, p2, z4.d | same identity: 0xfff0000000000000 instead of 0x7ff8000000000000. |
| sve-fminnmv-h.s | fcmeq p6.d, p2/z, z31.d, #0.0; fminnmv h2, p6, z29.h | the empty predicate returned +Infinity 0x7c00 instead of the default NaN 0x7e00. |
| sve-fminnmv-s.s | fminnmv s11, p2, z4.s | same identity: 0x7f800000 instead of 0x7fc00000. |
| sve-fminnmv-d.s | fminnmv d29, p4, z7.d | with two active NaN lanes the +Infinity identity won; FMINNMV must keep the NaN 0x7ff8000007968b49. |
| a64-frsqrts-d.s | frsqrts d14, d16, d30 | FPCR.RMode = +Infinity and a tiny positive product: 0x3ff8000000000001 instead of 0x3ff8000000000000. |
| advsimd-frsqrts-d.s | frsqrts v26.2d, v17.2d, v9.2d | FPCR.RMode = zero and a tiny positive product: 0x3ff8000000000000 instead of 0x3ff7ffffffffffff. |
| advsimd-frsqrts-h.s | frsqrts v19.8h, v5.8h, v5.8h | FPCR.RMode = +Infinity and a tiny positive lane-2 product: 0x3e01 instead of 0x3e00. |
| advsimd-fmulx-d.s | smaxv b17, v23.16b; fmulx v3.2d, v14.2d, v17.2d | an infinity-times-zero lane returned +2.0 instead of -2.0: the operand-sign XOR was dropped. |
| advsimd-fmulx-element-s.s | dup v3.2d, v11.d[1]; fmla v23.4s, v22.4s, v15.4s; fmulx v19.4s, v23.4s, v3.s[3] | the by-element form of the same special case returned +2.0 instead of -2.0. |

## Known-gap round 4 (2026-11)

These six cases were the minimized representatives of the resumable 20,000-case campaign 4
(commit fb00477). The four FMA/FCMLA cases were fixed by `fma_bits` in `rox-softfloat`;
FRECPX and FMULX were fixed in `rox-interp`. Every case replays green, and the directory is
now replayed with the rest of the regressions. The unit tests that pin the same roots are
`fma_flushed_addend_reports_idc` (both crates),
`fmls_by_element_flushed_addend_reports_idc`, `fcmla_flushed_addend_reports_idc`,
`frecpx_flushes_a_denormal_source_with_idc`,
`fmulx_flushes_a_denormal_before_infinity_times_zero`,
`sve_fma_flushed_addend_reports_idc`,
`sve_frecpx_flushes_a_denormal_source_with_idc` and
`sve_fmulx_flushes_a_denormal_before_the_special_case`.

| Case | Minimized form | Former result |
|------|----------------|---------------|
| a64-fma-addend-idc.s | fmaxnm s4, s30, s25; fnmsub d7, d22, d28, d4 | The FMAXNM left a subnormal double in d4. qemu FPSR 0x90 (IDC+IXC), rox 0x10 (IXC): the FZ flush of the addend did not raise IDC. |
| advsimd-fmls-element-addend-idc.s | fmls v22.4s, v26.4s, v8.s[0] | qemu FPSR 0x90, rox 0x10: the by-element FMLS addend was flushed without IDC. |
| advsimd-fcmla-addend-idc.s | fcmla v14.2d, v31.2d, v31.2d, #90 | qemu FPSR 0x88, rox 0x08: the complex FMA addend was flushed without IDC. |
| sve-fmla-addend-idc.s | fmla z12.d, p3/m, z10.d, z5.d | qemu FPSR 0x90, rox 0x10: the same addend-flush flag loss on the SVE path. |
| sve-frecpx-fz-idc.s | frecpx z19.s, p4/m, z26.s | qemu FPSR 0x80 (IDC), rox 0x00. The result agreed; FRECPX never reported the FZ input flush. |
| sve-fmulx-fz-denorm-inf.s | ld1b {z2.d}, p5/z, [x28]; fmulx z2.d, p5/m, z2.d, z28.d | Lane Z2.d[1] was a denormal times infinity: qemu 0x4000000000000000 (2.0), rox 0x7ff8000000000000 (default NaN). FPSR happened to agree here (0x81) because another active lane already raised IOC. |
