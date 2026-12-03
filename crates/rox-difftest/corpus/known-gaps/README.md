# Known differential-fuzz gaps

This directory is empty: the queue from the resumable 20,000-case campaign 4 (commit fb00477)
has been fixed and its six minimized representatives moved to
[../regressions](../regressions/README.md) as "Known-gap round 4". The four FMA/FCMLA entries
were fixed by `rox-softfloat`'s `fma_bits`; FRECPX and FMULX were fixed in `rox-interp`.
The fixes and their unit regressions landed together with the move.

Replay the fixed entries with:

    cargo run -p rox-difftest --bin rox-fuzz -- \
        --corpus crates/rox-difftest/corpus/regressions

Expected result: every case passes. This directory remains the landing zone for a future
campaign; a new mismatch is committed here first and leaves only with an owning fix and a green
replay.

## The three round-4 roots (closed)

Campaign 4's extended half produced 822 mismatches; reducing every saved case to its FPCR
rounding-mode bits made all 822 agree, so each difference involved FZ, DN or FZ16. Isolating one
control bit at a time separated the documented qemu 8.2.2 FZ16 compatibility gap from the 46
FZ-only cases, which minimize to the roots below. All six representatives carry FPCR = 0x01000000
(FZ set, RMode = nearest-even) and now replay green.

### The FMA/FCMLA addend flush dropped FPSR.IDC

`fma_bits` in `crates/rox-softfloat/src/arith.rs` flushes a, b and c through
`flush_input`, which correctly ORs IDC into the accumulated flags. The fused paths then
finished in `round_pack(...)` and returned its flags directly, discarding the accumulated
flush flags. A flushed a or b took the zero-product early return, which kept the flags, so only a
flushed addend with a nonzero product reached the lossy path. That is why scalar
FMADD/FMSUB/FNMADD/FNMSUB, Advanced SIMD FMLA/FMLS (vector and by-element) and FCMLA all showed it
while FADD and FMUL did not. The fix unions the input-flush flags into every final
`round_pack` return.

Hand probe (FPCR = 0x01000000, FZ set, RMode = nearest-even):

    fmov d1, #1.0
    fmov d2, #1.0
    mov x9, #1
    fmov d3, x9        // 0x0000000000000001, a subnormal double
    fmadd d0, d1, d2, d3
    // qemu: d0 = 1.0, FPSR = 0x80 (IDC)
    // rox before the fix: d0 = 1.0, FPSR = 0x00

The result is identical; only the flag was missing. The same probe with the subnormal in d1 or d2
instead of d3 passed, which isolates the addend path.

### FRECPX ignored FPCR.FZ

`frecpx_bits` in `crates/rox-interp/src/simd_fp.rs` and `frecpx_lane` in
`crates/rox-interp/src/sve.rs` inverted the exponent without ever applying the FZ input
flush, so a subnormal source raised no IDC. Arm's FPRecipExponent flushes a denormal source when
FPCR.FZ is set and reports IDC, and qemu 8.2.2 agrees. The result is unchanged because both sides
already clamp a zero exponent field. Both paths now call the shared `flush_fp{16,32,64}`
helper before deriving the exponent; the binary16 form follows FPCR.FZ16.

Hand probe:

    mov w9, #1
    fmov s1, w9        // 0x00000001, a subnormal single
    frecpx s0, s1
    // qemu: s0 = 0x7f000000, FPSR = 0x80 (IDC)
    // rox before the fix: s0 = 0x7f000000, FPSR = 0x00

The Advanced SIMD and SVE paths behaved the same; the committed entry covered the SVE form the
generator reaches.

### FMULX tested the raw operands before the FZ flush

`fmulx32`/`fmulx64` in `crates/rox-interp/src/lib.rs` and `fmulx16` in
`crates/rox-interp/src/simd_fp.rs` checked `is_inf()`/`is_zero()` on the
unflushed operands. With FPCR.FZ a denormal is not zero, so the 0 x infinity special case was
skipped; the fallback multiply then flushed the denormal to zero and raised Invalid Operation,
returning the default NaN instead of 2.0. The architecture flushes first, so the special case
applies. The helpers now flush both operands (IDC) before the test and union those flags with the
ordinary product. The scalar, Advanced SIMD and SVE paths all share these helpers.

Hand probe:

    mov x9, #1
    fmov d1, x9        // 0x0000000000000001, a subnormal double
    ldr x10, =0x7ff0000000000000
    fmov d2, x10       // +infinity
    fmulx d0, d1, d2
    // qemu: d0 = 0x4000000000000000 (2.0), FPSR = 0x80 (IDC)
    // rox before the fix: d0 = 0x7ff8000000000000 (default NaN), FPSR = 0x81 (IDC+IOC)

The campaign manifest, per-seed states, per-chunk logs, `failures.log` and the full
822-case masked-replay evidence remain under `target/fuzz-long/c4-core` and
`target/fuzz-long/c4-extended`.
