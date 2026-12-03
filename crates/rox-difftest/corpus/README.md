# Differential-fuzz corpus

Every entry is a complete freestanding AArch64 guest plus a one-line header:

    // rox-fuzz-case v1 kind=sve seed=0x0011223344556677 vl=256

| Field | Meaning |
|-------|---------|
| kind | a64, advsimd or sve; selects the qemu CPU model, the assembler -march and the rox persona |
| seed | original generator seed, for provenance |
| vl | SVE vector length in bits (256 for generated SVE cases) |

A generated entry is a self-contained reproduction: the header records the provenance, and the
body contains the full prologue, instruction sequence, dump epilogue and initial data. It can be
assembled by hand with:

    aarch64-linux-gnu-gcc -nostdlib -static -march=armv8.2-a+sve2+fp16 \
        -Wl,--build-id=none -o /tmp/case target/fuzz/corpus/sve-....s

or replayed under both engines with:

    cargo run -p rox-difftest --bin rox-fuzz -- --corpus target/fuzz/corpus

## generated

Passing campaigns do not write here; a mismatch writes the minimized sequence as
target/fuzz/corpus/<kind>-<seed>.s. Those files are working artifacts and are not committed.

## regressions

The minimized cases from the first through fourth fuzzer campaigns. They used to diverge and
now pass; tools/fuzz.sh replays the directory as part of the bounded gate. The fourth campaign
added the six campaign-4 known-gap cases, so the gate currently replays 49 entries. See
regressions/README.md for the list and the owning fixes.

## known-gaps

Empty: the resumable 20,000-case campaign 4 (10,000 core + 10,000 extended over a fresh seed
range) produced 822 extended-profile mismatches. Reducing FPCR to one control bit at a time
showed that all of them need FZ or FZ16: 777 are the documented qemu 8.2.2 FZ16 gap, while 46
FZ-only failures minimized to three roots in the FMA/FCMLA addend flush, FRECPX and FMULX. All
three were fixed (rox-softfloat's fma_bits, rox-interp's frecpx and fmulx helpers), and the six
minimized representatives moved to regressions/. The directory remains the landing zone for
future campaigns; a case leaves it only with an owning fix and a green replay.

## qemu-gaps

Compatibility evidence for cases where the architecture says rox is correct and qemu-aarch64
8.2.2 differs. The two FZ16 entries live here; they are not part of the bounded gate. See
qemu-gaps/README.md.

## Profiles

The generator has two instruction pools. The core profile is the bounded-CI pool: the original
A64/AdvSIMD/SVE families plus the expanded forms that agree with qemu. The extended profile adds
the SVE2 indexed/logical/compare/reduction pools, the Advanced SIMD saturating/by-element/FP16
pools and curated floating-point edge-case data; it deliberately reaches the FZ/DN/FZ16 edge
cases tracked in qemu-gaps and is the pool tools/fuzz-long.sh runs. The corpus header is unchanged: a saved entry
is replayed exactly as written, independently of the profile that produced it.

## Hand-written entries

A hand-written entry only needs the header and a complete guest. The corpus runner does not
assume the generated dump layout; it reports the first differing raw byte. a64-fp16-int-to-fp.s,
a64-fp16-fp-to-int.s and a64-fcvtxn.s are hand-written variants of the minimized template for
forms that the extended generator reached only inside a longer sequence.
