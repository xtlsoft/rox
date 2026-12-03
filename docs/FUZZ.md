# Seeded A64/AdvSIMD/SVE differential fuzzing

The fuzzer in crates/rox-difftest/src/fuzz.rs generates deterministic random-instruction cases
from one seed, executes each ELF under qemu-aarch64 and rox T0, compares the complete observable
state, and delta-debugs a mismatch into a self-contained corpus entry.

The design follows the same oracle order as [design/09](design/09-verification-and-performance.md):
real hardware traces are authoritative, qemu is the second opinion, and self-consistency is
always on. This harness uses qemu-user because it is available on x86 CI; it is explicitly not
treated as ground truth.

## What a case compares

Every generated guest starts from a seeded, fully explicit initial state and ends with a fixed
dump epilogue. Both engines execute the same ELF, so a byte difference in that dump is an
architectural difference (or a qemu/rox divergence).

| Region | A64 / AdvSIMD cases | SVE cases |
|--------|---------------------|-----------|
| Scalar | x0..x30, SP, NZCV, FPCR, FPSR | x0..x30, SP, NZCV, FPCR, FPSR |
| Vector | V0..V31 (128 bits each) | Z0..Z31 at VL = 256 bits |
| Predicate | none | P0..P15 and FFR |
| Memory | 8 KiB seeded scratch arena | 8 KiB seeded scratch arena |

SVE Z architecturally subsumes the low 128 bits of V, so the SVE dump compares V's contents
through the Z view. A64 and AdvSIMD cases exercise the V view directly.

The prologue sets FPCR, FPSR and NZCV explicitly and fills the scratch arena from the case seed.
The epilogue first spills the sequence-final GPRs to the stack, then writes the register state
and the arena with two write syscalls. qemu's stdout is drained concurrently, so a dump larger
than a pipe buffer cannot deadlock the harness.

## Profiles

The generator has two pools, selected with --profile:

* **core** is the bounded-CI pool. It is the original A64/AdvSIMD/SVE family plus the expanded
  forms that have been shown to agree with qemu. The default fuzz gate runs this pool.
* **extended** adds the full expanded instruction surface and curated floating-point edge-case
  data. It deliberately includes the FZ/DN/FZ16 forms tracked under corpus/qemu-gaps, so a run
  can report a compatibility mismatch; tools/fuzz-long.sh uses it for the opt-in campaign.

Case generation is a pure function of (seed, kind, profile). The profile is not written to the
corpus header: a saved entry is replayed exactly as written regardless of the profile that
produced it.

## Families

* a64: scalar integer ALU, shifts, bitfields, multiply/divide, conditionals, loads/stores and
  system-register reads, plus scalar FP at H/S/D: arithmetic, fused multiply-add, compares,
  conversions, reciprocal estimates, FRINTX/FRINTI, FMULX/FABD/FRECPS/FRSQRTS and FMOV.
  The core pool uses the original S/D surface; the extended pool adds the FP16 forms (including
  integer<->FP16 conversions, which are still unallocated in rox).
* advsimd: integer three-same, FP three-same, saturating three-same and unary forms
  (SQADD/UQADD/SQSUB/UQSUB/SQSHL/UQRSHL/SQDMULH/SQRDMULH/SQABS/SQNEG/SUQADD/USQADD), shifts by
  immediate, two-register miscellaneous, permutes, copies, narrowing saturating extracts,
  multiply/accumulate by element (integer, FP and widening), across-lane integer and FP
  reductions, FP pairwise forms, FP16/single/double conversion, FRECPE/FRSQRTE/FRECPS/FRSQRTS,
  FMULX/FABD, FCADD/FCMLA, and vector loads/stores. The extended profile adds the by-element,
  saturating, FP16 and reduction arms; the core profile keeps the subset that passes.
* sve: predicated and unpredicated integer/FP arithmetic, selects, permutes, compares (integer,
  immediate and FP), predicate generation, predicate loads/stores and first-fault-control
  writes at the architectural default vector length of 256 bits. The extended profile adds
  SVE2 indexed integer and widening multiply/accumulate, unpredicated logical register and
  modified-immediate forms, predicate-writing FP compares (including #0.0), predicated
  FABD/FMULX/FSCALE, FP precision and odd-element conversions, pairwise FP, scalar reductions,
  saturating shifts and the saturating/halving/widening integer groups.

The SVE cases run with the rox sve persona and CpuState::set_vl_bits(256); qemu is invoked with
-cpu max,sve=on,sve-default-vector-length=32. SVE cases use -march=armv8.2-a+sve2+fp16, AdvSIMD
cases -march=armv8.2-a+fp16+fcma, and A64 cases -march=armv8.2-a+fp16. Unsupported families are
deliberately left out of the core pool so a "case fails to assemble" is a generator bug, not an
unimplemented-instruction noise source.

## Reproducibility

Case i uses:

    seed_i = base_seed + i * 0x9e3779b97f4a7c15

`--skip N` starts the stream at case N without changing that derivation, which is what the
resumable long campaign uses after a restart.

The full case (initial GPRs, NZCV, FPCR, FPSR, V/Z data, predicate setup, arena and instruction
lines) is a pure function of seed_i, the selected family and the profile. Re-running with the
same --seed, --iters and --profile reproduces the same sources byte for byte. Every saved corpus
entry carries a header:

    // rox-fuzz-case v1 kind=sve seed=0x0011223344556677 vl=256

The extended profile also seeds some GPRs, V and Z registers with curated FP patterns (NaN,
infinity, signed zero, subnormal boundaries) so the half/single/double edge cases are reached
without depending on random bit patterns.

## Running

    # Bounded CI run (40 core cases, mixed families, then the fixed regressions)
    ./tools/fuzz.sh

    # Reproduce one family for longer
    ./tools/fuzz.sh --kind sve --iters 200 --keep

    # Replay every saved failure or fixed regression
    ./tools/fuzz.sh --corpus target/fuzz/corpus
    ./tools/fuzz.sh --corpus crates/rox-difftest/corpus/regressions

    # Long opt-in campaign (4000 extended cases over four seeds, four workers)
    ./tools/fuzz-long.sh

    # A green long regression run (core pool)
    ROX_FUZZ_LONG_PROFILE=core ROX_FUZZ_LONG_CASES=2000 ./tools/fuzz-long.sh

    # Directly
    cargo run -p rox-difftest --bin rox-fuzz -- --iters 40 --seed 0x00726f785f66757a
    cargo run -p rox-difftest --bin rox-fuzz -- --iters 200 --profile extended --kind sve

The fuzzer exits 0 when every case matches, 1 on an architectural mismatch, and 2 on a harness
error. A mismatch writes the minimized assembly to target/fuzz/corpus/ and prints the first
differing field. Missing aarch64-linux-gnu-gcc or qemu-aarch64 is reported as SKIP, matching the
repository's fixture policy.

The bounded gate is wired into tools/ci.sh as the fuzz gate; ROX_FUZZ_CASES and ROX_FUZZ_SEED
override the bound used there. tools/fuzz.sh additionally replays corpus/regressions so a fixed
divergence cannot silently return. The corpus/qemu-gaps compatibility directory is never part of
the bounded gate.

## Long campaign

tools/fuzz-long.sh splits the campaign into independent rox-fuzz workers, one per seed. A
worker commits its progress in chunks of ROX_FUZZ_LONG_CHUNK cases (25 by default), so a killed
or time-limited run can be restarted with the same command and continues at the first case that
was not committed. The defaults are 4000 cases over four stable seeds and four workers.

    # Bounded campaign
    ./tools/fuzz-long.sh

    # A 24h or 72h soak: unbounded case stream, wall-clock budget, resumable
    ./tools/fuzz-long.sh --hours 24 --cases 0 --profile core --jobs 8 --out target/soak-core
    ./tools/fuzz-long.sh --hours 72 --cases 0 --profile core --jobs 8 --out target/soak-core

    # Allocate a disjoint seed range to another machine, then report its progress
    ./tools/fuzz-long.sh --seeds 0x1000-0x100f --cases 8000 --jobs 8
    ./tools/fuzz-long.sh --out target/fuzz-long --status

The campaign root is self-describing and safe to inspect while it is stopped:

    target/fuzz-long/
      campaign                  profile, kind, seed list, per-seed target
      progress.log              timestamped, one line per chunk (all seeds)
      failures.log              one line per mismatch, with the minimized repro path
      failures.count            campaign-wide mismatch counter for --max-failures
      seed-0x<16 hex>/
        state                   atomically replaced after every committed chunk
        progress.log            the same events for this seed
        logs/00000000-00000024.log   the full rox-fuzz output for that chunk
        corpus/                 minimized failures (or full cases with --no-shrink)

`state` records `next_iter`, `passed`, `failed`, `complete` and `status`. It is replaced with
`mv` after a chunk finishes, so a crash loses at most the current chunk; that chunk is replayed
from the last committed `next_iter`. `target/debug/rox-fuzz --skip N` is the positional resume
primitive: case N of a seed is derived from the same `iteration_seed(base, N)` whether or not
the earlier cases ran in this process. A `.lock` file (flock) rejects a second concurrent
campaign on the same root, and `STOP` makes a failure-cap or signal stop the workers at the next
chunk boundary. Rerunning clears a stale `STOP` and resumes.

`--hours` is a wall-clock budget; with `--cases 0` the seed stream is unbounded and the
campaign runs until the budget expires or `--max-failures` is reached. A deadline pause exits 0
and leaves every state resumable; a mismatch exits 1; a harness error exits 2. `--reset`
archives an existing root to `<out>.reset-<UTC timestamp>` instead of deleting evidence.

| Variable | Default |
|----------|---------|
| ROX_FUZZ_LONG_CASES | 4000 (total across seeds; 0 with --hours is unbounded) |
| ROX_FUZZ_LONG_SEEDS | four stable base seeds; accepts space/comma lists and inclusive ranges |
| ROX_FUZZ_LONG_JOBS | 4 |
| ROX_FUZZ_LONG_PROFILE | extended |
| ROX_FUZZ_LONG_KIND | empty (mixed) |
| ROX_FUZZ_LONG_OUT | target/fuzz-long |
| ROX_FUZZ_LONG_HOURS | 0 (no wall-clock budget; fractions allowed) |
| ROX_FUZZ_LONG_CHUNK | 25 |
| ROX_FUZZ_LONG_MAX_FAILURES | 0 (no campaign-wide cap) |
| ROX_FUZZ_LONG_SHRINK | 1 (set 0 for a broad pass that keeps full sequences) |
| ROX_FUZZ_LONG_MAX_SEEDS | 256 (cap after expanding ranges) |

`--seeds` expands inclusive ranges (`0x1000-0x100f`, or `0x1000..0x100f`) and accepts decimal
seeds as well as 0x-prefixed ones. Seeds are canonicalized to 16 hex digits, so a range may
span the full unsigned 64-bit space without signed overflow. Each seed gets
`ceil(cases / seeds)` cases; with `--cases 0` the limit comes only from the time budget.

The same campaign is exposed as the ignored integration test
`long_campaign_matches_qemu` in tests/fuzz_differential.rs:

    ROX_FUZZ_LONG_CASES=2000 cargo test -p rox-difftest --test fuzz_differential \
        -- --ignored long_campaign

It defaults to the core profile because the test is meant to be a green opt-in regression; set
ROX_FUZZ_LONG_PROFILE=extended to let it reach the known gaps, in which case a failure is
expected until the owning crates are fixed.

The same campaign is exposed as the ignored integration test
`long_campaign_matches_qemu` in tests/fuzz_differential.rs:

    ROX_FUZZ_LONG_CASES=2000 cargo test -p rox-difftest --test fuzz_differential \
        -- --ignored long_campaign

It defaults to the core profile because the test is meant to be a green opt-in regression; set
ROX_FUZZ_LONG_PROFILE=extended to let it reach the known gaps, in which case a failure is
expected until the owning crates are fixed.

## Shrinking

A failing sequence is delta-debugged in four passes over chunk sizes 8, 4, 2 and 1. Removing a
chunk is kept only when the candidate still differs. After the instruction sequence stops
shrinking, the harness tries four whole-input simplifications in turn: zero GPRs, zero
FPCR/FPSR/NZCV, zero vector initialisation, and a zero arena. Every candidate is re-run under
both engines, and the run budget bounds the work.

The resulting .s file is a complete guest, not a pseudo-reproduction: it can be assembled with
aarch64-linux-gnu-gcc and run under qemu-aarch64, or replayed through --corpus.

## Known limitations

* qemu-user is a second opinion, not the architecture. A mismatch must be checked against the
  Arm ARM before it is reported as a rox bug.
* Only EL0-observable state is compared. EL1 system registers, translation tables, interrupts
  and SME ZA/ZT0 are outside this harness.
* SVE cases use one vector length (256 bits). The multi-VL differential test in
  tests/sve_differential.rs stays the authority for VL-dependent behaviour.
* The generated sequence is straight-line. Branches, exceptions and memory faults are covered by
  the dedicated litmus/trace tests rather than this fuzzer.
* qemu and rox may legitimately differ on IMPLEMENTATION DEFINED values such as MIDR_EL1. The
  shrinker test uses MIDR only to prove the shrinking path works; it is not a product bug.
* qemu 8.2.2 does not model FPCR.FZ16 denormal flushing for every half-precision SVE/AdvSIMD
  helper, and FZ/DN expose further denormal/NaN edge cases. The extended profile enables FZ, DN
  and FZ16 to keep those differences visible; the core pool leaves all three clear so the
  bounded gate does not fail on a known edge-case gap.

## Findings

The first campaign (commit de7f646) found seven real divergences; the fixes landed in a68f86e
and fe45d20 and the minimized cases live under
[crates/rox-difftest/corpus/regressions](../crates/rox-difftest/corpus/regressions/README.md),
where tools/fuzz.sh replays them.

The expanded generator and the long campaign found the next wave. The final survey ran 4000
extended cases over eight seeds (2010 matched, 1990 diverged, no harness errors), and a separate
shrink pass ran 120 cases per family with a 40-failure budget to reduce every new root to one or
a few instructions. The 2000-case core campaign passes, which is what the opt-in green target
checks. Every rox-side root has now been fixed; the minimized cases moved to
[crates/rox-difftest/corpus/regressions](../crates/rox-difftest/corpus/regressions/README.md)
and the directory is replayed by tools/fuzz.sh.

| Area | Minimized form | Resolution |
|------|----------------|------------|
| Scalar FP16 conversions | scvtf h5, w15; fcvtzu w22, h4 | Implemented the scalar H<->integer conversions in the raw-word binary16 path. |
| Scalar FP16 FMA | fmadd h11, h18, h22, h22 | The scalar H FMADD family is no longer claimed by the vector by-element decoder. |
| SVE FP16 FMA | fmls z26.h, p1/m, z13.h, z17.h | The SVE binary16 FMA now preserves the exact-zero sign required by FPCR.RMode. |
| Scalar FCVTXN | fcvtxn s14, d28 | Implemented scalar round-to-odd double-to-single. |
| SVE compare flags | cmpne p2.d, p6/z, z6.d, z21.d | PredTest uses the governing predicate Pg, so PSTATE.C comes from the last active element. |
| SVE FP reductions | fminv s12, p6, z21.s | The inactive-lane identity is plus infinity for minima and minus infinity for maxima. |
| SVE FP compare flags | fcmle p6.s, p0/z, z30.s, z20.s | The ordering FP compares use the signaling compare and raise FPSR.IOC for NaN. |
| SVE FRINTI | frinti z2.h, p3/m, z13.h | FRINTI no longer raises Inexact; only FRINTX may. |
| AdvSIMD FP pairwise | fmaxp v24.2d, v26.2d, v28.2d; fminp v6.8h, v8.8h, v23.8h | Implemented the adjacent-pair lane layout for every arrangement. |
| AdvSIMD FMULX by element | fmulx v9.8h, v13.8h, v7.h[1] | The indexed U=1 FMULX form is decoded and executed. |
| AdvSIMD FP16 reciprocal | frecpe v28.8h, v10.8h | Added binary16 FRECPE/FRSQRTE with the Arm estimate tables. |
| FPCR.FZ16 (qemu side) | fscale z4.h, p3/m, z4.h, z16.h; fcvtn v24.4h, v7.4s | With FZ16=1 rox flushes denormal inputs/results and sets IDC; qemu 8.2.2 does not. FPCR=0 variants agree, so these moved to corpus/qemu-gaps as compatibility evidence. |

All of the rox-side findings were outside the difftest harness: they belong to rox-a64 and
rox-interp. The harness reported them, it did not paper over them, and the core pool still leaves
their forms out so the bounded CI gate stays green.

### Resumable 10,000-case campaign (2026-11-24)

The first campaign to use the resumable driver ran two bounded 5,000-case halves over the four
stable seeds with eight workers and 25-case chunks:

    ./tools/fuzz-long.sh --cases 5000 --profile core --jobs 8 --chunk 25 \
        --no-shrink --out target/fuzz-long/core
    ./tools/fuzz-long.sh --cases 5000 --profile extended --jobs 8 --chunk 25 \
        --no-shrink --out target/fuzz-long/extended

The core half completed all 5,000 cases (4,999 passed, 1 failed); the extended half completed
all 5,000 (4,464 passed, 536 failed). The core failure was
`sve-fmla-s-zero-sign` (FPCR.RMode = round toward -infinity, exact-zero sign of an SVE FMLA).
The extended failures were then filtered by replaying every saved case with FPCR reduced to
its RMode bits, which separates the known qemu FZ16/FZ/DN gap from a result difference: 395 of
the 536 passed and 141 still failed. Shrinking those 141 and replaying the minimized cases with
the same RMode-only FPCR left 133 genuine failures in twelve families. All twelve are committed
under [crates/rox-difftest/corpus/known-gaps](../crates/rox-difftest/corpus/known-gaps/README.md)
and have since been fixed and moved to
[crates/rox-difftest/corpus/regressions](../crates/rox-difftest/corpus/regressions/README.md)
("Known-gap round 2"):

| Family | Minimized root | Observed |
|--------|----------------|----------|
| scalar FP16 FMAX | fmax h21, h20, h0 | qemu +0.0, rox 0x003f (hand probe 2.0 max 1.0 gives 0x0030 vs 0x4000) |
| scalar HP FMINNM | fminnm h31, h5, h0 | qemu 0xadb6, rox leaves the destination unchanged |
| FRSQRTS (h/s/d and AdvSIMD) | frsqrts h28, h2, h20 | qemu byte 0xfb, rox 0xf7; 50 minimized cases |
| AdvSIMD FMAXV | fmaxv h7, v15.8h | qemu 0xfffb, rox 0x7eb9 (a different, quieted NaN) |
| AdvSIMD FMAXNMV | fmaxnmv h31, v8.8h | qemu 0x7b07, rox 0x778c |
| AdvSIMD FMINNMV | fminnmv s0, v16.4s | qemu 0xda9c4fe1, rox 0x7fcff9bd (NaN) |
| AdvSIMD FMLA flags | fcvtn v13.4h, v13.4s; fmla v20.4s, v6.4s, v13.4s | FPSR qemu 0x1d, rox 0x1c (IOC missing) |
| SVE compare immediate | cmplt/cmple ..., #imm | NZCV qemu 0x60000000, rox 0x80000000 |
| SVE saturating integer QC | sqrdmlah/sqrdmlsh indexed | FPSR qemu 0, rox 0x08000000 |
| SVE FMLA exact zero | fmla z25.s, p5/m, z8.s, z17.s under RMode = toward -inf | qemu -0.0, rox +0.0 |

None of these is the documented qemu FZ16 gap: every committed case still fails with FZ, DN
and FZ16 clear. No engine code was changed by this campaign; the findings were reported in
known-gaps for the owning crates, all were subsequently fixed and moved to regressions, and the
bounded fuzz gate still passes because it runs the core pool at the default seed (the core
failure needs the 0x5eed5eed5eed5eed seed at case 1226). The resumable
driver itself was exercised separately: a 200-case campaign killed after four seconds had committed
case 50 in each seed, and the resume started at exactly 50 and completed 100/100 cases per
seed with no gap or duplicate.

The bounded gates were re-run after the campaign: `cargo test -p rox-difftest` passed, and
`./tools/fuzz.sh` reported 40/40 bounded cases plus 20/20 fixed regressions. `./tools/e2e.sh`
reported 51/51 guest fixtures.

The campaign artifacts are working evidence under target/fuzz-long/{core,extended}: per-seed
state files, per-chunk logs, progress.log and failures.log. The documented counts are the
`passed`/`failed` totals from those files.

### Resumable 20,000-case campaign (2026-11-24)

The next campaign used a disjoint seed range, `0xf0220000-0xf0220007` (eight seeds, 1,250
cases each per half). Both halves ran through the resumable driver with in-line shrinking off,
so every mismatch left a complete case to triage:

    ./tools/fuzz-long.sh --cases 10000 --seeds 0xf0220000-0xf0220007 --profile core \
        --jobs 8 --no-shrink --out target/fuzz-long/c3-core
    ./tools/fuzz-long.sh --cases 10000 --seeds 0xf0220000-0xf0220007 --profile extended \
        --jobs 8 --no-shrink --out target/fuzz-long/c3-extended

The core half completed 10,000/10,000 with no mismatch. The extended half completed 10,000
(9,174 passed, 826 failed, no harness errors). Replaying every saved case with FPCR reduced to
its rounding-mode bits left 796 passing (the documented qemu 8.2.2 FZ16/FZ/DN gap) and 30 still
differing. Twenty-seven of the harness-shrunk cases still failed with the masked FPCR; the
other three had shrunk onto the FZ difference, so they were minimized again from the masked
guest by deleting instruction items while the mismatch persisted. The 30 collapse into three
roots:

| Root | Minimized form | Observed |
|------|----------------|----------|
| SVE number-selecting reduction identity | whilelt p0.d, x0, x0; fmaxnmv d0, p0, z1.d | With no active elements the architecture and qemu return the default NaN 0x7ff8000000000000; rox returns the -Infinity identity 0xfff0000000000000. FMINNMV mirrors it with +Infinity. |
| FRSQRTS tiny-product directed rounding | frsqrts d14, d16, d30 | Both operands subnormal and FPCR.RMode = +Infinity: qemu 0x3ff8000000000000, rox 0x3ff8000000000001. The one-ulp correction lands on the wrong side of 1.5 for every directed mode. |
| FMULX infinity times zero | fmulx v3.2d, v14.2d, v17.2d | An infinity-times-zero lane: qemu -2.0, rox +2.0. The special case drops the exclusive-or of the operand signs. |

All three roots live in rox-interp's floating-point execution and need the extended pool. They
were fixed together:

* `exec_fp_reduce` now passes the default NaN as the FMAXNMV/FMINNMV identity (only the
  propagating FMAXV/FMINV keep +/-Infinity);
* `recip_step_tiny` derives the FRSQRTS directed correction from the product sign, so a
  positive tiny product lands just below 1.5 and a negative one just above it;
* the scalar, vector, by-element and SVE FMULX infinity-times-zero special case returns +/-2.0
  from the exclusive-or of the operand signs.

The eleven minimized representatives moved to
[crates/rox-difftest/corpus/regressions](../crates/rox-difftest/corpus/regressions/README.md)
("Known-gap round 3"), where tools/fuzz.sh replays them; unit tests in rox-interp pin each root.
A replay of the moved directory passes (11/11), and the bounded gate now replays 43 regressions.

The campaign itself changed no engine code. The gates after the fixes were `cargo test -p
rox-interp -p rox-a64`, `./tools/fuzz.sh` (40/40 bounded cases plus 43/43 fixed regressions),
`./tools/e2e.sh` (51/51 guest fixtures) and `./tools/busybox-e2e.sh` (10/10). The campaign
artifacts (manifest, per-seed state, per-chunk logs, failures.log) remain as working evidence
under target/fuzz-long/c3-{core,extended}.

### Resumable 20,000-case campaign 4 (2026-11-24)

A fresh campaign used the disjoint seed range `0xf0440000-0xf0440007` (eight seeds, 1,250
cases each per profile). Both halves ran through the resumable driver with in-line shrinking
off, so every mismatch left a complete case for triage:

    ./tools/fuzz-long.sh --cases 10000 --seeds 0xf0440000-0xf0440007 --profile core \
        --jobs 8 --chunk 25 --no-shrink --out target/fuzz-long/c4-core
    ./tools/fuzz-long.sh --cases 10000 --seeds 0xf0440000-0xf0440007 --profile extended \
        --jobs 8 --chunk 25 --no-shrink --out target/fuzz-long/c4-extended

The core half completed 10,000/10,000 with no mismatch. The extended half completed 10,000
cases (9,178 passed, 822 failed, no harness errors). Reducing each saved case's FPCR to its
rounding-mode bits let all 822 agree, so every difference involves FZ, DN or FZ16. Replaying
with one additional control bit at a time separated the documented qemu 8.2.2 FZ16 gap from
new rox-side behaviour:

| FPCR bits kept | Passed | Failed |
|----------------|-------:|-------:|
| RMode only | 822 | 0 |
| RMode + DN | 822 | 0 |
| RMode + FZ | 776 | 46 |
| RMode + FZ16 | 45 | 777 |

The 777 FZ16-only failures are the compatibility difference already tracked under
[crates/rox-difftest/corpus/qemu-gaps](../crates/rox-difftest/corpus/qemu-gaps/README.md) and
were not committed as rox findings. The 46 FZ-only failures were minimized to one or two
instructions and collapse into three new rox-side roots (39 FMA/FCMLA addend, six FRECPX, one
FMULX):

| Root | Minimized form | Observed |
|------|----------------|----------|
| FMA/FCMLA addend flush drops IDC | fmadd d0, d1, d2, d3 with a subnormal d3 | qemu FPSR 0x80, rox 0x00; the result agrees |
| FRECPX ignores FPCR.FZ | frecpx s0, s1 with a subnormal s1 | qemu FPSR 0x80, rox 0x00; the result agrees |
| FMULX tests operands before the FZ flush | fmulx d0, d1, d2 with a subnormal d1 and d2 = +infinity | qemu 2.0 (0x4000000000000000) plus IDC, rox default NaN plus IDC+IOC |

Six minimized representatives were committed under
[crates/rox-difftest/corpus/known-gaps](../crates/rox-difftest/corpus/known-gaps/README.md):
four FMA/FCMLA forms (scalar, Advanced SIMD FMLS by element, FCMLA, SVE FMLA), one FRECPX and
one FMULX. Each carried FPCR = 0x01000000 and failed on replay. All three roots were then fixed:

* `fma_bits` in rox-softfloat unions the input-flush flags into every final `round_pack`
  return, so a flushed addend keeps FPSR.IDC;
* `frecpx_bits` and `frecpx_lane` apply the shared FZ/FZ16 input flush before deriving the
  exponent, raising IDC;
* `fmulx16/32/64` flush both operands before the infinity-times-zero test and union the flush
  flags with the ordinary product.

The six representatives moved to
[crates/rox-difftest/corpus/regressions](../crates/rox-difftest/corpus/regressions/README.md)
("Known-gap round 4"), where tools/fuzz.sh replays them; the rox-softfloat and rox-interp unit
tests pin every root. A replay of the moved directory passes (6/6), and the bounded gate now
replays 49 regressions.

The campaign itself changed no engine code. The gates after the fixes were `cargo test -p
rox-difftest`, `./tools/fuzz.sh` (40/40 bounded cases plus 49/49 fixed regressions),
`./tools/e2e.sh` (51/51 guest fixtures) and `./tools/busybox-e2e.sh` (10/10). The campaign
artifacts (manifest, per-seed state, per-chunk logs, failures.log, the 822-case masked replay log
and the minimized cases) remain as working evidence under target/fuzz-long/c4-{core,extended}.

## Berkeley TestFloat replay (2026-11-24)

The soft-float core is checked against Berkeley TestFloat's independent oracle rather than only
against the host FPU. tools/fetch-testfloat.sh downloads pinned SoftFloat 3e and TestFloat 3e
archives, verifies their SHA-256, builds them in target/testfloat, and installs
target/testfloat/bin/testfloat_gen. No upstream source is vendored in the repository.

| Component | Pin |
|---|---|
| berkeley-softfloat-3 | commit 07ebd29db0cfb55723a79fbbffe99103ef38e305 (archive SHA-256 4b003e4983b53f11919c9375a589199f74b86339e4f746165812f3d9c18bfd78) |
| berkeley-testfloat-3 | commit a9c849f1b0eb0264b626d9686ffae167d996e3be (archive SHA-256 54852fd1d11f0109011e54d69952cda097d3c49709ce46e4800353a6e8c764c3) |

The replay side is `crates/rox-difftest/src/testfloat.rs` with the
`rox-testfloat` binary; tools/testfloat.sh generates the vectors and runs it:

    ./tools/fetch-testfloat.sh              # build the oracle once
    ./tools/testfloat.sh                    # 5,550,000 cases (default)
    ./tools/testfloat.sh --quick            # 909,312 cases
    ./tools/testfloat.sh --cases 46464      # custom bound per file

TestFloat writes one line per case: operands, expected result and expected SoftFloat exception
flags. The harness maps TestFloat function names to rox-softfloat entry points, replays each line
with FPCR.FZ=0, FPCR.DN=0 and tininess detected before rounding, and compares the result bits and
the IOC/DZC/OFC/UFC/IXC flags. SoftFloat numbering (inexact=1, underflow=2, overflow=4,
divide-by-zero=8, invalid=16) is translated to the AArch64 FPSR positions.

Every arithmetic operation runs in all four FPCR rounding modes (RNE, RTZ, RTP, RTM); roundToInt
also runs FRINTA (-rnear_maxMag). Vectors are generated with -level 1 -seed 1. Float-to-integer
conversions use -exact so TestFloat expects FPSR.IXC when the value is not integral. The
`_r_minMag` names are generated through the rounding-mode-parameterised `f32_to_i32
-rminMag` form because testfloat_gen 3e rejects the `_r_minMag` table names as
options (the generated vectors are identical).

### Bounded run result

The default run generated 111 vector files and replayed **5,550,000 cases: 5,549,747 pass, 253
fail**, with 358,558 NaN-bit variations and 276,822 integer-saturation reference variations
(explained below). Runtime is about five seconds on the 20-thread WSL host, including generation.

| Family | Files | Cases | Pass | Fail |
|---|---:|---:|---:|---:|
| F32 add/sub/mul/div | 16 | 800,000 | 800,000 | 0 |
| F32 sqrt | 4 | 200,000 | 200,000 | 0 |
| F32 FMA | 4 | 200,000 | 199,872 | 128 |
| F64 add/sub/mul/div | 16 | 800,000 | 800,000 | 0 |
| F64 sqrt | 4 | 200,000 | 200,000 | 0 |
| F64 FMA | 4 | 200,000 | 199,875 | 125 |
| F32/F64 roundToInt | 10 | 500,000 | 500,000 | 0 |
| F32 to F64, F64 to F32 | 5 | 250,000 | 250,000 | 0 |
| F32 to i32/i64/ui32/ui64 (RN and RZ) | 8 | 400,000 | 400,000 | 0 |
| F64 to i32/i64/ui32/ui64 (RN and RZ) | 8 | 400,000 | 400,000 | 0 |
| i32/i64/ui32/ui64 to F32 (4 modes) | 16 | 800,000 | 800,000 | 0 |
| i32/i64/ui32/ui64 to F64 (4 modes) | 16 | 800,000 | 800,000 | 0 |
| **Total** | **111** | **5,550,000** | **5,549,747** | **253** |

Coverage of the interesting inputs and exception paths, counted per case (an FMA case can
contribute several operands):

| Counter | Cases | Counter | Cases |
|---|---:|---|---:|
| NaN operand | 182,238 | IOC expected | 538,423 |
| infinity operand | 36,113 | DZC expected | 2,852 |
| subnormal operand | 205,955 | OFC expected | 82,920 |
| zero operand | 212,723 | UFC expected | 94,228 |
| integer zero | 5,048 | IXC expected | 2,816,514 |
| negative integer | 398,200 | integer min/max | 5,000 |

FPSR.IDC is zero in every file because all vectors run with FPCR.FZ=0; Arm only raises IDC when a
subnormal input is flushed to zero. The harness still masks IDC out of the comparison because
the SoftFloat oracle has no input-denormal status, so an FZ=1 variant can be replayed without
turning every subnormal input into a flag mismatch.

### Mismatch found: FMA exact-zero sign under round-toward-negative

All 253 failures are the same rox-softfloat root, and only in the RDN files:

    f32_mulAdd rtn: +0.0 * 5.0 + (-0.0)
      expected 0x80000000 (FpFlags(0)), got 0x00000000
    f64_mulAdd rtn: +0.0 * 5.0 + (-0.0)
      expected 0x8000000000000000, got 0x0000000000000000

The count is 128 F32 and 125 F64 cases in the 50,000-case prefixes; RNE, RTZ and RTP pass. IEEE
754 and the Arm ARM require an exact-zero sum of opposite signs to be -0 when rounding toward
-infinity, and the direct add path already does this. A qemu-aarch64 probe with
FPCR.RMode=10 executing `fmadd s0, s1, s2, s3` on the same operands prints
`80000000`, so AArch64 and TestFloat agree and rox-softfloat is wrong. The affected
inputs are exactly the cases where the product is zero (including `0 * inf`-invalid
variants aside) and the addend is -0; 1.0*1.0+(-1.0) already returns -0.

The mismatch is not fixed here: the task's edit scope is crates/rox-difftest/**,
crates/rox-softfloat/tests/**, tools/** and these two docs, and engine semantics were explicitly
out of scope. Two ignored probes pin it:

    cargo test -p rox-softfloat --test testfloat_findings -- --ignored

Both currently fail as expected. Once arith.rs is fixed the probes can be un-ignored and the two
RDN rows should reach 50,000/50,000.

### Reference differences accepted by the harness

SoftFloat and AArch64 differ in two areas that are not numerical errors. The harness accepts
only the architectural value, with matching flags, and counts each case separately:

* **NaN selection and default-NaN sign (358,558 cases).** SoftFloat's default NaN is negative
  (0xffc00000 / 0xfff8000000000000) and it can prefer a quiet first operand even when the second
  is signaling; AArch64's default NaN is positive and a signaling NaN takes priority. rox follows
  Arm. A differing result is accepted only when the expected and actual results are both NaN,
  the actual result is a quiet NaN, and the flags match; anything else still fails.
* **Invalid integer conversions (276,822 cases).** On NaN or out-of-range input, SoftFloat
  returns an indefinite value (0x80000000 for signed, all-ones for unsigned), while AArch64
  returns 0 for NaN and saturates to the signed/unsigned minimum or maximum. The harness accepts
  a differing result only when the rox value equals the exact Arm saturation value and the flags
  match. A wrong saturation value still fails (unit-tested).

### Limits of this oracle run

* TestFloat 3e exposes only nearest-even and `_r_minMag` float-to-integer generators, so
  this harness covers FCVTNS/FCVTNU and FCVTZS/FCVTZU (both formats, all four widths). The
  toward +infinity/-infinity and ties-away directions (FCVTPS/FCVTPU, FCVTMS/FCVTMU,
  FCVTAS/FCVTAU) are not in this run; they remain covered by the soft-float unit tests only.
* testfloat_gen refuses a case count below its level-1 total: 46,464 for F32 add and 6,133,248
  for F32 FMA. Arithmetic and conversions use -n 50000 when allowed. FMA vectors are the first
  50,000 lines of the same level-1 stream, which is special-case-heavy but not exhaustive; the
  full 6.1M-case stream is an opt-in future run.
* The run uses FPCR.FZ=0, DN=0 and FZ16=0. FZ/FZ16 flush and default-NaN vectors are not part of
  this corpus, and the SoftFloat oracle cannot express FPSR.IDC.
* Only binary32 and binary64 are covered. FP16, BF16 and the estimate instructions are outside
  this harness.
* qemu is used only to confirm the one FMA finding, not as the general oracle.

### Gates after the replay

    cargo test -p rox-difftest      # 97 passed, 0 failed, 1 ignored
    ./tools/e2e.sh                  # 51/51 guest fixtures
    cargo test -p rox-softfloat --test testfloat_findings -- --ignored
                                    # 2 failed (the FMA exact-zero-sign probes)

Artifacts are under target/testfloat: vectors/ (the 111 .vec files plus PROVENANCE),
report/report.json (per-file counters and mismatches), report/coverage.csv (input and flag
coverage), report/summary.md (per-operation totals) and report/mismatches.txt.

The TestFloat replay is intentionally not part of tools/ci.sh: it downloads a pinned oracle on
first use. Run it explicitly when changing rox-softfloat or its consumers.
