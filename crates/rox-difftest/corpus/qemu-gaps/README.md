# qemu-side compatibility gaps

These minimized cases diverge between qemu-aarch64 8.2.2 and rox T0, but the architecture (and
the fuzzer's oracle order) says rox is the correct side. They are kept as compatibility evidence,
not as requests to change rox, and are deliberately not part of the bounded gate.

Replay them with:

    cargo run -p rox-difftest --bin rox-fuzz -- \
        --corpus crates/rox-difftest/corpus/qemu-gaps

Expected result: both cases fail. The failure is the documented qemu 8.2.2 FZ16 gap.

| Case | Minimized form | Observed |
|------|----------------|----------|
| sve-fz16-qemu-gap.s | fscale z4.h, p3/m, z4.h, z16.h, FPCR.FZ16=1 | qemu FPSR 0x15, rox 0x95: rox sets IDC and flushes a denormal result (qemu keeps the minimum subnormal). |
| advsimd-fz16-qemu-gap.s | fcvtn v24.4h, v7.4s, FPCR.FZ16=1 | qemu writes the minimum-subnormal half 0x0001, rox 0x0000. |

## Notes

* qemu-user is a second opinion, not the architecture. With FPCR.FZ16=0 (or FPCR=0) the same
  cases agree, and qemu 8.2.2 does not model FZ16 denormal flushing for every SVE/AdvSIMD
  half-precision helper. rox's flush and IDC handling match the Arm ARM as read.
* FZ/DN edge cases beyond FZ16 are still intentionally reachable from the extended profile; see
  docs/FUZZ.md.
