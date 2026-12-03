# 03 — Frontend: decoder, semantics, persona

## 1. Decoder generated from Arm's machine-readable spec

* Source: **AARCHMRS**, BSD-3-Clause JSON release (`Instructions.json`, `Registers.json`,
  `Features.json`). Descriptions are redacted, but encodings, fields and feature conditions are
  present. Mirror: `kernel.googlesource.com/pub/scm/linux/kernel/git/maz/AARCHMRS` (latest
  2026-03).
* `cargo xtask gen-decoder <AARCHMRS dir>` generates the following in `rox-a64`:
  * an `Inst`/`Opcode` enum (one variant per encoding) and operand field extractors;
  * a decision tree over fixed bits, emitted as nested `match`es (target < 5 ns per decode);
  * feature gating (`FEAT_*` → UNDEFINED unless implemented);
  * a disassembler for tracing, perf maps and test failure reports.
* The generated code is **checked in**, so the spec isn't needed to build. The spec version is
  recorded in the header, and the generator is pinned to a release because the schema is still
  changing.
* Validation: an exhaustive 2³² decode compared against a second, independent spec-derived
  decoder and against LLVM MC (`llvm-mc --disassemble`).
* `rox-a64` is `no_std`.

## 2. One semantic source of truth: `rox-sem`

Instruction semantics are written **once**, in a small Rust-embedded DSL (macros/builders over a
bit-vector + FP + memory vocabulary). The DSL expands into:

* the **T0 interpreter** (`rox-interp`);
* the **T2 lifter** (DSL → `rox-ir`);
* a **symbolic model** exported for SMT checks of T1 templates and T2 rewrite rules.

T1 templates are hand-written x86, because they are the performance-critical artifact, and are
*checked against* `rox-sem` by exhaustive/random differential tests and SMT proofs.

Common-mode bugs (a wrong DSL definition propagating to every tier) are caught by the external
oracles: hardware traces, ASL/Sail and QEMU (09). Hand-writing three implementations would
instead mean years spent on the differences between them.

Translating ASL directly would give the best fidelity but poor code quality and an unclear
licence. ASL stays an **oracle**, not the source.

## 3. Lifting conventions (DSL and templates)

* `XZR`/`WZR` folding. W-register writes zero-extend; the IR tracks "zero-extended from 32 bits"
  as a fact. Logical immediates (`DecodeBitMasks`) are decoded at translation time.
* Address modes are canonicalised into `base + index<<scale + disp`, with writeback, so x86 SIB
  can be selected directly.
* Flag producers carry a *kind* (Sub, Add, Logic, Adc, Sbc, FpCmp, Ptest, Imm) for polarity and
  condition derivation (02 §3).
* Memory ops carry `{size, sign, ordering, exclusive, may-be-tagged, first-fault}`.
* Unallocated encodings → `Undefined`. Rarely used instructions call into T0 semantics, so coverage
  grows without blocking progress.

## 4. Persona (`Features` model)

`rox-a64` also holds the feature model generated from `Features.json` (dependencies between
`FEAT_*`). A `Persona` (06 §2) is validated against it, so rox can't advertise inconsistent
feature sets, and it drives HWCAPs, ID registers, `/proc/cpuinfo` and decoder gating from a
single value.
