# Execution plan — agent teams

Status: active. This document is the working agreement for the agent teams executing
[docs/PLAN.md](PLAN.md). The plan is the destination; this file is the current wave, the file
ownership map and the interface contract that lets teams work in parallel without merge hell.

## 1. Mission gate

**Wave 1 gate (P0 vertical slice):**

1. cargo test --workspace is green, cargo fmt and clippy clean.
2. The decoder handles the A64 integer, branch, load/store, system and scalar-FP subset emitted by
   gcc/clang for ordinary C code, with unit tests and a disassembler.
3. T0 executes that subset correctly against hand-written unit tests and a differential harness.
4. rox-linux-user loads a static aarch64 ELF, sets up the stack and auxv, translates the syscalls
   a freestanding binary needs, and runs it on T0.
5. cargo xtask guest-tests builds aarch64 fixtures with aarch64-linux-gnu-gcc.
6. `cargo run -p rox-cli -- run <static-aarch64-elf>` prints the expected output.
7. The x86 encoder, soft-float core, code-cache allocator and difftest harness compile, are
   tested independently and are ready for T1.

**Stretch:** CoreMark built for aarch64 runs on T0 and its output matches qemu-aarch64.

### Wave 1 result (2026-11-22)

Achieved on the T0 path:

| Area | State |
|------|-------|
| rox-a64 | core integer/branch/load-store/system/scalar-FP decoder + disassembler, 8 tests incl. 200k-word no-panic fuzz |
| rox-sem | semantics helpers, 15 tests |
| rox-interp | T0 for integer, flags, branches, memory, exclusives/LSE, system, scalar FP; 79 tests |
| rox-mem | sparse VmSpace with perms/VMA/brk, checked GuestPtr; 13 tests |
| rox-linux-user | static ELF loader (ET_EXEC + static-PIE), stack/auxv, ~40 syscalls, runner; 38 tests |
| rox-runtime | Platform, StdPlatform, Dispatcher, safepoints, helper ABI; 29 tests |
| rox-cache | double-mapped executable cache, shadow map, epochs; 20 tests |
| rox-asm | x86-64 encoder, labels/fixups, ModRM/SIB, VEX subset; 41 tests |
| rox-softfloat | complete binary32/64 core: arith, fma, compare, min/max, FRINT, int<->float, f32<->f64, FRECPE/FRSQRTE; 77 tests incl. exhaustive f32 sqrt/abs/neg/classify |
| rox-difftest | RISU-lite random instruction programs vs qemu (200 programs, 199 pass), qemu per-instruction trace parser/comparator |
| e2e | `tools/e2e.sh` passes hello, exit42, arith, fp and mem against qemu-aarch64 |
| CoreMark | vendored with a freestanding port; 20 iterations under T0 produce qemu-identical CRCs (seed 0xe9f5, list 0xe714, matrix 0x1fd7, state 0x8e3a, final 0x4983). Fixed two T0/decoder bugs (BFXIL insertion, register-offset extend scale). |

### Wave 2 result (in progress)

| Area | State |
|------|-------|
| T1 | template JIT with a static/memory register map, flag liveness, pair fusion, BlockExit contract; 51 tests across control/differential/flags/memory/misc (T1-vs-T0 state equality) |
| system mode | S executor: QEMU-virt-compatible machine map, PL011/PL031, MMIO bus, hand-written FDT, raw/ELF loaders, PSCI HVC, sysreg shim; boots a bare-metal EL1 payload that prints over PL011; 43 tests |
| difftest | RISU-lite runs 200 seeded random programs against qemu (199 pass, one flaky output-capture case under investigation); qemu per-instruction trace parser and a first-divergence T0 test |
| softfloat | complete binary32/64 core, 77 tests; integration into T0 in progress |
| CoreMark | 20-iteration T0 CRCs match qemu exactly; -O1/O2 bugs were a register-offset extend scale (decoder) and BFXIL insertion (T0) |
| NEON | MOVI, three-same logical/arith/compare/shift, DUP, UZP/ZIP/TRN, immediate shifts; FP/mem fixtures pass |
| T2 IR | SSA arena IR, builder, verifier, textual printer and first passes (constant folding, DCE, flag rematerialisation) in progress |


### Wave 3 progress

| Area | State |
|------|-------|
| system mode | the real Alpine v3.20 PE Image loads at RAM_BASE+2 MiB and boots through SMP, GICv3, arch_timer and initramfs unpack with timer IRQs. Linux enters EL0 and runs `/init`: a static hello prints `hello`, a minimal initramfs runs dynamic musl busybox (`SYSTEM_SHELL_OK`, `~ #`), and the **full Alpine initramfs** runs Alpine Init to `Mounting boot media... failed.` and launches its emergency recovery shell `~ #` (3B instructions, 208 lines), matching QEMU. Path fixes: lower-EL abort EC 0x20/0x24, SVC ELR=pc+4, /dev/console, EL1 publish before IRQ vector fetch, INS (element). Next: real tty and virtio devices. 63 tests. |
| userspace | Alpine arm64 minirootfs (`cargo xtask rootfs`): all 7 busybox cases match qemu — `sh` scripts, `echo`, `ls`, `grep`, `awk`, `sed`, `wc`. The regex/number failures were a T0 FMOV high-lane bug (musl long double), not regex. |
| dynamic glibc | eager dynlink, RELA+RELR, GNU/SysV hash, sysroot overlay, multi-module variant-I TLS and static-PIE work end to end: `dyn_hello` prints "dynamic hello 42" and a qsort/snprintf/strlen binary matches qemu exactly; the dynamic fixture is in the e2e gate. 65 linux-user tests. |
| T2 IR | arena SSA, verifier, pass pipeline, multi-block region lifter and an executable stack-slot x86 backend (integer IR, block params, precise exit sites, safe/unsafe runners): 125 rox-t2 tests and ~3,900 generated-code executions compared against T0. `ROX_T2=1` runs it from the CLI with T0 fallback; `tools/e2e.sh` is 24/24 (T0/T1/T2 8 each). After ending regions at calls and adding LDP/STP, ADR/ADRP, bitfield, register-offset addressing and CCMP, `arith` compiles 9/9 regions with 288 T0 steps (was 4477); after lifting A64 SDIV/UDIV, divide fallbacks are zero and dynamic-hello is 629 regions / 9918 T0 steps (was 90,261). CLZ/RBIT/REV, SMULH/UMULH and MRS TPIDR_EL0 are lifted and executed too: aggregate T2 T0 steps fell 25,969 -> 9,268 and count/reverse/multiply-high vanished from the fallback table. A linear-scan register allocator (5 homes, live intervals, hints, parallel-copy edge handling, stack-slot kill switch) and region-ABI liveness pruning (blocks carry 1-5 params instead of 33; exit maps are all-Home) cut generated code 85-95% and compile time ~70%; 175 rox-t2 tests, e2e 24/24. V registers are untyped i128 state with 16-byte SIMD LDR/STR/LDP/STP, and integer three-same ADD/SUB/AND/ORR/EOR, MOVI/MVNI, DUP and CMEQ/CMGT/CMGE/CMLE/CMLT #0 are lifted and executed with VEX.128: dynamic-hello T2 T0 steps 2,561 -> 1,631 (-36%) and dynamic-work 5,071 -> 2,182 (-57%). Constant MRS (MIDR/CTR/DCZID/CNTFRQ/ID_AA64*) and DC ZVA/cache maintenance are lifted too, removing the mrs/cache families (aggregate T2 T0 steps 4,823 -> 3,773, -21.8%; dyn_hello 1,631 -> 1,182). SIMD lane/permute coverage includes UMOV/SMOV, INS, EXT, ZIP/UZP/TRN, immediate shifts and MLA/MLS. Indirect BR/BLR/RET exits compute their target in generated code and the CLI continues T2 there (no_pc 0; total T0 3,501 -> 959). A direct-mapped chain table now jumps straight to cached region bodies: dyn_hello dispatcher runs 2,914 -> 2,376 with 538/856 hits, dyn_work 3,473 -> 2,582 with 891/1,224 hits (ROX_T2_CHAIN=0 kill switch). Register compares, SMULL/SMULL2, byte MLA, LD1/ST1, FMOV, BIC/ORN/BSL/BIT/BIF, pairwise ADDP/SMAXP/UMAXP/SMINP/UMINP, every MOVI/MVNI/ORR/BIC immediate, TBL/TBX, SHLL/SSHLL/USHLL, SSHL/USHL (32/64) and DUP (element) are lifted: dyn_work 411 -> 270, dyn_hello 229 -> 207, pie_tls 241 -> 223. Lifting SHRN/SHRN2/RSHRN/RSHRN2 then collapsed the remaining T0 steps (dyn_hello 199 -> 71, dyn_work 262 -> 71, pie_tls 225 -> 71; -62.5% aggregate) after fixing a latent swapped-source BIT lowering that SHRN exposed. Exclusives, LSE atomics/CASP, MSR TPIDR_EL0 and the high-lane UMOV forms are lifted too: dyn_hello/dyn_work and the static-PIE fixtures now run with **zero T2 T0 steps**. T0 also executes ORR/BIC immediates as read-modify-write and SSHL .2d as an arithmetic shift. |
| difftest | 200/200 random programs, 5000-capture stress, opt-in deterministic clock; W-form EXTR re-enabled after the T0 fix. |
| T1 | green and wired into `rox run` via `ROX_JIT=1` on the identity-mapped `HostSpace`, falling back to T0 per unsupported block. CoreMark is 23.9x faster than T0 on the 20-iteration gate (6.45ms vs 154.4ms; qemu 5.79ms, so T1 is 1.10x qemu) and 35.4x T0 / 1.75x qemu at 100 iterations. Flag-neutral blocks/loops no longer round-trip NZCV (301->117 materialisations, 261->4 restores), NZCV packs via lahf/setcc, ALU results accumulate in the destination home, and template-shape work (move aliases, in-place ALU, home masks) cuts chained code -1.4% and count-mode code -34% with -2.5% dynamic host instructions. Minimal bitfield templates (2.19M -> 1.12M dynamic instructions), folded load/store addressing and direct CMP reduce the whole corpus -6.8% dynamic host instructions and -4.3% count-mode code bytes. Conditional exits now decide B.cond from the stored NZCV tuple, test CBZ values in place and use one bt for TBZ/TBNZ (a further -2.5% in-process A/B); the block-local value cache was measured neutral and stays off. 180 T1 tests, e2e 27/27 (crypto included), crypto fixture exact under T1. A persistent AOT cache (`rox aot`, `ROX_AOT_CACHE`) exports/imports translated blocks: CoreMark 3.03 -> 2.00 ms (+34%), arith +8%, zero translations on a hit, safe fallback on stale/corrupt caches. |
| decoder | BTI/hint fixed; LDAR/STLR/LDAXR/STLXR/LDXP/STXP, LSE LDADD/SWP/CAS and SIMD structure ops decoded. |
| crypto | AES (AESE/AESD/AESMC/AESIMC), SHA-1 (SHA1C/P/M/H/SU0/SU1) and SHA-256 (SHA256H/H2/SU0/SU1) decoded, executed on T0 and differentially tested against qemu-aarch64 -cpu max (FIPS-197 AES-128, SHA-1/SHA-256 "abc"); SHA-512/SHA-3/SM3/SM4 stay UNDEFINED. See [CRYPTO.md](CRYPTO.md). |

**Wave 3:**

1. Wire T1 into the Linux-user runner behind a flag: first implement the identity-mapped
   address space (docs/design/10), then translate a block, run it, fall back to T0 on
   Unsupported and handle BlockExit::Syscall; compare T1 vs T0 vs qemu on the whole fixture set.
2. T1 precise fault recovery maps and indirect-branch shadow dispatch.
3. System mode: Linux Image loader, stage-1 4 KiB translation, earlycon boot.
4. Linux: dynamic glibc + TLS, then signals and threads.
5. T2: lift rox-sem semantics into rox-ir, select x86, integrate regalloc2.
6. Softfloat in T0 and exhaustive FP conformance.
7. SVE/SVE2 decoding and a VL=256 predicate model on AVX-512 hosts.

**Wave 2 (P1 start):**

1. Fix the softfloat edge cases and wire it into T0's FP trap/fix-up path.
2. T1 template JIT for the same subset: static register map, flag liveness, BL/RET pairing,
   chaining, precise fault side tables; target at least 5 M guest insn/s.
3. T1-vs-T0 differential fuzzing driven by the qemu trace comparator, and perf counters.
4. Linux breadth: dynamic glibc binaries (PT_INTERP + relocations), initial signals, threads
   (raw clone), futex, /proc/self/maps, vDSO.
5. Branch/exception coverage: CBZ/CBNZ/TBZ edge cases, indirect dispatch.
6. Start system mode: S executor skeleton (Arm CPU model, PL011, DTB, direct kernel boot).
7. CoreMark and a small C benchmark matrix on T0 and T1.

## 2. Environment facts

- Repo: the conversation workspace, `.../home/xtlsoft/labs/rox` (Ubuntu WSL, x86-64).
- Toolchain: Rust 1.90.0, edition 2024. qemu-aarch64 8.2.2, qemu-system-aarch64,
  aarch64-linux-gnu-gcc 13.3.0 are installed.
- Host: Intel Core Ultra 7 265K (Arrow Lake): AVX2/FMA/BMI2, AES-NI, VAES, SHA-NI, SHA512,
  SM3/SM4, AVX-VNNI, no AVX-512, no AMX.
- crates.io and GitHub are reachable. New external dependencies are allowed when justified and
  must be declared in the owning crate's Cargo.toml.
- No approval prompts: never request sandbox escalation. The workspace is writable.

## 3. Dependency graph and interfaces

```
rox-a64  rox-mem  rox-softfloat
   |        |          |
   +----+---+          |
        |              |
     rox-sem           |
        |              |
     rox-state (uses rox-a64)
        |              |
     rox-interp  <-----+
        |
     rox-runtime --- rox-cache, rox-t1, rox-t2
        |
     rox-linux-user, rox-system
        |
     rox-cli
```

Shared contracts, already committed and stable:

- **rox-a64::Op / Inst / MemAddr / SysReg / Persona** — the decoded-instruction contract. Variants
  may be appended; existing variant layouts must not change without telling the orchestrator.
- **rox-state::CpuState** — guest architectural state. x0..x30, sp, pc, nzcv, fpcr, fpsr,
  tpidr_el0, exclusive monitor, rel_pending, v0..v31.
- **rox-mem::Memory** — byte-exact little-endian read/write plus load/store/read_uN helpers.
  FlatMemory is the test implementation.
- **decode(word, addr, &Persona) -> Inst** — never panics, returns Op::Unallocated for undefined.

Rules for extending the contract:

1. Append Op variants; do not repurpose or renumber existing ones.
2. If an existing variant needs a new field, message the orchestrator first.
3. Interp must use a wildcard arm for variants it does not execute yet and return its
   unimplemented error rather than panicking.

## 4. Team roster and ownership

Each team owns the listed paths. No team edits another team's paths. Every team may add tests
inside its own crate, and may add a dev-dependency to its own Cargo.toml. Root Cargo.toml,
rust-toolchain.toml, docs/PLAN.md and docs/design/** are orchestrator-owned.

| Team | Model | Owns | Deliverable |
|------|-------|------|-------------|
| a64-decoder | Claude Opus 5.5 | crates/rox-a64/src/{decode,disasm}.rs, tests | Full core A64 decoder + disassembler + tests |
| t0-interp | GPT-6 Astra | crates/rox-sem, crates/rox-interp | Semantics helpers + T0 execution of the decoded subset |
| linux-user | Claude Opus 5.5 | crates/rox-mem, crates/rox-linux-user | ELF loader, address space, syscalls, runner |
| x86-asm | GPT-6 Astra | crates/rox-asm | x86-64 encoder (legacy/VEX subset) + tests |
| softfloat | Claude Opus 5.5 | crates/rox-softfloat | IEEE-754 binary32/64 core + tests |
| runtime-cache | GPT-6 Astra | crates/rox-runtime, crates/rox-cache | Platform trait, dispatcher, executable code cache |
| harness | orchestrator / later | crates/rox-difftest, xtask, .github | Fixtures, differential runner, CI |
| t1-jit (wave 2) | TBD | crates/rox-t1 | Template JIT |
| t2 (wave 3) | TBD | crates/rox-ir, crates/rox-t2 | SSA compiler |

## 5. Working rules

1. Read docs/PLAN.md and the relevant docs/design/*.md before coding.
2. Keep crates no_std where they already are. Tests may use std.
3. Run `cargo fmt` and `cargo test -p <your-crate>` before committing. Do not run
   `cargo build --workspace` while other teams are mid-edit; it is normal for another crate to be
   temporarily broken. Use `cargo test -p <crate>` and, if needed, `cargo check -p <crate>`.
4. Commit only your own paths:
   `git add crates/rox-X && git commit -m "[team] ..."`.
   Never `git add -A`, never amend, never rebase, never push.
5. Prefer many small commits. If you must leave a stub, mark it `todo!(...)` in a way that
   compiles, not `unimplemented!()` on a path a test can hit.
6. Every public item gets a doc comment. No unsafe without a safety comment.
7. Report back: files changed, tests run, what works, what is missing, and the exact next step.
8. Do not stop at scaffolding: tests must exercise behaviour, not just compilation.

## 6. Integration protocol

- The orchestrator merges by committing integration fixes and running the workspace suite after
  each wave.
- Cross-team API changes are announced through the orchestrator; do not edit another crate to
  make your code compile.
- If your crate needs a type from another crate, use the existing contract. If it is missing,
  implement the missing piece in your own crate first and report the gap.

## 7. Wave 1 acceptance in detail

### a64-decoder
- Decode all of: add/sub immediate/shifted/extended/carry, logical immediate/shifted, move wide,
  bitfield, extract, conditional select/compare, ADR/ADRP, branches (B/BL/B.cond/CBZ/CBNZ/TBZ/
  TBNZ/BR/BLR/RET), loads/stores (unsigned/scaled/unscaled/pre/post/register/literal, pairs,
  exclusives, LSE atomics), MADD/MSUB/SMULH/UMULH/SDIV/UDIV, variable shifts, CLZ/RBIT/REV,
  CRC32/CRC32C, MRS/MSR/hints/barriers/SVC/BRK/HLT, DMB/DSB/ISB, and scalar FP
  (FADD/FSUB/FMUL/FDIV/FSQRT/FMA/FMIN/FMAX/FMINNM/FMAXNM/FCMP/FCVT/FRINT/FRECPE/CSEL/FMOV).
- Return Op::Unallocated (never panic) for reserved encodings.
- Disassembler renders every implemented variant.
- Tests: hand-checked encodings for every family, property tests that decode never panics, and a
  disassembler round-trip sanity set.

### t0-interp
- `execute(&mut CpuState, &mut impl Memory, &Inst) -> Result<(), Trap>` plus
  `step(state, mem) -> Result<(), Trap>` that fetches at state.pc, executes and advances pc
  (branches set pc directly).
- Correct NZCV for add/sub/logical/carry/compare, including Arm carry polarity.
- 32-bit writes zero-extend; XZR discards; SP contexts handled.
- Loads/stores with all addressing modes, endianness, signed extension, pair writeback,
  exclusives and LSE atomics.
- Unaligned ordinary accesses allowed; exclusive accesses require natural alignment.
- Memory faults return Trap::MemoryFault with guest PC and access info.
- SVC returns Trap::Syscall with the guest register file intact (linux-user owns the ABI).
- Unit tests per instruction family, including flag edge cases, branches and memory faults.

### linux-user
- ELF64 little-endian AArch64 loader: ET_EXEC and ET_DYN/static-PIE, PT_LOAD with bss, entry,
  `PT_GNU_STACK` ignored; rejects non-AArch64 and non-ELF with clear errors.
- Synthetic initial stack: argc, argv, envp, auxv (AT_PAGESZ=4096, AT_HWCAP/HWCAP2 from Persona,
  AT_RANDOM, AT_PHDR/PHENT/PHNUM, AT_ENTRY, AT_UID/EUID/GID/EGID, AT_SECURE=0), 16-byte aligned.
- A `Memory` implementation over a VMA table covering guest zone [64 KiB, 2^45), with map,
  unmap, protect, brk, mmap basics.
- Syscall dispatch for the generic arm64 table: write, writev, read, openat, close, fstat/statx,
  lseek, brk, mmap, munmap, mprotect, rt_sigaction (stub), prctl (identity stubs), uname,
  getpid/gettid, exit, exit_group, set_tid_address, set_robust_list, futex (basic), clock_gettime,
  getrandom, ioctl (pass-through for common), and unknown-number -> ENOSYS. Translate arm64 O_*
  flag values where they differ.
- `run_static(path, argv, envp) -> ExitStatus` that loops rox-interp::step, handles SVC and
  exit, and returns the guest exit code.
- Tests: parse a fixture ELF built by xtask; run a hand-made tiny ELF that does
  write(1, "hi\n", 3); exit(0).

### x86-asm
- Table-driven emitter with labels, fixups and relocation of rel8/rel32 branches.
- Encode: mov (r/r, r/imm, r/m, m/r), lea, add/sub/and/or/xor/cmp/test, inc/dec, neg/not, imul,
  mul/div/idiv, shifts, movzx/movsx, setcc, cmovcc, jcc, jmp, call, ret, push/pop, nop, syscall,
  cpuid, rdtsc, endbr64, and a VEX subset (vmovdqu/vmovdqa, vpaddb/w/d/q, vpxor, vpcmpeq*,
  vpshufb, vzeroupper).
- Tests: known-good byte sequences from the Intel SDM, plus label/fixup resolution.

### softfloat
- binary32 and binary64: add, sub, mul, div, sqrt, fma, compare, min/max (Arm semantics),
  conversions to/from int (all rounding modes, saturation, NaN behavior), int/float/pack/unpack,
  default NaN, FPCR rounding modes, FZ, cumulative exception flags.
- Tests: exhaustive-ish on a curated corpus and randomized differential tests against host f64
  for RN cases; explicit edge-case tables for NaN, inf, subnormal, signed zero, rounding.

### runtime-cache
- `rox-runtime`: Platform trait (reserve/map/protect memory, take faults, time, kick), a
  Dispatcher that steps T0 for now, Trap/ExitStatus types, safepoint flag.
- `rox-cache`: a double-mapped (RW view + RX view) executable region allocated with memfd on
  Linux, a bump allocator, chaining/patching primitives, and an epoch-based invalidation API.
  Unit tests for allocation/patching; the mmap path is behind a Linux cfg.

## 8. Non-goals for wave 1

Full AARCHMRS generation, exhaustive 2^32 decode agreement, NEON/SVE/SME semantics, signals,
threads, system mode, T1/T2 code generation, persistent cache. These are later waves; do not
block wave 1 on them.

## 9. CI gates and local runs

`tools/ci.sh` is the local entry point for the same gates as
[`.github/workflows/ci.yml`](../.github/workflows/ci.yml). It needs no CI-only environment,
streams every gate to `target/ci/<gate>.log`, prints a PASS/FAIL/SKIP summary and exits
non-zero only when a gate fails. `./tools/ci.sh --list` shows the gate names; run a subset with
`./tools/ci.sh fmt clippy test`. Gates run sequentially because they share Cargo's `target/`
directory; Cargo already parallelises compilation and test execution within a gate.

| Gate | Command | Proves |
|------|---------|--------|
| format | `cargo fmt --all --check` | rustfmt is clean across the workspace |
| clippy | `cargo clippy --workspace --all-targets -- -D warnings` | no compiler or clippy warnings |
| test | `cargo test --workspace -- --skip real_linux_image_earlycon_boot` | every crate and harness test, including signals, SVE discovery and T2 vector/SIMD |
| guests | `cargo xtask guest-tests` | static, static-PIE and dynamic aarch64 fixtures build |
| e2e | `ROX_E2E_STRICT=1 ./tools/e2e.sh` | 27/27: T0, T1 and T2 on every fixture plus the crypto fixture |
| busybox | `cargo xtask rootfs && ./tools/busybox-e2e.sh` | 8/8 Alpine musl busybox applets match qemu |
| coremark | `cargo run -p xtask -- coremark --iterations 20 --run` | qemu-identical CoreMark CRCs under T0 and T1 |
| difftest | `cargo xtask difftest` and `cargo test -p rox-difftest --test sve_differential` | RISU-lite differential plus the SVE qemu differential |
| system | `./tools/system-boot.sh` | the Alpine Image + initramfs boot reaches earlycon, GICv3 and arch_timer |
| rustdoc | `cargo doc --workspace --no-deps` | documentation builds for every crate |
| docs | `./tools/docs-link-check.sh` | relative links in README and `docs/**/*.md` resolve |

Skip and failure policy:

- Missing external tools are explicit skips, not failures: `e2e`, `busybox`, `coremark` and
  `difftest` need `qemu-aarch64`; `guests`, `e2e`, `coremark` and `difftest` need
  `aarch64-linux-gnu-gcc`; `e2e` also needs the `/usr/aarch64-linux-gnu` sysroot for its
  dynamic fixtures. CI installs all of them, so a CI skip means something is wrong with the
  runner, while a developer without the Arm tools still gets fmt/clippy/tests/rustdoc/docs.
- The system-mode images are not committed. Cached `testdata/images` files are SHA-256
  verified on every run; `ROX_SYSTEM_IMAGES_URL` (wired to a repository secret in CI) or
  `ROX_SYSTEM_ALLOW_DOWNLOAD=1 ./tools/fetch-system-images.sh` fetches the pinned Alpine
  v3.20.9 / 6.6.134-0-virt netboot files and extracts the raw `Image`. With neither a cache
  nor a URL, the gate reports `SKIP`; it never downloads implicitly.
- The `test` gate excludes `real_linux_image_earlycon_boot` so the 30-second boot test runs
  once, in the `system` gate. Every other workspace test runs in `test`.
- The `system` gate is deliberately an earlycon/GICv3/arch_timer smoke test at the default
  150M-instruction budget. The full Alpine initramfs emergency-recovery-shell path described in
  STATUS.md needs roughly 3B instructions, so it stays documented but is not a CI gate; adding
  it would make CI minutes long and fragile on a shared runner.
- Do not relax a gate to hide a crate failure. Clippy stays at `-D warnings`; Rustdoc is built
  without `RUSTDOCFLAGS=-D warnings` only because the existing crate docs have broken
  intra-doc links and unclosed HTML tags, which are documentation work in the owning crates.
  If a gate is red, fix the underlying crate or report it; `tools/ci.sh` deliberately keeps
  running the remaining gates so one failure does not mask another.

