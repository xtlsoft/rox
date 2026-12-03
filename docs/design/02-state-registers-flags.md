# 02 — Guest state, register mapping, condition flags

Detail and rationale: [research memo](../research/design-memo.md) §2–§3.

## 1. `CpuState`

One per guest thread (user mode) or vCPU (system mode). It is 64-byte aligned and addressed
through a **pinned `RBP`, biased by +128** so that the 32 GPR slots fit in `disp8`.
`[rbp+disp8]` needs no SIB byte or REX.B, and constant-displacement accesses from a stable base
are what modern memory renaming handles best. Hot fields come first: x0–x30, SP, NZCV spill image,
FPCR/FPSR, TPIDR_EL0, exclusive monitor record, `rel_pending` (05 §4), poll pointer, then V/Z/P
registers, FFR and lazily allocated ZA.

**Guest SP is never host RSP.** RSP stays a real host stack so that guest BL/RET can be
host CALL/RET (01 §5), Windows SEH and POSIX signals don't write into guest memory, and Rust
helpers get an ABI-conforming stack.

## 2. GPR mapping

### 2.1 Non-APX hosts (16 GPRs)

| Host | Role |
|------|------|
| RSP | host stack (return-address stack for BL/RET pairing, helper frames) |
| RBP | `CpuState` + 128 |
| RAX, RCX, RDX | scratch: mul/div, cmpxchg, `lahf/seto` flag parking, `jrcxz`, return checks |
| RBX, RSI, RDI, R8–R15 (11) | T1: static homes of the 11 hottest guest registers; T2: allocatable |

* The **T1 static map** is also the inter-unit calling convention: every unit entry and exit
  conforms to it, so chaining never shuffles registers.
* The map is **chosen from data and set per process**. The starting point is
  {SP, x0–x4, x8, x19–x21, x29}, measured with a dynamic register-use histogram over the
  benchmark corpus. Go binaries (x28 = g, x26/x27), Android ART (x19 thread, x20 marking) and
  C/C++ have different hot sets. The map is part of the persistent-cache key.
* x30 lives in memory by default. With the low-address policy (05 §1), `BL` writes it with one
  `mov qword [rbp+x30], imm32`. Promote it if the return checks show up as hot.
* Memory-resident guest registers are used directly as x86 memory operands
  (`add rbx, [rbp+0x38]`, one fused uop). T1 never loads a value and then operates on it in a
  separate step.
* **T2** allocates all 14 non-pinned GPRs inside a region. It uses `regalloc2` with fixed-register
  constraints and folds spilled uses into memory operands. Live ranges are split at loop
  boundaries, and the region conforms to the T1 map at entry and side exits. Goal: no reloads in
  innermost loops with ≤ 14 live integer values. T2 also **de-hoists**: guest registers that hold
  known constants or addresses (the Arm compiler hoisted them because Arm immediates are small)
  become immediates and displacements again.

### 2.2 APX hosts (Nova Lake / Diamond Rapids, not shipping as of 2026-11)

32 GPRs, NDD three-operand forms, `{nf}` no-flags forms, CCMP/CTEST with a default-flags value
(effectively AArch64 `CCMP`) and CFCMOV. With APX, guest registers map almost 1:1 and the flag
preservation rules below mostly disappear. Design the backend to be host-parametric, but don't
depend on APX. Develop and test this path under Intel SDE.

### 2.3 Vector registers

There are 32 V registers but only 16 xmm/ymm on AVX2 (32 on AVX-512/AVX10). The same scheme
applies: a static T1 map for the hottest registers (v0–v7, then by histogram), the rest as memory
operands of VEX instructions, and region allocation in T2. Scalar FP and VEX.128 writes zero the
upper bits on both architectures, and the IR tracks "upper bits known zero" to avoid redundant
moves. Never use legacy-SSE encodings: they cause false dependencies and SSE/AVX transition
penalties.

### 2.4 Low-address immediates

Guest executables are loaded below 1 GiB (05 §1). ADRP/ADR results and return addresses then fit
in `imm32`/`disp32`, so `adrp x0, sym; ldr x1, [x0, #lo]` becomes one load with an absolute
`disp32`, and BL's return address becomes a 32-bit immediate. Each site checks whether the
constant fits; correctness never depends on it.

## 3. Condition flags

### 3.1 The problem

AArch64 writes flags only from S-suffixed instructions, CCMP and FCMP, and compilers freely place
flag-neutral instructions between a compare and its consumer. On x86 almost every ALU instruction
clobbers EFLAGS. So the job is not "compute flags lazily". It is to **keep the host from
destroying flags the guest still considers live**, and to get the carry polarity right.

### 3.2 Mapping

N↔SF, Z↔ZF and V↔OF always. Carry depends on the producer:

| Producer kind | x86 | Relation |
|---|---|---|
| SUBS/CMP/SBCS/NEGS, and CMN #imm≠0 as `cmp r,-imm` | `sub/cmp/sbb` | **C = ¬CF** ("sub polarity") |
| ADDS/CMN/ADCS | `add/adc` | C = CF |
| ANDS/TST/BICS | `and/test/andn` | C = V = 0 |

After a sub-kind producer, all 14 Arm conditions map to one x86 cc
(HS→AE, LO→B, HI→A, LS→BE, GE/LT/GT/LE→GE/L/G/LE, …), so `cmp; b.cond` becomes a macro-fused
`cmp; jcc`, one uop, the same as native code. Carry chains: `adds; adcs` → `add; adc` and
`subs; sbcs` → `sub; sbb` map 1:1 (Arm SBC with CF = ¬C is exactly x86 `sbb`). Only mixed
chains pay a `cmc`. `csetm cc` → `sbb r,r`; `cinc` after an add → `adc rd,0`.

### 3.3 Representation policy (static, no `cc_op` at run time)

1. **Fuse** the producer and consumer when they are adjacent or separated only by flag-preserving
   host code.
2. **Preserve**: while flags are live, translate the instructions in between with flag-free host
   forms: `lea`, `mov r32, imm` (not `xor`), BMI2 `shlx/shrx/sarx/rorx/mulx/pext/pdep`, `not`,
   `bswap`, `movzx/movsx`, `cmov`, `setcc`, loads, stores and all VEX SIMD. Note that
   `bzhi/andn/bextr/blsr/lzcnt/tzcnt/popcnt` **do** write flags. `pext r, r, mask` works as a
   flag-free AND.
3. **Rematerialise** (T2): sink or duplicate the `cmp` next to its consumer.
4. **Park** as a last resort with `lahf; seto al` (2 uops), and restore with `add al,0x7f; sahf`.
5. On APX, use `{nf}` forms.

Flag liveness is cheap even in T1 because instructions are fixed width. Scan forward from each
producer along both arms of direct branches, with a bound, and cache a 4-bit live-in mask per
block.

### 3.4 Unit boundaries

* At unit boundaries where the successor's live-in mask needs it, the canonical form is
  **NZCV in EFLAGS with sub polarity**. After a CMP this is free. A live C from an add costs a
  `cmc`, and one from a logic op costs an `stc`.
* Glue code must be flag-free wherever flags may be live. That covers chaining jumps, safepoint
  polls (a pointer load, 01 §6), tier-up counters (prefer sampling) and return landing-pad checks
  (`lea rcx,[rcx-R]; jrcxz`).
* Indirect lookups need a range check, which clobbers flags. In strict mode, park the flags in AX
  first (+2 uops per indirect branch or return). Blocks with a non-empty live-in mask get an
  indirect-entry stub that restores them.
* An **`abi-flags` mode** assumes NZCV is dead across BL/BLR/RET, which holds for all
  AAPCS64 compiler output, and uses the cheaper flag-clobbering sequences. The profile records
  evidence per binary so this can be enabled safely. The default is strict.

### 3.5 Specific instructions

* **CCMP/CCMN**: treat `cmp a,b; ccmp c,d,#nzcv,cc1; b.cc2` as `cc1 ? cc2(c,d) : K`, where K is a
  compile-time constant. The default lowering is **branchless operand-select** (`cmov` a constant
  operand into the second compare, 3–5 uops). Lowering it to branches would turn data-oblivious
  guest code (MAC comparisons) into a timing leak, so that is opt-in only. On APX, use native
  `ccmp{dfv}`. Never lower CSEL/CSET/CCMP to branches.
* **CSEL/CSINC/CSINV/CSNEG** → `cmov` family. **FCSEL** → `vblendvpd` when fused with FCMP.
* **FCMP** → `vucomisd`, choosing the operand order so that each Arm condition is one host cc
  (GT/LE: `a,b` A/BE; MI/PL: `b,a` A/BE; HI/LS: `b,a` B/AE; VS/VC: P/NP). EQ/NE need a `jp`+`je`
  pair, as native x86 does. Escaping FCMP flags are rebuilt in canonical form. Use quiet compares
  so that NaN-laden data doesn't trap (06).
* **CBZ/CBNZ/TBZ/TBNZ** are flag-neutral on Arm, but `test` clobbers flags. When flags are live
  across them (bignum carry loops), use `mov rcx, r; jrcxz` or `setc`/restore. This is the most
  common place for a naive translator to silently corrupt carry chains.
* **MSR/MRS NZCV**, RMIF, SETF8/16, CFINV (`cmc`), AXFLAG/XAFLAG go through the parked image.
  They are rare.
