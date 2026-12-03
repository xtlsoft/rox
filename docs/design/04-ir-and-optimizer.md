# 04 — rox IR and the T2 optimiser

Detail and rationale: [research memo](../research/design-memo.md) §1.4, §2.3, §12.

## 1. IR shape (`rox-ir`, `no_std`)

* SSA with block parameters (no phis). Arena-allocated with `u32` indices and no per-node heap
  allocation. Types: `i1…i128`; `v128/v256/v512` with lane types; `pred<esize>`; `nzcv<kind>`.
* Guest state is accessed through explicit `Get/Set{Reg,V,Z,P,Nzcv,Fpcr}` ops. SSA construction
  is one forward pass, because regions are reducible by construction.
* Memory: one alias class for guest memory plus distinct classes for guest-context fields. Loads
  are never forwarded across guest stores unless the addresses are provably equal or disjoint
  (same base + constant offsets covers about 95%: prologue/epilogue pairs).
* Facts on values: "zero-extended from 32", "upper vector bits zero", "untagged",
  "aligned to N".
* SVE vectors have a fixed size in the IR, because VL is fixed per process.
* Exits carry a **state map** (which value holds each guest register); faulting ops carry
  **recovery maps** (01 §6).

## 2. Passes

1. Guest-state forwarding and dead `Set*` elimination across the region.
2. Flag liveness and **rematerialisation** of compares next to their consumers (02 §3).
3. Constant folding and **de-hoisting**: registers holding known constants or addresses become
   immediates or displacements again. Absolute addresses become `disp32`.
4. Address-mode fusion (shifted/extended offsets → SIB) and writeback sinking.
5. Fence relaxation (STLR, redundant DMBs), litmus-gated.
6. **Idiom fusion**: LL/SC loops → locked ops; AES round chains (key reassociation); SHA256
   H/H2 pairs with shuffle folding; CRC loops → VPCLMULQDQ folding; movemask/popcount/SAD/
   remainder/ctz idioms; jump tables; PLT stubs; SME int8 GEMM loops → AMX (late).
7. Loop optimisations on hot loops: LICM of guest-state accesses, keeping loop-carried guest
   registers in host registers, strip-mined polls.
8. Profile-guided devirtualisation of indirect branches, with the region continuing through the
   target.
9. SLP widening of NEON to 256/512-bit (later).

Every pass has a kill switch and consumes **optimisation fuel**, so the differential fuzzer can
bisect miscompiles automatically.

## 3. Backend (`rox-t2` + `rox-asm`)

* A tree-pattern instruction selector over each block's DAG. It knows x86 addressing modes,
  load-op folding, flag-free forms while flags are live, and the host tier (v3/v4/avx10/apx/amx).
* `regalloc2` with fixed constraints (RAX/RCX/RDX uses, T1-map conformance at exits), then a
  post-pass that folds spills into ModRM.
* Emission: code, chaining sites, recovery maps, and perf jitdump records.
* `rox-asm` is a table-driven encoder (legacy, VEX, EVEX, REX2). `iced-x86` is used only in tests,
  to cross-check encodings.
