#![allow(clippy::doc_lazy_continuation)]
//! AArch64-to-rox-IR region lifter: the T2 front end.
//!
//! # Contract
//!
//! [lift_region] decodes A64 instructions starting at a guest PC, forms a region of up to
//! [RegionConfig::max_blocks] basic blocks and [RegionConfig::max_insns] instructions, and returns
//! one verified [Function]. [lift_block] is the same operation with [RegionConfig::default].
//!
//! ## Region formation
//!
//! Block starts are the entry PC, every direct branch target, every conditional fall-through and
//! every instruction-cap fall-through. A block ends at the first terminator, at the next known
//! block start (a fall-through edge), or after [RegionConfig::max_block_insns] instructions.
//! Direct B/B.cond/CBZ/CBNZ/TBZ/TBNZ edges are followed; loop back-edges are therefore ordinary CFG
//! edges and loop headers are ordinary blocks. A target that cannot be fetched, decoded or fitted
//! in the block/instruction budget is a region exit instead of an error.
//!
//! Calls (BL/BLR), indirect branches (BR/RET), SVC and HLT stop region formation: they are exits
//! whose continuation is resolved by the runtime from the guest state, not by a CFG edge. A direct
//! BL still records the callee PC as an exit, and BR/BLR/RET record the architectural register
//! that holds the target (see [RegionExit::target_reg]). The region has no placeholder successor
//! blocks and no later splicing step: every IR block either contains guest code, is the entry
//! preheader, or is an explicit exit pad that only describes the state at a region exit.
//!
//! One kind of BR keeps going inside the region: a bounded byte jump table (`cmp; b.ls; ldrb;
//! adr; add sxtb #2; br`, a compiled dense `switch`) whose table address the region proves
//! constant (`switch_candidates`). Once the direct successors are placed, the table is read at
//! lift time, its targets join the region (up to `MAX_SWITCH_BLOCKS` beyond the block budget),
//! and the BR lowers to a chain of `target == pc` tests branching to them, ending in the usual
//! indirect exit; the table read only discovers candidates, so a table that changes later
//! costs speed, never correctness. An interpreter loop then stays in one region instead of
//! leaving and re-entering through the dispatch table at every bytecode.
//!
//! ## Block parameters
//!
//! The function layout is:
//!
//! ```text
//! bb0 preheader: get-state for the live header parameters; br bb1(args)
//! bb1 header:    pruned parameters; guest code for entry_pc
//! ...            one block per guest basic block, each with its own pruned parameter list
//! ...            exit pads: no parameters, unreachable(all-home state map)
//! ```
//!
//! The preheader is the function entry. A branch back to entry_pc targets the header, so the
//! header is a real loop header and its parameters are initialised by the preheader on the first
//! iteration and by the back-edge on later iterations.
//!
//! Parameter policy: the lifter computes per-block live-in/live-out over the guest state keys
//! (x0..x30, SP, NZCV and the V registers the region touches) for the region CFG, and a block
//! receives a parameter only for a key that is **live-in and read before its next definition in
//! that block** (its upward-exposed use). Keys that are live only because a later exit observes
//! them are *not* threaded: a pass-through value does not become a parameter. The preheader
//! initialises just the live header parameters from GetState, and an edge passes an argument for
//! each of its target's parameters only, reading a key the source block does not currently hold
//! straight from CpuState. Parameter order is the canonical key order (x0..x30, SP, v0..v31,
//! NZCV), and the types are i64 for GPRs and SP, **i128 for V registers** and nzcv<unknown> for
//! NZCV. A parameter's value and the architectural home always agree because every state write is
//! committed with SetState; the parameters exist so that a read near the top of a block (and a
//! loop-carried value on a back edge) does not have to reload CpuState.
//!
//! NZCV is canonicalised at an edge with a get-state when the current SSA value came from a typed
//! flag producer (nzcv<add>/nzcv<sub>/nzcv<logic>), because the canonical block-parameter type is
//! nzcv<unknown>. The coalescing pass can still remove a parameter whose incoming value is
//! identical on every edge; a loop-carried parameter survives.
//!
//! ## State and recovery maps
//!
//! Every terminator (including unreachable) carries a [rox_ir::StateMap] naming every live key,
//! so the map remains complete for the IR contract and the verifier. A state write is committed
//! with SetState before the next instruction executes - except a V-register write inside a loop
//! that stays in the region, which is *lazy* (`is_lazy_key`, `block_cyclic`): it only updates
//! the SSA value, the key becomes dirty, and every observation writes it home. An exit or helper
//! state map names each dirty key as a [rox_ir::StateLocation::Value] (the backend stores it
//! before leaving) and every other key at its Home; a recovery map names every live value
//! anyway. Dirt flows along the edges inside one loop and only into blocks that read the key
//! (`block_dirty_in`); any other edge on which the key can still be observed commits it in a
//! pad on that edge (`committing_edge`), or once before the branch when both edges need it, and
//! a key every path rewrites before it can be observed is dead and dropped
//! (`block_needed_in`). A loop's vector accumulators therefore stay out of CpuState until the
//! loop exits. Exit pads need no parameters and no edge arguments. Every load and store carries
//! a [rox_ir::RecoveryMap] whose guest_pc is the instruction address and whose entries name
//! every live key before the access and before any base-register writeback.
//!
//! ## Control-flow exits
//!
//! [LiftedRegion::exits] lists every edge that leaves the region:
//!
//! | terminator | exit | kind | target |
//! |---|---|---|---|
//! | B / conditional arm / cap fall-through outside the region | target PC | Branch / Fallthrough | a constant PC |
//! | BL | callee PC | Call | a constant PC |
//! | BR Rn / BLR Rn (Rn != x30) / RET Rn | none | Indirect / Return | the architectural Rn |
//! | BLR x30 | none | Indirect | unknown (the link write destroys it) |
//! | HLT | none | Halt | none |
//! | SVC | resume PC | Syscall | a constant PC |
//!
//! An [ExitKind::Indirect] or [ExitKind::Return] exit carries no statically bound PC, but for
//! BR/BLR/RET it does carry the register that holds the target, and every guest state write is
//! committed with `SetState`, so the register's architectural home in `CpuState` is
//! authoritative when the region exits. The T2 backend therefore reads that register at the
//! exit and writes it to `state.pc`, which lets the dispatcher continue in T2 at the computed
//! target instead of re-executing the branch under T0.
//!
//! Unconditional and conditional out-of-region edges branch to a parameterised exit pad; the pad
//! has no guest code and its only terminator is unreachable. A **call is a dispatch exit, not an
//! IR call**: BL writes the link register and branches to an exit pad whose bound PC is the
//! callee, so a dispatcher that follows [LiftedRegion::exits] resumes at the callee with x30
//! already holding the continuation. Control returns to the continuation through the guest's own
//! RET, which is itself a [ExitKind::Return] exit with no statically known target (its computed
//! target is the architectural x30). The IR therefore never contains a call terminator, and a
//! region never contains a callee body.
//!
//! BLR cannot name its target statically either, but it does not have to: the target is the
//! architectural value of Rn, and by the time the region exits the link register already holds
//! the continuation. Only `BLR x30` is genuinely unknown, because the link write overwrites the
//! only copy of the target; that one form keeps the no-target exit and the dispatcher finishes
//! the single instruction under T0 from the recorded source PC (which writes the same link value
//! again and jumps there).
//!
//! ## Documented gaps
//!
//! * No chaining: BR/BLR/RET end the region, and the dispatcher must lift and compile a new
//!   region at the computed target. The target itself is computed by the backend at the exit, so
//!   the branch costs no T0 step except for `BLR x30`.
//! * No calls inside a region: BL/BLR are exits; callee return values and stack effects are not
//!   modelled, and a callee is a separate region.
//! * Scalar and packed FP arithmetic are lifted (see the two floating-point sections below),
//!   including the binary16 slice whose binary32 evaluation rounds once to the same value and
//!   the exact BFloat16 slice; crypto, CRC and add/sub-with-carry are not.
//!   Barriers
//!   (`DMB`/`DSB`/`ISB`), `NOP` and the hint space are lifted as no-ops, matching rox-interp's
//!   single-process functional model. `CLREX` is still **not** lifted: it clears the exclusive
//!   monitor, which the IR keeps in CpuState outside the SSA state keys, so it stays in T0 where
//!   the monitor lives (lifting it as a no-op would diverge after a T0-executed `LDXR`).
//! * The single-register **exclusives** `LDXR`/`LDAXR`/`STXR`/`STLXR` at B/H/S/X are lifted.
//!   `LDXR`/`LDAXR` arm the same `CpuState::exclusive_addr/value/size/valid` monitor rox-interp
//!   uses, so a T0 step between the two halves observes exactly the same state; `STXR`/`STLXR`
//!   evaluate the monitor match, clear it in every case and write the 0/1 status to `Ws`. Pair
//!   (`LDXP`/`STXP`) and vector (`LDXR Q`) exclusives stay in T0: their monitor value is a hash
//!   of two or sixteen bytes and no dynamic fixture uses them.
//! * The LSE read-modify-writes `LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/`LDSMIN`/`LDUMAX`/
//!   `LDUMIN`/`SWP` and `CAS` at B/H/S/X are lifted, as is `CASP` at W/X (the decoder leaves
//!   CASP unallocated, so the lifter synthesises the existing `Op::Atomic` shape for it).
//!   `LSE` and `CAS` lower to `AtomicRmw`, whose result is the old value: the add-family and
//!   `SWP` write it to `Wt`, while `CAS` writes it to `Ws` and leaves `Wt` untouched. `LDAR`/
//!   `STLR` already decode as ordinary `LDR`/`STR`, which is exactly equivalent for this
//!   single-threaded guest model.
//! * The SIMD&FP **load/store** class is lifted: `LDR/STR Q`, `LDP/STP Q`, and the D/S/H/B
//!   low-lane forms with their architectural zero-extension, in the unsigned-offset, pre/post-index
//!   and register-offset addressing modes (and LDR literal).
//! * The 128-bit **integer** SIMD data-processing slice is lifted (see [decode_simd]):
//!   three-same `ADD`/`SUB` at 8/16/32/64-bit lanes and `MUL` at 8/16/32-bit lanes (A64
//!   encodes no `.2d` multiply), the bitwise `AND`/`ORR`/`EOR`, the `MOVI`/`MVNI` modified
//!   immediates at every `cmode` the architecture defines (including the `MSL #8`/`MSL #16`
//!   ones-filled forms, the byte replicate and the 2D bitmask), the matching `ORR`/`BIC`
//!   modified immediates, `DUP (general)` and the `CMEQ`/`CMGT`/`CMGE`/`CMLE`/`CMLT #0`
//!   compares, each at `Q = 0` and `Q = 1`. A `Q = 0` instruction zeroes the upper 64 bits of
//!   its destination, as the architecture requires.
//! * The rest of the **integer arithmetic** three-same group is lifted too:
//!   `SMAX`/`UMAX`/`SMIN`/`UMIN` and `SABD`/`UABD` at 8/16/32-bit lanes, `SABA`/`UABA`
//!   (the absolute difference added to the destination), `SQADD`/`UQADD`/`SQSUB`/`UQSUB`
//!   at every lane size (they and `ADD`/`SUB` are the only three-same arithmetic forms A64
//!   encodes at 64-bit lanes), and the halving `SHADD`/`UHADD`/`SHSUB`/`UHSUB`/`SRHADD`/
//!   `URHADD` at 8/16/32-bit lanes.
//!   The saturating forms accumulate the architectural `FPSR.QC` bit in the IR (see the FPSR
//!   policy below).
//! * The **by-element** multiply family is lifted: `MUL`, `MLA` and `MLS` with an indexed
//!   element of `V0`-`V15` at 16- and 32-bit lanes (`Vm.H[i]`, `Vm.S[i]`). The lifter
//!   broadcasts the element with `VectorLaneExtract` + `VectorDup`, so the multiply itself is
//!   the ordinary packed lane-wise form.
//! * The across-lane **reductions** `ADDV`, `SMAXV`, `UMAXV`, `SMINV` and `UMINV` are lifted
//!   (`VectorReduce`, reduced into one scalar lane and zero-extended into the V register).
//! * `LD1R` (load one element and replicate it) is lifted, including the post-index forms, to a
//!   per-element load plus `VectorDup`.
//! * The SIMD **lane**, **alignment**, **permutation**, **immediate-shift**, **register-compare**,
//!   **widening-multiply**, **multiply-accumulate** and **structure-access** families are lifted
//!   too:
//!   `UMOV`/`SMOV` (lane to GPR, zero- or sign-extended to 32/64 bits), `FMOV` between a
//!   GPR and a scalar FP register (the low-lane transfer, not FP arithmetic), `INS (general)`
//!   and `INS (element)` (GPR or V lane to a V lane), `EXT` at every legal byte offset,
//!   `ZIP1`/`ZIP2`/`UZP1`/`UZP2`/`TRN1`/`TRN2` at B/H/S/D, `SHL`/`USHR`/`SSHR`/`SRI` by an
//!   immediate at every legal amount, `CMEQ`/`CMGT`/`CMGE`/`CMHI`/`CMHS` (and the `CMLE`/
//!   `CMLT` operand-swap aliases) with a register second operand, `CMTST` (the AND-is-nonzero
//!   bit test, composed from `AND` plus a `CMP #0`), `SMULL`/`SMULL2`/`UMULL`/
//!   `UMULL2` at 8/16/32-bit source lanes, `MLA`/`MLS` at 8-, 16- and 32-bit lanes, the
//!   `BIC`/`ORN` and `BSL`/`BIT`/`BIF` bitwise forms (lowered as exact `EOR`/`AND`/`ORR`
//!   identities over the existing `VectorBin`), the pairwise `ADDP`/`SMAXP`/`UMAXP`/`SMINP`/
//!   `UMINP` reductions at 8-, 16- and 32-bit lanes (plus `ADDP` at `.2d`), `TBL`/`TBX` over one
//!   to four table registers, `DUP (element)`, the widening shifts `SHLL`/`SSHLL`/`USHLL` (and
//!   their `2` forms), the narrowing shifts `SHRN`/`SHRN2`/`RSHRN`/`RSHRN2` at 16->8, 32->16
//!   and 64->32 bits (the logical shift is followed by a truncation, `RSHRN` adds the rounding
//!   constant first, `Q` selects the destination half, `Q = 0` zeroes the high half and `Q = 1`
//!   merges the low half), and `LD1`/`ST1` (single and multiple structures, one to four
//!   registers, post-index by `#imm` or `Xm`). Lane indices and shift amounts are validated
//!   against the container selected by `Q`, so a reserved encoding is refused rather than
//!   executed with a clamped index.
//! * The packed floating-point forms have their own section below.
//! * Everything else in the SIMD space stays in T0: the saturating narrowing forms
//!   (`SQXTN`/`UQXTN` and the `SQ`/`UQ` shift-narrow family), `XTN`/`XTN2`, the widening
//!   reductions `SADDLV`/`UADDLV`, `LD2R`/`LD3R`/`LD4R`, the register shifts
//!   `SSHL`/`USHL` at 8- and 16-bit lanes and `SRSHL`, the scalar pairwise forms (a
//!   different encoding group from the vector ones), the narrowing `MLA` counterpart `.2d`
//!   (which A64 does not encode), and the interleaved `LD2`/`LD3`/`LD4` / `ST2`/`ST3`/
//!   `ST4` structure forms.  The register shifts at 32- and 64-bit lanes *are* lifted
//!   (`SSHL`/`USHL`, including the 64-bit arithmetic sign fill), but AVX2 has no sub-dword
//!   per-lane variable shift, so the narrower widths stay in T0 rather than being widened group
//!   by group.

//!   (Bitfield/extract, ADR/ADRP, CCMP/CCMN, load/store pairs, register-offset and literal
//!   addressing, extended add/sub, multiply-add, SMULH/UMULH, CLZ/RBIT/REV, variable shifts and
//!   integer divide are lifted.)
//! * CLS is not lifted: the IR has no count-leading-sign-bits operation and libc/TLS code does not
//!   use it. Every other Count encoding is lifted.
//! * `MRS` is lifted for two disjoint purposes (see [system_register_constant]): `TPIDR_EL0` is
//!   the one system register the **IR models**, because TLS code reads the thread pointer with
//!   `MRS xN, TPIDR_EL0`, so it lowers to a read of `StateKey::TpidrEl0`; and the read-only
//!   identification/counter registers that are constant on this CPU model lower to an IR constant -
//!   `MIDR_EL1`, `CTR_EL0`, `DCZID_EL0`, `CNTFRQ_EL0`, `ID_AA64PFR0_EL1`, `ID_AA64ISAR0_EL1`
//!   and `ID_AA64MMFR0_EL1` - with the values the user-mode interpreter and the system-mode CPU
//!   model already expose, quoted in that function's doc.
//!   Every other `MRS` stays in T0: `SCTLR_EL1` and the other mutable EL1 system registers are not
//!   modelled by the IR (and `MRS SCTLR_EL1` traps in T0 today), `NZCV`/`DAIF` are not
//!   representable as a 64-bit integer value, `TPIDRRO_EL0` has a different architectural
//!   definition from the thread pointer the IR holds, and `CNTVCT_EL0`/`CNTPCT_EL0` are not
//!   constant. `FPCR`/`FPSR` are modelled as state keys, but reading them stays in T0 on
//!   purpose: the FP environment is a *region-entry* property here (the guard below refuses to
//!   run a region whose FPCR is not the default), and FPSR's cumulative exception flags are
//!   only folded in when generated code returns (see the FPSR policy below), so the region is
//!   cut in front of the `MRS FPSR` like any other unsupported instruction.
//!   `MSR TPIDR_EL0` is lifted: it is the one writable system register the IR models, and it
//!   writes the same `StateKey::TpidrEl0` field a later T0 `MRS` reads. Every other `MSR`
//!   (`NZCV`, `FPCR`, `FPSR` and the EL1 registers) stays in T0. `MSR FPCR` changing the
//!   environment out from under a lifted FP region is exactly what the region-entry guard
//!   detects, so the T0 `MSR` and the guard cooperate instead of disagreeing.
//! * Cache and TLB maintenance is lifted as a functional no-op, matching rox-interp: `DC CVAC`,
//!   `DC CVAU`, `DC CIVAC`, `DC IVAC`, `IC IALLU`, `IC IALLUIS` and the `AT`/`TLBI` space have no
//!   observable effect on a single-process guest whose code cache is keyed by guest PC, so they
//!   unconditionally retire. `DC ZVA` is **not** a no-op: it zeroes the 64 bytes at `X[Rt]`
//!   (see [DC_ZVA_BYTES]) as four 16-byte zero stores, one recovery map each. The address is
//!   aligned down to the 64-byte block, as the architecture (and rox-interp) define.
//!   Self-modifying code remains unsupported: lifting `IC IVAU` does not add code-cache
//!   invalidation, because the dispatcher's region cache is keyed by PC and never invalidated.
//! * Only the `DC ZVA` and `IC IVAU` cache encodings are decoded by rox-a64 today; every other
//!   `SYS` cache/TLB word decodes as unallocated and stays a decode error, unchanged by T2.
//! * A conditional compare whose encoded flag image has no producer witness (N and Z together,
//!   or the three images that would need C = V = 1 with N set) is refused rather than
//!   approximated: an nzcv value can only come from a flag producer, and no add or subtract
//!   yields those images. See [flag_image_witness].
//! * No fault side-exits: a faulting memory operation relies on the recovery map, as the IR
//!   contract specifies. A pair is lowered as two independent accesses, each with its own
//!   recovery map; the architecturally permitted partial-completion window of a pair is therefore
//!   observable only along a fault path, which never reaches generated code today.
//! * One region per [lift_region] call; nested regions and chaining are the caller's job.
//!
//! # Scalar floating point
//!
//! The scalar FP data-processing slice is lifted:
//!
//! * `FADD`, `FSUB`, `FMUL`, `FDIV`, `FMAX`, `FMIN`, `FMAXNM` and `FMINNM` at `.s`
//!   and `.d` ([rox_ir::InstKind::FpBinary]);
//! * `FABS`, `FNEG` and `FSQRT` ([rox_ir::InstKind::FpUnary]);
//! * `FMADD`, `FMSUB`, `FNMADD` and `FNMSUB` as one fused operation
//!   ([rox_ir::InstKind::FpFma]);
//! * `FCMP` and `FCMPE`, including the `#0.0` form, as four predicate compares assembled
//!   into the architectural NZCV image ([rox_ir::InstKind::FpCmp] plus
//!   [rox_ir::InstKind::NzcvFromBits]);
//! * `SCVTF`, `UCVTF`, `FCVTZS`, `FCVTZU` and `FCVT` between the two formats
//!   ([rox_ir::InstKind::FpConvert]);
//! * `FMOV` between FP registers, `FMOV (immediate)` and the `FMOV` GPR transfers, as pure
//!   bit patterns.
//!
//! A scalar FP operand is the low lane of the architectural V register, so a read is
//! `GetState(V)` + `VectorLaneExtract` + `Bitcast` and a write is `Bitcast` + `Cast(Zext)`
//! + `SetState(V)`, which reproduces the architectural "the rest of the container becomes zero"
//! rule exactly. `FMULX` is lifted as [rox_ir::FpBinaryOp::MulX], the one form that
//! differs from `FMUL`: a zero times an infinity yields a signed 2.0 instead of the
//! default NaN. The `FRINT*` family, the `FRECPE` / `FRSQRTE` / `FRECPX` estimates,
//! `FADDP` / `FABD`, the scalar `FMLA` / `FMLS` and `FMUL` / `FMULX` with their indexed
//! second source, the fused
//! `FRECPS` / `FRSQRTS` steps, the scalar `FCMEQ` / `FCMGT` / `FCMGE` / `FCMLE` / `FCMLT` /
//! `FACGE` / `FACGT` compares, `FCVTXN` and `FCSEL`, the non-truncating integer conversions
//! (`FCVTNS` / `FCVTNU` / `FCVTMS` / ...) and the fixed-point `SCVTF` / `UCVTF` / `FCVTZS` /
//! `FCVTZU` forms are lifted as well.
//!
//! ## Half precision (binary16)
//!
//! The exact half-precision scalar forms are lifted ([Type::F16]):
//!
//! * `FADD`, `FSUB`, `FMUL` and `FDIV` at `.h`;
//! * `FABS`, `FNEG`, `FSQRT` and every `FRINT*` at `.h`;
//! * `FMAX`, `FMIN`, `FMAXNM` and `FMINNM` at `.h`, evaluated on the half encodings;
//! * `FCMEQ`, `FCMGE`, `FCMGT`, `FACGE`, `FACGT` and the `FCMGT`/`FCMGE`/`FCMEQ`/
//!   `FCMLE`/`FCMLT #0.0` forms, producing a 16-bit mask;
//! * `FADDP` (scalar) and `FABD` (scalar);
//! * `SCVTF`/`UCVTF` from `Wn`/`Xn` and every `FCVTNS/NU/PS/PU/MS/MU/AS/AU/ZS/ZU` to
//!   `Wd`/`Xd`, with the fixed-point `#fbits` forms;
//! * `FCVT` between binary16 and binary32/binary64, and `FMOV` (register, scalar immediate,
//!   the vector immediate `.4h`/`.8h`, the lane move `Hd,Vn.H[i]`, and
//!   `Hd,Wn`/`Hd,Xn`/`Wd,Hn`/`Xd,Hn`).
//!
//! The arithmetic is evaluated by promoting both operands to binary32, operating there and
//! narrowing back. That is exact for these four operations, for the square root, for the
//! rounding-to-integral family (an integral binary16 result is representable in binary16
//! whenever the input is finite) and for the integer conversions, because binary32 carries
//! 24 significand bits, at least the `2 * 11 + 2` a single correctly rounded binary16 result
//! needs. The promoted operands and the f32 result are exact binary16 values, including
//! subnormals; `FABS`/`FNEG` are sign-bit operations on the 16-bit encoding and never quieten
//! a NaN. `FCVT H<->S` is exact or correctly rounded (the hardware conversion), `FCVT H<->D`
//! composes it with the exact binary32<->binary64 widening and with the round-to-odd narrowing,
//! which is correctly rounded for every binary64 input. The one NaN rule the arithmetic
//! promotion would lose - a signalling `rhs` must beat a quiet `lhs` - is repaired explicitly.
//!
//! Min/max is **not** evaluated through binary32: its NaN propagation order and signed-zero
//! selection are defined on the half encodings, so the scalar IR form names those rules and the
//! backend compares the promoted values only for the numeric decision. The scalar compare form
//! promotes its operands, which is exact and preserves the unordered relation; the integer
//! conversions widen to binary32, round there (exactly, because every half value that rounds
//! is representable in binary32) and then use the saturating binary32->integer conversion.
//! Fixed-point half conversions scale in binary64/binary32 where the scale is an exact power of
//! two. The 32-bit integer side and every half -> integer direction are exact at every `fbits`.
//! For the 64-bit integer -> half direction, `fbits <= 32` is exact (every finite half result
//! has an exactly representable integer side); `fbits > 32` can carry significand bits below
//! binary64's 53 and is left in T0 rather than double-rounded, which is the one documented gap
//! of the fixed-point slice.
//!
//! The fused forms (`FMADD`/`FMLA` and the vector `FMLA`/`FMLS`), `FMULX`, the reciprocal
//! estimates and `FCMP`/`FCSEL` stay in T0: a fused half operation needs one rounding at half
//! precision, and the others belong to a flag contract the IR does not model. BFloat16 is a
//! separate format and has its own section below.
//!
//! ## The FP-environment guard
//!
//! The IR's floating-point semantics are the AArch64 default FP environment (round to nearest
//! ties to even, no flush-to-zero, no default NaN, AHP = 0), which is what the backend implements
//! exactly. A region that computes with floating point therefore begins with an FPCR guard: the
//! preheader reads `StateKey::Fpcr`, compares it against zero and branches. A zero FPCR enters
//! the region; anything else leaves through a **guard pad**, a no-parameter exit block with no
//! bound PC and no target register, which the dispatcher turns into one T0 step at the region's
//! entry PC. A guest that changes rounding mode, enables flush-to-zero or selects the default NaN
//! therefore keeps exact T0 semantics and simply loses the T2 speedup for that stretch of code.
//! The guard costs one FPCR load and one compare per region entry, and it is emitted only for
//! regions that actually compute with floating point.
//!
//! ## FPSR policy
//!
//! Lifted floating point accumulates FPSR's cumulative exception flags (IOC, DZC, OFC, UFC,
//! IXC) exactly, without any per-instruction cost: the lowerings run on SSE/AVX under the
//! default Arm environment (the FPCR guard above), the host's sticky MXCSR flags are cleared
//! before generated code runs and folded into `FPSR` when it returns
//! (`backend::host_fp_flags_clear` / `host_fp_flags_merge`, in every `CompiledRunner` entry
//! point), and every lowering is arranged to raise exactly the Arm exceptions in MXCSR. Where
//! the host instruction differs, the lowering compensates: `ROUNDPS` suppresses Inexact for
//! `FRINT*` (but not `FRINTX`, nor the rounding half of `FCVTN*`/`FCVTA*`/...), internal lane
//! selections use quiet compares, `FMAX`/`FMIN` zero NaN lanes before `MAXPS`/`MINPS` (which
//! signal on a quiet NaN) and raise Invalid Operation for signalling NaNs with a quiet compare,
//! `FMULX`/`FRECPS`/`FRSQRTS` zero the infinity-times-zero operand pairs, the 64-bit vector
//! forms load only their active lanes, the fixed-point conversions clamp before scaling, and
//! the integer-built results (conversion saturation, `FRECPE`/`FRSQRTE`, `FCVTXN`) OR their
//! flags into `FPSR` directly. The scalar compares that Arm defines as signalling (`FCMGE`,
//! `FCMGT`, `FACGE`, ...) use `COMISS`/`COMISD`. A floating-point instruction whose value is
//! dead is still emitted (`InstKind::raises_fp_exceptions`), since Arm raised its flags. The
//! saturating integer forms accumulate `QC` in the IR (`accumulate_qc`).
//!
//! `MRS FPSR` / `MSR FPSR` are not lowered: the region is cut in front of them (the generated
//! code returns, its flags are folded in, and the instruction runs in T0). Input-denormal
//! (`IDC`) needs flush-to-zero, which the FPCR guard never lifts, so the host DE flag is
//! dropped. One known difference remains: x86 detects underflow tininess after rounding and
//! Arm before rounding, so a result that rounds up to the smallest normal can differ in `UFC`.
//! `tests/fp.rs`, `tests/fp_vector_lift.rs` and `tests/fp_special.rs` compare `FPSR` with
//! rox-interp, and the `simd_fp` guest fixture with an `MRS FPSR` after every instruction
//! matches QEMU line for line.
//!
//! # Packed floating point (Advanced SIMD)
//!
//! The vector forms of the same instructions are lifted, in the `2S`, `4S` and `2D`
//! arrangements the architecture encodes:
//!
//! * `FADD`, `FSUB`, `FMUL`, `FMULX`, `FDIV`, `FMAX`, `FMIN`, `FMAXNM` and
//!   `FMINNM` ([rox_ir::InstKind::FpVectorBinary]);
//! * `FMLA` and `FMLS` as one fused operation ([rox_ir::InstKind::FpVectorFma]). The
//!   architecture defines the vector forms as fused (a qemu-aarch64 probe of the classic
//!   product-rounding case confirms it) and `FMLS` negates the multiplicand before the
//!   fused operation, which is exactly the scalar `FMSUB` mapping;
//! * `FABS`, `FNEG` and `FSQRT` ([rox_ir::InstKind::FpVectorUnary]);
//! * `FCMEQ`, `FCMGT`, `FCMGE`, `FCMLE`, `FCMLT`, `FACGE` and `FACGT`
//!   ([rox_ir::InstKind::FpVectorCmp], with `absolute` selecting the `FAC` magnitude
//!   compare); the compare-against-zero encodings are the same operation against a zero
//!   vector;
//! * `SCVTF`, `UCVTF`, `FCVTZS`, `FCVTZU`, `FCVTL` and `FCVTN`
//!   ([rox_ir::InstKind::FpVectorConvert]).
//!
//! A packed operand is the whole 128-bit V register, so a read is `GetState(V)` +
//! `Bitcast` and a write is `Bitcast` + `SetState(V)`; the operation names how many
//! lanes are active and zeroes the lanes above them, which is the architectural `Q = 0`
//! write rule for `2S`. The FPCR guard covers these forms exactly as it covers scalar
//! arithmetic, so a guest with a non-default rounding mode, flush-to-zero or default-NaN
//! setting keeps T0 semantics.
//!
//! The same section also covers the `FRINT*` rounding family, the `FRECPE` / `FRSQRTE`
//! estimates, `FADDP` / `FABD`, the fused `FRECPS` / `FRSQRTS` steps, `FCSEL`, the
//! high-half conversions `FCVTL2` / `FCVTN2` / `FCVTXN`, the non-truncating conversions,
//! the fixed-point `VCVT` forms and the `FMOV` vector immediate. The packed binary16 forms
//! are lifted too (see the section below). What stays in T0 in this space is `BFMLALB`/
//! `BFMLALT`, the fused/compare/integer-conversion half forms and the complex-number
//! `FCADD`/`FCMLA` family. The vector
//! load/store, permutation, integer-arithmetic and compare space around them is lifted as
//! integer operations.
//!
//! ## Packed half precision
//!
//! The IR has a first-class binary16 scalar and a `v128<8xf16>` lane type. The packed forms
//! lifted at `.4h`/`.8h` are `FADD`/`FSUB`/`FMUL`/`FDIV`, `FABS`/`FNEG`/`FSQRT`,
//! `FMAX`/`FMIN`/`FMAXNM`/`FMINNM`, `FCMEQ`/`FCMGE`/`FCMGT`/`FACGE`/`FACGT`
//! and the `#0.0` compares, `FADDP`/`FABD`, every `FRINT*`, and the 16-bit-lane
//! `SCVTF`/`UCVTF`/`FCVTNS/NU/PS/PU/MS/MU/AS/AU/ZS/ZU` plus their `#fbits` forms.
//! `FCVTL`/`FCVTL2`/`FCVTN`/`FCVTN2` move between binary16 and binary32 lanes.
//!
//! The forms the IR names as packed operations (arithmetic and unary) keep the packed
//! promote/operate/narrow lowering and the explicit signaller-first NaN repair. Everything
//! whose decision or destination lane is defined on the 16-bit encoding - min/max, compares,
//! rounding, the integer conversions and the fixed-point forms - is decomposed into one scalar
//! half operation per active lane, which is exact and keeps the half-encoding NaN and zero
//! rules; the lanes above the active count are zero, as the `Q = 0` rule requires. The packed
//! fused forms, `FMULX` and the estimates stay in T0. The refusal of the remainder is pinned by
//! `tests/vector_lifter.rs::fp16_forms_that_double_round_or_are_bf16_stay_unsupported` and
//! the lifted slice by `tests/fp_half.rs`.
//!
//! ## BFloat16 (FEAT_BF16)
//!
//! BFloat16 is a distinct 16-bit format with binary32's exponent range and a seven-bit
//! fraction. It is lifted as [rox_ir::Type::BF16] and the v128<8xbf16> lane type, and its
//! Advanced SIMD slice is:
//!
//! * BFCVT Hd, Sn, the scalar binary32 -> BFloat16 conversion (round to nearest, ties to
//!   even, independent of FPCR.RMode, with BFloat16's subnormal range and overflow to
//!   infinity);
//! * BFCVTN/BFCVTN2 Vd.4H/8H, Vn.4S, the packed form, with Q selecting the destination half
//!   and Q = 0 zeroing the high half;
//! * BFDOT (vector and by element, .2S/.4S) and BFMMLA Vd.4S, Vn.8H, Vm.8H.
//!
//! The conversions are one IR [rox_ir::InstKind::FpConvert] each. The dot-product forms have
//! no arithmetic format of their own: every BFloat16 lane widens exactly to binary32 and the
//! products, intermediate pair sums and accumulator adds are binary32 operations. FEAT_BF16
//! without FEAT_EBF16 defines them as **unfused**, with the non-IEEE **round-to-odd** mode,
//! with denormal inputs and results flushed to zero and with the default NaN. The lifter
//! expresses that directly: each sum is formed as an exact binary64 double-double (Fast2Sum),
//! narrowed with FCVTXN's round-to-odd rule and corrected by one ulp when the exact error
//! points away from an exactly representable binary32 value, so the result is round-to-odd of
//! the exact sum for every finite exponent difference. Products and sums are then flushed and
//! canonicalised to the positive default NaN. The SVE BFDOT/BFMMLA/BFCVT encodings are not
//! lifted because T2 has no SVE vector state; with [`RegionConfig::sve_helpers`] on, the SVE
//! space (those included) stays in the region through the single-instruction helper call
//! ([`crate::helper`]) instead of being refused with the whole region. The hottest
//! register-only forms take `crate::sve` instead: same call terminator, but the callee is a
//! native 128-bit chunk loop rather than the interpreter ([`RegionConfig::sve_native`]).
//!
//! The SME space rides the same helper: `SMSTART`/`SMSTOP`, `ZERO`, `MOVA` (including the
//! quadword forms), the ZA `LD1/ST1`/`LDR/STR` forms, `ADDHA/ADDVA` and the integer, FP
//! and bf16 outer products all execute through the interpreter on the live `CpuState`, whose
//! ZA/SVCR/SMCR_ELx fields are the architectural ones. The SME system-register MRS/MSR forms
//! are covered when the interpreter implements them, so a feature-discovery block stays in the
//! region too. A guest block keeps its scalar prefix and ends at the SME instruction; the
//! continuation re-reads every state value it needs with `GetState`.
//!
//! # live_out
//!
//! live_out is x0..x30, SP and NZCV, plus exactly those V registers (`StateKey::V`) the region
//! reads or writes: a pure integer region therefore still declares no vector state, while a SIMD
//! prologue/epilogue threads its q/d/s/h/b registers as 128-bit values, and a scalar FP region
//! threads the V registers its lanes live in. V writes are committed with `SetState`, so every
//! exit map is all-home and CpuState is authoritative. Z/P registers are not declared either:
//! SVE instructions are opaque calls (native or interpreter) that read and write `CpuState`
//! directly, and FPCR/FPSR are not in the set: the guard *reads* FPCR without declaring it live,
//! and no lifted instruction writes either register. Recovery maps describe the same set as
//! live_out.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use rox_a64::{
    AddSubOp, AtomicOp, BitfieldOp, CacheOp, Cond, CondSelectOp, CountOp, Extend, ExtendType, Inst,
    LogicalOp, MemAddr, MinMaxOp, MoveWideOp, Op, Persona, Reg, ShiftType, SysOp, SysReg, decode,
};
use rox_ir::{
    AtomicRmwOp, BinOp, BlockId, Builder, CallTarget, CastOp, CmpPred, CondCode, FlagBinOp,
    FpBinaryOp, FpCmpPred, FpConvertOp, FpFmaOp, FpUnaryOp, Function, IrError, IrErrorKind,
    LiveSet, MemAttrs, MemoryOrder, RotateOp, ShiftOp, StateEntry, StateKey, StateMapId, Type,
    UnaryOp, ValueId, VectorBinOp, VectorLane, VectorPairwiseOp, VectorPermuteOp, VectorReduceOp,
    VectorShiftOp,
};
use rox_mem::Memory;

/// Maximum number of guest instructions in one guest basic block by default.
pub const MAX_BLOCK_INSNS: usize = 64;

/// Default maximum number of guest basic blocks in one region.
pub const DEFAULT_MAX_BLOCKS: usize = 16;

/// Default maximum number of guest instructions in one region.
pub const DEFAULT_MAX_INSNS: usize = 1024;

/// Configuration for [lift_region].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionConfig {
    /// Maximum number of guest basic blocks to include (at least one).
    pub max_blocks: usize,
    /// Maximum number of guest instructions to include across all blocks (at least one).
    pub max_insns: usize,
    /// Maximum number of guest instructions in one basic block (at least one).
    pub max_block_insns: usize,
    /// Keep SVE and SME instructions inside the region with a single-instruction helper call.
    ///
    /// On by default. The helper executes the instruction through the reference interpreter
    /// ([`crate::helper`]), which is exact but slower than a native template, and it relies on
    /// the identity guest mapping the T2 ABI documents. A guest block ends at its first SVE or
    /// SME instruction and the region continues after a `Call { Helper }` terminator; a trapped
    /// helper instruction exits to the dispatcher's T0 fallback at that instruction. Turning
    /// the switch off restores the whole-region refusal.
    ///
    /// The SME half covers the complete FEAT_SME1 instruction surface (`SMSTART`/`SMSTOP`,
    /// `ZERO`, `MOVA` including the quadword forms, the ZA `LD1/ST1` and `LDR/STR` forms,
    /// `ADDHA/ADDVA` and the integer, FP and bf16 outer products) plus the SME system-register
    /// MRS/MSR forms the interpreter implements. The name is historical: it is the switch the CLI
    /// already sets for the SVE helper rollout, and SME rides the same region contract.
    pub sve_helpers: bool,
    /// Lower the hot SVE register forms natively instead of calling the interpreter helper.
    ///
    /// On by default. The instruction family is the one `crate::sve` documents: unpredicated
    /// integer `ADD`/`SUB`, the predicated integer `ADD`/`SUB`/`AND`/`ORR`/`EOR` forms, the
    /// unpredicated and predicated floating-point `FADD`/`FSUB`/`FMUL`/`FDIV` forms, `FMLA`/
    /// `FMLS`, `SEL` and scalar `DUP`. They keep the same `Call { Helper }` region shape and a
    /// 128-bit chunk loop over the live vector length, so every VL from 128 to 2048 bits and
    /// both allocators are unchanged. Every other SVE/SME instruction still uses
    /// `crate::helper`, and turning [`Self::sve_helpers`] off still refuses the whole region.
    /// Turning this switch off emits the interpreter helper for the covered family as well.
    pub sve_native: bool,
}

impl Default for RegionConfig {
    fn default() -> Self {
        RegionConfig {
            max_blocks: DEFAULT_MAX_BLOCKS,
            max_insns: DEFAULT_MAX_INSNS,
            max_block_insns: MAX_BLOCK_INSNS,
            sve_helpers: true,
            sve_native: true,
        }
    }
}

impl RegionConfig {
    /// The default configuration.
    pub const fn new() -> Self {
        RegionConfig {
            max_blocks: DEFAULT_MAX_BLOCKS,
            max_insns: DEFAULT_MAX_INSNS,
            max_block_insns: MAX_BLOCK_INSNS,
            sve_helpers: true,
            sve_native: true,
        }
    }

    /// A configuration that lifts exactly one guest basic block.
    pub const fn single_block() -> Self {
        RegionConfig {
            max_blocks: 1,
            max_insns: MAX_BLOCK_INSNS,
            max_block_insns: MAX_BLOCK_INSNS,
            sve_helpers: true,
            sve_native: true,
        }
    }

    fn normalised(self) -> Self {
        RegionConfig {
            max_blocks: self.max_blocks.max(1),
            max_insns: self.max_insns.max(1),
            max_block_insns: self.max_block_insns.max(1),
            sve_helpers: self.sve_helpers,
            sve_native: self.sve_native,
        }
    }
}

/// Why a region could not be lifted.
///
/// Every variant names the guest PC it applies to. The lifter never panics; a failed lift drops
/// the partially built function and returns one of these errors instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LiftError {
    /// Fetching the instruction word failed.
    Fetch {
        /// Address of the fetch.
        pc: u64,
        /// Underlying memory error.
        error: rox_mem::MemError,
    },
    /// The word decoded to Op::Unallocated (an undefined or reserved encoding).
    Decode {
        /// Address of the instruction.
        pc: u64,
        /// Raw encoding.
        word: u32,
    },
    /// The instruction is valid A64 but outside the supported subset.
    Unsupported {
        /// Address of the instruction.
        pc: u64,
        /// Raw encoding.
        word: u32,
        /// Family name for diagnostics.
        detail: &'static str,
    },
    /// A validated IR mutation or build operation failed.
    IrBuild {
        /// Address of the instruction being lowered.
        pc: u64,
        /// Underlying IR error.
        error: IrError,
    },
    /// The verifier rejected the lifted function.
    Verify {
        /// Entry PC of the lifted region.
        entry_pc: u64,
        /// Verifier report.
        errors: rox_ir::VerifyErrors,
    },
}

impl LiftError {
    /// The guest PC this error refers to.
    pub const fn pc(&self) -> u64 {
        match self {
            LiftError::Fetch { pc, .. }
            | LiftError::Decode { pc, .. }
            | LiftError::Unsupported { pc, .. }
            | LiftError::IrBuild { pc, .. } => *pc,
            LiftError::Verify { entry_pc, .. } => *entry_pc,
        }
    }

    /// Whether this is an [LiftError::Unsupported] error.
    pub const fn is_unsupported(&self) -> bool {
        matches!(self, LiftError::Unsupported { .. })
    }
}

impl fmt::Display for LiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LiftError::Fetch { pc, error } => {
                write!(f, "failed to fetch the instruction at {pc:#x}: {error}")
            }
            LiftError::Decode { pc, word } => {
                write!(f, "unallocated encoding {word:#010x} at {pc:#x}")
            }
            LiftError::Unsupported { pc, word, detail } => {
                write!(
                    f,
                    "unsupported {detail} instruction {word:#010x} at {pc:#x}"
                )
            }
            LiftError::IrBuild { pc, error } => {
                write!(f, "IR construction failed at {pc:#x}: {error}")
            }
            LiftError::Verify { entry_pc, errors } => {
                write!(
                    f,
                    "function lifted at {entry_pc:#x} failed verification: {errors}"
                )
            }
        }
    }
}

impl core::error::Error for LiftError {}

/// What kind of control transfer leaves a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitKind {
    /// An unconditional or taken conditional direct branch.
    Branch,
    /// A conditional-branch fall-through, an instruction-cap fall-through, or a block that fell
    /// through into a target outside the region.
    Fallthrough,
    /// A direct call to another guest PC.
    Call,
    /// The continuation PC of a call.
    CallReturn,
    /// An indirect branch or an indirect call with a dynamic target.
    Indirect,
    /// A return.
    Return,
    /// A supervisor call; the runtime resumes at the recorded PC.
    Syscall,
    /// A halt instruction.
    Halt,
}

impl ExitKind {
    /// A stable lower-case diagnostic name.
    pub const fn name(self) -> &'static str {
        match self {
            ExitKind::Branch => "branch",
            ExitKind::Fallthrough => "fallthrough",
            ExitKind::Call => "call",
            ExitKind::CallReturn => "call-return",
            ExitKind::Indirect => "indirect",
            ExitKind::Return => "return",
            ExitKind::Syscall => "syscall",
            ExitKind::Halt => "halt",
        }
    }
}

/// One guest basic block included in the lifted region.
#[derive(Clone, Debug)]
pub struct RegionBlock {
    /// Guest PC of the block's first instruction.
    pub pc: u64,
    /// IR block containing the lifted instructions.
    pub block: BlockId,
    /// Number of guest bytes in the block (4 * instruction count).
    pub guest_bytes: u64,
    /// Number of guest instructions in the block.
    pub instruction_count: usize,
    /// Number of IR block parameters.
    pub param_count: usize,
    /// The guest-state key of each IR block parameter, in parameter order.
    ///
    /// This is the block's pruned parameter list: only keys that are live-in and read before
    /// their next definition in the block. It is empty for the preheader and for exit pads.
    pub param_keys: Vec<StateKey>,
}

/// One control-flow edge that leaves the region.
#[derive(Clone, Debug)]
pub struct RegionExit {
    /// IR block that contains the exiting terminator (or whose instruction traps/exits).
    pub from: BlockId,
    /// Guest PC at which execution resumes, when statically known.
    pub pc: Option<u64>,
    /// Why execution leaves the region.
    pub kind: ExitKind,
    /// The IR exit pad that represents this edge, when the edge is a branch-like edge.
    pub block: Option<BlockId>,
    /// The guest GPR (x0..x30) whose architectural value is the next guest PC, when the exit is a
    /// BR/BLR/RET and the target register still holds the target at the exit.
    ///
    /// The lifter commits every state write with `SetState`, so this register's home in
    /// `CpuState` is current when the region exits: the backend reads it and writes `state.pc`,
    /// which is why the exit needs no T0 step. It is `None` for every statically bound exit
    /// (those use [RegionExit::pc]) and for the one genuinely dynamic case, `BLR x30`, whose
    /// link write destroys the target.
    pub target_reg: Option<u8>,
}

/// One lifted guest region.
#[derive(Clone, Debug)]
pub struct LiftedRegion {
    /// The verified SSA function.
    pub function: Function,
    /// Guest address of the first instruction of the region (the header block).
    pub entry_pc: u64,
    /// The function entry block: the block that reads the incoming architectural state.
    pub preheader: BlockId,
    /// The block that starts at [LiftedRegion::entry_pc]. Back-edges target this block.
    pub header: BlockId,
    /// Total number of guest bytes decoded (4 * instruction count, including overlapping blocks).
    pub guest_bytes: u64,
    /// The guest basic blocks in the region, in formation order.
    pub blocks: Vec<RegionBlock>,
    /// Every edge that leaves the region, in lowering order.
    pub exits: Vec<RegionExit>,
    /// IR blocks that end in a single-instruction helper call, with that instruction's PC.
    ///
    /// A helper that traps (a guest memory fault, an undefined encoding) leaves through the
    /// block's unbound dispatch exit without writing `state.pc`, and the dispatcher re-executes
    /// the instruction named here in T0 so the trap is raised architecturally.
    pub helper_traps: Vec<(BlockId, u64)>,
}

impl LiftedRegion {
    /// The guest PC at which the region starts.
    pub const fn entry_pc(&self) -> u64 {
        self.entry_pc
    }

    /// Number of guest bytes covered by the region's blocks.
    pub const fn guest_bytes(&self) -> u64 {
        self.guest_bytes
    }

    /// The guest basic block starting at the given PC, if it is part of this region.
    pub fn block_for_pc(&self, pc: u64) -> Option<BlockId> {
        self.blocks
            .iter()
            .find_map(|block| (block.pc == pc).then_some(block.block))
    }

    /// The region block descriptor starting at the given PC.
    pub fn region_block(&self, pc: u64) -> Option<&RegionBlock> {
        self.blocks.iter().find(|block| block.pc == pc)
    }

    /// The in-region successors of the guest block starting at the given PC.
    ///
    /// Edges that leave the region are recorded in [LiftedRegion::exits] instead.
    pub fn successors_for_pc(&self, pc: u64) -> Option<Vec<BlockId>> {
        self.block_for_pc(pc)
            .map(|block| self.function.successors(block))
    }
}

/// Historical name kept for callers of the single-block slice; now a region.
pub type LiftedBlock = LiftedRegion;

/// Lifts one region starting at entry_pc with the default configuration.
///
/// This is the convenience entry point for [lift_region]; the name is retained for compatibility
/// with the earlier single-block API.
pub fn lift_block(
    mem: &impl Memory,
    entry_pc: u64,
    persona: Persona,
) -> Result<LiftedRegion, LiftError> {
    lift_region(mem, entry_pc, persona, RegionConfig::default())
}

/// Lifts one verified guest region starting at entry_pc.
///
/// Decoding, region formation, block-parameter threading, flag materialisation and memory recovery
/// maps are described in the module documentation. The result is verified before it is returned.
pub fn lift_region(
    mem: &impl Memory,
    entry_pc: u64,
    persona: Persona,
    config: RegionConfig,
) -> Result<LiftedRegion, LiftError> {
    let config = config.normalised();
    // An instruction the lowering cannot handle does not sink the whole region: the region is
    // formed again with the guest block cut in front of it (the instruction itself then runs in
    // T0 and the next PC starts a new region). Only a refusal at the entry PC refuses the region.
    let mut stops: Vec<u64> = Vec::new();
    loop {
        let guest = form_region(mem, entry_pc, persona, config, &stops)?;
        match build_region(
            guest,
            entry_pc,
            persona,
            config.sve_helpers,
            config.sve_native,
        ) {
            Err(LiftError::Unsupported { pc, .. })
                if pc != entry_pc && !stops.contains(&pc) && stops.len() < MAX_REGION_STOPS =>
            {
                stops.push(pc);
            }
            other => return other,
        }
    }
}

/// Forwards scalar values through the V-register round trips the per-instruction lowering
/// creates.
///
/// A scalar FP or SIMD result is written to its V register as `zext x : i128`, and the next
/// instruction reads it back as `vlane-extract .d[0]` (or `trunc ... : i64`) of that value: the
/// read is exactly `x`. Likewise `bitcast (bitcast x)` back to the original type is `x`. The
/// uses are redirected to `x`; the now-unused instructions are left for the backend's dead-code
/// skip. Every rewritten use reads a value that dominates it (the source of the original
/// operand), so SSA form is preserved.
fn forward_scalar_vector_values(function: &mut Function) {
    // A forwarded use can expose the next round trip (`bitcast (extract (zext (bitcast x)))`),
    // so repeat until nothing changes.
    for _ in 0..4 {
        if !forward_scalar_vector_round(function) {
            break;
        }
    }
}

fn forward_scalar_vector_round(function: &mut Function) -> bool {
    use rox_ir::{InstKind, ValueDef};
    let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();
    for block in function.blocks() {
        for inst_id in block.insts() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let Some(result) = inst.result() else {
                continue;
            };
            let source = match inst.kind() {
                InstKind::VectorLaneExtract {
                    lane: VectorLane::D,
                    index: 0,
                    value,
                } => value,
                InstKind::Cast {
                    op: CastOp::Trunc,
                    value,
                } if function.value_type(result) == Some(Type::I64) => value,
                InstKind::Bitcast { value } => value,
                _ => continue,
            };
            let Some(ValueDef::Inst(def)) = function.value_def(source) else {
                continue;
            };
            let Some(def) = function.inst(def) else {
                continue;
            };
            let forwarded = match (inst.kind(), def.kind()) {
                (
                    InstKind::VectorLaneExtract { .. } | InstKind::Cast { .. },
                    InstKind::Cast {
                        op: CastOp::Zext,
                        value: inner,
                    },
                ) if function.value_type(inner) == Some(Type::I64) => inner,
                (InstKind::Bitcast { .. }, InstKind::Bitcast { value: inner })
                    if function.value_type(inner) == function.value_type(result) =>
                {
                    inner
                }
                _ => continue,
            };
            replacements.push((result, forwarded));
        }
    }
    let mut changed = false;
    for (old, new) in replacements {
        changed |= function.replace_all_uses(old, new) > 0;
    }
    changed
}

/// How many times [lift_region] re-forms a region around instructions it cannot lower.
const MAX_REGION_STOPS: usize = 32;

// ---------------------------------------------------------------------------
// Region formation
// ---------------------------------------------------------------------------

/// One decoded guest basic block.
struct GuestBlock {
    pc: u64,
    insts: Vec<Inst>,
    end: BlockEnd,
    /// For a block ending in a `BR` through a recognised jump table, the in-region candidate
    /// targets (see [switch_candidates]); empty otherwise.
    switch: Vec<u64>,
}

/// How a guest basic block ends.
#[derive(Clone, Copy, Debug)]
enum BlockEnd {
    /// Unconditional direct branch.
    Branch(u64),
    /// Conditional direct branch.
    Cond { target: u64, fallthrough: u64 },
    /// Direct or indirect call.
    Call,
    /// A dynamic or trapping stop.
    Stop,
    /// A supervisor call with a known resume PC.
    Exit,
    /// The block hit the instruction cap.
    Cap { next: u64 },
    /// The block was cut after an SVE instruction that the single-instruction helper executes.
    ///
    /// The next guest block starts at `next`; the call terminator runs the helper first.
    Helper { next: u64 },
}

/// A stop with no static continuation.
#[derive(Clone, Copy, Debug)]
enum StopKind {
    /// An indirect branch (BR Rn) or an indirect call (BLR Rn) whose target register survives the
    /// instruction: the guest PC is the architectural value of Rn.
    Indirect(u8),
    /// A `BLR x30`: the target is the architectural x30, but the link write overwrites it, so no
    /// register in `CpuState` still holds it when the region exits.
    IndirectLinkClobbered,
    /// A return (RET Rn): the guest PC is the architectural value of Rn, x30 for RET.
    Return(u8),
    /// A halt instruction.
    Halt,
}

impl StopKind {
    const fn exit_kind(self) -> ExitKind {
        match self {
            StopKind::Indirect(_) | StopKind::IndirectLinkClobbered => ExitKind::Indirect,
            StopKind::Return(_) => ExitKind::Return,
            StopKind::Halt => ExitKind::Halt,
        }
    }

    /// The guest GPR whose architectural value is the exit's next guest PC, when it is known.
    const fn target_reg(self) -> Option<u8> {
        match self {
            StopKind::Indirect(reg) | StopKind::Return(reg) => Some(reg),
            StopKind::IndirectLinkClobbered | StopKind::Halt => None,
        }
    }
}

fn form_region(
    mem: &impl Memory,
    entry_pc: u64,
    persona: Persona,
    config: RegionConfig,
    stops: &[u64],
) -> Result<Vec<GuestBlock>, LiftError> {
    let mut starts = Vec::new();
    starts.push(entry_pc);
    let entry = decode_guest_block(
        mem,
        entry_pc,
        persona,
        config.max_block_insns,
        &starts,
        config.sve_helpers,
        stops,
    )?;
    add_follow_starts(&mut starts, &entry.end);
    let mut total_insns = entry.insts.len();
    let mut blocks = vec![entry];
    let mut cursor = 0usize;
    let mut refused: Vec<u64> = Vec::new();

    while cursor < blocks.len() {
        let end = blocks[cursor].end;
        for pc in follow_pcs(&end) {
            if !starts.contains(&pc) {
                starts.push(pc);
            }
            if blocks.iter().any(|block| block.pc == pc) || refused.contains(&pc) {
                continue;
            }
            if blocks.len() >= config.max_blocks || total_insns >= config.max_insns {
                continue;
            }
            let Ok(block) = decode_guest_block(
                mem,
                pc,
                persona,
                config.max_block_insns,
                &starts,
                config.sve_helpers,
                stops,
            ) else {
                refused.push(pc);
                continue;
            };
            if total_insns + block.insts.len() > config.max_insns {
                refused.push(pc);
                continue;
            }
            add_follow_starts(&mut starts, &block.end);
            total_insns += block.insts.len();
            blocks.push(block);
        }
        cursor += 1;
        if cursor == blocks.len() {
            // Every direct successor is placed: resolve the jump tables the region can now
            // prove constant and pull their targets in, then keep following from them.
            let before = blocks.len();
            for index in 0..blocks.len() {
                if !blocks[index].switch.is_empty() {
                    continue;
                }
                let Some(targets) = switch_candidates(mem, &blocks, index) else {
                    continue;
                };
                for &pc in &targets {
                    if !starts.contains(&pc) {
                        starts.push(pc);
                    }
                    if blocks.iter().any(|block| block.pc == pc) || refused.contains(&pc) {
                        continue;
                    }
                    if blocks.len() >= config.max_blocks + MAX_SWITCH_BLOCKS
                        || total_insns >= config.max_insns
                    {
                        continue;
                    }
                    let Ok(block) = decode_guest_block(
                        mem,
                        pc,
                        persona,
                        config.max_block_insns,
                        &starts,
                        config.sve_helpers,
                        stops,
                    ) else {
                        refused.push(pc);
                        continue;
                    };
                    if total_insns + block.insts.len() > config.max_insns {
                        refused.push(pc);
                        continue;
                    }
                    add_follow_starts(&mut starts, &block.end);
                    total_insns += block.insts.len();
                    blocks.push(block);
                }
                blocks[index].switch = targets;
            }
            if blocks.len() == before {
                break;
            }
        }
    }
    // A table base proven constant over the first block set must still be constant over the
    // final one (a block added later could write it); drop any switch that no longer proves.
    for index in 0..blocks.len() {
        if !blocks[index].switch.is_empty() && switch_candidates(mem, &blocks, index).is_none() {
            blocks[index].switch.clear();
        }
    }
    Ok(blocks)
}

/// How many blocks beyond [RegionConfig::max_blocks] jump-table targets may add.
const MAX_SWITCH_BLOCKS: usize = 48;

/// The candidate targets of a `BR` through a bounded byte jump table, when the region proves
/// the table's address.
///
/// The recognised shape is what compilers emit for a dense `switch`:
///
/// ```text
///     cmp   wJ, #K            ; in a predecessor block ending in b.ls <this block>
///     b.ls  <this block>      ; (or b.hi <default> falling through into it)
///     ...
///     ldrb  wI, [xT, wJ, uxtw]
///     adr   xB, base
///     add   xN, xB, wI, sxtb #2
///     br    xN
/// ```
///
/// `xT` must be set by an `adrp xT; add xT, xT, #imm` pair in the region's entry block and
/// written nowhere else in the region, so it holds that address whenever the `BR` runs. The
/// `K + 1` table bytes are read at lift time to *discover* the targets only: the lowering
/// compares the computed target with each candidate at run time and leaves through the
/// ordinary indirect exit when none matches, so a table that changes later costs speed, never
/// correctness.
fn switch_candidates(mem: &impl Memory, blocks: &[GuestBlock], index: usize) -> Option<Vec<u64>> {
    let block = blocks.get(index)?;
    if !matches!(block.end, BlockEnd::Stop) {
        return None;
    }
    let insts = &block.insts;
    let len = insts.len();
    if len < 4 {
        return None;
    }
    let Op::BranchReg { rn: target_reg } = insts[len - 1].op else {
        return None;
    };
    let Op::AddSubExtended {
        rd,
        rn: base_reg,
        rm: offset_reg,
        extend,
        op: AddSubOp::Add,
        is_64: true,
    } = insts[len - 2].op
    else {
        return None;
    };
    let signed = match (extend.kind, extend.amount) {
        (ExtendType::Sxtb, 2) => true,
        (ExtendType::Uxtb, 2) => false,
        _ => return None,
    };
    if rd != target_reg {
        return None;
    }
    let Op::PcRel {
        rd: adr_reg,
        target: base,
        page: false,
    } = insts[len - 3].op
    else {
        return None;
    };
    if adr_reg != base_reg {
        return None;
    }
    let Op::LoadStore {
        rt,
        addr:
            MemAddr::Register {
                rn: table_reg,
                rm: index_reg,
                extend: index_extend,
                shift: 0,
            },
        size: 1,
        signed: false,
        load: true,
        vector: false,
        ..
    } = insts[len - 4].op
    else {
        return None;
    };
    if rt != offset_reg
        || !matches!(
            index_extend,
            None | Some(Extend {
                kind: ExtendType::Uxtw,
                ..
            })
        )
        || table_reg == 31
        || index_reg == 31
    {
        return None;
    }
    // The bound: a predecessor `cmp wJ, #K; b.ls` into this block (or `b.hi` past it).
    let mut bound = None;
    for pred in blocks {
        let Some(last) = pred.insts.last() else {
            continue;
        };
        let into = match (pred.end, last.op) {
            (BlockEnd::Cond { target, .. }, Op::CondBranch { cond: Cond::Ls, .. }) => {
                target == block.pc
            }
            (BlockEnd::Cond { fallthrough, .. }, Op::CondBranch { cond: Cond::Hi, .. }) => {
                fallthrough == block.pc
            }
            _ => false,
        };
        if !into || pred.insts.len() < 2 {
            continue;
        }
        if let Op::AddSubImm {
            rd: 31,
            rn,
            imm,
            shift12: false,
            op: AddSubOp::Subs,
            ..
        } = pred.insts[pred.insts.len() - 2].op
            && rn == index_reg
        {
            bound = Some(imm);
        }
    }
    let bound = bound?;
    if bound >= 256 {
        return None;
    }
    // The table address: an adrp/add pair in the entry block, and no other write to xT.
    let entry = blocks.first()?;
    let mut page = None;
    let mut table = None;
    let mut defining = Vec::new();
    for inst in &entry.insts {
        match inst.op {
            Op::PcRel {
                rd,
                target,
                page: true,
            } if rd == table_reg => {
                page = Some(target);
                table = None;
                defining.push(inst.addr);
            }
            Op::AddSubImm {
                rd,
                rn,
                imm,
                shift12: false,
                op: AddSubOp::Add,
                is_64: true,
            } if rd == table_reg && rn == table_reg => {
                table = page.map(|page| page.wrapping_add(u64::from(imm)));
                defining.push(inst.addr);
            }
            _ => {}
        }
    }
    let table = table?;
    for candidate in blocks {
        for inst in &candidate.insts {
            if defining.contains(&inst.addr) {
                continue;
            }
            let mut reads = LiveSet::empty();
            let mut writes = LiveSet::empty();
            inst_state_access(inst, &mut reads, &mut writes);
            if writes.contains(StateKey::Reg(table_reg)) {
                return None;
            }
        }
        if matches!(candidate.end, BlockEnd::Helper { .. }) {
            return None;
        }
    }
    let mut bytes = vec![0u8; bound as usize + 1];
    mem.read(table, &mut bytes).ok()?;
    let mut targets = Vec::new();
    for byte in bytes {
        let offset = if signed {
            i64::from(byte as i8)
        } else {
            i64::from(byte)
        };
        let pc = base.wrapping_add((offset * 4) as u64);
        if !targets.contains(&pc) {
            targets.push(pc);
        }
    }
    Some(targets)
}

/// Decodes one guest block, stopping before the next known region block start.
fn decode_guest_block(
    mem: &impl Memory,
    pc: u64,
    persona: Persona,
    max_insns: usize,
    starts: &[u64],
    sve_helpers: bool,
    stops: &[u64],
) -> Result<GuestBlock, LiftError> {
    let mut insts = Vec::new();
    let mut cur = pc;
    while insts.len() < max_insns {
        if cur != pc && starts.contains(&cur) {
            return Ok(GuestBlock {
                pc,
                insts,
                end: BlockEnd::Cap { next: cur },
                switch: Vec::new(),
            });
        }
        let word = match mem.fetch(cur) {
            Ok(word) => word,
            Err(error) => {
                if insts.is_empty() {
                    return Err(LiftError::Fetch { pc: cur, error });
                }
                return Ok(GuestBlock {
                    pc,
                    insts,
                    end: BlockEnd::Cap { next: cur },
                    switch: Vec::new(),
                });
            }
        };
        let mut inst = decode(word, cur, &persona);
        if matches!(inst.op, Op::Unallocated)
            && let Some(op) = decode_casp(word)
        {
            inst.op = op;
        }
        // The A64 decoder classifies the FEAT_BF16 words as SIMD (the scalar BFCVT word is in
        // the SIMD-shaped space too) but does not decode their fields. T2 recognises the four
        // forms it lifts from the raw word; a persona without FEAT_BF16 still reaches the
        // SIMD lowering, which refuses them as unsupported (the pre-slice behaviour).
        if matches!(inst.op, Op::Unallocated) && decode_simd_fp_bf16(word).is_some() {
            inst.op = Op::Simd { word };
        }
        if matches!(inst.op, Op::Unallocated) {
            if insts.is_empty() {
                return Err(LiftError::Decode { pc: cur, word });
            }
            return Ok(GuestBlock {
                pc,
                insts,
                end: BlockEnd::Cap { next: cur },
                switch: Vec::new(),
            });
        }
        // A BRK is never lowered (T0 raises its exception). Ending the block in front of it keeps
        // the rest of the region compiled: compilers place a trap (`__builtin_trap`) on a cold
        // path inside hot functions, and refusing the whole region would leave every instruction
        // of that function to T0. A region entered at the BRK itself is still refused.
        // An instruction an earlier attempt could not lower (see lift_region): end the block in
        // front of it, or refuse a block that starts with it.
        if stops.contains(&cur) {
            if insts.is_empty() {
                return Err(LiftError::Unsupported {
                    pc: cur,
                    word,
                    detail: "refused",
                });
            }
            return Ok(GuestBlock {
                pc,
                insts,
                end: BlockEnd::Cap { next: cur },
                switch: Vec::new(),
            });
        }
        if matches!(inst.op, Op::System { op: SysOp::Brk(_) }) {
            if insts.is_empty() {
                return Err(LiftError::Unsupported {
                    pc: cur,
                    word,
                    detail: "brk",
                });
            }
            return Ok(GuestBlock {
                pc,
                insts,
                end: BlockEnd::Cap { next: cur },
                switch: Vec::new(),
            });
        }
        if sve_helpers && crate::helper::liftable(&inst.op) {
            // The helper call terminator executes this instruction, so the guest block ends
            // here; the next guest block starts after it and re-reads whatever state it needs
            // (the call clobbers the whole architectural state as far as the IR knows).
            insts.push(inst);
            return Ok(GuestBlock {
                pc,
                insts,
                end: BlockEnd::Helper {
                    next: cur.wrapping_add(4),
                },
                switch: Vec::new(),
            });
        }
        let end = classify_end(&inst);
        insts.push(inst);
        cur = cur.wrapping_add(4);
        if let Some(end) = end {
            return Ok(GuestBlock {
                pc,
                insts,
                end,
                switch: Vec::new(),
            });
        }
    }
    Ok(GuestBlock {
        pc,
        insts,
        end: BlockEnd::Cap { next: cur },
        switch: Vec::new(),
    })
}

/// Records the immediate successors of a freshly decoded block as block starts.
fn add_follow_starts(starts: &mut Vec<u64>, end: &BlockEnd) {
    for pc in follow_pcs(end) {
        if !starts.contains(&pc) {
            starts.push(pc);
        }
    }
}

/// The direct successors a region formation step follows.
fn follow_pcs(end: &BlockEnd) -> Vec<u64> {
    match *end {
        BlockEnd::Branch(target) => vec![target],
        BlockEnd::Cond {
            target,
            fallthrough,
        } => vec![fallthrough, target],
        BlockEnd::Call | BlockEnd::Stop | BlockEnd::Exit => Vec::new(),
        BlockEnd::Cap { next } | BlockEnd::Helper { next } => vec![next],
    }
}

/// Classifies an instruction as a block terminator, if it is one.
fn classify_end(inst: &Inst) -> Option<BlockEnd> {
    let next = inst.addr.wrapping_add(4);
    match inst.op {
        Op::Branch { target } => Some(BlockEnd::Branch(target)),
        Op::BranchLink { target: _ } => Some(BlockEnd::Call),
        Op::BranchReg { .. } => Some(BlockEnd::Stop),
        Op::BranchLinkReg { .. } => Some(BlockEnd::Call),
        Op::Ret { .. } => Some(BlockEnd::Stop),
        Op::CondBranch { cond, target } => {
            if matches!(cond, Cond::Al | Cond::Nv) {
                Some(BlockEnd::Branch(target))
            } else {
                Some(BlockEnd::Cond {
                    target,
                    fallthrough: next,
                })
            }
        }
        Op::CompareBranch { target, .. } | Op::TestBranch { target, .. } => Some(BlockEnd::Cond {
            target,
            fallthrough: next,
        }),
        Op::Halt => Some(BlockEnd::Stop),
        Op::System { op: SysOp::Svc(_) } => Some(BlockEnd::Exit),
        Op::System { op: SysOp::Hlt(_) } => Some(BlockEnd::Stop),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Region construction
// ---------------------------------------------------------------------------

/// The guest state threaded through block parameters, in parameter order.
///
/// x0..x30, SP and NZCV are always live. V registers are included only when the region actually
/// reads or writes them: a non-vector region keeps exactly the integer exit map it had before,
/// while a prologue or epilogue that touches q0/q1 gets those registers as 128-bit parameters and
/// exit entries. Every V write is committed with `SetState`, so an all-home exit map is still
/// authoritative.
fn live_out_set(guest: &[GuestBlock]) -> LiveSet {
    let mut live = LiveSet::empty();
    for reg in 0..31u8 {
        live.insert(StateKey::Reg(reg));
    }
    live.insert(StateKey::Sp);
    live.insert(StateKey::Nzcv);
    for block in guest {
        for inst in &block.insts {
            let mut reads = LiveSet::empty();
            let mut writes = LiveSet::empty();
            inst_state_access(inst, &mut reads, &mut writes);
            for key in reads.iter() {
                if matches!(key, StateKey::V(_)) {
                    live.insert(key);
                }
            }
            for key in writes.iter() {
                if matches!(key, StateKey::V(_)) {
                    live.insert(key);
                }
            }
        }
    }
    live
}

fn live_param_types(function: &Function, live: LiveSet) -> Vec<Type> {
    let mut types = Vec::with_capacity(live.len());
    for key in live.iter() {
        types.push(key.ty(function).unwrap_or(Type::I64));
    }
    types
}

/// Liveness of one guest block over the guest state keys, for the region CFG.
///
/// The fixed point is the usual backwards data flow over the in-region edges. An out-of-region
/// edge contributes no liveness because the exit observation reads CpuState (a [rox_ir::StateMap]
/// with [rox_ir::StateLocation::Home] entries), so it does not need a threaded value.
#[derive(Clone, Copy, Debug)]
struct BlockLiveness {
    /// Keys read before the block's first definition of that key (upward-exposed uses).
    uses: LiveSet,
    /// Keys the block writes anywhere.
    defs: LiveSet,
    /// Keys live on entry: `uses ∪ (live_out - defs)`.
    live_in: LiveSet,
}

/// Per-block live-in/live-out over x0..x30, SP and NZCV for the region CFG.
///
/// The pruned parameter set of a block is `live_in ∩ uses`: a key must be live on entry *and*
/// actually be read before its next definition there. A key that is live only because a later
/// exit observes it is a pass-through and is not threaded; the exit map reads it from CpuState.
fn block_liveness(guest: &[GuestBlock]) -> Vec<BlockLiveness> {
    let mut info: Vec<BlockLiveness> = guest
        .iter()
        .map(|block| {
            let (uses, defs) = block_state_access(block);
            BlockLiveness {
                uses,
                defs,
                live_in: uses,
            }
        })
        .collect();
    let successors: Vec<Vec<usize>> = (0..guest.len())
        .map(|index| block_successor_indices(guest, index))
        .collect();
    loop {
        let mut changed = false;
        for index in 0..guest.len() {
            let mut live_out = LiveSet::empty();
            for successor in &successors[index] {
                live_out = key_set_union(live_out, info[*successor].live_in);
            }
            let live_in = key_set_union(
                info[index].uses,
                key_set_difference(live_out, info[index].defs),
            );
            if live_in != info[index].live_in {
                info[index].live_in = live_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    info
}

/// Whether a state key is committed lazily: written only as an SSA value inside a loop and
/// stored home at the exits, helper calls and faults that observe it.
///
/// Only the V registers are. A 128-bit write costs a 16-byte store (and the SVE alias
/// store), and the loop-carried accumulators of vector code are exactly what laziness keeps
/// out of memory. The general registers were measured both ways: with six allocatable host
/// registers, keeping their values live until the exits (precise fault recovery needs every
/// dirty value at every load) spills more than the stores it saves, and the suite got slower.
fn is_lazy_key(key: StateKey) -> bool {
    matches!(key, StateKey::V(_))
}

/// Whether each guest block lies on a loop of the region CFG that stays in the region: a
/// cycle with no call or syscall exit in it. A loop that leaves the region every iteration
/// would write its dirty keys home at that exit anyway, so laziness only lengthens live
/// ranges there.
fn block_cyclic(guest: &[GuestBlock]) -> Vec<bool> {
    let count = guest.len();
    let successors: Vec<Vec<usize>> = (0..count)
        .map(|index| block_successor_indices(guest, index))
        .collect();
    let mut reach = vec![vec![false; count]; count];
    for (start, row) in reach.iter_mut().enumerate() {
        let mut stack = successors[start].clone();
        while let Some(next) = stack.pop() {
            if !row[next] {
                row[next] = true;
                stack.extend(successors[next].iter().copied());
            }
        }
    }
    (0..count)
        .map(|index| {
            reach[index][index]
                && (0..count).all(|other| {
                    !(reach[index][other]
                        && reach[other][index]
                        && matches!(guest[other].end, BlockEnd::Call | BlockEnd::Exit))
                })
        })
        .collect()
}

fn block_dirty_in(guest: &[GuestBlock], liveness: &[BlockLiveness]) -> Vec<LiveSet> {
    let mut lazy_defs = Vec::with_capacity(guest.len());
    for info in liveness {
        let mut defs = LiveSet::empty();
        for key in info.defs.iter() {
            if is_lazy_key(key) {
                defs.insert(key);
            }
        }
        lazy_defs.push(defs);
    }
    let successors: Vec<Vec<usize>> = (0..guest.len())
        .map(|index| block_successor_indices(guest, index))
        .collect();
    // Reachability, for the strongly connected components: dirt flows only along edges inside
    // one loop. Every other edge (into a loop, out of it, or straight-line) commits the dirty
    // keys with SetState (see `edge_args`), so straight-line code keeps its short live ranges
    // and only loop-carried writes stay in registers across iterations.
    let count = guest.len();
    let mut reach = vec![vec![false; count]; count];
    for (start, row) in reach.iter_mut().enumerate() {
        let mut stack = successors[start].clone();
        while let Some(next) = stack.pop() {
            if !row[next] {
                row[next] = true;
                stack.extend(successors[next].iter().copied());
            }
        }
    }
    let mut dirty = vec![LiveSet::empty(); count];
    loop {
        let mut changed = false;
        for index in 0..count {
            let out = key_set_union(dirty[index], lazy_defs[index]);
            for &successor in &successors[index] {
                if !(reach[index][successor] && reach[successor][index]) {
                    continue;
                }
                let merged = key_set_union(dirty[successor], out);
                if merged != dirty[successor] {
                    dirty[successor] = merged;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    dirty
}

/// Whether an instruction can observe the guest state (fault, exit or call a helper), as
/// opposed to the pure data processing whose lowering only reads and writes SSA values.
fn observes_state(op: &Op) -> bool {
    !matches!(
        op,
        Op::AddSubImm { .. }
            | Op::AddSubReg { .. }
            | Op::AddSubExtended { .. }
            | Op::AddSubCarry { .. }
            | Op::LogicalImm { .. }
            | Op::LogicalReg { .. }
            | Op::MoveWide { .. }
            | Op::Bitfield { .. }
            | Op::Extract { .. }
            | Op::CondSelect { .. }
            | Op::CondCompare { .. }
            | Op::PcRel { .. }
            | Op::Madd { .. }
            | Op::MulLong { .. }
            | Op::MulHigh { .. }
            | Op::Div { .. }
            | Op::VarShift { .. }
            | Op::Count { .. }
            | Op::MinMax { .. }
            | Op::Branch { .. }
            | Op::CondBranch { .. }
            | Op::CompareBranch { .. }
            | Op::TestBranch { .. }
    )
}

/// For each guest block, the lazily committed keys whose value on entry can still be observed
/// (by a fault, an exit or a helper) before the block or its successors redefine them.
///
/// A dirty key outside this set is dead: every path rewrites it before anything can see it,
/// so it is neither threaded nor written home.
fn block_needed_in(guest: &[GuestBlock], universe: LiveSet) -> Vec<LiveSet> {
    let count = guest.len();
    let successors: Vec<Vec<usize>> = (0..count)
        .map(|index| block_successor_indices(guest, index))
        .collect();
    // Per block: (keys defined before the first observing instruction, whether there is one,
    // whether the block also leaves the region at its end, all lazy defs).
    let mut shape = Vec::with_capacity(count);
    for (index, block) in guest.iter().enumerate() {
        let mut killed = LiveSet::empty();
        let mut defs = LiveSet::empty();
        let mut observed = false;
        for inst in &block.insts {
            if !observed && observes_state(&inst.op) {
                observed = true;
            }
            let mut reads = LiveSet::empty();
            let mut writes = LiveSet::empty();
            inst_state_access(inst, &mut reads, &mut writes);
            for key in writes.iter() {
                if is_lazy_key(key) {
                    defs.insert(key);
                    if !observed {
                        killed.insert(key);
                    }
                }
            }
        }
        let in_region = successors[index].len();
        let leaves = match block.end {
            BlockEnd::Branch(_) | BlockEnd::Cap { .. } => in_region < 1,
            BlockEnd::Cond { .. } => in_region < 2,
            BlockEnd::Call | BlockEnd::Stop | BlockEnd::Exit | BlockEnd::Helper { .. } => true,
        };
        shape.push((killed, observed, leaves, defs));
    }
    let mut needed = vec![LiveSet::empty(); count];
    loop {
        let mut changed = false;
        for index in (0..count).rev() {
            let (killed, observed, leaves, defs) = shape[index];
            let value = if observed {
                key_set_difference(universe, killed)
            } else {
                let mut out = if leaves { universe } else { LiveSet::empty() };
                for &successor in &successors[index] {
                    out = key_set_union(out, needed[successor]);
                }
                key_set_difference(out, defs)
            };
            if value != needed[index] {
                needed[index] = value;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    needed
}

/// The in-region successor indices of one guest block, in edge order.
fn block_successor_indices(guest: &[GuestBlock], index: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut push = |pc: u64| {
        if let Some(successor) = guest.iter().position(|block| block.pc == pc) {
            out.push(successor);
        }
    };
    match guest[index].end {
        BlockEnd::Branch(target) => push(target),
        BlockEnd::Cond {
            target,
            fallthrough,
        } => {
            push(fallthrough);
            push(target);
        }
        BlockEnd::Cap { next } | BlockEnd::Helper { next } => push(next),
        BlockEnd::Call | BlockEnd::Stop | BlockEnd::Exit => {}
    }
    for &pc in &guest[index].switch {
        push(pc);
    }
    out
}

/// The keys read before their first definition and the keys written by one guest block.
fn block_state_access(block: &GuestBlock) -> (LiveSet, LiveSet) {
    let mut uses = LiveSet::empty();
    let mut defs = LiveSet::empty();
    for inst in &block.insts {
        let mut reads = LiveSet::empty();
        let mut writes = LiveSet::empty();
        inst_state_access(inst, &mut reads, &mut writes);
        for key in reads.iter() {
            if !defs.contains(key) {
                uses.insert(key);
            }
        }
        for key in writes.iter() {
            defs.insert(key);
        }
    }
    (uses, defs)
}

fn key_set_union(a: LiveSet, b: LiveSet) -> LiveSet {
    let mut out = a;
    for key in b.iter() {
        out.insert(key);
    }
    out
}

fn key_set_difference(a: LiveSet, b: LiveSet) -> LiveSet {
    let mut out = LiveSet::empty();
    for key in a.iter() {
        if !b.contains(key) {
            out.insert(key);
        }
    }
    out
}

fn key_set_intersection(a: LiveSet, b: LiveSet) -> LiveSet {
    let mut out = LiveSet::empty();
    for key in a.iter() {
        if b.contains(key) {
            out.insert(key);
        }
    }
    out
}

/// Records the guest-state keys one instruction reads and writes.
///
/// The analysis mirrors the lowering for the supported integer subset. It does not have to be
/// exact for correctness: a read it misses becomes a GetState from CpuState at the use site, which
/// is always architecturally correct, and an over-approximation only costs a block parameter.
/// System state outside live_out (TPIDR_EL0) is deliberately not recorded: the lifter always reads
/// it from CpuState, so it is never threaded as a parameter.
fn inst_state_access(inst: &Inst, reads: &mut LiveSet, writes: &mut LiveSet) {
    match inst.op {
        Op::MoveWide { rd, op, .. } => {
            if matches!(op, MoveWideOp::MovK) {
                read_reg(rd, reads);
            }
            write_reg(rd, writes);
        }
        Op::AddSubImm { rd, rn, op, .. } => {
            read_reg_or_sp(rn, reads);
            add_sub_state(rd, op, writes);
        }
        Op::AddSubReg { rd, rn, rm, op, .. } => {
            read_reg(rn, reads);
            read_reg(rm, reads);
            add_sub_state(rd, op, writes);
        }
        Op::AddSubExtended { rd, rn, rm, op, .. } => {
            read_reg_or_sp(rn, reads);
            read_reg(rm, reads);
            add_sub_state(rd, op, writes);
        }
        Op::Madd { rd, rn, rm, ra, .. } => {
            read_reg(rn, reads);
            read_reg(rm, reads);
            read_reg(ra, reads);
            write_reg(rd, writes);
        }
        Op::MulLong { rd, rn, rm, ra, .. } => {
            read_reg(rn, reads);
            read_reg(rm, reads);
            read_reg(ra, reads);
            write_reg(rd, writes);
        }
        Op::Div { rd, rn, rm, .. }
        | Op::MulHigh { rd, rn, rm, .. }
        | Op::VarShift { rd, rn, rm, .. }
        | Op::Extract { rd, rn, rm, .. } => {
            read_reg(rn, reads);
            read_reg(rm, reads);
            write_reg(rd, writes);
        }
        Op::Count { rd, rn, .. } => {
            read_reg(rn, reads);
            write_reg(rd, writes);
        }
        Op::MinMax {
            rd,
            rn,
            rm,
            use_imm,
            ..
        } => {
            read_reg(rn, reads);
            if !use_imm {
                read_reg(rm, reads);
            }
            write_reg(rd, writes);
        }
        Op::Bitfield { rd, rn, op, .. } => {
            read_reg(rn, reads);
            if matches!(op, BitfieldOp::Bfm) {
                read_reg(rd, reads);
            }
            write_reg(rd, writes);
        }
        Op::CondCompare { rn, rm, is_imm, .. } => {
            reads.insert(StateKey::Nzcv);
            read_reg(rn, reads);
            if !is_imm {
                read_reg(rm, reads);
            }
            writes.insert(StateKey::Nzcv);
        }
        Op::PcRel { rd, .. } => write_reg(rd, writes),
        Op::LogicalImm { rd, rn, op, .. } => {
            read_reg(rn, reads);
            if op.sets_flags() {
                write_reg(rd, writes);
                writes.insert(StateKey::Nzcv);
            } else {
                // AND/ORR/EOR (immediate) write SP when Rd is 31.
                write_reg_or_sp(rd, writes);
            }
        }
        Op::LogicalReg { rd, rn, rm, op, .. } => {
            read_reg(rn, reads);
            read_reg(rm, reads);
            write_reg(rd, writes);
            if op.sets_flags() {
                writes.insert(StateKey::Nzcv);
            }
        }
        Op::CondSelect { rd, rn, rm, .. } => {
            reads.insert(StateKey::Nzcv);
            read_reg(rn, reads);
            read_reg(rm, reads);
            write_reg(rd, writes);
        }
        Op::Branch { .. } => {}
        Op::BranchLink { .. } => write_reg(30, writes),
        Op::BranchReg { rn } | Op::Ret { rn } => read_reg(rn, reads),
        Op::BranchLinkReg { rn } => {
            read_reg(rn, reads);
            write_reg(30, writes);
        }
        Op::CondBranch { cond, .. } => {
            if !matches!(cond, Cond::Al | Cond::Nv) {
                reads.insert(StateKey::Nzcv);
            }
        }
        Op::CompareBranch { rt, .. } | Op::TestBranch { rt, .. } => read_reg(rt, reads),
        // FMOV between a GPR and a scalar FP register: the architectural transfer only moves
        // the low lane, so it is a V lane read or a zero-extending write.
        Op::FpMovGpr { rd, rn, to_gpr, .. } => {
            if to_gpr {
                read_v(rn, reads);
                write_reg(rd, writes);
            } else {
                read_reg(rn, reads);
                write_v(rd, writes);
            }
        }
        Op::LoadStore {
            rt,
            addr,
            load,
            vector,
            ..
        } => {
            address_state(&addr, reads, writes);
            if vector {
                if load {
                    write_v(rt, writes);
                } else {
                    read_v(rt, reads);
                }
            } else if load {
                write_reg(rt, writes);
            } else {
                read_reg(rt, reads);
            }
        }
        Op::LoadStorePair {
            rt,
            rt2,
            addr,
            load,
            vector,
            ..
        } => {
            address_state(&addr, reads, writes);
            if vector {
                if load {
                    write_v(rt, writes);
                    write_v(rt2, writes);
                } else {
                    read_v(rt, reads);
                    read_v(rt2, reads);
                }
            } else if load {
                write_reg(rt, writes);
                write_reg(rt2, writes);
            } else {
                read_reg(rt, reads);
                read_reg(rt2, reads);
            }
        }
        Op::LoadStoreExclusive {
            rt,
            rt2,
            rs,
            rn,
            load,
            pair,
            vector,
            ..
        } => {
            read_reg_or_sp(rn, reads);
            if load {
                if vector {
                    write_v(rt, writes);
                    if pair {
                        write_v(rt2, writes);
                    }
                } else {
                    write_reg(rt, writes);
                    if pair {
                        write_reg(rt2, writes);
                    }
                }
            } else {
                if vector {
                    read_v(rt, reads);
                    if pair {
                        read_v(rt2, reads);
                    }
                } else {
                    read_reg(rt, reads);
                    if pair {
                        read_reg(rt2, reads);
                    }
                }
                write_reg(rs, writes);
            }
        }
        Op::Atomic { rs, rt, rn, op, .. } => {
            read_reg_or_sp(rn, reads);
            read_reg(rs, reads);
            match op {
                AtomicOp::Cas => {
                    read_reg(rt, reads);
                    write_reg(rs, writes);
                }
                AtomicOp::Casp => {
                    read_reg(rt, reads);
                    read_reg((rt + 1) & 31, reads);
                    write_reg(rs, writes);
                    write_reg((rs + 1) & 31, writes);
                }
                _ => write_reg(rt, writes),
            }
        }
        Op::System { op } => match op {
            // The thread pointer and the constant identification registers are both reads that
            // write a GPR; the constant case is worth recording so a block that only starts a
            // region after an MRS does not thread a pass-through parameter for it.
            SysOp::Mrs { rt, reg }
                if reg == SysReg::TPIDR_EL0 || system_register_constant(reg).is_some() =>
            {
                write_reg(rt, writes);
            }
            // DC ZVA reads its address from a GPR; every other cache-maintenance encoding is a
            // no-op with no guest-state operand.
            SysOp::Cache {
                rt,
                op: CacheOp::DcZva,
            } => read_reg(rt, reads),
            _ => {}
        },
        Op::Simd { word } => {
            // The lifted SIMD families read and write V registers (and DUP reads a GPR), so the
            // region's live-out set and its block parameters must account for them.
            if let Some(lift) = decode_simd(word) {
                match lift {
                    SimdLift::Bitwise3 {
                        kind, rn, rm, rd, ..
                    } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        if matches!(kind, BitwiseKind::Bsl | BitwiseKind::Bit | BitwiseKind::Bif) {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::Binary { rn, rm, rd, .. } | SimdLift::Pairwise { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::AbdAccumulate { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        read_v(rd, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::Reduce { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::MulElement {
                        kind, rn, rm, rd, ..
                    } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        if kind != MulElementKind::Mul {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::LoadReplicate {
                        rt,
                        rn,
                        rm,
                        post_index,
                        ..
                    } => {
                        read_reg_or_sp(rn, reads);
                        write_v(rt, writes);
                        if post_index {
                            if rm == 31 {
                                write_reg_or_sp(rn, writes);
                            } else {
                                read_reg(rm, reads);
                                write_reg_or_sp(rn, writes);
                            }
                        }
                    }
                    SimdLift::Immediate { rd, .. } => write_v(rd, writes),
                    SimdLift::BitwiseImmediate { rd, .. } => {
                        read_v(rd, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::Broadcast { rn, rd, .. } => {
                        read_reg(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::DupElement { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::StructMultiple {
                        load,
                        count,
                        rt,
                        rn,
                        rm,
                        post_index,
                        ..
                    } => {
                        read_reg_or_sp(rn, reads);
                        for index in 0..u32::from(count) {
                            let reg = ((u32::from(rt) + index) % 32) as Reg;
                            if load {
                                write_v(reg, writes);
                            } else {
                                read_v(reg, reads);
                            }
                        }
                        if rm != 0 || post_index {
                            write_reg_or_sp(rn, writes);
                        }
                    }
                    SimdLift::StructSingle {
                        load, rt, rn, rm, ..
                    } => {
                        read_reg_or_sp(rn, reads);
                        if load {
                            read_v(rt, reads);
                            write_v(rt, writes);
                        } else {
                            read_v(rt, reads);
                        }
                        if rm != 0 {
                            write_reg_or_sp(rn, writes);
                        }
                    }
                    SimdLift::Compare { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::TestBits { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::MulLong {
                        rn,
                        rm,
                        rd,
                        accumulate,
                        ..
                    } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        if accumulate.is_some() {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::CompareZero { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::PopCount { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::ScalarDupElement { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::LaneToGpr { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_reg(rd, writes);
                    }
                    SimdLift::InsertGeneral { rn, rd, .. } => {
                        read_reg(rn, reads);
                        read_v(rd, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::InsertElement { rn, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rd, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::Ext { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::Table {
                        extend,
                        count,
                        rn,
                        rm,
                        rd,
                        ..
                    } => {
                        for slot in 0..u32::from(count) {
                            read_v(((u32::from(rn) + slot) % 32) as Reg, reads);
                        }
                        read_v(rm, reads);
                        if extend {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::Permute { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::ShiftLong { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::NarrowShift { q, rn, rd, .. } => {
                        read_v(rn, reads);
                        // SHRN2 merges the untouched low lanes of Vd; SHRN (Q = 0) does not
                        // read it.
                        if q {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::ShiftReg { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::ShiftImm {
                        op,
                        accumulate,
                        rn,
                        rd,
                        ..
                    } => {
                        read_v(rn, reads);
                        if op == VectorShiftOp::Sri || accumulate {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::MulAdd { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        read_v(rd, reads);
                        write_v(rd, writes);
                    }
                    // The packed floating-point families read both sources (the fused form
                    // also reads the destination accumulator) and write the destination
                    // whole.
                    SimdLift::FpBinary { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpFma { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        read_v(rd, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpUnary { rn, rd, .. }
                    | SimdLift::FpScalarUnary { rn, rd, .. }
                    | SimdLift::FpScalarPairwiseAdd { rn, rd, .. }
                    | SimdLift::FpCmpZero { rn, rd, .. }
                    | SimdLift::FpConvert { rn, rd, .. }
                    | SimdLift::FpConvertRounded { rn, rd, .. }
                    | SimdLift::FpFixedConvert { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpConvertHigh { widen, rn, rd } => {
                        read_v(rn, reads);
                        if !widen {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    // The binary16 forms in the raw-SIMD space. The scalar arithmetic and
                    // conversions read Vn and write Vd; the GPR transfers move across the
                    // two register files.
                    SimdLift::FpScalarHalfBinary { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarHalfUnary { rn, rd, .. }
                    | SimdLift::FpScalarHalfConvert { rn, rd, .. }
                    | SimdLift::FpScalarHalfMov { rn, rd } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarHalfImm { rd, .. } => {
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarHalfFromGpr { rn, rd, .. } => {
                        read_reg(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarHalfToGpr { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_reg(rd, writes);
                    }
                    SimdLift::FpConvertHalf {
                        widen,
                        high,
                        rn,
                        rd,
                    } => {
                        read_v(rn, reads);
                        if !widen && high {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarBf16Convert { rn, rd } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpBf16Convert { high, rn, rd } => {
                        read_v(rn, reads);
                        if high {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::BfDot { rn, rm, rd, .. } | SimdLift::BfMmla { rn, rm, rd } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        read_v(rd, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpPairwiseAdd { rn, rm, rd, .. }
                    | SimdLift::FpAbd { rn, rm, rd, .. }
                    | SimdLift::FpRecipStep { rn, rm, rd, .. }
                    | SimdLift::FpScalarAbd { rn, rm, rd, .. }
                    | SimdLift::FpCmp { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpConvertOdd { q, rn, rd } => {
                        read_v(rn, reads);
                        if q {
                            read_v(rd, reads);
                        }
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarConvertRounded { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarBinary { rn, rm, rd, .. }
                    | SimdLift::FpScalarRecipStep { rn, rm, rd, .. }
                    | SimdLift::FpScalarCmp { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarBinaryIndexed { rn, rm, rd, .. }
                    | SimdLift::FpScalarFmaIndexed { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        read_v(rd, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarCmpZero { rn, rd, .. }
                    | SimdLift::FpScalarConvertOdd { rn, rd } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarFixedConvert { op, rn, rd, .. } => {
                        if matches!(op, FpConvertOp::SCvtf | FpConvertOp::UCvtf) {
                            read_reg(rn, reads);
                            write_v(rd, writes);
                        } else {
                            read_v(rn, reads);
                            // A 32-bit result still writes the architectural X register
                            // zero-extended, so the live key is the full GPR.
                            write_reg(rd, writes);
                        }
                    }
                    SimdLift::FpScalarHalfCmp { rn, rm, rd, .. }
                    | SimdLift::FpScalarHalfAbd { rn, rm, rd, .. }
                    | SimdLift::FpHalfMinMax { rn, rm, rd, .. }
                    | SimdLift::FpHalfCmp { rn, rm, rd, .. } => {
                        read_v(rn, reads);
                        read_v(rm, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarHalfCmpZero { rn, rd, .. }
                    | SimdLift::FpHalfCmpZero { rn, rd, .. }
                    | SimdLift::FpHalfRound { rn, rd, .. }
                    | SimdLift::FpScalarHalfPairwiseAdd { rn, rd }
                    | SimdLift::FpHalfToInt { rn, rd, .. }
                    | SimdLift::FpHalfFromInt { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarHalfToInt { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_reg(rd, writes);
                    }
                    SimdLift::FpScalarHalfFromInt { rn, rd, .. } => {
                        read_reg(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpHalfFixed { rn, rd, .. }
                    | SimdLift::FpHalfMovLane { rn, rd, .. } => {
                        read_v(rn, reads);
                        write_v(rd, writes);
                    }
                    SimdLift::FpScalarHalfFixed { op, rn, rd, .. } => {
                        if matches!(op, FpConvertOp::SCvtf | FpConvertOp::UCvtf) {
                            read_reg(rn, reads);
                            write_v(rd, writes);
                        } else {
                            read_v(rn, reads);
                            write_reg(rd, writes);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// The state writes of an add/subtract: a flag-setting form discards an XZR destination and
/// writes NZCV, a flag-neutral form writes SP for register 31.
fn add_sub_state(rd: Reg, op: AddSubOp, writes: &mut LiveSet) {
    if op.sets_flags() {
        write_reg(rd, writes);
        writes.insert(StateKey::Nzcv);
    } else {
        write_reg_or_sp(rd, writes);
    }
}

/// The state reads and any base writeback of a memory operand.
fn address_state(addr: &MemAddr, reads: &mut LiveSet, writes: &mut LiveSet) {
    match *addr {
        MemAddr::Offset { rn, .. } => read_reg_or_sp(rn, reads),
        MemAddr::PreIndex { rn, .. } | MemAddr::PostIndex { rn, .. } => {
            read_reg_or_sp(rn, reads);
            write_reg_or_sp(rn, writes);
        }
        MemAddr::Register { rn, rm, .. } => {
            read_reg_or_sp(rn, reads);
            read_reg(rm, reads);
        }
        MemAddr::Literal { .. } => {}
    }
}

fn read_reg(reg: Reg, set: &mut LiveSet) {
    if reg < 31 {
        set.insert(StateKey::Reg(reg));
    }
}

fn read_reg_or_sp(reg: Reg, set: &mut LiveSet) {
    if reg < 31 {
        set.insert(StateKey::Reg(reg));
    } else {
        set.insert(StateKey::Sp);
    }
}

fn write_reg(reg: Reg, set: &mut LiveSet) {
    if reg < 31 {
        set.insert(StateKey::Reg(reg));
    }
}

fn write_reg_or_sp(reg: Reg, set: &mut LiveSet) {
    if reg < 31 {
        set.insert(StateKey::Reg(reg));
    } else {
        set.insert(StateKey::Sp);
    }
}

fn read_v(reg: Reg, set: &mut LiveSet) {
    if reg < 32 {
        set.insert(StateKey::V(reg));
    }
}

fn write_v(reg: Reg, set: &mut LiveSet) {
    if reg < 32 {
        set.insert(StateKey::V(reg));
    }
}

fn build_region(
    guest: Vec<GuestBlock>,
    entry_pc: u64,
    persona: Persona,
    sve_helpers: bool,
    sve_native: bool,
) -> Result<LiftedRegion, LiftError> {
    let live = live_out_set(&guest);
    let liveness = block_liveness(&guest);
    // One parameter-key set per IR block, in block-creation order: the preheader has none, then
    // one entry per guest block (the pruned live-in read set), then one per exit pad (empty).
    let mut universe = LiveSet::empty();
    for key in live.iter() {
        if is_lazy_key(key) {
            universe.insert(key);
        }
    }
    // A later read observes a key too: a pass-through key a successor reads is fetched from
    // CpuState, so it must have been written home.
    let needed_in: Vec<LiveSet> = block_needed_in(&guest, universe)
        .into_iter()
        .zip(&liveness)
        .map(|(needed, info)| key_set_union(needed, key_set_intersection(info.live_in, universe)))
        .collect();
    // A dirty key stays dirty into a block only when the block reads it anyway (so it is a
    // parameter regardless): threading an unread key would cost an edge move per iteration,
    // more than the single store that commits it on the edge.
    let dirty_in: Vec<LiveSet> = block_dirty_in(&guest, &liveness)
        .into_iter()
        .zip(&needed_in)
        .zip(&liveness)
        .map(|((dirty, needed), info)| {
            key_set_intersection(
                key_set_intersection(dirty, *needed),
                key_set_intersection(info.live_in, info.uses),
            )
        })
        .collect();
    let mut param_keys: Vec<LiveSet> = Vec::with_capacity(guest.len() + 1);
    param_keys.push(LiveSet::empty());
    for (info, dirty) in liveness.iter().zip(&dirty_in) {
        // A key some path into the block has written but not committed must be threaded, so
        // the block's exits can still write it home.
        param_keys.push(key_set_union(
            key_set_intersection(info.live_in, info.uses),
            *dirty,
        ));
    }
    let mut builder = Builder::new(format!("guest_{entry_pc:x}_region"), live, &[]);
    let preheader = builder.entry();
    let mut ids = Vec::with_capacity(guest.len());
    for keys in param_keys.iter().skip(1) {
        let types = live_param_types(builder.function(), *keys);
        ids.push(builder.create_block(&types));
    }
    let header = ids.first().copied().ok_or_else(|| LiftError::IrBuild {
        pc: entry_pc,
        error: IrError::new(IrErrorKind::InvalidBlock, "empty guest region"),
    })?;

    builder
        .switch_to(preheader)
        .map_err(|error| LiftError::IrBuild {
            pc: entry_pc,
            error,
        })?;
    let header_keys = param_keys[1];
    let mut args = Vec::with_capacity(header_keys.len());
    for key in header_keys.iter() {
        args.push(builder.get_state(key).map_err(|error| LiftError::IrBuild {
            pc: entry_pc,
            error,
        })?);
    }
    // The FP-environment guard. A region that computes with floating point is only valid under
    // the AArch64 default FP environment, because the IR's and the backend's FP semantics are
    // fixed to it. The preheader therefore checks FPCR once: zero means round-to-nearest, no
    // flush-to-zero, no default NaN and no alternative half-precision. A non-zero FPCR takes the
    // guard pad - a no-parameter exit block that the dispatcher recognises as "execute this
    // instruction in T0" (the pad's region-block entry names the region entry PC as its single
    // instruction) - so a guest that changes FPCR keeps exact semantics at the cost of T0 speed.
    let guard = if region_uses_fp(&guest) {
        let pad = builder.create_block(&[]);
        // The pad takes no parameters, like every exit pad; its keys entry keeps the edge-argument
        // lookup total.
        param_keys.push(LiveSet::empty());
        let fpcr = builder
            .get_state(StateKey::Fpcr)
            .map_err(|error| LiftError::IrBuild {
                pc: entry_pc,
                error,
            })?;
        let zero = builder
            .constant_int(Type::I32, 0)
            .map_err(|error| LiftError::IrBuild {
                pc: entry_pc,
                error,
            })?;
        let modelled =
            builder
                .compare(CmpPred::Eq, fpcr, zero)
                .map_err(|error| LiftError::IrBuild {
                    pc: entry_pc,
                    error,
                })?;
        let state = builder.all_home_state_map();
        builder
            .cond_br(modelled, header, args, pad, Vec::new(), state)
            .map_err(|error| LiftError::IrBuild {
                pc: entry_pc,
                error,
            })?;
        builder.switch_to(pad).map_err(|error| LiftError::IrBuild {
            pc: entry_pc,
            error,
        })?;
        let state = builder.all_home_state_map();
        builder
            .unreachable(state)
            .map_err(|error| LiftError::IrBuild {
                pc: entry_pc,
                error,
            })?;
        Some(pad)
    } else {
        let state = builder.all_home_state_map();
        builder
            .br(header, args, state)
            .map_err(|error| LiftError::IrBuild {
                pc: entry_pc,
                error,
            })?;
        None
    };

    let mut lowerer = RegionLowerer {
        dirty: LiveSet::empty(),
        dirty_in,
        needed_in,
        cyclic: block_cyclic(&guest),
        lazy_block: false,
        switch: Vec::new(),
        builder,
        env: StateEnv::new(),
        param_keys,
        guest,
        ids,
        exits: Vec::new(),
        helper_traps: Vec::new(),
        guard,
        bf16: persona.bf16,
        pc: entry_pc,
        sve_helpers,
        sve_native,
    };
    if let Some(pad) = guard {
        // No bound PC and no target register: the dispatcher's contract for "finish this one
        // instruction in T0", with the instruction named by the pad's region-block entry.
        lowerer.exits.push(RegionExit {
            from: pad,
            pc: None,
            kind: ExitKind::Indirect,
            block: None,
            target_reg: None,
        });
    }
    lowerer.lower_all()?;
    lowerer.finish(entry_pc)
}

struct RegionLowerer {
    /// The lazily committed keys ([is_lazy_key]) written since the region entry on the path
    /// being lowered and not yet written home: an exit, a helper call or a fault writes them
    /// from their SSA values (see the module docs).
    dirty: LiveSet,
    /// The keys possibly dirty (and still observable) on entry to each guest block
    /// ([block_dirty_in], [block_needed_in]).
    dirty_in: Vec<LiveSet>,
    /// The lazily committed keys each guest block can still observe ([block_needed_in]).
    needed_in: Vec<LiveSet>,
    /// Whether each guest block is on a loop ([block_cyclic]).
    cyclic: Vec<bool>,
    /// Whether the block being lowered writes lazily: only loop blocks do, where a write
    /// repeats every iteration; straight-line code commits at once and keeps short live
    /// ranges.
    lazy_block: bool,
    /// The jump-table candidates of the guest block being lowered (see [switch_candidates]).
    switch: Vec<u64>,
    builder: Builder,
    env: StateEnv,
    /// The parameter keys of every IR block, indexed by block id.
    param_keys: Vec<LiveSet>,
    guest: Vec<GuestBlock>,
    ids: Vec<BlockId>,
    exits: Vec<RegionExit>,
    /// See [LiftedRegion::helper_traps].
    helper_traps: Vec<(BlockId, u64)>,
    /// The FP-environment guard pad, when this region computes with floating point.
    guard: Option<BlockId>,
    /// Whether the selected persona implements FEAT_BF16.
    bf16: bool,
    pc: u64,
    /// Whether SVE instructions are kept in the region through the helper call.
    sve_helpers: bool,
    /// Whether the hot SVE register forms are lowered natively ([crate::sve]).
    sve_native: bool,
}

impl RegionLowerer {
    fn lower_all(&mut self) -> Result<(), LiftError> {
        for index in 0..self.guest.len() {
            let block = self.ids[index];
            self.set_block_env(block)?;
            self.dirty = self.dirty_in[index];
            self.lazy_block = self.cyclic[index];
            let pc = self.guest[index].pc;
            self.pc = pc;
            let mut term = None;
            let mut helper_cut = false;
            let insts = self.guest[index].insts.clone();
            let last = insts.last().map(|inst| inst.addr);
            for inst in &insts {
                self.pc = inst.addr;
                let next_pc = inst.addr.wrapping_add(4);
                if self.sve_helpers && Some(inst.addr) == last && crate::helper::liftable(&inst.op)
                {
                    self.emit_helper_call(block, inst, next_pc)?;
                    helper_cut = true;
                    break;
                }
                match self.lower(inst, next_pc)? {
                    Lowered::Continue => {}
                    Lowered::Term(terminator) => {
                        term = Some(terminator);
                        break;
                    }
                }
            }
            if helper_cut {
                // The call terminator already ends this block, and the continuation it created
                // ends in the edge to the next guest block.
                continue;
            }
            let term = match term {
                Some(term) => term,
                None => {
                    let last = self.guest[index]
                        .insts
                        .last()
                        .map(|inst| inst.addr.wrapping_add(4))
                        .unwrap_or(pc);
                    Term::Cap { next: last }
                }
            };
            self.switch = self.guest[index].switch.clone();
            self.materialise(block, term)
                .map_err(|error| self.lower_error(error))?;
        }
        Ok(())
    }

    /// End `block` with the single-instruction helper call for its last SVE instruction.
    ///
    /// The call terminator returns to a fresh parameterless continuation block. That block
    /// re-reads the guest state it needs with `GetState` (the helper may have rewritten any of
    /// it), then branches to the next guest block. The edge arguments are therefore read *after*
    /// the call, which is what makes the helper's writes visible to the rest of the region.
    fn emit_helper_call(
        &mut self,
        block: BlockId,
        inst: &Inst,
        next_pc: u64,
    ) -> Result<(), LiftError> {
        // The hot register-only SVE forms take the native step; every other SVE/SME
        // instruction keeps the interpreter helper. Both are the same Call { Helper } shape,
        // so the block structure, the state map and both allocators are unchanged.
        let native = if self.sve_native {
            crate::sve::descriptor(&inst.op)
        } else {
            None
        };
        let (helper_id, first) = match native {
            Some(desc) => (
                crate::sve::NATIVE_HELPER_ID,
                self.builder
                    .constant_int(Type::I64, u128::from(desc))
                    .map_err(|error| self.lower_error(LowerError::Ir(error)))?,
            ),
            None => (
                crate::helper::STEP_HELPER_ID,
                self.builder
                    .constant_int(Type::I64, u128::from(inst.addr))
                    .map_err(|error| self.lower_error(LowerError::Ir(error)))?,
            ),
        };
        let word_value = self
            .builder
            .constant_int(Type::I64, u128::from(inst.word))
            .map_err(|error| self.lower_error(LowerError::Ir(error)))?;
        let continuation = self.builder.create_block(&[]);
        self.param_keys.push(LiveSet::empty());
        // The helper reads and writes CpuState: write the dirty keys home first, and read
        // everything afresh after it.
        let state = self.exit_state_map();
        if let Some(current) = self.builder.current_block() {
            self.helper_traps.push((current, inst.addr));
        }
        self.builder
            .call(
                CallTarget::Helper { id: helper_id },
                vec![first, word_value],
                continuation,
                Vec::new(),
                state,
            )
            .map_err(|error| self.lower_error(LowerError::Ir(error)))?;
        self.builder
            .switch_to(continuation)
            .map_err(|error| self.lower_error(LowerError::Ir(error)))?;
        self.env = StateEnv::new();
        self.dirty = LiveSet::empty();
        let _ = block;
        match self.block_id_for_pc(next_pc) {
            Some(target) => {
                let args = self
                    .edge_args(target)
                    .map_err(|error| self.lower_error(error))?;
                let state = self.exit_state_map();
                self.builder
                    .br(target, args, state)
                    .map_err(|error| self.lower_error(LowerError::Ir(error)))?;
            }
            None => {
                // The region ends at the helper: leave to the instruction after it, which the
                // dispatcher lifts as a new region.
                let state = self.exit_state_map();
                self.builder
                    .unreachable(state)
                    .map_err(|error| self.lower_error(LowerError::Ir(error)))?;
                self.exits.push(RegionExit {
                    from: continuation,
                    pc: Some(next_pc),
                    kind: ExitKind::Fallthrough,
                    block: None,
                    target_reg: None,
                });
            }
        }
        Ok(())
    }

    fn set_block_env(&mut self, block: BlockId) -> Result<(), LiftError> {
        self.builder
            .switch_to(block)
            .map_err(|error| LiftError::IrBuild { pc: self.pc, error })?;
        let params = self
            .builder
            .function()
            .block_params(block)
            .ok_or_else(|| LiftError::IrBuild {
                pc: self.pc,
                error: IrError::new(IrErrorKind::InvalidBlock, "region block has no params"),
            })?
            .to_vec();
        let keys =
            self.param_keys
                .get(block.index())
                .copied()
                .ok_or_else(|| LiftError::IrBuild {
                    pc: self.pc,
                    error: IrError::new(
                        IrErrorKind::InvalidBlock,
                        "region block has no parameter keys",
                    ),
                })?;
        let mut env = StateEnv::new();
        for (key, param) in keys.iter().zip(params.iter()) {
            env.set(key, *param);
        }
        self.env = env;
        Ok(())
    }

    fn block_id_for_pc(&self, pc: u64) -> Option<BlockId> {
        self.guest
            .iter()
            .zip(self.ids.iter())
            .find_map(|(block, id)| (block.pc == pc).then_some(*id))
    }

    /// The dirty keys an in-region edge to `target` must write home: those the target does
    /// not keep dirty but can still observe (an edge that leaves or enters a loop, or a write
    /// the access analysis did not see). A key the target rewrites first is simply dead.
    fn edge_commits(&self, target: BlockId) -> Vec<(StateKey, ValueId)> {
        let Some(index) = self.ids.iter().position(|id| *id == target) else {
            return Vec::new();
        };
        let target_dirty = self.dirty_in[index];
        let target_needed = self.needed_in[index];
        self.dirty
            .iter()
            .filter(|key| !target_dirty.contains(*key) && target_needed.contains(*key))
            .filter_map(|key| self.env.get(key).map(|value| (key, value)))
            .collect()
    }

    /// The values to pass to a target's parameters: one value per pruned live-in key.
    ///
    /// A key the source block does not currently hold in SSA is read from CpuState, which is
    /// always architecturally current; a key that only a later exit observes is not a parameter at
    /// all, so there is nothing to thread for it.
    fn edge_args(&mut self, target: BlockId) -> Result<Vec<ValueId>, LowerError> {
        let params = self
            .builder
            .function()
            .block_params(target)
            .ok_or(LowerError::Internal("target block has no parameter list"))?
            .len();
        let keys = self
            .param_keys
            .get(target.index())
            .copied()
            .ok_or(LowerError::Internal("target block has no parameter keys"))?;
        let mut args = Vec::with_capacity(keys.len());
        for key in keys.iter() {
            let mut value = match self.env.get(key) {
                Some(value) => value,
                None => self.builder.get_state(key)?,
            };
            if key == StateKey::Nzcv {
                let ty = self
                    .builder
                    .function()
                    .value_type(value)
                    .ok_or(LowerError::Internal("nzcv value has no type"))?;
                if ty != Type::nzcv_unknown() {
                    value = self.builder.get_state(StateKey::Nzcv)?;
                }
            }
            args.push(value);
        }
        if args.len() != params {
            return Err(LowerError::Internal("block parameter arity mismatch"));
        }
        Ok(args)
    }

    fn live_entries(&self) -> Vec<StateEntry> {
        let live = *self.builder.function().live_out();
        let mut entries = Vec::with_capacity(live.len());
        for key in live.iter() {
            entries.push(match self.env.get(key) {
                Some(value) => StateEntry::value(key, value),
                None => StateEntry::home(key),
            });
        }
        entries
    }

    /// The exit state map: every live key at its architectural home, except the dirty lazily
    /// committed keys, which the exit writes from their SSA values (see the module docs). The
    /// map stays complete for the IR contract (the verifier requires an entry for every
    /// live_out key).
    fn exit_state_map(&mut self) -> StateMapId {
        if self.dirty.is_empty() {
            return self.builder.all_home_state_map();
        }
        let live = *self.builder.function().live_out();
        let mut entries = Vec::with_capacity(live.len());
        for key in live.iter() {
            entries.push(match self.env.get(key) {
                Some(value) if self.dirty.contains(key) => StateEntry::value(key, value),
                _ => StateEntry::home(key),
            });
        }
        self.builder.state_map(entries)
    }

    /// Writes a guest state key: lazily (SSA value only, committed at the next exit) for the
    /// general registers, SP and the V registers, with SetState for everything else.
    fn write_key(&mut self, key: StateKey, value: ValueId) -> Result<(), LowerError> {
        // A key outside live_out (an access the region analysis did not see) has no entry in
        // the exit maps, so it is committed eagerly.
        if self.lazy_block && is_lazy_key(key) && self.builder.function().live_out().contains(key) {
            self.dirty.insert(key);
        } else {
            self.builder.set_state(key, value)?;
        }
        self.env.set(key, value);
        Ok(())
    }

    /// Creates a parameterless exit pad and terminates it immediately with unreachable.
    fn make_exit_pad(&mut self) -> Result<BlockId, LowerError> {
        let pad = self.builder.create_block(&[]);
        self.param_keys.push(LiveSet::empty());
        let current = self.builder.current_block().ok_or(LowerError::Internal(
            "no current block while creating an exit pad",
        ))?;
        self.builder.switch_to(pad)?;
        let state = self.exit_state_map();
        self.builder.unreachable(state)?;
        self.builder.switch_to(current)?;
        Ok(pad)
    }

    /// Resolves one outgoing edge to an in-region block or a fresh exit pad.
    fn edge_block(
        &mut self,
        from: BlockId,
        pc: u64,
        kind: ExitKind,
    ) -> Result<(BlockId, Vec<ValueId>, Option<RegionExit>), LowerError> {
        if let Some(target) = self.block_id_for_pc(pc) {
            let block = self.committing_edge(target)?;
            let args = if block == target {
                self.edge_args(target)?
            } else {
                Vec::new()
            };
            Ok((block, args, None))
        } else {
            let pad = self.make_exit_pad()?;
            let args = self.edge_args(pad)?;
            let exit = RegionExit {
                from,
                pc: Some(pc),
                kind,
                block: Some(pad),
                target_reg: None,
            };
            Ok((pad, args, Some(exit)))
        }
    }

    /// `target` itself when the edge commits nothing; otherwise a parameterless pad on the
    /// edge that writes the edge's dirty keys home ([Self::edge_commits]) and branches on, so
    /// the stores run only when that edge is taken (a loop exit, not every iteration).
    fn committing_edge(&mut self, target: BlockId) -> Result<BlockId, LowerError> {
        let commits = self.edge_commits(target);
        if commits.is_empty() {
            return Ok(target);
        }
        let current = self.builder.current_block().ok_or(LowerError::Internal(
            "no current block while creating a commit pad",
        ))?;
        let pad = self.builder.create_block(&[]);
        self.param_keys.push(LiveSet::empty());
        self.builder.switch_to(pad)?;
        for (key, value) in commits {
            self.builder.set_state(key, value)?;
        }
        let args = self.edge_args(target)?;
        let state = self.exit_state_map();
        self.builder.br(target, args, state)?;
        self.builder.switch_to(current)?;
        Ok(pad)
    }

    fn branch_to(&mut self, from: BlockId, pc: u64, kind: ExitKind) -> Result<(), LowerError> {
        let (target, args, exit) = self.edge_block(from, pc, kind)?;
        let state = self.exit_state_map();
        self.builder.br(target, args, state)?;
        if let Some(exit) = exit {
            self.exits.push(exit);
        }
        Ok(())
    }

    fn materialise(&mut self, block: BlockId, term: Term) -> Result<(), LowerError> {
        match term {
            Term::Branch { target } => self.branch_to(block, target, ExitKind::Branch),
            Term::Cond { cond, target } => {
                let fallthrough = self.pc.wrapping_add(4);
                // Keys both edges would write home are committed once, before the branch,
                // instead of in a pad on each edge.
                let commits_for = |this: &Self, pc: u64| -> LiveSet {
                    match this.block_id_for_pc(pc) {
                        Some(id) => {
                            let mut set = LiveSet::empty();
                            for (key, _) in this.edge_commits(id) {
                                set.insert(key);
                            }
                            set
                        }
                        None => this.dirty,
                    }
                };
                let common =
                    key_set_intersection(commits_for(self, target), commits_for(self, fallthrough));
                if !common.is_empty() {
                    for key in common.iter() {
                        if let Some(value) = self.env.get(key) {
                            self.builder.set_state(key, value)?;
                        }
                    }
                    self.dirty = key_set_difference(self.dirty, common);
                }
                let state = self.exit_state_map();
                let (then_block, then_args, then_exit) =
                    self.edge_block(block, target, ExitKind::Branch)?;
                let (else_block, else_args, else_exit) =
                    self.edge_block(block, fallthrough, ExitKind::Fallthrough)?;
                self.builder
                    .cond_br(cond, then_block, then_args, else_block, else_args, state)?;
                if let Some(exit) = then_exit {
                    self.exits.push(exit);
                }
                if let Some(exit) = else_exit {
                    self.exits.push(exit);
                }
                Ok(())
            }
            Term::Call { target } => {
                // A call is a dispatch exit: the link register is already written by the
                // lowering of the BL, and the bound PC is the callee. The pad is never reused
                // for an in-region block, so a call to a PC that also starts a region block
                // still leaves the region instead of branching into the callee's body.
                let pad = self.make_exit_pad()?;
                let args = self.edge_args(pad)?;
                let state = self.exit_state_map();
                self.builder.br(pad, args, state)?;
                self.exits.push(RegionExit {
                    from: block,
                    pc: Some(target),
                    kind: ExitKind::Call,
                    block: Some(pad),
                    target_reg: None,
                });
                Ok(())
            }
            Term::Stop(kind) => {
                let mut block = block;
                if let StopKind::Indirect(rn) = kind
                    && !self.switch.is_empty()
                {
                    // A recognised jump table: compare the computed target with each
                    // in-region candidate, and leave through the indirect exit below when
                    // none matches.
                    let target = self.read_gpr(rn, true)?;
                    // Keys every candidate edge (and the default exit) would write home are
                    // committed once, before the compare chain.
                    let mut common = self.dirty;
                    for &pc in &self.switch {
                        if let Some(id) = self.block_id_for_pc(pc) {
                            let mut set = LiveSet::empty();
                            for (key, _) in self.edge_commits(id) {
                                set.insert(key);
                            }
                            common = key_set_intersection(common, set);
                        }
                    }
                    for key in common.iter() {
                        if let Some(value) = self.env.get(key) {
                            self.builder.set_state(key, value)?;
                        }
                    }
                    self.dirty = key_set_difference(self.dirty, common);
                    for pc in core::mem::take(&mut self.switch) {
                        let Some(id) = self.block_id_for_pc(pc) else {
                            continue;
                        };
                        let candidate = self.konst(Type::I64, u128::from(pc))?;
                        let hit = self.builder.compare(CmpPred::Eq, target, candidate)?;
                        let next = self.builder.create_block(&[]);
                        self.param_keys.push(LiveSet::empty());
                        let id = self.committing_edge(id)?;
                        let args = if self.ids.contains(&id) {
                            self.edge_args(id)?
                        } else {
                            Vec::new()
                        };
                        let state = self.exit_state_map();
                        self.builder
                            .cond_br(hit, id, args, next, Vec::new(), state)?;
                        self.builder.switch_to(next)?;
                        block = next;
                    }
                }
                let state = self.exit_state_map();
                self.builder.unreachable(state)?;
                self.exits.push(RegionExit {
                    from: block,
                    pc: None,
                    kind: kind.exit_kind(),
                    block: None,
                    target_reg: kind.target_reg(),
                });
                Ok(())
            }
            Term::Exit { next } => {
                let state = self.exit_state_map();
                self.builder.unreachable(state)?;
                self.exits.push(RegionExit {
                    from: block,
                    pc: Some(next),
                    kind: ExitKind::Syscall,
                    block: None,
                    target_reg: None,
                });
                Ok(())
            }
            Term::Cap { next } => self.branch_to(block, next, ExitKind::Fallthrough),
        }
    }

    fn finish(self, entry_pc: u64) -> Result<LiftedRegion, LiftError> {
        let guest_bytes = self
            .guest
            .iter()
            .map(|block| (block.insts.len() as u64).saturating_mul(4))
            .sum();
        let mut function = self.builder.finish();
        forward_scalar_vector_values(&mut function);
        function
            .verify()
            .map_err(|errors| LiftError::Verify { entry_pc, errors })?;
        let blocks: Vec<RegionBlock> = self
            .guest
            .iter()
            .zip(self.ids.iter())
            .enumerate()
            .map(|(index, (guest, id))| {
                let keys = self.param_keys.get(index + 1).copied().unwrap_or_default();
                RegionBlock {
                    pc: guest.pc,
                    block: *id,
                    guest_bytes: (guest.insts.len() as u64).saturating_mul(4),
                    instruction_count: guest.insts.len(),
                    param_count: function
                        .block_params(*id)
                        .map(|params| params.len())
                        .unwrap_or(0),
                    param_keys: keys.iter().collect(),
                }
            })
            .collect();
        let mut blocks = blocks;
        if let Some(pad) = self.guard {
            // The guard pad is not guest code, but the exit contract names the PC to re-execute
            // in T0 as "the entry PC of the block that holds the exit plus its instruction
            // count", so it is described as a one-instruction block at the region entry. Its
            // instruction is the region's first instruction, which is exactly what T0 must run
            // to make progress after the guard declined.
            blocks.push(RegionBlock {
                pc: entry_pc,
                block: pad,
                guest_bytes: 0,
                instruction_count: 1,
                param_count: 0,
                param_keys: Vec::new(),
            });
        }
        let preheader = function.entry();
        Ok(LiftedRegion {
            function,
            entry_pc,
            preheader,
            header: self.ids[0],
            guest_bytes,
            blocks,
            exits: self.exits,
            helper_traps: self.helper_traps,
        })
    }

    fn lower_error(&self, error: LowerError) -> LiftError {
        match error {
            LowerError::Decode => LiftError::IrBuild {
                pc: self.pc,
                error: IrError::new(IrErrorKind::PassFailure, "unallocated instruction"),
            },
            LowerError::Unsupported(detail) => LiftError::IrBuild {
                pc: self.pc,
                error: IrError::new(IrErrorKind::PassFailure, detail),
            },
            LowerError::Ir(error) => LiftError::IrBuild { pc: self.pc, error },
            LowerError::Internal(detail) => LiftError::IrBuild {
                pc: self.pc,
                error: IrError::new(IrErrorKind::PassFailure, detail),
            },
        }
    }

    fn lower(&mut self, inst: &Inst, next_pc: u64) -> Result<Lowered, LiftError> {
        self.lower_inner(inst, next_pc)
            .map_err(|error| match error {
                LowerError::Decode => LiftError::Decode {
                    pc: inst.addr,
                    word: inst.word,
                },
                LowerError::Unsupported(detail) => LiftError::Unsupported {
                    pc: inst.addr,
                    word: inst.word,
                    detail,
                },
                LowerError::Ir(error) => LiftError::IrBuild {
                    pc: inst.addr,
                    error,
                },
                LowerError::Internal(detail) => LiftError::IrBuild {
                    pc: inst.addr,
                    error: IrError::new(IrErrorKind::PassFailure, detail),
                },
            })
    }

    fn lower_inner(&mut self, inst: &Inst, next_pc: u64) -> Result<Lowered, LowerError> {
        // The scalar FP `type` field is bits 23:22: 00 is binary32, 01 binary64 and 11 binary16.
        // rox-a64's scalar decoder reads only bit 22, so a half-precision FADD/FSUB/FMUL
        // arrives as the binary64 form. Those three are the exact binary16 arithmetic forms
        // (and FDIV through the raw-SIMD decoder); every other scalar half encoding - fused
        // arithmetic, min/max, compares, the integer conversions and the estimates - stays in
        // T0 rather than being approximated through binary32.
        if inst.word & (1 << 23) != 0 {
            if let Op::FpBinary {
                rd,
                rn,
                rm,
                op,
                is_double,
            } = &inst.op
            {
                // `type = 11` is binary16; `type = 10` is unallocated for this group, and
                // rox-a64 reads only bit 22, so it arrives with `is_double = false`.
                if !*is_double {
                    return Err(LowerError::Unsupported("half-precision floating point"));
                }
                let operation = match op {
                    rox_a64::FpBinaryOp::Add => FpBinaryOp::Add,
                    rox_a64::FpBinaryOp::Sub => FpBinaryOp::Sub,
                    rox_a64::FpBinaryOp::Mul => FpBinaryOp::Mul,
                    rox_a64::FpBinaryOp::Div => FpBinaryOp::Div,
                    rox_a64::FpBinaryOp::Max => FpBinaryOp::Max,
                    rox_a64::FpBinaryOp::Min => FpBinaryOp::Min,
                    rox_a64::FpBinaryOp::MaxNm => FpBinaryOp::MaxNum,
                    rox_a64::FpBinaryOp::MinNm => FpBinaryOp::MinNum,
                    _ => return Err(LowerError::Unsupported("half-precision floating point")),
                };
                let lhs = self.fp_read_half(*rn)?;
                let rhs = self.fp_read_half(*rm)?;
                let result = self.builder.fp_binary(operation, lhs, rhs)?;
                self.fp_write_half(*rd, result)?;
                return Ok(Lowered::Continue);
            }
            if matches!(
                &inst.op,
                Op::FpUnary { .. }
                    | Op::FpTernary { .. }
                    | Op::FpCompare { .. }
                    | Op::FpToInt { .. }
                    | Op::IntToFp { .. }
                    | Op::FpConvert { .. }
                    | Op::FpCondSelect { .. }
                    | Op::FpMov { .. }
                    | Op::FpMovImm { .. }
                    | Op::FpMovGpr { .. }
            ) {
                return Err(LowerError::Unsupported("half-precision floating point"));
            }
        }
        match inst.op {
            Op::Unallocated => Err(LowerError::Decode),
            Op::Nop => Ok(Lowered::Continue),
            Op::Halt => Ok(Lowered::Term(Term::Stop(StopKind::Halt))),
            Op::MoveWide {
                rd,
                imm16,
                shift,
                op,
                is_64,
            } => {
                self.lower_move_wide(rd, imm16, shift, op, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::AddSubImm {
                rd,
                rn,
                imm,
                shift12,
                op,
                is_64,
            } => {
                let lhs = self.read_gpr_or_sp(rn, is_64)?;
                let operand = (imm as u128) << if shift12 { 12 } else { 0 };
                let rhs = self.konst(width_ty(is_64), operand)?;
                let value = self.add_sub(op, lhs, rhs)?;
                if op.sets_flags() {
                    self.write_gpr(rd, value, is_64)?;
                } else {
                    self.write_gpr_or_sp(rd, value, is_64)?;
                }
                Ok(Lowered::Continue)
            }
            Op::AddSubReg {
                rd,
                rn,
                rm,
                shift,
                op,
                is_64,
            } => {
                let lhs = self.read_gpr(rn, is_64)?;
                let rhs = self.read_gpr(rm, is_64)?;
                let rhs = self.apply_shift(rhs, shift, is_64)?;
                let value = self.add_sub(op, lhs, rhs)?;
                self.write_gpr(rd, value, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::AddSubExtended {
                rd,
                rn,
                rm,
                extend,
                op,
                is_64,
            } => {
                let lhs = self.read_gpr_or_sp(rn, is_64)?;
                let raw = self.read_gpr(rm, is_64)?;
                let rhs = self.extend_reg(raw, extend, is_64)?;
                let value = self.add_sub(op, lhs, rhs)?;
                if op.sets_flags() {
                    self.write_gpr(rd, value, is_64)?;
                } else {
                    self.write_gpr_or_sp(rd, value, is_64)?;
                }
                Ok(Lowered::Continue)
            }
            Op::Madd {
                rd,
                rn,
                rm,
                ra,
                sub,
                is_64,
            } => {
                let lhs = self.read_gpr(rn, is_64)?;
                let rhs = self.read_gpr(rm, is_64)?;
                let acc = self.read_gpr(ra, is_64)?;
                let product = self.builder.binary(BinOp::Mul, lhs, rhs)?;
                let op = if sub { BinOp::Sub } else { BinOp::Add };
                let value = self.builder.binary(op, acc, product)?;
                self.write_gpr(rd, value, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::MulLong {
                rd,
                rn,
                rm,
                ra,
                sub,
                signed,
            } => {
                // W x W -> X long multiply: extend the 32-bit operands first so the
                // 64-bit product is exact, then apply the 64-bit accumulator.
                let lhs = self.read_gpr(rn, false)?;
                let rhs = self.read_gpr(rm, false)?;
                let cast = if signed { CastOp::Sext } else { CastOp::Zext };
                let lhs = self.builder.cast(cast, lhs, Type::I64)?;
                let rhs = self.builder.cast(cast, rhs, Type::I64)?;
                let product = self.builder.binary(BinOp::Mul, lhs, rhs)?;
                let acc = self.read_gpr(ra, true)?;
                let op = if sub { BinOp::Sub } else { BinOp::Add };
                let value = self.builder.binary(op, acc, product)?;
                self.write_gpr(rd, value, true)?;
                Ok(Lowered::Continue)
            }
            Op::Div {
                rd,
                rn,
                rm,
                signed,
                is_64,
            } => {
                // The IR's SDiv/UDiv are total and already implement the architectural
                // semantics: a zero divisor yields zero and INT_MIN / -1 yields INT_MIN. The
                // backend therefore needs no guard here, only the operands at the operation
                // width; write_gpr applies the W-form zero extension.
                let lhs = self.read_gpr(rn, is_64)?;
                let rhs = self.read_gpr(rm, is_64)?;
                let op = if signed { BinOp::SDiv } else { BinOp::UDiv };
                let value = self.builder.binary(op, lhs, rhs)?;
                self.write_gpr(rd, value, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::MulHigh {
                rd,
                rn,
                rm,
                signed,
                is_64,
            } => {
                // SMULH/UMULH are exact in the IR at both widths: the operation produces the
                // high half of the 2*width-bit two's-complement product, so no widening or
                // shift sequence is needed here. The W form writes a 32-bit high word and
                // write_gpr zero-extends it into the destination X register, as AArch64 does.
                let lhs = self.read_gpr(rn, is_64)?;
                let rhs = self.read_gpr(rm, is_64)?;
                let value = self.builder.mul_high(signed, lhs, rhs)?;
                self.write_gpr(rd, value, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::Count { rd, rn, op, is_64 } => {
                let value = self.read_gpr(rn, is_64)?;
                let result = match op {
                    CountOp::Clz => self.builder.unary(UnaryOp::Clz, value)?,
                    CountOp::Rbit => self.builder.unary(UnaryOp::Rbit, value)?,
                    CountOp::Rev16 => self.builder.reverse_bytes(value, 2)?,
                    CountOp::Rev32 => self.builder.reverse_bytes(value, 4)?,
                    CountOp::Rev64 if is_64 => self.builder.reverse_bytes(value, 8)?,
                    CountOp::Rev64 => {
                        // REV64 has no W form; the decoder cannot produce this combination.
                        return Err(LowerError::Unsupported("byte reversal of a W register"));
                    }
                    CountOp::Cls => {
                        return Err(LowerError::Unsupported("count leading sign bits"));
                    }
                    // FEAT_CSSC CTZ(x) = CLZ(RBIT(x)), at either width.
                    CountOp::Ctz => {
                        let reversed = self.builder.unary(UnaryOp::Rbit, value)?;
                        self.builder.unary(UnaryOp::Clz, reversed)?
                    }
                    // FEAT_CSSC CNT: the SWAR population count (the IR has no popcount).
                    CountOp::Cnt => self.popcount(value, is_64)?,
                    // FEAT_CSSC ABS: x < 0 ? -x : x (the most negative value wraps).
                    CountOp::Abs => {
                        let negated = self.builder.unary(UnaryOp::Neg, value)?;
                        let zero = self.konst(width_ty(is_64), 0)?;
                        let negative = self.builder.compare(CmpPred::Slt, value, zero)?;
                        self.builder.select(negative, negated, value)?
                    }
                };
                self.write_gpr(rd, result, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::MinMax {
                rd,
                rn,
                rm,
                imm,
                use_imm,
                op,
                is_64,
            } => {
                // FEAT_CSSC SMAX/SMIN/UMAX/UMIN (register and immediate): compare and select.
                let lhs = self.read_gpr(rn, is_64)?;
                let rhs = if use_imm {
                    self.konst(width_ty(is_64), u128::from(imm as u64 & width_mask(is_64)))?
                } else {
                    self.read_gpr(rm, is_64)?
                };
                let pred = match op {
                    MinMaxOp::Smax => CmpPred::Sgt,
                    MinMaxOp::Umax => CmpPred::Ugt,
                    MinMaxOp::Smin => CmpPred::Slt,
                    MinMaxOp::Umin => CmpPred::Ult,
                };
                let keep = self.builder.compare(pred, lhs, rhs)?;
                let value = self.builder.select(keep, lhs, rhs)?;
                self.write_gpr(rd, value, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::VarShift {
                rd,
                rn,
                rm,
                kind,
                is_64,
            } => {
                // The architectural shift count is taken modulo the datasize; the IR shift
                // saturates, so mask the count first and the two agree.
                let value = self.read_gpr(rn, is_64)?;
                let amount = self.read_gpr(rm, is_64)?;
                let amount = self.and_const(amount, if is_64 { 63 } else { 31 }, is_64)?;
                let shifted = match kind {
                    ShiftType::Lsl => self.builder.shift(ShiftOp::Shl, value, amount)?,
                    ShiftType::Lsr => self.builder.shift(ShiftOp::Lshr, value, amount)?,
                    ShiftType::Asr => self.builder.shift(ShiftOp::Ashr, value, amount)?,
                    ShiftType::Ror => self.builder.rotate(RotateOp::Rotr, value, amount)?,
                };
                self.write_gpr(rd, shifted, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::Bitfield {
                rd,
                rn,
                lsb,
                width,
                op,
                is_64,
            } => {
                self.lower_bitfield(rd, rn, lsb, width, op, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::Extract {
                rd,
                rn,
                rm,
                lsb,
                is_64,
            } => {
                self.lower_extract(rd, rn, rm, lsb, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::CondCompare {
                rn,
                rm,
                imm,
                cond,
                nzcv: _,
                is_imm,
                is_64,
            } => {
                self.lower_cond_compare(inst, rn, rm, imm, cond, is_imm, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::PcRel {
                rd,
                target,
                page: _,
            } => {
                // ADR/ADRP: the decoder already produced the final absolute address.
                let value = self.konst(Type::I64, u128::from(target))?;
                self.write_gpr(rd, value, true)?;
                Ok(Lowered::Continue)
            }
            Op::LogicalImm {
                rd,
                rn,
                imm,
                op,
                is_64,
            } => {
                let lhs = self.read_gpr(rn, is_64)?;
                let mask = width_mask(is_64);
                let bits = imm & mask;
                let rhs_value = if op.inverts_rhs() { !bits & mask } else { bits };
                let rhs = self.konst(width_ty(is_64), rhs_value as u128)?;
                let value = self.builder.binary(logical_bin(op), lhs, rhs)?;
                if op.sets_flags() {
                    self.set_logic_flags(value)?;
                    self.write_gpr(rd, value, is_64)?;
                } else {
                    // Rd = 31 is SP here (`and sp, x9, #~0x7f`); only ANDS discards it.
                    self.write_gpr_or_sp(rd, value, is_64)?;
                }
                Ok(Lowered::Continue)
            }
            Op::LogicalReg {
                rd,
                rn,
                rm,
                shift,
                op,
                is_64,
            } => {
                let lhs = self.read_gpr(rn, is_64)?;
                let rhs = self.read_gpr(rm, is_64)?;
                let rhs = self.apply_shift(rhs, shift, is_64)?;
                let rhs = if op.inverts_rhs() {
                    self.builder.unary(UnaryOp::Not, rhs)?
                } else {
                    rhs
                };
                let value = self.builder.binary(logical_bin(op), lhs, rhs)?;
                if op.sets_flags() {
                    self.set_logic_flags(value)?;
                }
                self.write_gpr(rd, value, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::CondSelect {
                rd,
                rn,
                rm,
                cond,
                op,
                is_64,
            } => {
                let nzcv = self.read_nzcv()?;
                let condition = self.builder.cond(nzcv, cond_code(cond))?;
                let lhs = self.read_gpr(rn, is_64)?;
                let rhs = self.read_gpr(rm, is_64)?;
                let else_value = match op {
                    CondSelectOp::Csel => rhs,
                    CondSelectOp::Csinc => {
                        let one = self.konst(width_ty(is_64), 1)?;
                        self.builder.binary(BinOp::Add, rhs, one)?
                    }
                    CondSelectOp::Csinv => self.builder.unary(UnaryOp::Not, rhs)?,
                    CondSelectOp::Csneg => self.builder.unary(UnaryOp::Neg, rhs)?,
                };
                let value = self.builder.select(condition, lhs, else_value)?;
                self.write_gpr(rd, value, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::Branch { target } => Ok(Lowered::Term(Term::Branch { target })),
            Op::BranchLink { target } => {
                self.write_link_register(next_pc)?;
                Ok(Lowered::Term(Term::Call { target }))
            }
            Op::BranchReg { rn } => {
                // The target is the architectural value of Rn, which the exit reports so the
                // dispatcher can continue in T2 without a T0 step. The read also keeps Rn in
                // the block's live set.
                let _ = self.read_gpr(rn, true)?;
                Ok(Lowered::Term(Term::Stop(StopKind::Indirect(rn))))
            }
            Op::BranchLinkReg { rn } => {
                // The callee is dynamic, so the region cannot name it. Write the link register
                // first (that is the architectural order), then stop. Rn still holds the target
                // afterwards unless Rn is x30 itself, in which case the link write overwrote the
                // only copy of it: that form leaves the target unknown and is finished by one T0
                // step at this PC, which reproduces the same link value and jump.
                let _ = self.read_gpr(rn, true)?;
                self.write_link_register(next_pc)?;
                if rn == 30 {
                    Ok(Lowered::Term(Term::Stop(StopKind::IndirectLinkClobbered)))
                } else {
                    Ok(Lowered::Term(Term::Stop(StopKind::Indirect(rn))))
                }
            }
            Op::Ret { rn } => {
                // A RET's target is the architectural value of Rn (x30 for the common form).
                let _ = self.read_gpr(rn, true)?;
                Ok(Lowered::Term(Term::Stop(StopKind::Return(rn))))
            }
            Op::CondBranch { cond, target } => {
                if matches!(cond, Cond::Al | Cond::Nv) {
                    return Ok(Lowered::Term(Term::Branch { target }));
                }
                let nzcv = self.read_nzcv()?;
                let condition = self.builder.cond(nzcv, cond_code(cond))?;
                Ok(Lowered::Term(Term::Cond {
                    cond: condition,
                    target,
                }))
            }
            Op::CompareBranch {
                rt,
                target,
                nonzero,
                is_64,
            } => {
                let value = self.read_gpr(rt, is_64)?;
                let zero = self.konst(width_ty(is_64), 0)?;
                let pred = if nonzero { CmpPred::Ne } else { CmpPred::Eq };
                let condition = self.builder.compare(pred, value, zero)?;
                Ok(Lowered::Term(Term::Cond {
                    cond: condition,
                    target,
                }))
            }
            Op::TestBranch {
                rt,
                bit,
                target,
                nonzero,
            } => {
                let is_64 = bit >= 32;
                let value = self.read_gpr(rt, is_64)?;
                let mask = width_mask(is_64);
                let bit_index = (bit as u32) & 63;
                let mask_value = (1u64 << bit_index) & mask;
                let mask = self.konst(width_ty(is_64), mask_value as u128)?;
                let masked = self.builder.binary(BinOp::And, value, mask)?;
                let zero = self.konst(width_ty(is_64), 0)?;
                let pred = if nonzero { CmpPred::Ne } else { CmpPred::Eq };
                let condition = self.builder.compare(pred, masked, zero)?;
                Ok(Lowered::Term(Term::Cond {
                    cond: condition,
                    target,
                }))
            }
            Op::LoadStore {
                rt,
                addr,
                size,
                signed,
                load,
                reg64,
                vector,
            } => {
                self.lower_load_store(inst, rt, &addr, size, signed, load, reg64, vector)?;
                Ok(Lowered::Continue)
            }
            Op::LoadStorePair {
                rt,
                rt2,
                addr,
                size,
                load,
                signed,
                vector,
            } => {
                self.lower_pair(inst, rt, rt2, &addr, size, load, signed, vector)?;
                Ok(Lowered::Continue)
            }
            Op::LoadStoreExclusive {
                rt,
                rt2,
                rs,
                rn,
                size,
                load,
                pair,
                acquire,
                release,
                vector,
            } => {
                self.lower_exclusive(
                    inst, rt, rt2, rs, rn, size, load, pair, acquire, release, vector,
                )?;
                Ok(Lowered::Continue)
            }
            Op::Atomic {
                rs,
                rt,
                rn,
                size,
                op,
                acquire,
                release,
            } => {
                self.lower_atomic(inst, rs, rt, rn, size, op, acquire, release)?;
                Ok(Lowered::Continue)
            }
            Op::System { op } => match op {
                SysOp::Nop | SysOp::Hint(_) | SysOp::Dmb(_) | SysOp::Dsb(_) | SysOp::Isb => {
                    Ok(Lowered::Continue)
                }
                SysOp::Svc(_) => Ok(Lowered::Term(Term::Exit { next: next_pc })),
                SysOp::Hlt(_) => Ok(Lowered::Term(Term::Stop(StopKind::Halt))),
                // TLS reads the thread pointer directly: the one system register the IR models.
                SysOp::Mrs { rt, reg } if reg == SysReg::TPIDR_EL0 => {
                    let value = self.builder.get_state(StateKey::TpidrEl0)?;
                    self.write_gpr(rt, value, true)?;
                    Ok(Lowered::Continue)
                }
                // The thread pointer is also the one writable system register the IR models.
                // rox-interp stores it in CpuState.tpidr_el0 and every reader (including a T0
                // MRS after this region) observes the same field, so a direct SetState is exact.
                SysOp::Msr { rt, reg } if reg == SysReg::TPIDR_EL0 => {
                    let value = self.read_gpr(rt, true)?;
                    self.builder.set_state(StateKey::TpidrEl0, value)?;
                    Ok(Lowered::Continue)
                }
                // A read-only identification/counter register that is constant on this CPU model
                // is exactly an IR constant; see system_register_constant for the provenance of
                // every value. Everything else stays in T0, including SCTLR_EL1 (mutable and not
                // modelled) and every MSR.
                SysOp::Mrs { rt, reg } => {
                    let Some(value) = system_register_constant(reg) else {
                        return Err(LowerError::Unsupported(system_name(SysOp::Mrs { rt, reg })));
                    };
                    let constant = self.konst(Type::I64, u128::from(value))?;
                    self.write_gpr(rt, constant, true)?;
                    Ok(Lowered::Continue)
                }
                // DC ZVA is the one cache-maintenance operation with an observable effect; every
                // other DC/IC/AT/TLBI encoding is a functional no-op on a single-process guest and
                // matching rox-interp means retiring it without touching memory.
                SysOp::Cache { rt, op } => {
                    if op == CacheOp::DcZva {
                        self.lower_dc_zva(inst, rt)?;
                    }
                    Ok(Lowered::Continue)
                }
                other => Err(LowerError::Unsupported(system_name(other))),
            },
            Op::FpMovGpr {
                rd,
                rn,
                to_gpr,
                is_64,
                is_double,
            } => {
                if to_gpr {
                    // Xd, Dn / Wd, Sn: the low lane leaves the vector register; writing a W
                    // destination zero-extends into the 64-bit GPR.
                    if rd < 31 {
                        let vector = self.read_v(rn)?;
                        let lane = if is_double {
                            VectorLane::D
                        } else {
                            VectorLane::S
                        };
                        let value = self.builder.vector_lane_extract(lane, 0, vector)?;
                        self.write_gpr(rd, value, is_64)?;
                    }
                } else {
                    // Dd, Xn / Sd, Wn: a scalar FP write zeroes the rest of the container.
                    let raw = self.read_gpr(rn, is_64)?;
                    let value = self.builder.cast(CastOp::Zext, raw, Type::I128)?;
                    self.write_v(rd, value)?;
                }
                Ok(Lowered::Continue)
            }
            // ----- scalar floating point -----
            //
            // A scalar FP operand is the low lane of the architectural V register, which the IR
            // carries as an untyped i128: a read is a lane extract plus a bitcast, and a write is
            // a bitcast plus a zero-extending cast into the container, because every A64 scalar
            // FP write zeroes the bits above the lane. The arithmetic itself is the IR's FP
            // operation, whose semantics are the AArch64 default FP environment; the region
            // entry guard (see [build_region]) keeps a guest with a different FPCR out of it.
            Op::FpUnary {
                rd,
                rn,
                op,
                is_double,
            } => {
                let operation = match op {
                    rox_a64::FpUnaryOp::Abs => FpUnaryOp::Abs,
                    rox_a64::FpUnaryOp::Neg => FpUnaryOp::Neg,
                    rox_a64::FpUnaryOp::Sqrt => FpUnaryOp::Sqrt,
                    rox_a64::FpUnaryOp::RoundN => FpUnaryOp::RoundN,
                    rox_a64::FpUnaryOp::RoundP => FpUnaryOp::RoundP,
                    rox_a64::FpUnaryOp::RoundM => FpUnaryOp::RoundM,
                    rox_a64::FpUnaryOp::RoundZ => FpUnaryOp::RoundZ,
                    rox_a64::FpUnaryOp::RoundA => FpUnaryOp::RoundA,
                    rox_a64::FpUnaryOp::RoundX => FpUnaryOp::RoundX,
                    rox_a64::FpUnaryOp::RoundI => FpUnaryOp::RoundI,
                    rox_a64::FpUnaryOp::Recpe => FpUnaryOp::Recpe,
                    rox_a64::FpUnaryOp::Rsqrte => FpUnaryOp::Rsqrte,
                    rox_a64::FpUnaryOp::Recpx => FpUnaryOp::Recpx,
                };
                let value = self.fp_read(rn, is_double)?;
                let result = self.builder.fp_unary(operation, value)?;
                self.fp_write(rd, is_double, result)?;
                Ok(Lowered::Continue)
            }
            Op::FpBinary {
                rd,
                rn,
                rm,
                op,
                is_double,
            } => {
                let operation = match op {
                    rox_a64::FpBinaryOp::Add => Some(FpBinaryOp::Add),
                    rox_a64::FpBinaryOp::Sub => Some(FpBinaryOp::Sub),
                    rox_a64::FpBinaryOp::Mul => Some(FpBinaryOp::Mul),
                    rox_a64::FpBinaryOp::Div => Some(FpBinaryOp::Div),
                    rox_a64::FpBinaryOp::Min => Some(FpBinaryOp::Min),
                    rox_a64::FpBinaryOp::Max => Some(FpBinaryOp::Max),
                    rox_a64::FpBinaryOp::MinNm => Some(FpBinaryOp::MinNum),
                    rox_a64::FpBinaryOp::MaxNm => Some(FpBinaryOp::MaxNum),
                    // FMULX is FMUL with the zero-times-infinity lane replaced by a signed 2.0.
                    rox_a64::FpBinaryOp::Fmulx => Some(FpBinaryOp::MulX),
                    // FNMUL is FMUL followed by FNEG (the sign flip is exact, NaNs included).
                    rox_a64::FpBinaryOp::Nmul => Some(FpBinaryOp::Mul),
                    // The reciprocal steps are fused, so they are lowered separately.
                    rox_a64::FpBinaryOp::Recps | rox_a64::FpBinaryOp::Rsqrts => None,
                    _ => return Err(LowerError::Unsupported(op_name(&inst.op))),
                };
                let lhs = self.fp_read(rn, is_double)?;
                let rhs = self.fp_read(rm, is_double)?;
                let result = match operation {
                    Some(operation) => self.builder.fp_binary(operation, lhs, rhs)?,
                    None => {
                        let constant = |value: f64, is_double: bool| {
                            if is_double {
                                value.to_bits()
                            } else {
                                u64::from((value as f32).to_bits())
                            }
                        };
                        let three = self
                            .builder
                            .constant_float(fp_ty(is_double), constant(3.0, is_double))?;
                        let two = self
                            .builder
                            .constant_float(fp_ty(is_double), constant(2.0, is_double))?;
                        // FMSUB is (-a) * b + c, the fused reciprocal step.
                        let step = self.builder.fp_fma(
                            FpFmaOp::Msub,
                            lhs,
                            rhs,
                            if op == rox_a64::FpBinaryOp::Rsqrts {
                                three
                            } else {
                                two
                            },
                        )?;
                        if op == rox_a64::FpBinaryOp::Rsqrts {
                            let half = self
                                .builder
                                .constant_float(fp_ty(is_double), constant(0.5, is_double))?;
                            self.builder.fp_binary(FpBinaryOp::Mul, step, half)?
                        } else {
                            step
                        }
                    }
                };
                let result = if op == rox_a64::FpBinaryOp::Nmul {
                    self.builder.fp_unary(FpUnaryOp::Neg, result)?
                } else {
                    result
                };
                self.fp_write(rd, is_double, result)?;
                Ok(Lowered::Continue)
            }
            Op::FpTernary {
                rd,
                rn,
                rm,
                ra,
                op,
                is_double,
            } => {
                // rox-a64's FpTernaryOp names the two negated variants in the opposite order to
                // the ARM ARM (its Nmadd negates both operands, which is FNMSUB, and its Nmsub
                // negates only the addend, which is FNMADD). rox-interp is this project's
                // reference, so the lift follows it; see the FP section of the module docs.
                let operation = match op {
                    rox_a64::FpTernaryOp::Madd => FpFmaOp::Madd,
                    rox_a64::FpTernaryOp::Msub => FpFmaOp::Msub,
                    rox_a64::FpTernaryOp::Nmadd => FpFmaOp::Nmsub,
                    rox_a64::FpTernaryOp::Nmsub => FpFmaOp::Nmadd,
                };
                let a = self.fp_read(rn, is_double)?;
                let b = self.fp_read(rm, is_double)?;
                let c = self.fp_read(ra, is_double)?;
                let result = self.builder.fp_fma(operation, a, b, c)?;
                self.fp_write(rd, is_double, result)?;
                Ok(Lowered::Continue)
            }
            Op::FpCondSelect {
                rd,
                rn,
                rm,
                cond,
                is_double,
            } => {
                let then_value = self.fp_read(rn, is_double)?;
                let else_value = self.fp_read(rm, is_double)?;
                let nzcv = self.read_nzcv()?;
                let condition = self.builder.cond(nzcv, cond_code(cond))?;
                let result = self.builder.select(condition, then_value, else_value)?;
                self.fp_write(rd, is_double, result)?;
                Ok(Lowered::Continue)
            }
            Op::FpCompare {
                rn,
                rm,
                signal,
                zero,
            } => {
                // FpCompare has no type field, so the format is the raw encoding's bit 22,
                // exactly as rox-interp reads it.
                let is_double = inst.word & (1 << 22) != 0;
                let lhs = self.fp_read(rn, is_double)?;
                let rhs = if zero {
                    self.builder.constant_float(fp_ty(is_double), 0)?
                } else {
                    self.fp_read(rm, is_double)?
                };
                // A64 sets N=less, Z=equal, C=equal|greater|unordered, V=unordered.
                let n = self.builder.fp_cmp(FpCmpPred::Lt, signal, lhs, rhs)?;
                let z = self.builder.fp_cmp(FpCmpPred::Eq, signal, lhs, rhs)?;
                let ge = self.builder.fp_cmp(FpCmpPred::Ge, signal, lhs, rhs)?;
                let v = self.builder.fp_cmp(FpCmpPred::Unord, signal, lhs, rhs)?;
                let c = self.builder.binary(BinOp::Or, ge, v)?;
                let nzcv = self.builder.nzcv_from_bits(n, z, c, v)?;
                self.builder.set_state(StateKey::Nzcv, nzcv)?;
                self.env.nzcv = Some(nzcv);
                Ok(Lowered::Continue)
            }
            Op::FpToInt {
                rd,
                rn,
                unsigned,
                is_64,
                op,
                is_double,
            } => {
                // The non-truncating forms are the truncating conversion of the integrally
                // rounded value: FCVTNS/FCVTPS/FCVTMS/FCVTAS each round with their own mode and
                // then convert toward zero, which is exactly FCVTZS/FCVTZU applied afterwards.
                let round = match op {
                    rox_a64::FpToIntOp::Z => None,
                    rox_a64::FpToIntOp::N => Some(FpUnaryOp::RoundN),
                    rox_a64::FpToIntOp::A => Some(FpUnaryOp::RoundA),
                    rox_a64::FpToIntOp::P => Some(FpUnaryOp::RoundP),
                    rox_a64::FpToIntOp::M => Some(FpUnaryOp::RoundM),
                };
                let operation = if unsigned {
                    FpConvertOp::FCvtzu
                } else {
                    FpConvertOp::FCvtzs
                };
                let mut value = self.fp_read(rn, is_double)?;
                if let Some(round) = round {
                    value = self.builder.fp_unary(round, value)?;
                }
                let converted = self.builder.fp_convert(operation, value, width_ty(is_64))?;
                self.write_gpr(rd, converted, is_64)?;
                Ok(Lowered::Continue)
            }
            Op::IntToFp {
                rd,
                rn,
                unsigned,
                is_64,
                op: _,
                is_double,
            } => {
                let operation = if unsigned {
                    FpConvertOp::UCvtf
                } else {
                    FpConvertOp::SCvtf
                };
                let value = self.read_gpr(rn, is_64)?;
                let converted = self
                    .builder
                    .fp_convert(operation, value, fp_ty(is_double))?;
                self.fp_write(rd, is_double, converted)?;
                Ok(Lowered::Continue)
            }
            Op::FpConvert {
                rd,
                rn,
                op,
                from,
                to,
            } => {
                if !matches!(op, rox_a64::FpConvertOp::Fp) {
                    return Err(LowerError::Unsupported(op_name(&inst.op)));
                }
                let (operation, ty) = match (from, to) {
                    (4, 8) => (FpConvertOp::Widen, Type::F64),
                    (8, 4) => (FpConvertOp::Narrow, Type::F32),
                    // FCVT with the same precision is a register-to-register bit copy, which
                    // rox-interp models as a copy of the low lane and a zeroing of the rest.
                    (4, 4) | (8, 8) => {
                        let vector = self.read_v(rn)?;
                        let lane = if to == 8 {
                            VectorLane::D
                        } else {
                            VectorLane::S
                        };
                        let bits = self.builder.vector_lane_extract(lane, 0, vector)?;
                        let container = self.builder.cast(CastOp::Zext, bits, Type::I128)?;
                        self.write_v(rd, container)?;
                        return Ok(Lowered::Continue);
                    }
                    _ => return Err(LowerError::Unsupported(op_name(&inst.op))),
                };
                let value = self.fp_read(rn, from == 8)?;
                let converted = self.builder.fp_convert(operation, value, ty)?;
                self.fp_write(rd, to == 8, converted)?;
                Ok(Lowered::Continue)
            }
            Op::FpMov { rd, rn, is_double } => {
                let vector = self.read_v(rn)?;
                let lane = if is_double {
                    VectorLane::D
                } else {
                    VectorLane::S
                };
                let bits = self.builder.vector_lane_extract(lane, 0, vector)?;
                let container = self.builder.cast(CastOp::Zext, bits, Type::I128)?;
                self.write_v(rd, container)?;
                Ok(Lowered::Continue)
            }
            Op::FpMovImm {
                rd,
                imm8,
                is_double,
            } => {
                // FMOV (immediate) is a constant: VFPExpandImm expands the eight encoded bits.
                let bits = fp_expand_imm(imm8, is_double);
                let constant = self.builder.constant_float(fp_ty(is_double), bits)?;
                self.fp_write(rd, is_double, constant)?;
                Ok(Lowered::Continue)
            }
            Op::Simd { word } => {
                if self.lower_simd(inst, word)? {
                    Ok(Lowered::Continue)
                } else {
                    Err(LowerError::Unsupported(op_name(&inst.op)))
                }
            }
            ref other => Err(LowerError::Unsupported(op_name(other))),
        }
    }

    /// Lowers the 128-bit integer Advanced SIMD encodings, returning false for anything this
    /// slice does not lift.
    ///
    /// The rox-a64 decoder leaves the whole Advanced SIMD space as Op::Simd with the raw word,
    /// so decode_simd decodes the families T2 executes and this turns them into IR. Everything
    /// else in the SIMD space - FP arithmetic, lane insert/extract, structure loads, permutations,
    /// widening/narrowing, saturating forms, crypto and SVE - stays in T0: returning false makes
    /// the caller report the simd refusal, exactly as before.
    /// LD2/LD3/LD4 and ST2/ST3/ST4 (multiple structures): `count` registers whose lanes are
    /// every `count`-th element of the memory block.
    ///
    /// The block is moved as whole 8- or 16-byte chunks (one access per chunk, in order, each
    /// with its own recovery map, like LD1/ST1), and the interleaving is a constant byte
    /// permutation: a load picks each register's bytes out of the chunks with a table lookup,
    /// a store builds each chunk out of the registers the same way. A load reads every chunk
    /// before it writes any register, so a fault leaves the registers untouched.
    #[allow(clippy::too_many_arguments)]
    fn lower_struct_interleaved(
        &mut self,
        inst: &Inst,
        q: bool,
        load: bool,
        count: u8,
        element: u8,
        rt: Reg,
        rn: Reg,
        rm: Reg,
        post_index: bool,
    ) -> Result<(), LowerError> {
        let base = self.read_gpr_or_sp(rn, true)?;
        let chunk: u32 = if q { 16 } else { 8 };
        let n = u32::from(count);
        let e = u32::from(element);
        let lanes = chunk / e;
        // The position of memory byte `m` in a table of whole 16-byte registers/chunks.
        let table_pos = |m: u32| (m / chunk) * 16 + m % chunk;
        let address_of = |this: &mut Self, index: u32| -> Result<ValueId, LowerError> {
            let offset = u64::from(index * chunk);
            if offset == 0 {
                Ok(base)
            } else {
                let offset = this.konst(Type::I64, u128::from(offset))?;
                Ok(this.builder.binary(BinOp::Add, base, offset)?)
            }
        };
        let index_vector = |this: &mut Self, bytes: &[u8]| -> Result<ValueId, LowerError> {
            let mut value = 0u128;
            for (position, byte) in bytes.iter().enumerate() {
                value |= u128::from(*byte) << (8 * position);
            }
            this.konst(Type::I128, value)
        };
        if load {
            let mut table = [None; 4];
            for index in 0..n {
                let address = address_of(self, index)?;
                let entries = self.live_entries();
                let recovery = self.builder.recovery_map_with(inst.addr, entries);
                let value = if q {
                    self.builder
                        .load(Type::I128, address, MemAttrs::new(16, recovery))?
                } else {
                    let raw = self
                        .builder
                        .load(Type::I64, address, MemAttrs::new(8, recovery))?;
                    self.builder.cast(CastOp::Zext, raw, Type::I128)?
                };
                table[index as usize] = Some(value);
            }
            let mut results = Vec::with_capacity(n as usize);
            for reg in 0..n {
                let mut bytes = [0u8; 16];
                for lane in 0..lanes {
                    for byte in 0..e {
                        let memory = (lane * n + reg) * e + byte;
                        bytes[(lane * e + byte) as usize] = table_pos(memory) as u8;
                    }
                }
                let index = index_vector(self, &bytes[..chunk as usize])?;
                results.push(self.builder.vector_table(q, count, table, index, None)?);
            }
            for (reg, value) in results.into_iter().enumerate() {
                self.write_v(((u32::from(rt) + reg as u32) % 32) as Reg, value)?;
            }
        } else {
            let mut table = [None; 4];
            for reg in 0..n {
                table[reg as usize] = Some(self.read_v(((u32::from(rt) + reg) % 32) as Reg)?);
            }
            for index in 0..n {
                let mut bytes = [0u8; 16];
                for offset in 0..chunk {
                    let memory = index * chunk + offset;
                    let element_index = memory / e;
                    let byte = memory % e;
                    let reg = element_index % n;
                    let lane = element_index / n;
                    bytes[offset as usize] = (reg * 16 + lane * e + byte) as u8;
                }
                let index_value = index_vector(self, &bytes[..chunk as usize])?;
                let gathered = self
                    .builder
                    .vector_table(q, count, table, index_value, None)?;
                let address = address_of(self, index)?;
                let entries = self.live_entries();
                let recovery = self.builder.recovery_map_with(inst.addr, entries);
                let value = if q {
                    gathered
                } else {
                    self.builder.cast(CastOp::Trunc, gathered, Type::I64)?
                };
                self.builder
                    .store(address, value, MemAttrs::new(chunk as u8, recovery))?;
            }
        }
        let total = u64::from(n * chunk);
        let updated = if rm == 0 && !post_index {
            None
        } else if rm == 31 {
            let delta = self.konst(Type::I64, u128::from(total))?;
            Some(self.builder.binary(BinOp::Add, base, delta)?)
        } else {
            let delta = self.read_gpr(rm, true)?;
            Some(self.builder.binary(BinOp::Add, base, delta)?)
        };
        if let Some(updated) = updated {
            self.write_gpr_or_sp(rn, updated, true)?;
        }
        Ok(())
    }

    /// ORs FPSR.QC (bit 27) into FPSR when the 128-bit values `saturated` and `exact` differ.
    /// Zeroes both operands in the lanes where `lhs * rhs` is infinity times zero (either
    /// order), for FRECPS/FRSQRTS: the architecture defines that step as exactly 2.0 / 1.5
    /// with no Invalid Operation, which is what the fused step computes from two zeros.
    fn zero_inf_times_zero_lanes(
        &mut self,
        lane: VectorLane,
        lanes: u8,
        ty: Type,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(ValueId, ValueId), LowerError> {
        let int_lane = if lane == VectorLane::D {
            VectorLane::D
        } else {
            VectorLane::S
        };
        let infinity = if lane == VectorLane::D {
            let bits = 0x7ff0_0000_0000_0000u128;
            bits | (bits << 64)
        } else {
            replicate32(0x7f80_0000)
        };
        let infinity = self.konst(Type::I128, infinity)?;
        let infinity = self.builder.bitcast(infinity, ty)?;
        let zero = self.konst(Type::I128, 0)?;
        let zero = self.builder.bitcast(zero, ty)?;
        let abs_lhs = self.builder.fp_vector_unary(FpUnaryOp::Abs, lanes, lhs)?;
        let abs_rhs = self.builder.fp_vector_unary(FpUnaryOp::Abs, lanes, rhs)?;
        let mut masks = Vec::with_capacity(4);
        for (value, against) in [
            (abs_lhs, infinity),
            (rhs, zero),
            (lhs, zero),
            (abs_rhs, infinity),
        ] {
            let mask = self
                .builder
                .fp_vector_cmp(FpCmpPred::Eq, false, lanes, value, against)?;
            masks.push(self.builder.bitcast(mask, Type::I128)?);
        }
        let first =
            self.builder
                .vector_bin(VectorBinOp::And, int_lane, true, masks[0], masks[1])?;
        let second =
            self.builder
                .vector_bin(VectorBinOp::And, int_lane, true, masks[2], masks[3])?;
        let hit = self
            .builder
            .vector_bin(VectorBinOp::Orr, int_lane, true, first, second)?;
        let mut cleared = [lhs, rhs];
        for value in &mut cleared {
            let bits = self.builder.bitcast(*value, Type::I128)?;
            let hit_bits = self
                .builder
                .vector_bin(VectorBinOp::And, int_lane, true, bits, hit)?;
            let bits = self
                .builder
                .vector_bin(VectorBinOp::Eor, int_lane, true, bits, hit_bits)?;
            *value = self.builder.bitcast(bits, ty)?;
        }
        Ok((cleared[0], cleared[1]))
    }

    fn accumulate_qc(&mut self, saturated: ValueId, exact: ValueId) -> Result<(), LowerError> {
        let diff =
            self.builder
                .vector_bin(VectorBinOp::Eor, VectorLane::D, true, saturated, exact)?;
        let low = self.builder.cast(CastOp::Trunc, diff, Type::I64)?;
        let high = self.builder.vector_lane_extract(VectorLane::D, 1, diff)?;
        let any = self.builder.binary(BinOp::Or, low, high)?;
        let zero = self.konst(Type::I64, 0)?;
        let saturated_any = self.builder.compare(CmpPred::Ne, any, zero)?;
        let flag = self.builder.cast(CastOp::Zext, saturated_any, Type::I32)?;
        let shift = self.konst(Type::I32, 27)?;
        let qc = self.builder.shift(ShiftOp::Shl, flag, shift)?;
        let fpsr = self.builder.get_state(StateKey::Fpsr)?;
        let updated = self.builder.binary(BinOp::Or, fpsr, qc)?;
        self.builder.set_state(StateKey::Fpsr, updated)?;
        Ok(())
    }

    fn lower_simd(&mut self, inst: &Inst, word: u32) -> Result<bool, LowerError> {
        let Some(lift) = decode_simd(word) else {
            return Ok(false);
        };
        if !self.bf16
            && matches!(
                lift,
                SimdLift::FpScalarBf16Convert { .. }
                    | SimdLift::FpBf16Convert { .. }
                    | SimdLift::BfDot { .. }
                    | SimdLift::BfMmla { .. }
            )
        {
            return Ok(false);
        }
        match lift {
            SimdLift::Bitwise3 {
                kind,
                q,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                // BIC/ORN invert the second source; the select forms are one XOR of a masked
                // difference into the "else" operand:
                //   BSL: Vd ? Vn : Vm = Vm ^ ((Vn ^ Vm) & Vd)
                //   BIT: Vn ? Vm : Vd = Vd ^ ((Vd ^ Vm) & Vn)
                //   BIF: Vm ? Vd : Vn = Vn ^ ((Vn ^ Vd) & Vm)
                let value = match kind {
                    BitwiseKind::Bic | BitwiseKind::Orn => {
                        let ones = self.konst(Type::I128, u128::MAX)?;
                        let inverted = self.builder.vector_bin(
                            VectorBinOp::Eor,
                            VectorLane::B,
                            q,
                            rhs,
                            ones,
                        )?;
                        let op = if kind == BitwiseKind::Bic {
                            VectorBinOp::And
                        } else {
                            VectorBinOp::Orr
                        };
                        self.builder
                            .vector_bin(op, VectorLane::B, q, lhs, inverted)?
                    }
                    kind => {
                        let dest = self.read_v(rd)?;
                        let (difference, mask, base) = match kind {
                            BitwiseKind::Bsl => (
                                self.builder.vector_bin(
                                    VectorBinOp::Eor,
                                    VectorLane::B,
                                    q,
                                    lhs,
                                    rhs,
                                )?,
                                dest,
                                rhs,
                            ),
                            // BIT inserts Vn where Vm is set: Vd ^ ((Vd ^ Vn) & Vm).
                            BitwiseKind::Bit => (
                                self.builder.vector_bin(
                                    VectorBinOp::Eor,
                                    VectorLane::B,
                                    q,
                                    dest,
                                    lhs,
                                )?,
                                rhs,
                                dest,
                            ),
                            BitwiseKind::Bif => (
                                self.builder.vector_bin(
                                    VectorBinOp::Eor,
                                    VectorLane::B,
                                    q,
                                    lhs,
                                    dest,
                                )?,
                                rhs,
                                lhs,
                            ),
                            _ => unreachable!("BIC/ORN are handled above"),
                        };
                        let selected = self.builder.vector_bin(
                            VectorBinOp::And,
                            VectorLane::B,
                            q,
                            difference,
                            mask,
                        )?;
                        self.builder.vector_bin(
                            VectorBinOp::Eor,
                            VectorLane::B,
                            q,
                            base,
                            selected,
                        )?
                    }
                };
                self.write_v(rd, value)?;
            }
            SimdLift::Binary {
                op,
                lane,
                q,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let value = self.builder.vector_bin(op, lane, q, lhs, rhs)?;
                self.write_v(rd, value)?;
                if let Some(wrapping) = match op {
                    VectorBinOp::Sqadd | VectorBinOp::Uqadd => Some(VectorBinOp::Add),
                    VectorBinOp::Sqsub | VectorBinOp::Uqsub => Some(VectorBinOp::Sub),
                    _ => None,
                } {
                    // FPSR.QC is sticky: set it when any lane saturated, which is exactly when the
                    // saturating result differs from the wrapping one.
                    let wrapped = self.builder.vector_bin(wrapping, lane, q, lhs, rhs)?;
                    self.accumulate_qc(value, wrapped)?;
                }
            }
            SimdLift::AbdAccumulate {
                signed,
                lane,
                q,
                rn,
                rm,
                rd,
            } => {
                // SABA/UABA are the absolute difference plus the destination, and the
                // accumulate step wraps within the lane, so the two packed steps compose
                // exactly.
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let addend = self.read_v(rd)?;
                let op = if signed {
                    VectorBinOp::Sabd
                } else {
                    VectorBinOp::Uabd
                };
                let difference = self.builder.vector_bin(op, lane, q, lhs, rhs)?;
                let value =
                    self.builder
                        .vector_bin(VectorBinOp::Add, lane, q, difference, addend)?;
                self.write_v(rd, value)?;
            }
            SimdLift::Reduce {
                op,
                lane,
                q,
                rn,
                rd,
            } => {
                // The architectural destination is the reduced lane zero-extended into the
                // whole V register.
                let source = self.read_v(rn)?;
                let scalar = self.builder.vector_reduce(op, lane, q, source)?;
                let value = self.builder.cast(CastOp::Zext, scalar, Type::I128)?;
                self.write_v(rd, value)?;
            }
            SimdLift::MulElement {
                kind,
                lane,
                index,
                q,
                rn,
                rm,
                rd,
            } => {
                // The element is one lane of Vm broadcast into every lane, so the multiply
                // itself is the ordinary packed lane-wise form. MLA/MLS read the destination
                // as the accumulator.
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let element = self.builder.vector_lane_extract(lane, index, rhs)?;
                let splat = self.builder.vector_dup(lane, q, element)?;
                let value = match kind {
                    MulElementKind::Mul => {
                        self.builder
                            .vector_bin(VectorBinOp::Mul, lane, q, lhs, splat)?
                    }
                    MulElementKind::Mla | MulElementKind::Mls => {
                        let addend = self.read_v(rd)?;
                        self.builder.vector_mul_add(
                            lane,
                            q,
                            kind == MulElementKind::Mls,
                            addend,
                            lhs,
                            splat,
                        )?
                    }
                };
                self.write_v(rd, value)?;
            }
            SimdLift::Pairwise {
                op,
                lane,
                q,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let value = self.builder.vector_pairwise(op, lane, q, lhs, rhs)?;
                self.write_v(rd, value)?;
            }
            SimdLift::BitwiseImmediate {
                q,
                invert,
                mask,
                rd,
            } => {
                // ORR reads and writes Vd: Vd = Vd | mask. BIC is the same instruction with a
                // complemented mask: Vd = Vd & ~mask. A Q = 0 write covers the low 64 bits and
                // zeroes the high half, which VectorBin already states.
                let vector = self.read_v(rd)?;
                let constant = if q {
                    if invert { !mask } else { mask }
                } else if invert {
                    !mask & u128::from(u64::MAX)
                } else {
                    mask & u128::from(u64::MAX)
                };
                let constant = self.konst(Type::I128, constant)?;
                let op = if invert {
                    VectorBinOp::And
                } else {
                    VectorBinOp::Orr
                };
                let value = self
                    .builder
                    .vector_bin(op, VectorLane::B, q, vector, constant)?;
                self.write_v(rd, value)?;
            }
            SimdLift::DupElement {
                lane,
                index,
                q,
                rn,
                rd,
            } => {
                let source = self.read_v(rn)?;
                let lane_value = self.builder.vector_lane_extract(lane, index, source)?;
                let result = self.builder.vector_dup(lane, q, lane_value)?;
                self.write_v(rd, result)?;
            }
            SimdLift::Immediate { q, value, rd } => {
                let value = if q {
                    value
                } else {
                    value & u128::from(u64::MAX)
                };
                let constant = self.konst(Type::I128, value)?;
                self.write_v(rd, constant)?;
            }
            SimdLift::Broadcast { lane, q, rn, rd } => {
                let source = self.read_gpr(rn, lane == VectorLane::D)?;
                // A 32- or 64-bit read is already exactly one lane wide; a byte or halfword read
                // has to be narrowed, which is what makes the broadcast use only the low lane.
                let source = match lane {
                    VectorLane::S | VectorLane::D => source,
                    VectorLane::B | VectorLane::H => {
                        self.builder.cast(CastOp::Trunc, source, lane.int_type())?
                    }
                };
                let value = self.builder.vector_dup(lane, q, source)?;
                self.write_v(rd, value)?;
            }
            // LD1/ST1 (multiple structures). Each register is an independent whole-register
            // access in architectural order with its own recovery map, so the failure window
            // matches LDP/STP's documented one: a fault leaves the chunks before it committed.
            // (The interpreter stages a whole structure before writing, which is observable only
            // along a fault path; generated code never sees guest faults yet.)
            SimdLift::StructMultiple {
                q,
                load,
                count,
                interleave: Some(element),
                rt,
                rn,
                rm,
                post_index,
            } => {
                self.lower_struct_interleaved(
                    inst, q, load, count, element, rt, rn, rm, post_index,
                )?;
            }
            SimdLift::StructMultiple {
                q,
                load,
                count,
                interleave: None,
                rt,
                rn,
                rm,
                post_index,
            } => {
                let base = self.read_gpr_or_sp(rn, true)?;
                let chunk: u8 = if q { 16 } else { 8 };
                for index in 0..u32::from(count) {
                    let offset = u64::from(index) * u64::from(chunk);
                    let address = if offset == 0 {
                        base
                    } else {
                        let offset = self.konst(Type::I64, u128::from(offset))?;
                        self.builder.binary(BinOp::Add, base, offset)?
                    };
                    let entries = self.live_entries();
                    let recovery = self.builder.recovery_map_with(inst.addr, entries);
                    let reg = ((u32::from(rt) + index) % 32) as Reg;
                    if load {
                        // A structure register is a whole 8- or 16-byte chunk of memory; the
                        // bytes of the chunk are the register's lanes in order.
                        let value = if q {
                            self.builder
                                .load(Type::I128, address, MemAttrs::new(16, recovery))?
                        } else {
                            let raw = self.builder.load(
                                Type::I64,
                                address,
                                MemAttrs::new(8, recovery),
                            )?;
                            self.builder.cast(CastOp::Zext, raw, Type::I128)?
                        };
                        self.write_v(reg, value)?;
                    } else {
                        let register = self.read_v(reg)?;
                        let value = if q {
                            register
                        } else {
                            self.builder.cast(CastOp::Trunc, register, Type::I64)?
                        };
                        self.builder
                            .store(address, value, MemAttrs::new(chunk, recovery))?;
                    }
                }
                let total = u64::from(count) * u64::from(chunk);
                let updated = if rm == 0 && !post_index {
                    None
                } else if rm == 31 {
                    let delta = self.konst(Type::I64, u128::from(total))?;
                    Some(self.builder.binary(BinOp::Add, base, delta)?)
                } else {
                    let delta = self.read_gpr(rm, true)?;
                    Some(self.builder.binary(BinOp::Add, base, delta)?)
                };
                if let Some(updated) = updated {
                    self.write_gpr_or_sp(rn, updated, true)?;
                }
            }
            SimdLift::LoadReplicate {
                lane,
                q,
                rt,
                rn,
                rm,
                post_index,
            } => {
                // LD1R reads exactly one element, so the load's size is the lane width (a
                // wider load could fault past the element the architecture reads).
                let base = self.read_gpr_or_sp(rn, true)?;
                let entries = self.live_entries();
                let recovery = self.builder.recovery_map_with(inst.addr, entries);
                let size = (lane.bits() / 8) as u8;
                let element =
                    self.builder
                        .load(lane.int_type(), base, MemAttrs::new(size, recovery))?;
                let value = self.builder.vector_dup(lane, q, element)?;
                self.write_v(rt, value)?;
                // The register post-index is added after the load, exactly like LD1/ST1.
                if post_index {
                    let amount = if rm == 31 {
                        self.konst(Type::I64, u128::from(size))?
                    } else {
                        self.read_gpr(rm, true)?
                    };
                    let updated = self.builder.binary(BinOp::Add, base, amount)?;
                    self.write_gpr_or_sp(rn, updated, true)?;
                }
            }
            SimdLift::StructSingle {
                q,
                load,
                lane,
                index,
                rt,
                rn,
                rm,
            } => {
                let base = self.read_gpr_or_sp(rn, true)?;
                let bytes = (lane.bits() / 8) as u8;
                let entries = self.live_entries();
                let recovery = self.builder.recovery_map_with(inst.addr, entries);
                if load {
                    let raw =
                        self.builder
                            .load(lane.int_type(), base, MemAttrs::new(bytes, recovery))?;
                    // The whole 128-bit register is written back: Q only selects the lane, so
                    // a lane load with Q = 0 keeps the upper half (q = true below).
                    let _ = q;
                    let vector = self.read_v(rt)?;
                    let value = self
                        .builder
                        .vector_lane_insert(lane, index, true, vector, raw)?;
                    self.write_v(rt, value)?;
                } else {
                    let vector = self.read_v(rt)?;
                    let value = self.builder.vector_lane_extract(lane, index, vector)?;
                    self.builder
                        .store(base, value, MemAttrs::new(bytes, recovery))?;
                }
                // Rm = 0 here is the no-offset form: the decoder leaves a post-index by X0 to
                // the interpreter.
                let updated = if rm == 0 {
                    None
                } else if rm == 31 {
                    let delta = self.konst(Type::I64, u128::from(bytes))?;
                    Some(self.builder.binary(BinOp::Add, base, delta)?)
                } else {
                    let delta = self.read_gpr(rm, true)?;
                    Some(self.builder.binary(BinOp::Add, base, delta)?)
                };
                if let Some(updated) = updated {
                    self.write_gpr_or_sp(rn, updated, true)?;
                }
            }
            SimdLift::Compare {
                pred,
                lane,
                q,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let result = self.builder.vector_cmp(pred, lane, q, lhs, rhs)?;
                self.write_v(rd, result)?;
            }
            SimdLift::TestBits {
                lane,
                q,
                rn,
                rm,
                rd,
            } => {
                // CMTST sets a lane when the bitwise AND is nonzero. Both steps are packed
                // host operations: the AND is a VectorBin and the nonzero test is the
                // compare-against-zero "not equal" predicate.
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let masked = self
                    .builder
                    .vector_bin(VectorBinOp::And, lane, q, lhs, rhs)?;
                let result = self.builder.vector_cmp_zero(CmpPred::Ne, lane, q, masked)?;
                self.write_v(rd, result)?;
            }
            SimdLift::MulLong {
                lane,
                high,
                signed,
                accumulate,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let product = self.builder.vector_mul_long(lane, high, signed, lhs, rhs)?;
                let result = match accumulate {
                    None => product,
                    Some(subtract) => {
                        let wide = match lane {
                            VectorLane::B => VectorLane::H,
                            VectorLane::H => VectorLane::S,
                            _ => VectorLane::D,
                        };
                        let acc = self.read_v(rd)?;
                        let op = if subtract {
                            VectorBinOp::Sub
                        } else {
                            VectorBinOp::Add
                        };
                        self.builder.vector_bin(op, wide, true, acc, product)?
                    }
                };
                self.write_v(rd, result)?;
            }
            SimdLift::CompareZero {
                pred,
                lane,
                q,
                rn,
                rd,
            } => {
                let value = self.read_v(rn)?;
                let result = self.builder.vector_cmp_zero(pred, lane, q, value)?;
                self.write_v(rd, result)?;
            }
            SimdLift::PopCount { q, rn, rd } => {
                // Per byte: popcount(low nibble) + popcount(high nibble), each a lookup in a
                // 16-entry table.
                let value = self.read_v(rn)?;
                let mut nibbles = 0u128;
                for nibble in 0u32..16 {
                    nibbles |= u128::from(nibble.count_ones()) << (8 * nibble);
                }
                let table = self.konst(Type::I128, nibbles)?;
                let mask = self.konst(Type::I128, 0x0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f)?;
                let low =
                    self.builder
                        .vector_bin(VectorBinOp::And, VectorLane::B, q, value, mask)?;
                let high = self.builder.vector_shift_imm(
                    VectorShiftOp::Ushr,
                    VectorLane::B,
                    q,
                    value,
                    None,
                    4,
                )?;
                let low_count =
                    self.builder
                        .vector_table(q, 1, [Some(table), None, None, None], low, None)?;
                let high_count =
                    self.builder
                        .vector_table(q, 1, [Some(table), None, None, None], high, None)?;
                let result = self.builder.vector_bin(
                    VectorBinOp::Add,
                    VectorLane::B,
                    q,
                    low_count,
                    high_count,
                )?;
                self.write_v(rd, result)?;
            }
            SimdLift::ScalarDupElement {
                lane,
                index,
                rn,
                rd,
            } => {
                let vector = self.read_v(rn)?;
                let extracted = self.builder.vector_lane_extract(lane, index, vector)?;
                let value = self.builder.cast(CastOp::Zext, extracted, Type::I128)?;
                self.write_v(rd, value)?;
            }
            SimdLift::LaneToGpr {
                lane,
                index,
                signed,
                q,
                rn,
                rd,
            } => {
                if rd < 31 {
                    let vector = self.read_v(rn)?;
                    let extracted = self.builder.vector_lane_extract(lane, index, vector)?;
                    let (value, is_64) = match (signed, q) {
                        (true, true) => {
                            (self.builder.cast(CastOp::Sext, extracted, Type::I64)?, true)
                        }
                        (true, false) => (
                            self.builder.cast(CastOp::Sext, extracted, Type::I32)?,
                            false,
                        ),
                        (false, true) => {
                            if lane == VectorLane::D {
                                (extracted, true)
                            } else {
                                (self.builder.cast(CastOp::Zext, extracted, Type::I64)?, true)
                            }
                        }
                        (false, false) => {
                            if lane == VectorLane::S {
                                (extracted, false)
                            } else {
                                (
                                    self.builder.cast(CastOp::Zext, extracted, Type::I32)?,
                                    false,
                                )
                            }
                        }
                    };
                    self.write_gpr(rd, value, is_64)?;
                }
            }
            SimdLift::InsertGeneral {
                lane,
                index,
                q,
                rn,
                rd,
            } => {
                let vector = self.read_v(rd)?;
                let raw = self.read_gpr(rn, lane == VectorLane::D)?;
                let value = match lane {
                    VectorLane::D | VectorLane::S => raw,
                    VectorLane::B | VectorLane::H => {
                        self.builder.cast(CastOp::Trunc, raw, lane.int_type())?
                    }
                };
                let result = self
                    .builder
                    .vector_lane_insert(lane, index, q, vector, value)?;
                self.write_v(rd, result)?;
            }
            SimdLift::InsertElement {
                lane,
                dst,
                src,
                q,
                rn,
                rd,
            } => {
                let source = self.read_v(rn)?;
                let extracted = self.builder.vector_lane_extract(lane, src, source)?;
                let vector = self.read_v(rd)?;
                let result = self
                    .builder
                    .vector_lane_insert(lane, dst, q, vector, extracted)?;
                self.write_v(rd, result)?;
            }
            SimdLift::Table {
                q,
                extend,
                count,
                rn,
                rm,
                rd,
            } => {
                // Read every source before the write: the table registers and the index may
                // alias the destination.
                let mut table = [None; 4];
                for (slot, entry) in table.iter_mut().enumerate().take(usize::from(count)) {
                    *entry = Some(self.read_v(((u32::from(rn) + slot as u32) % 32) as Reg)?);
                }
                let index = self.read_v(rm)?;
                let merge = if extend { Some(self.read_v(rd)?) } else { None };
                let result = self.builder.vector_table(q, count, table, index, merge)?;
                self.write_v(rd, result)?;
            }
            SimdLift::Ext { q, imm, rn, rm, rd } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let result = self.builder.vector_ext(q, imm, lhs, rhs)?;
                self.write_v(rd, result)?;
            }
            SimdLift::Permute {
                op,
                lane,
                q,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let result = self.builder.vector_permute(op, lane, q, lhs, rhs)?;
                self.write_v(rd, result)?;
            }
            SimdLift::ShiftLong {
                lane,
                high,
                signed,
                amount,
                rn,
                rd,
            } => {
                let value = self.read_v(rn)?;
                let result = self
                    .builder
                    .vector_shift_long(lane, high, signed, amount, value)?;
                self.write_v(rd, result)?;
            }
            SimdLift::NarrowShift {
                lane,
                q,
                round,
                shift,
                rn,
                rd,
            } => {
                // The destination lanes are half as wide as the source lanes, and one destination
                // half always holds exactly `64 / dsize` of them. Every source lane contributes
                // one, so the whole source register is read whichever half is written.
                let source_lane = match lane {
                    VectorLane::B => VectorLane::H,
                    VectorLane::H => VectorLane::S,
                    VectorLane::S => VectorLane::D,
                    VectorLane::D => {
                        return Err(LowerError::Unsupported("SHRN with a 128-bit source lane"));
                    }
                };
                let count = (64 / u32::from(lane.bits())) as u8;
                let source = self.read_v(rn)?;
                // Q = 0 writes a fresh low half and the architectural write rule zeroes the
                // high half; Q = 1 preserves the low lanes of Vd and fills the high half. Avoid
                // reading Vd in the Q = 0 case: SHRN does not read it.
                let mut vector = if q {
                    self.read_v(rd)?
                } else {
                    self.konst(Type::I128, 0)?
                };
                let amount = self.konst(source_lane.int_type(), u128::from(shift))?;
                let rounding = if round {
                    Some(self.konst(source_lane.int_type(), 1u128 << (shift - 1))?)
                } else {
                    None
                };
                for index in 0..count {
                    let raw = self
                        .builder
                        .vector_lane_extract(source_lane, index, source)?;
                    let raw = match rounding {
                        Some(rounding) => self.builder.binary(BinOp::Add, raw, rounding)?,
                        None => raw,
                    };
                    let shifted = self.builder.shift(ShiftOp::Lshr, raw, amount)?;
                    let narrowed = self.builder.cast(CastOp::Trunc, shifted, lane.int_type())?;
                    let dest_index = if q { index + count } else { index };
                    vector = self
                        .builder
                        .vector_lane_insert(lane, dest_index, q, vector, narrowed)?;
                }
                self.write_v(rd, vector)?;
            }
            SimdLift::ShiftReg {
                lane,
                q,
                signed,
                rn,
                rm,
                rd,
            } => {
                let value = self.read_v(rn)?;
                let amount = self.read_v(rm)?;
                let result = self
                    .builder
                    .vector_shift_reg(lane, q, signed, value, amount)?;
                self.write_v(rd, result)?;
            }
            SimdLift::ShiftImm {
                op,
                lane,
                q,
                accumulate,
                amount,
                rn,
                rd,
            } => {
                let value = self.read_v(rn)?;
                let insert = if op == VectorShiftOp::Sri {
                    Some(self.read_v(rd)?)
                } else {
                    None
                };
                let shifted = self
                    .builder
                    .vector_shift_imm(op, lane, q, value, insert, amount)?;
                let result = if accumulate {
                    let acc = self.read_v(rd)?;
                    self.builder
                        .vector_bin(VectorBinOp::Add, lane, q, acc, shifted)?
                } else {
                    shifted
                };
                self.write_v(rd, result)?;
            }
            SimdLift::MulAdd {
                lane,
                q,
                subtract,
                rn,
                rm,
                rd,
            } => {
                let addend = self.read_v(rd)?;
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let result = self
                    .builder
                    .vector_mul_add(lane, q, subtract, addend, lhs, rhs)?;
                self.write_v(rd, result)?;
            }
            SimdLift::FpBinary {
                op,
                lane,
                lanes,
                rn,
                rm,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let lhs = self.packed_read(rn, ty)?;
                let rhs = self.packed_read(rm, ty)?;
                let result = self.builder.fp_vector_binary(op, lanes, lhs, rhs)?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpFma {
                op,
                lane,
                lanes,
                rn,
                rm,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let addend = self.packed_read(rd, ty)?;
                let lhs = self.packed_read(rn, ty)?;
                let rhs = self.packed_read(rm, ty)?;
                let result = self.builder.fp_vector_fma(op, lanes, lhs, rhs, addend)?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpUnary {
                op,
                lane,
                lanes,
                rn,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let source = self.packed_read(rn, ty)?;
                let result = self.builder.fp_vector_unary(op, lanes, source)?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpScalarUnary {
                op,
                is_double,
                rn,
                rd,
            } => {
                let value = self.fp_read(rn, is_double)?;
                let result = self.builder.fp_unary(op, value)?;
                self.fp_write(rd, is_double, result)?;
            }
            SimdLift::FpPairwiseAdd {
                lane,
                lanes,
                rn,
                rm,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let lhs = self.packed_read(rn, ty)?;
                let rhs = self.packed_read(rm, ty)?;
                let mut result = self.konst(Type::I128, 0)?;
                let pairs = lanes / 2;
                for index in 0..pairs {
                    for (source, offset) in [(lhs, 0), (rhs, pairs)] {
                        let source_bits = self.builder.bitcast(source, Type::I128)?;
                        let first =
                            self.builder
                                .vector_lane_extract(lane, index * 2, source_bits)?;
                        let second =
                            self.builder
                                .vector_lane_extract(lane, index * 2 + 1, source_bits)?;
                        let first = self.builder.bitcast(first, lane_fp_ty(lane))?;
                        let second = self.builder.bitcast(second, lane_fp_ty(lane))?;
                        let sum = self.builder.fp_binary(FpBinaryOp::Add, first, second)?;
                        let sum = self.builder.bitcast(sum, lane.int_type())?;
                        result = self.builder.vector_lane_insert(
                            lane,
                            index + offset,
                            true,
                            result,
                            sum,
                        )?;
                    }
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpScalarPairwiseAdd { is_double, rn, rd } => {
                let vector = self.read_v(rn)?;
                let lane = if is_double {
                    VectorLane::D
                } else {
                    VectorLane::S
                };
                let first = self.builder.vector_lane_extract(lane, 0, vector)?;
                let second = self.builder.vector_lane_extract(lane, 1, vector)?;
                let first = self.builder.bitcast(first, fp_ty(is_double))?;
                let second = self.builder.bitcast(second, fp_ty(is_double))?;
                let sum = self.builder.fp_binary(FpBinaryOp::Add, first, second)?;
                self.fp_write(rd, is_double, sum)?;
            }
            SimdLift::FpAbd {
                lane,
                lanes,
                rn,
                rm,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let lhs = self.packed_read(rn, ty)?;
                let rhs = self.packed_read(rm, ty)?;
                let difference = self
                    .builder
                    .fp_vector_binary(FpBinaryOp::Sub, lanes, lhs, rhs)?;
                let result = self
                    .builder
                    .fp_vector_unary(FpUnaryOp::Abs, lanes, difference)?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpScalarAbd {
                is_double,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.fp_read(rn, is_double)?;
                let rhs = self.fp_read(rm, is_double)?;
                let difference = self.builder.fp_binary(FpBinaryOp::Sub, lhs, rhs)?;
                let result = self.builder.fp_unary(FpUnaryOp::Abs, difference)?;
                self.fp_write(rd, is_double, result)?;
            }
            SimdLift::FpScalarConvertRounded {
                round,
                unsigned,
                is_double,
                rn,
                rd,
            } => {
                let mut value = self.fp_read(rn, is_double)?;
                if let Some(round) = round {
                    value = self.builder.fp_unary(round, value)?;
                }
                let converted = self.builder.fp_convert(
                    if unsigned {
                        FpConvertOp::FCvtzu
                    } else {
                        FpConvertOp::FCvtzs
                    },
                    value,
                    width_ty(is_double),
                )?;
                // The SIMD&FP scalar form writes the integer into V`rd`, zero-extended.
                let container = self.builder.cast(CastOp::Zext, converted, Type::I128)?;
                self.write_v(rd, container)?;
            }
            SimdLift::FpRecipStep {
                rsqrt,
                lane,
                lanes,
                rn,
                rm,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let lhs = self.packed_read(rn, ty)?;
                let rhs = self.packed_read(rm, ty)?;
                let (lhs, rhs) = self.zero_inf_times_zero_lanes(lane, lanes, ty, lhs, rhs)?;
                let double = lane == VectorLane::D;
                let splat = |bits: u64| {
                    if double {
                        u128::from(bits) | (u128::from(bits) << 64)
                    } else {
                        replicate32(bits as u32)
                    }
                };
                let f = |value: f64| {
                    if double {
                        value.to_bits()
                    } else {
                        u64::from((value as f32).to_bits())
                    }
                };
                let result = if rsqrt {
                    // FRSQRTS is (3 - a*b) / 2 with a single rounding. Rounding 3 - a*b first
                    // overflows when |a*b| is in (max, 2*max], so a lane with 1 <= |a| < inf
                    // computes 1.5 - (a/2)*b instead (halving that a is an exact exponent
                    // decrement, done on the bits so it raises nothing); any other lane
                    // cannot overflow and keeps (3 - a*b) * 0.5, whose halving is exact.
                    let int_lane = if double { VectorLane::D } else { VectorLane::S };
                    let bits = self.builder.bitcast(lhs, Type::I128)?;
                    let abs_mask = self.konst(
                        Type::I128,
                        splat(if double { u64::MAX >> 1 } else { 0x7fff_ffff }),
                    )?;
                    let abs = self.builder.vector_bin(
                        VectorBinOp::And,
                        int_lane,
                        true,
                        bits,
                        abs_mask,
                    )?;
                    let one = self.konst(Type::I128, splat(f(1.0)))?;
                    let infinity = self.konst(
                        Type::I128,
                        splat(if double {
                            0x7ff0_0000_0000_0000
                        } else {
                            0x7f80_0000
                        }),
                    )?;
                    let big = self
                        .builder
                        .vector_cmp(CmpPred::Sge, int_lane, true, abs, one)?;
                    let finite =
                        self.builder
                            .vector_cmp(CmpPred::Slt, int_lane, true, abs, infinity)?;
                    let halve =
                        self.builder
                            .vector_bin(VectorBinOp::And, int_lane, true, big, finite)?;
                    let step =
                        self.konst(Type::I128, splat(if double { 1 << 52 } else { 1 << 23 }))?;
                    let step =
                        self.builder
                            .vector_bin(VectorBinOp::And, int_lane, true, step, halve)?;
                    let halved =
                        self.builder
                            .vector_bin(VectorBinOp::Sub, int_lane, true, bits, step)?;
                    let lhs = self.builder.bitcast(halved, ty)?;
                    let select = |this: &mut Self, normal: f64, halved: f64| {
                        let base = this.konst(Type::I128, splat(f(normal)))?;
                        let flip = this.konst(Type::I128, splat(f(normal) ^ f(halved)))?;
                        let flip = this.builder.vector_bin(
                            VectorBinOp::And,
                            int_lane,
                            true,
                            flip,
                            halve,
                        )?;
                        let value = this.builder.vector_bin(
                            VectorBinOp::Eor,
                            int_lane,
                            true,
                            base,
                            flip,
                        )?;
                        Ok::<_, LowerError>(this.builder.bitcast(value, ty)?)
                    };
                    let addend = select(self, 3.0, 1.5)?;
                    let scale = select(self, 0.5, 1.0)?;
                    // FMSUB is (-a) * b + c.
                    let fused =
                        self.builder
                            .fp_vector_fma(FpFmaOp::Msub, lanes, lhs, rhs, addend)?;
                    self.builder
                        .fp_vector_binary(FpBinaryOp::Mul, lanes, fused, scale)?
                } else {
                    let two = self.konst(Type::I128, splat(f(2.0)))?;
                    let two = self.builder.bitcast(two, ty)?;
                    // FMSUB is (-a) * b + c, which is the fused reciprocal step.
                    self.builder
                        .fp_vector_fma(FpFmaOp::Msub, lanes, lhs, rhs, two)?
                };
                self.packed_write(rd, result)?;
            }
            SimdLift::FpConvertHigh { widen, rn, rd } => {
                if widen {
                    let source = self.read_v(rn)?;
                    let mut low = self.konst(Type::I128, 0)?;
                    for index in 0..2 {
                        let lane =
                            self.builder
                                .vector_lane_extract(VectorLane::S, index + 2, source)?;
                        low = self.builder.vector_lane_insert(
                            VectorLane::S,
                            index,
                            true,
                            low,
                            lane,
                        )?;
                    }
                    let low = self.builder.bitcast(low, Type::V128_F32)?;
                    let result = self.builder.fp_vector_convert(
                        FpConvertOp::Widen,
                        2,
                        low,
                        Type::V128_F64,
                    )?;
                    self.packed_write(rd, result)?;
                } else {
                    let source = self.packed_read(rn, Type::V128_F64)?;
                    let converted = self.builder.fp_vector_convert(
                        FpConvertOp::Narrow,
                        2,
                        source,
                        Type::V128_F32,
                    )?;
                    let converted = self.builder.bitcast(converted, Type::I128)?;
                    let mut merged = self.read_v(rd)?;
                    for index in 0..2 {
                        let lane =
                            self.builder
                                .vector_lane_extract(VectorLane::S, index, converted)?;
                        merged = self.builder.vector_lane_insert(
                            VectorLane::S,
                            index + 2,
                            true,
                            merged,
                            lane,
                        )?;
                    }
                    self.write_v(rd, merged)?;
                }
            }
            SimdLift::FpConvertOdd { q, rn, rd } => {
                let source = self.packed_read(rn, Type::V128_F64)?;
                let converted = self.builder.fp_vector_convert(
                    FpConvertOp::NarrowOdd,
                    2,
                    source,
                    Type::V128_F32,
                )?;
                let converted = self.builder.bitcast(converted, Type::I128)?;
                if q {
                    let mut merged = self.read_v(rd)?;
                    for index in 0..2 {
                        let lane =
                            self.builder
                                .vector_lane_extract(VectorLane::S, index, converted)?;
                        merged = self.builder.vector_lane_insert(
                            VectorLane::S,
                            index + 2,
                            true,
                            merged,
                            lane,
                        )?;
                    }
                    self.write_v(rd, merged)?;
                } else {
                    self.write_v(rd, converted)?;
                }
            }
            SimdLift::FpConvertRounded {
                round,
                unsigned,
                lane,
                lanes,
                rn,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let source = self.packed_read(rn, ty)?;
                let rounded = self.builder.fp_vector_unary(round, lanes, source)?;
                let dst_ty = if lane == VectorLane::D {
                    Type::V128_I64
                } else {
                    Type::V128_I32
                };
                let result = self.builder.fp_vector_convert(
                    if unsigned {
                        FpConvertOp::FCvtzu
                    } else {
                        FpConvertOp::FCvtzs
                    },
                    lanes,
                    rounded,
                    dst_ty,
                )?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpFixedConvert {
                op,
                fbits,
                lane,
                lanes,
                rn,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let (src_ty, dst_ty) = match op {
                    FpConvertOp::SCvtf | FpConvertOp::UCvtf => (
                        if lane == VectorLane::D {
                            Type::V128_I64
                        } else {
                            Type::V128_I32
                        },
                        ty,
                    ),
                    FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => (
                        ty,
                        if lane == VectorLane::D {
                            Type::V128_I64
                        } else {
                            Type::V128_I32
                        },
                    ),
                    _ => return Err(LowerError::Unsupported("fixed-point conversion")),
                };
                let source = self.packed_read(rn, src_ty)?;
                let result = self
                    .builder
                    .fp_vector_fixed_convert(op, fbits, lanes, source, dst_ty)?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpScalarBinary {
                op,
                is_double,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.fp_read(rn, is_double)?;
                let rhs = self.fp_read(rm, is_double)?;
                let result = self.builder.fp_binary(op, lhs, rhs)?;
                self.fp_write(rd, is_double, result)?;
            }
            SimdLift::FpScalarRecipStep {
                rsqrt,
                is_double,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.fp_read(rn, is_double)?;
                let rhs = self.fp_read(rm, is_double)?;
                let ty = fp_ty(is_double);
                // Infinity times zero is exactly 2.0 / 1.5 architecturally, with no Invalid
                // Operation: zeroing both operands of that pair makes the fused step compute
                // exactly that (2 - 0*0, (3 - 0*0) / 2) without the host exception.
                let zero = self.builder.constant_float(ty, 0)?;
                let infinity = self.builder.constant_float(
                    ty,
                    if is_double {
                        0x7ff0_0000_0000_0000
                    } else {
                        0x7f80_0000
                    },
                )?;
                let abs_lhs = self.builder.fp_unary(FpUnaryOp::Abs, lhs)?;
                let abs_rhs = self.builder.fp_unary(FpUnaryOp::Abs, rhs)?;
                let inf_lhs = self
                    .builder
                    .fp_cmp(FpCmpPred::Eq, false, abs_lhs, infinity)?;
                let inf_rhs = self
                    .builder
                    .fp_cmp(FpCmpPred::Eq, false, abs_rhs, infinity)?;
                let zero_lhs = self.builder.fp_cmp(FpCmpPred::Eq, false, lhs, zero)?;
                let zero_rhs = self.builder.fp_cmp(FpCmpPred::Eq, false, rhs, zero)?;
                let first = self.builder.binary(BinOp::And, inf_lhs, zero_rhs)?;
                let second = self.builder.binary(BinOp::And, zero_lhs, inf_rhs)?;
                let hit = self.builder.binary(BinOp::Or, first, second)?;
                let lhs = self.builder.select(hit, zero, lhs)?;
                let rhs = self.builder.select(hit, zero, rhs)?;
                let constant = |value: f64| {
                    if is_double {
                        value.to_bits()
                    } else {
                        u64::from((value as f32).to_bits())
                    }
                };
                let result = if rsqrt {
                    // (3 - a*b) / 2 with one rounding: see the packed form. A finite |a| >= 1
                    // is halved exactly on its bits and the step becomes 1.5 - (a/2)*b.
                    let int_ty = if is_double { Type::I64 } else { Type::I32 };
                    let bits = self.builder.bitcast(lhs, int_ty)?;
                    let abs_mask = self.konst(
                        int_ty,
                        if is_double {
                            u128::from(u64::MAX >> 1)
                        } else {
                            0x7fff_ffff
                        },
                    )?;
                    let abs = self.builder.binary(BinOp::And, bits, abs_mask)?;
                    let one = self.konst(int_ty, u128::from(constant(1.0)))?;
                    let infinity = self.konst(
                        int_ty,
                        if is_double {
                            0x7ff0_0000_0000_0000
                        } else {
                            0x7f80_0000
                        },
                    )?;
                    let big = self.builder.compare(CmpPred::Uge, abs, one)?;
                    let finite = self.builder.compare(CmpPred::Ult, abs, infinity)?;
                    let halve = self.builder.binary(BinOp::And, big, finite)?;
                    let step = self.konst(int_ty, if is_double { 1 << 52 } else { 1 << 23 })?;
                    let halved = self.builder.binary(BinOp::Sub, bits, step)?;
                    let halved = self.builder.bitcast(halved, ty)?;
                    let lhs = self.builder.select(halve, halved, lhs)?;
                    let three = self.builder.constant_float(ty, constant(3.0))?;
                    let one_half = self.builder.constant_float(ty, constant(1.5))?;
                    let addend = self.builder.select(halve, one_half, three)?;
                    let half = self.builder.constant_float(ty, constant(0.5))?;
                    let unit = self.builder.constant_float(ty, constant(1.0))?;
                    let scale = self.builder.select(halve, unit, half)?;
                    let fused = self.builder.fp_fma(FpFmaOp::Msub, lhs, rhs, addend)?;
                    self.builder.fp_binary(FpBinaryOp::Mul, fused, scale)?
                } else {
                    let two = self.builder.constant_float(ty, constant(2.0))?;
                    // FMSUB is (-a)*b + c, which is exactly the architected 2 - a*b step.
                    self.builder.fp_fma(FpFmaOp::Msub, lhs, rhs, two)?
                };
                self.fp_write(rd, is_double, result)?;
            }
            SimdLift::FpScalarBinaryIndexed {
                op,
                is_double,
                index,
                rn,
                rm,
                rd,
            } => {
                let multiplicand = self.fp_read(rn, is_double)?;
                let source = self.read_v(rm)?;
                let lane = if is_double {
                    VectorLane::D
                } else {
                    VectorLane::S
                };
                let bits = self.builder.vector_lane_extract(lane, index, source)?;
                let multiplier = self.builder.bitcast(bits, fp_ty(is_double))?;
                let result = self.builder.fp_binary(op, multiplicand, multiplier)?;
                self.fp_write(rd, is_double, result)?;
            }
            SimdLift::FpScalarFmaIndexed {
                op,
                is_double,
                index,
                rn,
                rm,
                rd,
            } => {
                let addend = self.fp_read(rd, is_double)?;
                let multiplicand = self.fp_read(rn, is_double)?;
                let source = self.read_v(rm)?;
                let lane = if is_double {
                    VectorLane::D
                } else {
                    VectorLane::S
                };
                let bits = self.builder.vector_lane_extract(lane, index, source)?;
                let multiplier = self.builder.bitcast(bits, fp_ty(is_double))?;
                let result = self.builder.fp_fma(op, multiplicand, multiplier, addend)?;
                self.fp_write(rd, is_double, result)?;
            }
            SimdLift::FpScalarCmp {
                pred,
                absolute,
                is_double,
                rn,
                rm,
                rd,
            } => {
                let mut lhs = self.fp_read(rn, is_double)?;
                let mut rhs = self.fp_read(rm, is_double)?;
                if absolute {
                    lhs = self.builder.fp_unary(FpUnaryOp::Abs, lhs)?;
                    rhs = self.builder.fp_unary(FpUnaryOp::Abs, rhs)?;
                }
                let condition = self.builder.fp_cmp(pred, signalling(pred), lhs, rhs)?;
                self.write_mask(rd, is_double, condition)?;
            }
            SimdLift::FpScalarCmpZero {
                pred,
                is_double,
                rn,
                rd,
            } => {
                let lhs = self.fp_read(rn, is_double)?;
                let zero = self.builder.constant_float(fp_ty(is_double), 0)?;
                let condition = self.builder.fp_cmp(pred, signalling(pred), lhs, zero)?;
                self.write_mask(rd, is_double, condition)?;
            }
            SimdLift::FpScalarConvertOdd { rn, rd } => {
                let value = self.fp_read(rn, true)?;
                let result = self
                    .builder
                    .fp_convert(FpConvertOp::NarrowOdd, value, Type::F32)?;
                self.fp_write(rd, false, result)?;
            }
            SimdLift::FpScalarFixedConvert {
                op,
                fbits,
                is_double,
                is_64,
                rn,
                rd,
            } => {
                // The fixed-point scale is an exact power of two, so it commutes with the
                // conversion's single rounding: convert first and scale for the integer -> FP
                // direction, scale first and convert for FP -> integer. The scale of a
                // 32-bit integer side is at most 2^32 and a 64-bit one at most 2^64, both
                // normal in binary32 and binary64, so no subnormal result or double rounding
                // is reachable (the FP -> integer direction may overflow to an infinity, which
                // the saturating conversion handles exactly like an out-of-range value).
                let ty = fp_ty(is_double);
                match op {
                    FpConvertOp::SCvtf | FpConvertOp::UCvtf => {
                        let value = self.read_gpr(rn, is_64)?;
                        let converted = self.builder.fp_convert(op, value, ty)?;
                        let scale = self
                            .builder
                            .constant_float(ty, pow2_bits(-i32::from(fbits), is_double))?;
                        let result = self.builder.fp_binary(FpBinaryOp::Mul, converted, scale)?;
                        self.fp_write(rd, is_double, result)?;
                    }
                    FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => {
                        let value = self.fp_read(rn, is_double)?;
                        let scale = self
                            .builder
                            .constant_float(ty, pow2_bits(i32::from(fbits), is_double))?;
                        let scaled = self.builder.fp_binary(FpBinaryOp::Mul, value, scale)?;
                        let converted = self.builder.fp_convert(op, scaled, width_ty(is_64))?;
                        self.write_gpr(rd, converted, is_64)?;
                    }
                    _ => return Err(LowerError::Unsupported("fixed-point conversion")),
                }
            }
            SimdLift::FpCmp {
                pred,
                absolute,
                lane,
                lanes,
                rn,
                rm,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let lhs = self.packed_read(rn, ty)?;
                let rhs = self.packed_read(rm, ty)?;
                let result = self
                    .builder
                    .fp_vector_cmp(pred, absolute, lanes, lhs, rhs)?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpCmpZero {
                pred,
                lane,
                lanes,
                rn,
                rd,
            } => {
                let ty = fp_vector_ty(lane);
                let source = self.packed_read(rn, ty)?;
                // The compare-against-zero encodings only exist with a zero second operand, so
                // the IR form is the register compare against a zero vector.
                let zero_bits = self.konst(Type::I128, 0)?;
                let zero = self.builder.bitcast(zero_bits, ty)?;
                let result = self
                    .builder
                    .fp_vector_cmp(pred, false, lanes, source, zero)?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpConvert {
                op,
                lane,
                lanes,
                rn,
                rd,
            } => {
                let (src_ty, dst_ty) = match op {
                    FpConvertOp::SCvtf | FpConvertOp::UCvtf => (
                        if lane == VectorLane::D {
                            Type::V128_I64
                        } else {
                            Type::V128_I32
                        },
                        fp_vector_ty(lane),
                    ),
                    FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => (
                        fp_vector_ty(lane),
                        if lane == VectorLane::D {
                            Type::V128_I64
                        } else {
                            Type::V128_I32
                        },
                    ),
                    FpConvertOp::Widen => (Type::V128_F32, Type::V128_F64),
                    FpConvertOp::Narrow | FpConvertOp::NarrowOdd => {
                        (Type::V128_F64, Type::V128_F32)
                    }
                    FpConvertOp::WidenHalf => (Type::V128_F16, Type::V128_F32),
                    FpConvertOp::NarrowHalf => (Type::V128_F32, Type::V128_F16),
                    FpConvertOp::WidenBf16 => (Type::V128_BF16, Type::V128_F32),
                    FpConvertOp::NarrowBf16 => (Type::V128_F32, Type::V128_BF16),
                };
                let source = self.packed_read(rn, src_ty)?;
                let result = self.builder.fp_vector_convert(op, lanes, source, dst_ty)?;
                self.packed_write(rd, result)?;
            }
            SimdLift::FpScalarHalfBinary { op, rn, rm, rd } => {
                let lhs = self.fp_read_half(rn)?;
                let rhs = self.fp_read_half(rm)?;
                let result = self.builder.fp_binary(op, lhs, rhs)?;
                self.fp_write_half(rd, result)?;
            }
            SimdLift::FpScalarHalfUnary { op, rn, rd } => {
                let value = self.fp_read_half(rn)?;
                let result = self.builder.fp_unary(op, value)?;
                self.fp_write_half(rd, result)?;
            }
            SimdLift::FpScalarHalfConvert {
                widen,
                to_double,
                rn,
                rd,
            } => {
                if widen {
                    let value = self.fp_read_half(rn)?;
                    let wide = self
                        .builder
                        .fp_convert(FpConvertOp::WidenHalf, value, Type::F32)?;
                    if to_double {
                        // binary16 -> binary32 is exact, and so is binary32 -> binary64.
                        let double =
                            self.builder
                                .fp_convert(FpConvertOp::Widen, wide, Type::F64)?;
                        self.fp_write(rd, true, double)?;
                    } else {
                        self.fp_write(rd, false, wide)?;
                    }
                } else {
                    let value = self.fp_read(rn, to_double)?;
                    let narrow = if to_double {
                        // The round-to-odd intermediate carries the sticky bit the second
                        // rounding needs, so this pair is correctly rounded for every
                        // binary64 input.
                        let odd =
                            self.builder
                                .fp_convert(FpConvertOp::NarrowOdd, value, Type::F32)?;
                        self.builder
                            .fp_convert(FpConvertOp::NarrowHalf, odd, Type::F16)?
                    } else {
                        self.builder
                            .fp_convert(FpConvertOp::NarrowHalf, value, Type::F16)?
                    };
                    self.fp_write_half(rd, narrow)?;
                }
            }
            SimdLift::FpScalarHalfImm { bits, rd } => {
                let value = self.builder.constant_float(Type::F16, u64::from(bits))?;
                self.fp_write_half(rd, value)?;
            }
            SimdLift::FpScalarHalfMov { rn, rd } => {
                let value = self.fp_read_half(rn)?;
                self.fp_write_half(rd, value)?;
            }
            SimdLift::FpScalarHalfFromGpr { wide, rn, rd } => {
                let raw = self.read_gpr(rn, wide)?;
                let bits = self.builder.cast(CastOp::Trunc, raw, Type::I16)?;
                let container = self.builder.cast(CastOp::Zext, bits, Type::I128)?;
                self.write_v(rd, container)?;
            }
            SimdLift::FpScalarHalfToGpr { wide, rn, rd } => {
                let vector = self.read_v(rn)?;
                let bits = self.builder.vector_lane_extract(VectorLane::H, 0, vector)?;
                let narrow = self.builder.cast(CastOp::Zext, bits, Type::I32)?;
                let value = if wide {
                    self.builder.cast(CastOp::Zext, narrow, Type::I64)?
                } else {
                    narrow
                };
                self.write_gpr(rd, value, wide)?;
            }
            SimdLift::FpScalarBf16Convert { rn, rd } => {
                // BFCVT is BFCVT of the low binary32 lane: the IR conversion is exactly the
                // architecture's round-to-nearest-even narrowing, including the BFloat16
                // subnormal and NaN rules, and the scalar write zeroes the rest of V.
                let source = self.fp_read(rn, false)?;
                let converted =
                    self.builder
                        .fp_convert(FpConvertOp::NarrowBf16, source, Type::BF16)?;
                self.fp_write_bf16(rd, converted)?;
            }
            SimdLift::FpBf16Convert { high, rn, rd } => {
                let source = self.packed_read(rn, Type::V128_F32)?;
                let converted = self.builder.fp_vector_convert(
                    FpConvertOp::NarrowBf16,
                    4,
                    source,
                    Type::V128_BF16,
                )?;
                let converted = self.builder.bitcast(converted, Type::I128)?;
                if high {
                    // BFCVTN2 keeps the low four BFloat16 lanes of the destination.
                    let mut merged = self.read_v(rd)?;
                    for index in 0..4u8 {
                        let lane =
                            self.builder
                                .vector_lane_extract(VectorLane::H, index, converted)?;
                        merged = self.builder.vector_lane_insert(
                            VectorLane::H,
                            index + 4,
                            true,
                            merged,
                            lane,
                        )?;
                    }
                    self.write_v(rd, merged)?;
                } else {
                    self.write_v(rd, converted)?;
                }
            }
            SimdLift::BfDot {
                q,
                index,
                rn,
                rm,
                rd,
            } => {
                // BFDOT (FEAT_BF16, EBF = 0) is defined with the non-IEEE round-to-odd mode,
                // flush-to-zero inputs and results, and the default NaN. The vector and
                // by-element forms differ only in which 32-bit word of the second source is
                // used: the vector form picks the word of the output lane, the by-element
                // form picks the encoded word for every output lane in the segment.
                let source = self.read_v(rn)?;
                let multiplier = self.read_v(rm)?;
                let accumulator = self.read_v(rd)?;
                let lanes = if q { 4u8 } else { 2u8 };
                let mut result = self.konst(Type::I128, 0)?;
                for out in 0..lanes {
                    let n_word = out;
                    let m_word = index.unwrap_or(out);
                    let acc_bits =
                        self.builder
                            .vector_lane_extract(VectorLane::S, out, accumulator)?;
                    let acc = self.builder.bitcast(acc_bits, Type::F32)?;
                    let value = self.bf_dot_add(acc, source, n_word, multiplier, m_word)?;
                    result = self.bf_insert_f32(result, out, value)?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::BfMmla { rn, rm, rd } => {
                // BFMMLA is four BFDOT accumulation steps over the 128-bit segment: the two
                // source halves are a row-major 2x4 and a column-major 4x2 BFloat16 matrix,
                // and each output element consumes two adjacent 32-bit source words.
                let source = self.read_v(rn)?;
                let multiplier = self.read_v(rm)?;
                let accumulator = self.read_v(rd)?;
                let mut result = self.konst(Type::I128, 0)?;
                for out in 0..4u8 {
                    let row = out / 2;
                    let column = out % 2;
                    let acc_bits =
                        self.builder
                            .vector_lane_extract(VectorLane::S, out, accumulator)?;
                    let mut acc = self.builder.bitcast(acc_bits, Type::F32)?;
                    for pair in 0..2u8 {
                        acc = self.bf_dot_add(
                            acc,
                            source,
                            2 * row + pair,
                            multiplier,
                            2 * column + pair,
                        )?;
                    }
                    result = self.bf_insert_f32(result, out, acc)?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpConvertHalf {
                widen,
                high,
                rn,
                rd,
            } => {
                if widen {
                    let source = self.read_v(rn)?;
                    let source = if high {
                        let mut low = self.konst(Type::I128, 0)?;
                        for index in 0..4u8 {
                            let lane = self.builder.vector_lane_extract(
                                VectorLane::H,
                                index + 4,
                                source,
                            )?;
                            low = self.builder.vector_lane_insert(
                                VectorLane::H,
                                index,
                                true,
                                low,
                                lane,
                            )?;
                        }
                        low
                    } else {
                        source
                    };
                    let source = self.builder.bitcast(source, Type::V128_F16)?;
                    let result = self.builder.fp_vector_convert(
                        FpConvertOp::WidenHalf,
                        4,
                        source,
                        Type::V128_F32,
                    )?;
                    self.packed_write(rd, result)?;
                } else {
                    let source = self.packed_read(rn, Type::V128_F32)?;
                    let converted = self.builder.fp_vector_convert(
                        FpConvertOp::NarrowHalf,
                        4,
                        source,
                        Type::V128_F16,
                    )?;
                    let converted = self.builder.bitcast(converted, Type::I128)?;
                    if high {
                        let mut merged = self.read_v(rd)?;
                        for index in 0..4u8 {
                            let lane = self.builder.vector_lane_extract(
                                VectorLane::H,
                                index,
                                converted,
                            )?;
                            merged = self.builder.vector_lane_insert(
                                VectorLane::H,
                                index + 4,
                                true,
                                merged,
                                lane,
                            )?;
                        }
                        self.write_v(rd, merged)?;
                    } else {
                        self.write_v(rd, converted)?;
                    }
                }
            }
            SimdLift::FpHalfMinMax {
                op,
                lanes,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let mut result = self.konst(Type::I128, 0)?;
                for index in 0..lanes {
                    let a = self
                        .builder
                        .vector_lane_extract(VectorLane::H, index, lhs)?;
                    let b = self
                        .builder
                        .vector_lane_extract(VectorLane::H, index, rhs)?;
                    let a = self.builder.bitcast(a, Type::F16)?;
                    let b = self.builder.bitcast(b, Type::F16)?;
                    let value = self.builder.fp_binary(op, a, b)?;
                    let bits = self.builder.bitcast(value, Type::I16)?;
                    result = self.builder.vector_lane_insert(
                        VectorLane::H,
                        index,
                        true,
                        result,
                        bits,
                    )?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpScalarHalfCmp {
                pred,
                absolute,
                rn,
                rm,
                rd,
            } => {
                let mut lhs = self.fp_read_half(rn)?;
                let mut rhs = self.fp_read_half(rm)?;
                if absolute {
                    lhs = self.builder.fp_unary(FpUnaryOp::Abs, lhs)?;
                    rhs = self.builder.fp_unary(FpUnaryOp::Abs, rhs)?;
                }
                let condition = self.builder.fp_cmp(pred, signalling(pred), lhs, rhs)?;
                self.write_half_mask(rd, condition)?;
            }
            SimdLift::FpScalarHalfCmpZero { pred, rn, rd } => {
                let lhs = self.fp_read_half(rn)?;
                let zero = self.builder.constant_float(Type::F16, 0)?;
                let condition = self.builder.fp_cmp(pred, signalling(pred), lhs, zero)?;
                self.write_half_mask(rd, condition)?;
            }
            SimdLift::FpHalfCmp {
                pred,
                absolute,
                lanes,
                rn,
                rm,
                rd,
            } => {
                let lhs = self.read_v(rn)?;
                let rhs = self.read_v(rm)?;
                let ones = self.konst(Type::I16, 0xffff)?;
                let zeros = self.konst(Type::I16, 0)?;
                let mut result = self.konst(Type::I128, 0)?;
                for index in 0..lanes {
                    let a = self
                        .builder
                        .vector_lane_extract(VectorLane::H, index, lhs)?;
                    let b = self
                        .builder
                        .vector_lane_extract(VectorLane::H, index, rhs)?;
                    let mut a = self.builder.bitcast(a, Type::F16)?;
                    let mut b = self.builder.bitcast(b, Type::F16)?;
                    if absolute {
                        a = self.builder.fp_unary(FpUnaryOp::Abs, a)?;
                        b = self.builder.fp_unary(FpUnaryOp::Abs, b)?;
                    }
                    let condition = self.builder.fp_cmp(pred, signalling(pred), a, b)?;
                    let mask = self.builder.select(condition, ones, zeros)?;
                    result = self.builder.vector_lane_insert(
                        VectorLane::H,
                        index,
                        true,
                        result,
                        mask,
                    )?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpHalfCmpZero {
                pred,
                lanes,
                rn,
                rd,
            } => {
                let source = self.read_v(rn)?;
                let zero = self.builder.constant_float(Type::F16, 0)?;
                let ones = self.konst(Type::I16, 0xffff)?;
                let zeros = self.konst(Type::I16, 0)?;
                let mut result = self.konst(Type::I128, 0)?;
                for index in 0..lanes {
                    let lane = self
                        .builder
                        .vector_lane_extract(VectorLane::H, index, source)?;
                    let lane = self.builder.bitcast(lane, Type::F16)?;
                    let condition = self.builder.fp_cmp(pred, signalling(pred), lane, zero)?;
                    let mask = self.builder.select(condition, ones, zeros)?;
                    result = self.builder.vector_lane_insert(
                        VectorLane::H,
                        index,
                        true,
                        result,
                        mask,
                    )?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpScalarHalfPairwiseAdd { rn, rd } => {
                let vector = self.read_v(rn)?;
                let first = self.builder.vector_lane_extract(VectorLane::H, 0, vector)?;
                let second = self.builder.vector_lane_extract(VectorLane::H, 1, vector)?;
                let first = self.builder.bitcast(first, Type::F16)?;
                let second = self.builder.bitcast(second, Type::F16)?;
                let sum = self.builder.fp_binary(FpBinaryOp::Add, first, second)?;
                self.fp_write_half(rd, sum)?;
            }
            SimdLift::FpScalarHalfAbd { rn, rm, rd } => {
                let lhs = self.fp_read_half(rn)?;
                let rhs = self.fp_read_half(rm)?;
                let difference = self.builder.fp_binary(FpBinaryOp::Sub, lhs, rhs)?;
                let result = self.builder.fp_unary(FpUnaryOp::Abs, difference)?;
                self.fp_write_half(rd, result)?;
            }
            SimdLift::FpHalfRound { op, lanes, rn, rd } => {
                let source = self.read_v(rn)?;
                let mut result = self.konst(Type::I128, 0)?;
                for index in 0..lanes {
                    let lane = self
                        .builder
                        .vector_lane_extract(VectorLane::H, index, source)?;
                    let lane = self.builder.bitcast(lane, Type::F16)?;
                    let rounded = self.builder.fp_unary(op, lane)?;
                    let bits = self.builder.bitcast(rounded, Type::I16)?;
                    result = self.builder.vector_lane_insert(
                        VectorLane::H,
                        index,
                        true,
                        result,
                        bits,
                    )?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpScalarHalfToInt {
                round,
                unsigned,
                is_64,
                rn,
                rd,
            } => {
                let value = self.fp_read_half(rn)?;
                let wide = self
                    .builder
                    .fp_convert(FpConvertOp::WidenHalf, value, Type::F32)?;
                let rounded = match round {
                    Some(round) => self.builder.fp_unary(round, wide)?,
                    None => wide,
                };
                let converted = self.builder.fp_convert(
                    if unsigned {
                        FpConvertOp::FCvtzu
                    } else {
                        FpConvertOp::FCvtzs
                    },
                    rounded,
                    width_ty(is_64),
                )?;
                self.write_gpr(rd, converted, is_64)?;
            }
            SimdLift::FpHalfToInt {
                round,
                unsigned,
                lanes,
                rn,
                rd,
            } => {
                let source = self.packed_read(rn, Type::V128_F16)?;
                let source_bits = self.builder.bitcast(source, Type::I128)?;
                let mut result = self.konst(Type::I128, 0)?;
                for index in 0..lanes {
                    let lane =
                        self.builder
                            .vector_lane_extract(VectorLane::H, index, source_bits)?;
                    let lane = self.builder.bitcast(lane, Type::F16)?;
                    let wide = self
                        .builder
                        .fp_convert(FpConvertOp::WidenHalf, lane, Type::F32)?;
                    let rounded = match round {
                        Some(round) => self.builder.fp_unary(round, wide)?,
                        None => wide,
                    };
                    let converted = self.builder.fp_convert(
                        if unsigned {
                            FpConvertOp::FCvtzu
                        } else {
                            FpConvertOp::FCvtzs
                        },
                        rounded,
                        Type::I32,
                    )?;
                    // The packed conversion's integer lanes are 16 bits, so the 32-bit
                    // saturating conversion is followed by a clamp into the lane's range.
                    let clamped = if unsigned {
                        let high = self.konst(Type::I32, 0xffff)?;
                        let above = self.builder.compare(CmpPred::Ugt, converted, high)?;
                        self.builder.select(above, high, converted)?
                    } else {
                        let low = self.konst(Type::I32, (-32768i64) as u128)?;
                        let high = self.konst(Type::I32, 32767)?;
                        let below = self.builder.compare(CmpPred::Slt, converted, low)?;
                        let value = self.builder.select(below, low, converted)?;
                        let above = self.builder.compare(CmpPred::Sgt, value, high)?;
                        self.builder.select(above, high, value)?
                    };
                    let bits = self.builder.cast(CastOp::Trunc, clamped, Type::I16)?;
                    result = self.builder.vector_lane_insert(
                        VectorLane::H,
                        index,
                        true,
                        result,
                        bits,
                    )?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpScalarHalfFromInt {
                unsigned,
                is_64,
                rn,
                rd,
            } => {
                let value = self.read_gpr(rn, is_64)?;
                let converted = self.builder.fp_convert(
                    if unsigned {
                        FpConvertOp::UCvtf
                    } else {
                        FpConvertOp::SCvtf
                    },
                    value,
                    Type::F32,
                )?;
                let half =
                    self.builder
                        .fp_convert(FpConvertOp::NarrowHalf, converted, Type::F16)?;
                self.fp_write_half(rd, half)?;
            }
            SimdLift::FpHalfFromInt {
                unsigned,
                lanes,
                rn,
                rd,
            } => {
                let source = self.packed_read(rn, Type::V128_I16)?;
                let source_bits = self.builder.bitcast(source, Type::I128)?;
                let mut result = self.konst(Type::I128, 0)?;
                for index in 0..lanes {
                    let lane =
                        self.builder
                            .vector_lane_extract(VectorLane::H, index, source_bits)?;
                    let extended = self.builder.cast(
                        if unsigned { CastOp::Zext } else { CastOp::Sext },
                        lane,
                        Type::I32,
                    )?;
                    let converted = self.builder.fp_convert(
                        if unsigned {
                            FpConvertOp::UCvtf
                        } else {
                            FpConvertOp::SCvtf
                        },
                        extended,
                        Type::F32,
                    )?;
                    let half =
                        self.builder
                            .fp_convert(FpConvertOp::NarrowHalf, converted, Type::F16)?;
                    let bits = self.builder.bitcast(half, Type::I16)?;
                    result = self.builder.vector_lane_insert(
                        VectorLane::H,
                        index,
                        true,
                        result,
                        bits,
                    )?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpScalarHalfFixed {
                op,
                fbits,
                is_64,
                rn,
                rd,
            } => match op {
                FpConvertOp::SCvtf | FpConvertOp::UCvtf => {
                    // With fbits <= 32 every integer whose scaled result can be finite in
                    // binary16 is exact in binary64 (and every larger one is far above the
                    // overflow threshold), so the exact power-of-two scale and the
                    // round-to-odd narrowing give the single correctly rounded result.
                    let value = self.read_gpr(rn, is_64)?;
                    let wide = self.builder.fp_convert(op, value, Type::F64)?;
                    let scale = self
                        .builder
                        .constant_float(Type::F64, pow2_bits(-i32::from(fbits), true))?;
                    let scaled = self.builder.fp_binary(FpBinaryOp::Mul, wide, scale)?;
                    let odd = self
                        .builder
                        .fp_convert(FpConvertOp::NarrowOdd, scaled, Type::F32)?;
                    let half = self
                        .builder
                        .fp_convert(FpConvertOp::NarrowHalf, odd, Type::F16)?;
                    self.fp_write_half(rd, half)?;
                }
                FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => {
                    // The half value is exact in binary64 after the two exact widenings, so
                    // scaling by 2^fbits is exact and the truncating conversion is exact.
                    let value = self.fp_read_half(rn)?;
                    let wide32 =
                        self.builder
                            .fp_convert(FpConvertOp::WidenHalf, value, Type::F32)?;
                    let wide = self
                        .builder
                        .fp_convert(FpConvertOp::Widen, wide32, Type::F64)?;
                    let scale = self
                        .builder
                        .constant_float(Type::F64, pow2_bits(i32::from(fbits), true))?;
                    let scaled = self.builder.fp_binary(FpBinaryOp::Mul, wide, scale)?;
                    let converted = self.builder.fp_convert(op, scaled, width_ty(is_64))?;
                    self.write_gpr(rd, converted, is_64)?;
                }
                _ => return Err(LowerError::Unsupported("fixed-point conversion")),
            },
            SimdLift::FpHalfFixed {
                op,
                fbits,
                lanes,
                rn,
                rd,
            } => {
                let to_int = matches!(op, FpConvertOp::FCvtzs | FpConvertOp::FCvtzu);
                let source = self.packed_read(
                    rn,
                    if to_int {
                        Type::V128_F16
                    } else {
                        Type::V128_I16
                    },
                )?;
                let source_bits = self.builder.bitcast(source, Type::I128)?;
                let mut result = self.konst(Type::I128, 0)?;
                for index in 0..lanes {
                    let lane =
                        self.builder
                            .vector_lane_extract(VectorLane::H, index, source_bits)?;
                    let bits = if to_int {
                        // The half value is exact in binary64, scaling by 2^fbits is exact,
                        // and the 32-bit saturating conversion is followed by the lane clamp.
                        let value = self.builder.bitcast(lane, Type::F16)?;
                        let wide32 =
                            self.builder
                                .fp_convert(FpConvertOp::WidenHalf, value, Type::F32)?;
                        let wide =
                            self.builder
                                .fp_convert(FpConvertOp::Widen, wide32, Type::F64)?;
                        let scale = self
                            .builder
                            .constant_float(Type::F64, pow2_bits(i32::from(fbits), true))?;
                        let scaled = self.builder.fp_binary(FpBinaryOp::Mul, wide, scale)?;
                        let converted = self.builder.fp_convert(op, scaled, Type::I32)?;
                        let clamped = if op == FpConvertOp::FCvtzu {
                            let high = self.konst(Type::I32, 0xffff)?;
                            let above = self.builder.compare(CmpPred::Ugt, converted, high)?;
                            self.builder.select(above, high, converted)?
                        } else {
                            let low = self.konst(Type::I32, (-32768i64) as u128)?;
                            let high = self.konst(Type::I32, 32767)?;
                            let below = self.builder.compare(CmpPred::Slt, converted, low)?;
                            let value = self.builder.select(below, low, converted)?;
                            let above = self.builder.compare(CmpPred::Sgt, value, high)?;
                            self.builder.select(above, high, value)?
                        };
                        self.builder.cast(CastOp::Trunc, clamped, Type::I16)?
                    } else {
                        // A 16-bit integer is exact in binary32, and scaling by 2^-fbits
                        // (fbits <= 16) is an exact normal-range multiply, so the single
                        // binary16 narrowing is the only rounding.
                        let extended = self.builder.cast(
                            if op == FpConvertOp::UCvtf {
                                CastOp::Zext
                            } else {
                                CastOp::Sext
                            },
                            lane,
                            Type::I32,
                        )?;
                        let converted = self.builder.fp_convert(op, extended, Type::F32)?;
                        let scale = self.builder.constant_float(
                            Type::F32,
                            u64::from(pow2_bits(-i32::from(fbits), false) as u32),
                        )?;
                        let scaled = self.builder.fp_binary(FpBinaryOp::Mul, converted, scale)?;
                        let half =
                            self.builder
                                .fp_convert(FpConvertOp::NarrowHalf, scaled, Type::F16)?;
                        self.builder.bitcast(half, Type::I16)?
                    };
                    result = self.builder.vector_lane_insert(
                        VectorLane::H,
                        index,
                        true,
                        result,
                        bits,
                    )?;
                }
                self.write_v(rd, result)?;
            }
            SimdLift::FpHalfMovLane { index, rn, rd } => {
                let source = self.read_v(rn)?;
                let lane = self
                    .builder
                    .vector_lane_extract(VectorLane::H, index, source)?;
                let container = self.builder.cast(CastOp::Zext, lane, Type::I128)?;
                self.write_v(rd, container)?;
            }
        }
        Ok(true)
    }
    fn lower_move_wide(
        &mut self,
        rd: Reg,
        imm16: u16,
        shift: u8,
        op: MoveWideOp,
        is_64: bool,
    ) -> Result<(), LowerError> {
        let ty = width_ty(is_64);
        let mask = width_mask(is_64);
        let shift = (shift as u32) & 63;
        let placed = ((imm16 as u64) << shift) & mask;
        let value = match op {
            MoveWideOp::MovN => {
                let base = self.konst(ty, placed as u128)?;
                self.builder.unary(UnaryOp::Not, base)?
            }
            MoveWideOp::MovZ => self.konst(ty, placed as u128)?,
            MoveWideOp::MovK => {
                let old = self.read_gpr(rd, is_64)?;
                let clear = !(0xffffu64 << shift) & mask;
                let clear = self.konst(ty, clear as u128)?;
                let cleared = self.builder.binary(BinOp::And, old, clear)?;
                let bits = self.konst(ty, placed as u128)?;
                self.builder.binary(BinOp::Or, cleared, bits)?
            }
        };
        self.write_gpr(rd, value, is_64)
    }

    /// Maps the A64 atomic operation to its IR counterpart.
    const fn atomic_op(op: AtomicOp) -> AtomicRmwOp {
        match op {
            AtomicOp::Add => AtomicRmwOp::Add,
            AtomicOp::Clr => AtomicRmwOp::Clr,
            AtomicOp::Set => AtomicRmwOp::Set,
            AtomicOp::Eor => AtomicRmwOp::Eor,
            AtomicOp::SMax => AtomicRmwOp::SMax,
            AtomicOp::SMin => AtomicRmwOp::SMin,
            AtomicOp::UMax => AtomicRmwOp::UMax,
            AtomicOp::UMin => AtomicRmwOp::UMin,
            AtomicOp::Swp => AtomicRmwOp::Swap,
            AtomicOp::Cas => AtomicRmwOp::Cas,
            AtomicOp::Casp => AtomicRmwOp::Casp,
        }
    }

    fn memory_order(acquire: bool, release: bool) -> MemoryOrder {
        match (acquire, release) {
            (true, true) => MemoryOrder::AcqRel,
            (true, false) => MemoryOrder::Acquire,
            (false, true) => MemoryOrder::Release,
            (false, false) => MemoryOrder::Relaxed,
        }
    }

    /// Packs two GPRs into an `i128` in the layout CASP uses: element 0 in the low lane,
    /// element 1 in the next lane. The lane width is the CASP element size, so a 32-bit CASP
    /// packs both values into the low 64 bits of the container and a 64-bit CASP uses both
    /// 64-bit words.
    fn pack_pair(
        &mut self,
        lane: VectorLane,
        first: Reg,
        second: Reg,
    ) -> Result<ValueId, LowerError> {
        let zero = self.konst(Type::I128, 0)?;
        let is_64 = lane == VectorLane::D;
        let a = self.read_gpr(first, is_64)?;
        let b = self.read_gpr(second, is_64)?;
        let packed = self.builder.vector_lane_insert(lane, 0, true, zero, a)?;
        Ok(self.builder.vector_lane_insert(lane, 1, true, packed, b)?)
    }

    /// Lowers LSE `LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN/SWP/CAS/CASP`.
    ///
    /// The IR operation produces the old memory value. LDADD-family and SWP write it to `Wt`;
    /// CAS instead writes it to `Ws` and leaves `Wt` untouched, exactly as rox-interp does.
    /// The single-threaded guest model makes the un-locked read-modify-write exact; the order
    /// attribute records the acquire/release bits for a later multi-threaded runtime.
    #[allow(clippy::too_many_arguments)]
    fn lower_atomic(
        &mut self,
        inst: &Inst,
        rs: Reg,
        rt: Reg,
        rn: Reg,
        size: u8,
        op: AtomicOp,
        acquire: bool,
        release: bool,
    ) -> Result<(), LowerError> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(LowerError::Unsupported("atomic access size"));
        }
        if op == AtomicOp::Casp && !matches!(size, 4 | 8) {
            return Err(LowerError::Unsupported("CASP element size"));
        }
        let addr = self.read_gpr_or_sp(rn, true)?;
        let entries = self.live_entries();
        let recovery = self.builder.recovery_map_with(inst.addr, entries);
        let mem = MemAttrs::new(size, recovery).order(Self::memory_order(acquire, release));
        if op == AtomicOp::Casp {
            let lane = if size == 8 {
                VectorLane::D
            } else {
                VectorLane::S
            };
            let expected = self.pack_pair(lane, rs, (rs + 1) & 31)?;
            let replacement = self.pack_pair(lane, rt, (rt + 1) & 31)?;
            let old = self.builder.atomic_rmw(
                AtomicRmwOp::Casp,
                Type::I128,
                addr,
                expected,
                Some(replacement),
                mem,
            )?;
            let old0 = self.builder.vector_lane_extract(lane, 0, old)?;
            let old1 = self.builder.vector_lane_extract(lane, 1, old)?;
            let is_64 = lane == VectorLane::D;
            self.write_gpr(rs, old0, is_64)?;
            self.write_gpr((rs + 1) & 31, old1, is_64)?;
            return Ok(());
        }
        let operand = self.read_gpr(rs, true)?;
        let replacement = if op == AtomicOp::Cas {
            Some(self.read_gpr(rt, true)?)
        } else {
            None
        };
        let old = self.builder.atomic_rmw(
            Self::atomic_op(op),
            Type::I64,
            addr,
            operand,
            replacement,
            mem,
        )?;
        if op == AtomicOp::Cas {
            self.write_gpr(rs, old, true)?;
        } else {
            self.write_gpr(rt, old, true)?;
        }
        Ok(())
    }

    /// Lowers LDXR/STXR/LDAXR/STLXR (and their byte/half/word/dword widths).
    ///
    /// The monitor lives in `CpuState` through the same fields rox-interp uses, so a T0 step
    /// between a T2 load-exclusive and a T2 store-exclusive observes exactly the same monitor.
    /// Pair (`LDXP/STXP`) and vector (`LDXR Q`) exclusives are left in T0: their monitor value
    /// is a hash of two/ sixteen bytes, and no dynamic fixture uses them yet.
    #[allow(clippy::too_many_arguments)]
    fn lower_exclusive(
        &mut self,
        inst: &Inst,
        rt: Reg,
        _rt2: Reg,
        rs: Reg,
        rn: Reg,
        size: u8,
        load: bool,
        pair: bool,
        acquire: bool,
        release: bool,
        vector: bool,
    ) -> Result<(), LowerError> {
        if pair || vector {
            return Err(LowerError::Unsupported("pair or vector exclusive access"));
        }
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(LowerError::Unsupported("exclusive access size"));
        }
        let addr = self.read_gpr_or_sp(rn, true)?;
        let entries = self.live_entries();
        let recovery = self.builder.recovery_map_with(inst.addr, entries);
        let mem = MemAttrs::new(size, recovery).order(Self::memory_order(acquire, release));
        if load {
            let value = self.builder.exclusive_load(addr, mem)?;
            self.write_gpr(rt, value, true)?;
        } else {
            let value = self.read_gpr(rt, true)?;
            let status = self.builder.exclusive_store(addr, value, mem)?;
            self.write_gpr(rs, status, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_load_store(
        &mut self,
        inst: &Inst,
        rt: Reg,
        addr: &MemAddr,
        size: u8,
        signed: bool,
        load: bool,
        reg64: bool,
        vector: bool,
    ) -> Result<(), LowerError> {
        if vector {
            return self.lower_vector_load_store(inst, rt, addr, size, load);
        }
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(LowerError::Unsupported("load/store access size"));
        }
        let (effective, writeback) = self.effective_address(inst.addr, addr, size)?;
        let entries = self.live_entries();
        let recovery = self.builder.recovery_map_with(inst.addr, entries);
        let mut attrs = MemAttrs::new(size, recovery);
        if load && signed {
            attrs = attrs.signed();
        }
        if load {
            let result_ty = if size == 8 || (signed && reg64) {
                Type::I64
            } else {
                Type::I32
            };
            let value = self.builder.load(result_ty, effective, attrs)?;
            if rt < 31 {
                let committed = if result_ty == Type::I64 {
                    value
                } else {
                    self.builder.cast(CastOp::Zext, value, Type::I64)?
                };
                self.write_key(StateKey::Reg(rt), committed)?;
            }
        } else {
            let raw = self.read_gpr(rt, true)?;
            let value = match size {
                1 => self.builder.cast(CastOp::Trunc, raw, Type::I8)?,
                2 => self.builder.cast(CastOp::Trunc, raw, Type::I16)?,
                4 => self.builder.cast(CastOp::Trunc, raw, Type::I32)?,
                _ => raw,
            };
            self.builder.store(effective, value, attrs)?;
        }
        if let Some((rn, updated)) = writeback {
            self.write_gpr_or_sp(rn, updated, true)?;
        }
        Ok(())
    }

    /// Lowers `LDR/STR B|H|S|D|Q` (the SIMD&FP register forms).
    ///
    /// The architectural semantics are exactly "load into the low lane, zero the rest" and "store
    /// the low lane only", which is what the IR's `i128` type plus a zero-extending load / a
    /// truncating cast express: a Q access moves all 16 bytes, while any smaller access loads an
    /// `i64` (zero-extended by the load) and widens it into the register, or truncates the
    /// register to `i64` and stores the low bytes. Pre/post-index and register-offset addressing
    /// go through the same [Self::effective_address] as integer accesses, so writeback is shared.
    fn lower_vector_load_store(
        &mut self,
        inst: &Inst,
        rt: Reg,
        addr: &MemAddr,
        size: u8,
        load: bool,
    ) -> Result<(), LowerError> {
        if !matches!(size, 1 | 2 | 4 | 8 | 16) {
            return Err(LowerError::Unsupported("FP/SIMD load or store access size"));
        }
        let (effective, writeback) = self.effective_address(inst.addr, addr, size)?;
        let entries = self.live_entries();
        let recovery = self.builder.recovery_map_with(inst.addr, entries);
        if load {
            let value = if size == 16 {
                self.builder
                    .load(Type::I128, effective, MemAttrs::new(size, recovery))?
            } else {
                let raw = self
                    .builder
                    .load(Type::I64, effective, MemAttrs::new(size, recovery))?;
                self.builder.cast(CastOp::Zext, raw, Type::I128)?
            };
            self.write_v(rt, value)?;
        } else {
            let register = self.read_v(rt)?;
            let value = self.vector_store_value(register, size)?;
            self.builder
                .store(effective, value, MemAttrs::new(size, recovery))?;
        }
        if let Some((rn, updated)) = writeback {
            self.write_gpr_or_sp(rn, updated, true)?;
        }
        Ok(())
    }

    /// The value a SIMD store writes: the low lane of the register, typed to exactly the access
    /// width (the IR verifier requires a store value whose width equals the access size).
    fn vector_store_value(&mut self, register: ValueId, size: u8) -> Result<ValueId, LowerError> {
        let ty = match size {
            16 => return Ok(register),
            8 => Type::I64,
            4 => Type::I32,
            2 => Type::I16,
            1 => Type::I8,
            _ => return Err(LowerError::Unsupported("FP/SIMD store access size")),
        };
        Ok(self.builder.cast(CastOp::Trunc, register, ty)?)
    }

    /// Lowers `LDP/STP` in the SIMD&FP register form, including Q pairs.
    ///
    /// Each half is an independent access with its own recovery map, in architectural order; the
    /// base writeback is last, so a pair whose targets include the base register keeps it.
    fn lower_vector_pair(
        &mut self,
        inst: &Inst,
        rt: Reg,
        rt2: Reg,
        addr: &MemAddr,
        size: u8,
        load: bool,
    ) -> Result<(), LowerError> {
        if !matches!(size, 1 | 2 | 4 | 8 | 16) {
            return Err(LowerError::Unsupported("pair access size"));
        }
        let (effective, writeback) = self.effective_address(inst.addr, addr, size)?;
        let offset = self.konst(Type::I64, u128::from(size))?;
        let second = self.builder.binary(BinOp::Add, effective, offset)?;
        // One recovery map for both accesses: the state before the instruction (see
        // `lower_pair`).
        let entries = self.live_entries();
        let recovery = self.builder.recovery_map_with(inst.addr, entries);
        for (address, reg) in [(effective, rt), (second, rt2)] {
            if load {
                let value = if size == 16 {
                    self.builder
                        .load(Type::I128, address, MemAttrs::new(size, recovery))?
                } else {
                    let raw =
                        self.builder
                            .load(Type::I64, address, MemAttrs::new(size, recovery))?;
                    self.builder.cast(CastOp::Zext, raw, Type::I128)?
                };
                self.write_v(reg, value)?;
            } else {
                let register = self.read_v(reg)?;
                let value = self.vector_store_value(register, size)?;
                self.builder
                    .store(address, value, MemAttrs::new(size, recovery))?;
            }
        }
        if let Some((rn, updated)) = writeback {
            self.write_gpr_or_sp(rn, updated, true)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_pair(
        &mut self,
        inst: &Inst,
        rt: Reg,
        rt2: Reg,
        addr: &MemAddr,
        size: u8,
        load: bool,
        signed: bool,
        vector: bool,
    ) -> Result<(), LowerError> {
        if vector {
            return self.lower_vector_pair(inst, rt, rt2, addr, size, load);
        }
        if !matches!(size, 4 | 8) {
            return Err(LowerError::Unsupported("pair access size"));
        }
        let (effective, writeback) = self.effective_address(inst.addr, addr, size)?;
        let offset = self.konst(Type::I64, u128::from(size))?;
        let second = self.builder.binary(BinOp::Add, effective, offset)?;
        let ty = if size == 8 { Type::I64 } else { Type::I32 };
        // Two accesses in architectural order. Both share the recovery map of the state before
        // the instruction: a fault on the second one must restart the whole instruction, and
        // the first load may already have overwritten its target (which can be the base
        // register, `LDP X0, X1, [X0]`). The base writeback is the last thing the instruction
        // does, so a pair whose target registers include the base register keeps the
        // writeback value.
        let entries = self.live_entries();
        let recovery = self.builder.recovery_map_with(inst.addr, entries);
        for (address, reg) in [(effective, rt), (second, rt2)] {
            let attrs = MemAttrs::new(size, recovery);
            if load {
                let value = self.builder.load(ty, address, attrs)?;
                if reg < 31 {
                    // LDPSW sign-extends each word; a 32-bit LDP zero-extends.
                    let committed = if ty == Type::I64 {
                        value
                    } else if signed {
                        self.builder.cast(CastOp::Sext, value, Type::I64)?
                    } else {
                        self.builder.cast(CastOp::Zext, value, Type::I64)?
                    };
                    self.write_key(StateKey::Reg(reg), committed)?;
                }
            } else {
                let raw = self.read_gpr(reg, true)?;
                let value = if size == 4 {
                    self.builder.cast(CastOp::Trunc, raw, Type::I32)?
                } else {
                    raw
                };
                self.builder.store(address, value, attrs)?;
            }
        }
        if let Some((rn, updated)) = writeback {
            self.write_gpr_or_sp(rn, updated, true)?;
        }
        Ok(())
    }

    /// Lowers `DC ZVA, Xt`: zero the [DC_ZVA_BYTES] bytes at `X[Rt]`.
    ///
    /// The architecture zeroes the `4 << DCZID_EL0.BS`-byte block that contains the address;
    /// this CPU model reports `BS = 4` (64 bytes, see [DC_ZVA_BYTES]), so the address is
    /// aligned down to 64 bytes, exactly as rox-interp and T1 do (and qemu-aarch64). The lift
    /// writes the block as four 16-byte zero stores in ascending address order - 16 bytes is
    /// the widest access the IR and the backend share - with one recovery map per store,
    /// because an i128 value is the only 16-byte store operand the IR type system has.
    ///
    /// There is no alignment fault. The only observable difference from T0 is along a fault
    /// path: rox-interp
    /// pre-flights the whole block with one 64-byte read before writing anything, so a fault leaves
    /// no bytes zeroed, while generated code can have committed an earlier 16-byte chunk before a
    /// later one faults. Faults do not reach generated code today (see the module docs), and the
    /// same partial-completion window is already documented for `LDP/STP`.
    fn lower_dc_zva(&mut self, inst: &Inst, rt: Reg) -> Result<(), LowerError> {
        // The architecture zeroes the naturally aligned block that contains X[Rt].
        let address = self.read_gpr(rt, true)?;
        let mask = self.konst(Type::I64, u128::from(!(DC_ZVA_BYTES - 1)))?;
        let base = self.builder.binary(BinOp::And, address, mask)?;
        let zero = self.konst(Type::I128, 0)?;
        for index in 0..DC_ZVA_BYTES / u64::from(DC_ZVA_CHUNK) {
            let address = if index == 0 {
                base
            } else {
                let offset = self.konst(Type::I64, u128::from(index * u64::from(DC_ZVA_CHUNK)))?;
                self.builder.binary(BinOp::Add, base, offset)?
            };
            let entries = self.live_entries();
            let recovery = self.builder.recovery_map_with(inst.addr, entries);
            self.builder
                .store(address, zero, MemAttrs::new(DC_ZVA_CHUNK, recovery))?;
        }
        Ok(())
    }

    /// Computes the effective address of a memory operand and its optional base writeback.
    ///
    /// The writeback value is computed from the *original* base, so a base register that is
    /// also a destination of the access is written twice in architectural order: once with the
    /// loaded value and once with the writeback.
    fn effective_address(
        &mut self,
        inst_addr: u64,
        addr: &MemAddr,
        size: u8,
    ) -> Result<(ValueId, Option<(Reg, ValueId)>), LowerError> {
        match *addr {
            MemAddr::Offset { rn, imm } => Ok((self.address_offset(rn, imm)?, None)),
            MemAddr::PreIndex { rn, imm } => {
                let effective = self.address_offset(rn, imm)?;
                Ok((effective, Some((rn, effective))))
            }
            MemAddr::PostIndex { rn, imm } => {
                let base = self.read_gpr_or_sp(rn, true)?;
                let updated = if imm == 0 {
                    base
                } else {
                    let offset = self.konst(Type::I64, imm as u64 as u128)?;
                    self.builder.binary(BinOp::Add, base, offset)?
                };
                Ok((base, Some((rn, updated))))
            }
            MemAddr::Register {
                rn,
                rm,
                extend,
                shift,
            } => {
                let base = self.read_gpr_or_sp(rn, true)?;
                let raw = self.read_gpr(rm, true)?;
                let offset = match extend {
                    Some(extend) => {
                        // The decoder records the optional extend amount as the access scale
                        // in `shift`; derive it the way the reference interpreter does.
                        let amount = if extend.amount != 0 {
                            extend.amount
                        } else if shift != 0 {
                            size.trailing_zeros() as u8
                        } else {
                            0
                        };
                        let extend = Extend { amount, ..extend };
                        self.extend_reg(raw, extend, true)?
                    }
                    None => self.shift_const(ShiftOp::Shl, raw, u32::from(shift) & 63, true)?,
                };
                let effective = self.builder.binary(BinOp::Add, base, offset)?;
                Ok((effective, None))
            }
            MemAddr::Literal { imm } => {
                let address = inst_addr.wrapping_add_signed(imm);
                Ok((self.konst(Type::I64, u128::from(address))?, None))
            }
        }
    }

    fn address_offset(&mut self, rn: Reg, imm: i64) -> Result<ValueId, LowerError> {
        let base = self.read_gpr_or_sp(rn, true)?;
        if imm == 0 {
            return Ok(base);
        }
        let offset = self.konst(Type::I64, imm as u64 as u128)?;
        Ok(self.builder.binary(BinOp::Add, base, offset)?)
    }

    // ----- bitfield, extend and immediate helpers -----

    /// The AArch64 `Bitfield` lowering (SBFM/BFM/UBFM), expressed as shifts, masks and ors.
    ///
    /// The decoder contract stores the encoded `imms` as `width - 1`, so `imms` is recovered
    /// from `width` exactly as the reference interpreter does.
    fn lower_bitfield(
        &mut self,
        rd: Reg,
        rn: Reg,
        lsb: u8,
        width: u8,
        op: BitfieldOp,
        is_64: bool,
    ) -> Result<(), LowerError> {
        let bits = if is_64 { 64u32 } else { 32u32 };
        let immr = u32::from(lsb) & 63;
        let imms = u32::from(width.saturating_sub(1)) & 63;
        if imms >= bits || immr >= bits {
            // Reserved: the architectural destination is preserved.
            return Ok(());
        }
        let src = self.read_gpr(rn, is_64)?;
        let value = if imms >= immr {
            // The field at src[immr..=imms] moves to the bottom of the destination.
            let count = imms - immr + 1;
            let field = self.shift_const(ShiftOp::Lshr, src, immr, is_64)?;
            let field = self.and_const(field, ones(count), is_64)?;
            match op {
                BitfieldOp::Ubfm => field,
                BitfieldOp::Sbfm => self.sign_extend_bits(field, count, is_64)?,
                BitfieldOp::Bfm => {
                    // BFXIL keeps the destination outside the inserted field.
                    let dst = self.read_gpr(rd, is_64)?;
                    let keep = self.and_const(dst, !ones(count), is_64)?;
                    self.builder.binary(BinOp::Or, keep, field)?
                }
            }
        } else {
            // src[0..=imms] moves up to bit (datasize - immr).
            let place = bits - immr;
            let count = imms + 1;
            let field = self.and_const(src, ones(count), is_64)?;
            let field = self.shift_const(ShiftOp::Shl, field, place, is_64)?;
            match op {
                BitfieldOp::Ubfm => field,
                BitfieldOp::Sbfm => self.sign_extend_bits(field, count + place, is_64)?,
                BitfieldOp::Bfm => {
                    let dst = self.read_gpr(rd, is_64)?;
                    let keep = self.and_const(dst, !(ones(count) << place), is_64)?;
                    self.builder.binary(BinOp::Or, keep, field)?
                }
            }
        };
        self.write_gpr(rd, value, is_64)
    }

    /// EXTR: `{Rn, Rm} >> lsb`, assembled from a shift-left, a shift-right and an or.
    fn lower_extract(
        &mut self,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        lsb: u8,
        is_64: bool,
    ) -> Result<(), LowerError> {
        let bits = if is_64 { 64u32 } else { 32u32 };
        let shift = u32::from(lsb) & (bits - 1);
        let hi = self.read_gpr(rn, is_64)?;
        let lo = self.read_gpr(rm, is_64)?;
        let value = if shift == 0 {
            lo
        } else {
            let high = self.shift_const(ShiftOp::Shl, hi, bits - shift, is_64)?;
            let low = self.shift_const(ShiftOp::Lshr, lo, shift, is_64)?;
            self.builder.binary(BinOp::Or, high, low)?
        };
        self.write_gpr(rd, value, is_64)
    }

    /// CCMP/CCMN: compare when the condition holds, otherwise install the encoded flag image.
    #[allow(clippy::too_many_arguments)]
    fn lower_cond_compare(
        &mut self,
        inst: &Inst,
        rn: Reg,
        rm: Reg,
        imm: u8,
        cond: Cond,
        is_imm: bool,
        is_64: bool,
    ) -> Result<(), LowerError> {
        let take = {
            let flags = self.read_nzcv()?;
            self.builder.cond(flags, cond_code(cond))?
        };
        // The shared Op contract carries no CCMP/CCMN discriminator, so the opcode's bit 30
        // selects the operations exactly as the reference interpreter reads it: bit 30 clear is
        // CCMN (add), set is CCMP (subtract), and a synthesized word of zero is CCMP.
        let subtract = inst.word == 0 || inst.word & 0x4000_0000 != 0;
        let image = (inst.word & 0xf) as u8;
        let Some((witness_carry, witness_a, witness_b)) =
            flag_image_witness(image, is_64, subtract)
        else {
            // The IR has no way to materialise a constant flag image (an nzcv value can only
            // come from a flag producer), and no compare reproduces this image. Keep the
            // instruction in the interpreter rather than approximating it.
            return Err(LowerError::Unsupported("conditional compare flag image"));
        };
        let ty = width_ty(is_64);
        let lhs = self.read_gpr(rn, is_64)?;
        let rhs = if is_imm {
            self.konst(ty, u128::from(imm) & u128::from(width_mask(is_64)))?
        } else {
            self.read_gpr(rm, is_64)?
        };
        let witness_a = self.konst(ty, u128::from(witness_a) & u128::from(width_mask(is_64)))?;
        let witness_b = self.konst(ty, u128::from(witness_b) & u128::from(width_mask(is_64)))?;
        // The flag result of an add/subtract is a function of its operands, so selecting the
        // operands selects the flags: the condition-true path compares the guest operands and
        // the false path compares a compile-time witness pair whose flags are exactly the
        // encoded nzcv image. One producer, one state write, and no nzcv-typed select.
        let operand_a = self.builder.select(take, lhs, witness_a)?;
        let operand_b = self.builder.select(take, rhs, witness_b)?;
        let compare_carry = u8::from(subtract);
        let carry = if witness_carry == compare_carry {
            if subtract {
                Some(self.konst(Type::I1, 1)?)
            } else {
                None
            }
        } else {
            let taken = self.konst(Type::I1, u128::from(compare_carry))?;
            let fallback = self.konst(Type::I1, u128::from(witness_carry))?;
            Some(self.builder.select(take, taken, fallback)?)
        };
        let op = if subtract {
            FlagBinOp::Sub
        } else {
            FlagBinOp::Add
        };
        let flags = self
            .builder
            .nzcv_from_bin(op, operand_a, operand_b, carry)?;
        self.commit_nzcv(flags)
    }

    /// Applies [rox_sem]'s `extend_apply` at the instruction width: extend, shift, mask.
    fn extend_reg(
        &mut self,
        raw: ValueId,
        extend: Extend,
        is_64: bool,
    ) -> Result<ValueId, LowerError> {
        let extended = match extend.kind {
            ExtendType::Uxtb => self.and_const(raw, 0xff, is_64)?,
            ExtendType::Uxth => self.and_const(raw, 0xffff, is_64)?,
            ExtendType::Uxtw => self.and_const(raw, 0xffff_ffff, is_64)?,
            ExtendType::Uxtx => raw,
            ExtendType::Sxtb => self.sign_extend_bits(raw, 8, is_64)?,
            ExtendType::Sxth => self.sign_extend_bits(raw, 16, is_64)?,
            ExtendType::Sxtw => self.sign_extend_bits(raw, 32, is_64)?,
            ExtendType::Sxtx => raw,
        };
        let amount = u32::from(extend.amount) & 63;
        self.shift_const(ShiftOp::Shl, extended, amount, is_64)
    }

    /// Sign-extends the low `bits` bits of `value` inside a `width`-wide value.
    fn sign_extend_bits(
        &mut self,
        value: ValueId,
        bits: u32,
        is_64: bool,
    ) -> Result<ValueId, LowerError> {
        let width = if is_64 { 64u32 } else { 32u32 };
        if bits >= width {
            return Ok(value);
        }
        let shift = width - bits;
        let shifted = self.shift_const(ShiftOp::Shl, value, shift, is_64)?;
        self.shift_const(ShiftOp::Ashr, shifted, shift, is_64)
    }

    /// Masks `value` to `mask` at the instruction width (no instruction for a full mask).
    fn and_const(&mut self, value: ValueId, mask: u64, is_64: bool) -> Result<ValueId, LowerError> {
        let mask = mask & width_mask(is_64);
        if mask == width_mask(is_64) {
            return Ok(value);
        }
        let constant = self.konst(width_ty(is_64), u128::from(mask))?;
        Ok(self.builder.binary(BinOp::And, value, constant)?)
    }

    /// Shifts `value` by a constant amount at the instruction width.
    fn shift_const(
        &mut self,
        op: ShiftOp,
        value: ValueId,
        amount: u32,
        is_64: bool,
    ) -> Result<ValueId, LowerError> {
        if amount == 0 {
            return Ok(value);
        }
        let constant = self.konst(width_ty(is_64), u128::from(amount))?;
        Ok(self.builder.shift(op, value, constant)?)
    }

    // ----- guest-state access -----

    /// Population count at the operand width with the SWAR reduction.
    fn popcount(&mut self, value: ValueId, is_64: bool) -> Result<ValueId, LowerError> {
        let ty = width_ty(is_64);
        let half = self.shift_const(ShiftOp::Lshr, value, 1, is_64)?;
        let half = self.and_const(half, 0x5555_5555_5555_5555, is_64)?;
        let x = self.builder.binary(BinOp::Sub, value, half)?;
        let low = self.and_const(x, 0x3333_3333_3333_3333, is_64)?;
        let high = self.shift_const(ShiftOp::Lshr, x, 2, is_64)?;
        let high = self.and_const(high, 0x3333_3333_3333_3333, is_64)?;
        let x = self.builder.binary(BinOp::Add, low, high)?;
        let nibble = self.shift_const(ShiftOp::Lshr, x, 4, is_64)?;
        let x = self.builder.binary(BinOp::Add, x, nibble)?;
        let x = self.and_const(x, 0x0f0f_0f0f_0f0f_0f0f, is_64)?;
        let ones = self.konst(ty, u128::from(0x0101_0101_0101_0101 & width_mask(is_64)))?;
        let x = self.builder.binary(BinOp::Mul, x, ones)?;
        self.shift_const(ShiftOp::Lshr, x, if is_64 { 56 } else { 24 }, is_64)
    }

    fn konst(&mut self, ty: Type, value: u128) -> Result<ValueId, LowerError> {
        Ok(self.builder.constant_int(ty, value)?)
    }

    fn read_gpr(&mut self, reg: Reg, is_64: bool) -> Result<ValueId, LowerError> {
        if reg >= 31 {
            return self.konst(width_ty(is_64), 0);
        }
        let value = match self.env.regs.get(reg as usize).copied().flatten() {
            Some(value) => value,
            None => self.builder.get_state(StateKey::Reg(reg))?,
        };
        if is_64 {
            Ok(value)
        } else {
            Ok(self.builder.cast(CastOp::Trunc, value, Type::I32)?)
        }
    }

    fn read_gpr_or_sp(&mut self, reg: Reg, is_64: bool) -> Result<ValueId, LowerError> {
        if reg >= 31 {
            self.read_sp(is_64)
        } else {
            self.read_gpr(reg, is_64)
        }
    }

    /// Reads a guest V register as an `i128` value, from the block's SSA view when it has one.
    fn read_v(&mut self, reg: Reg) -> Result<ValueId, LowerError> {
        match self.env.get(StateKey::V(reg)) {
            Some(value) => Ok(value),
            None => Ok(self.builder.get_state(StateKey::V(reg))?),
        }
    }

    /// Reads the low lane of V`reg` as an `f32`/`f64` value.
    fn fp_read(&mut self, reg: Reg, is_double: bool) -> Result<ValueId, LowerError> {
        let vector = self.read_v(reg)?;
        let lane = if is_double {
            VectorLane::D
        } else {
            VectorLane::S
        };
        let bits = self.builder.vector_lane_extract(lane, 0, vector)?;
        Ok(self.builder.bitcast(bits, fp_ty(is_double))?)
    }

    /// Writes an `f32`/`f64` value to V`reg`, zeroing the rest of the container.
    fn fp_write(&mut self, reg: Reg, is_double: bool, value: ValueId) -> Result<(), LowerError> {
        let bits = self
            .builder
            .bitcast(value, if is_double { Type::I64 } else { Type::I32 })?;
        let container = self.builder.cast(CastOp::Zext, bits, Type::I128)?;
        self.write_v(reg, container)
    }

    /// Reads the low binary16 lane of V`reg` as an `f16` value.
    fn fp_read_half(&mut self, reg: Reg) -> Result<ValueId, LowerError> {
        let vector = self.read_v(reg)?;
        let bits = self.builder.vector_lane_extract(VectorLane::H, 0, vector)?;
        Ok(self.builder.bitcast(bits, Type::F16)?)
    }

    /// Writes an `f16` value to V`reg`, zeroing the rest of the container.
    ///
    /// The A64 write rule for a 16-bit scalar result zeroes bits 127:16 of the architectural
    /// register, which the zero-extending `i16 -> i128` cast reproduces exactly.
    fn fp_write_half(&mut self, reg: Reg, value: ValueId) -> Result<(), LowerError> {
        self.fp_write_16(reg, value)
    }

    /// Writes a BFloat16 value to V`reg`, zeroing the rest of the container like any other
    /// 16-bit scalar result.
    fn fp_write_bf16(&mut self, reg: Reg, value: ValueId) -> Result<(), LowerError> {
        self.fp_write_16(reg, value)
    }

    fn fp_write_16(&mut self, reg: Reg, value: ValueId) -> Result<(), LowerError> {
        let bits = self.builder.bitcast(value, Type::I16)?;
        let container = self.builder.cast(CastOp::Zext, bits, Type::I128)?;
        self.write_v(reg, container)
    }

    /// Writes one binary32 lane into a 128-bit container.
    fn bf_insert_f32(
        &mut self,
        container: ValueId,
        lane: u8,
        value: ValueId,
    ) -> Result<ValueId, LowerError> {
        let bits = self.builder.bitcast(value, Type::I32)?;
        Ok(self
            .builder
            .vector_lane_insert(VectorLane::S, lane, true, container, bits)?)
    }

    /// Applies the BFDOT/BFMMLA floating-point environment to one binary32 value:
    /// flush a subnormal input or result to a signed zero, and replace any NaN by the
    /// positive default NaN (FPCR.DN = 1, FPCR.FZ = 1 for both inputs and results).
    fn bf_fix_f32(&mut self, value: ValueId) -> Result<ValueId, LowerError> {
        let bits = self.builder.bitcast(value, Type::I32)?;
        let abs_mask = self.konst(Type::I32, 0x7fff_ffff)?;
        let abs = self.builder.binary(BinOp::And, bits, abs_mask)?;
        let infinity = self.konst(Type::I32, 0x7f80_0000)?;
        let nan = self.builder.compare(CmpPred::Sgt, abs, infinity)?;
        let min_normal = self.konst(Type::I32, 0x0080_0000)?;
        let subnormal = self.builder.compare(CmpPred::Slt, abs, min_normal)?;
        let sign_mask = self.konst(Type::I32, 0x8000_0000)?;
        let sign = self.builder.binary(BinOp::And, bits, sign_mask)?;
        let flushed = self.builder.select(subnormal, sign, bits)?;
        let default_nan = self.konst(Type::I32, 0x7fc0_0000)?;
        let fixed = self.builder.select(nan, default_nan, flushed)?;
        Ok(self.builder.bitcast(fixed, Type::F32)?)
    }

    /// One BFloat16 lane of a 128-bit container, widened exactly and put through the
    /// dot-product environment.
    fn bf_lane_f32(&mut self, container: ValueId, halfword: u8) -> Result<ValueId, LowerError> {
        let bits = self
            .builder
            .vector_lane_extract(VectorLane::H, halfword, container)?;
        let value = self.builder.bitcast(bits, Type::BF16)?;
        let wide = self
            .builder
            .fp_convert(FpConvertOp::WidenBf16, value, Type::F32)?;
        self.bf_fix_f32(wide)
    }

    /// The low and high BFloat16 of one 32-bit word, widened to binary32.
    fn bf_word(&mut self, container: ValueId, word: u8) -> Result<(ValueId, ValueId), LowerError> {
        let low = self.bf_lane_f32(container, 2 * word)?;
        let high = self.bf_lane_f32(container, 2 * word + 1)?;
        Ok((low, high))
    }

    /// One binary32 multiply under the dot-product environment (flush and default NaN).
    fn bf_mul(&mut self, a: ValueId, b: ValueId) -> Result<ValueId, LowerError> {
        let product = self.builder.fp_binary(FpBinaryOp::Mul, a, b)?;
        self.bf_fix_f32(product)
    }

    /// One binary32 addition with the round-to-odd result BFDOT and BFMMLA require.
    ///
    /// The exact sum is formed as a double-double (Fast2Sum over the two exactly widened
    /// binary32 operands), narrowed to binary32 with round-to-odd, and then stepped by one
    /// ulp when the sum landed exactly on a binary32 value but its exact error points away
    /// from it. Every binary32 operand is exact in binary64 and Fast2Sum recovers the exact
    /// error, so no information is lost even when the exponent difference exceeds binary64
    /// precision.
    fn bf_add_odd(&mut self, a: ValueId, b: ValueId) -> Result<ValueId, LowerError> {
        let a = self.bf_fix_f32(a)?;
        let b = self.bf_fix_f32(b)?;
        let zero = self.builder.constant_float(Type::F64, 0)?;
        let a_wide = self.builder.fp_convert(FpConvertOp::Widen, a, Type::F64)?;
        let b_wide = self.builder.fp_convert(FpConvertOp::Widen, b, Type::F64)?;
        let abs_a = self.builder.fp_unary(FpUnaryOp::Abs, a_wide)?;
        let abs_b = self.builder.fp_unary(FpUnaryOp::Abs, b_wide)?;
        let a_larger = self.builder.fp_cmp(FpCmpPred::Ge, false, abs_a, abs_b)?;
        // Fast2Sum needs |x| >= |y|; the error term is exact for binary32 operands.
        let x = self.builder.select(a_larger, a_wide, b_wide)?;
        let y = self.builder.select(a_larger, b_wide, a_wide)?;
        let hi = self.builder.fp_binary(FpBinaryOp::Add, x, y)?;
        let z = self.builder.fp_binary(FpBinaryOp::Sub, hi, x)?;
        let lo = self.builder.fp_binary(FpBinaryOp::Sub, y, z)?;

        // BFDOT's round-to-odd mode rounds an overflow to the appropriately signed infinity,
        // unlike FCVTXN, whose round-to-odd overflow saturates to the largest finite value.
        let max_f32 = self
            .builder
            .constant_float(Type::F64, f64::from(f32::MAX).to_bits())?;
        let abs_hi = self.builder.fp_unary(FpUnaryOp::Abs, hi)?;
        let overflow = self.builder.fp_cmp(FpCmpPred::Gt, false, abs_hi, max_f32)?;
        let hi_bits = self.builder.bitcast(hi, Type::I64)?;
        let shift = self.konst(Type::I64, 63)?;
        let hi_sign = self.builder.shift(ShiftOp::Lshr, hi_bits, shift)?;
        let hi_sign = self.builder.cast(CastOp::Trunc, hi_sign, Type::I32)?;
        let sign_position = self.konst(Type::I32, 31)?;
        let hi_sign = self.builder.shift(ShiftOp::Shl, hi_sign, sign_position)?;
        let inf_magnitude = self.konst(Type::I32, 0x7f80_0000)?;
        let overflow_bits = self.builder.binary(BinOp::Or, hi_sign, inf_magnitude)?;

        let odd = self
            .builder
            .fp_convert(FpConvertOp::NarrowOdd, hi, Type::F32)?;
        let odd_wide = self
            .builder
            .fp_convert(FpConvertOp::Widen, odd, Type::F64)?;
        let hi_is_f32 = self.builder.fp_cmp(FpCmpPred::Eq, false, hi, odd_wide)?;

        let odd_bits = self.builder.bitcast(odd, Type::I32)?;
        let one = self.konst(Type::I32, 1)?;
        let zero32 = self.konst(Type::I32, 0)?;
        let lsb = self.builder.binary(BinOp::And, odd_bits, one)?;
        let odd_lsb_even = self.builder.compare(CmpPred::Eq, lsb, zero32)?;
        let abs_mask = self.konst(Type::I32, 0x7fff_ffff)?;
        let abs_odd = self.builder.binary(BinOp::And, odd_bits, abs_mask)?;
        let infinity = self.konst(Type::I32, 0x7f80_0000)?;
        let finite = self.builder.compare(CmpPred::Slt, abs_odd, infinity)?;
        let lo_bits = self.builder.bitcast(lo, Type::I64)?;
        let zero64 = self.konst(Type::I64, 0)?;
        let lo_nonzero = self.builder.compare(CmpPred::Ne, lo_bits, zero64)?;
        let lo_negative = self.builder.fp_cmp(FpCmpPred::Lt, false, lo, zero)?;

        let sign_mask = self.konst(Type::I32, 0x8000_0000)?;
        let sign = self.builder.binary(BinOp::And, odd_bits, sign_mask)?;
        let negative = self.builder.compare(CmpPred::Ne, sign, zero32)?;
        let plus = self.builder.binary(BinOp::Add, odd_bits, one)?;
        let minus = self.builder.binary(BinOp::Sub, odd_bits, one)?;
        // Step one ulp toward the exact value: toward +inf for a positive encoding, toward
        // -inf for a negative one, with the two directions swapped for negative values.
        let toward_positive = self.builder.select(negative, minus, plus)?;
        let toward_negative = self.builder.select(negative, plus, minus)?;
        let step = self
            .builder
            .select(lo_negative, toward_negative, toward_positive)?;

        let mut adjust = odd_lsb_even;
        adjust = self.builder.binary(BinOp::And, adjust, finite)?;
        adjust = self.builder.binary(BinOp::And, adjust, hi_is_f32)?;
        adjust = self.builder.binary(BinOp::And, adjust, lo_nonzero)?;
        let selected = self.builder.select(adjust, step, odd_bits)?;
        let selected = self.builder.select(overflow, overflow_bits, selected)?;
        let sum = self.builder.bitcast(selected, Type::F32)?;
        self.bf_fix_f32(sum)
    }

    /// acc + (a0*b0 + a1*b1) with BFDOT's unfused, round-to-odd evaluation order.
    fn bf_dot_add(
        &mut self,
        acc: ValueId,
        source: ValueId,
        n_word: u8,
        multiplier: ValueId,
        m_word: u8,
    ) -> Result<ValueId, LowerError> {
        let (a0, a1) = self.bf_word(source, n_word)?;
        let (b0, b1) = self.bf_word(multiplier, m_word)?;
        let p0 = self.bf_mul(a0, b0)?;
        let p1 = self.bf_mul(a1, b1)?;
        let pair = self.bf_add_odd(p0, p1)?;
        self.bf_add_odd(acc, pair)
    }

    /// Writes an all-ones/all-zeros compare mask into the low lane of V`reg`.
    fn write_mask(
        &mut self,
        reg: Reg,
        is_double: bool,
        condition: ValueId,
    ) -> Result<(), LowerError> {
        let ty = fp_ty(is_double);
        let all_ones = if is_double {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        };
        let ones = self.builder.constant_float(ty, all_ones)?;
        let zeros = self.builder.constant_float(ty, 0)?;
        let mask = self.builder.select(condition, ones, zeros)?;
        self.fp_write(reg, is_double, mask)
    }

    /// Writes an all-ones/all-zeros halfword mask into V`reg`.
    fn write_half_mask(&mut self, reg: Reg, condition: ValueId) -> Result<(), LowerError> {
        let ones = self.konst(Type::I16, 0xffff)?;
        let zeros = self.konst(Type::I16, 0)?;
        let mask = self.builder.select(condition, ones, zeros)?;
        let container = self.builder.cast(CastOp::Zext, mask, Type::I128)?;
        self.write_v(reg, container)
    }

    /// Writes an `i128` value to V`reg` (lazily inside a loop, see [Self::write_key]).
    fn write_v(&mut self, reg: Reg, value: ValueId) -> Result<(), LowerError> {
        self.write_key(StateKey::V(reg), value)
    }

    /// Reads V`reg` as a packed floating-point vector of type `ty`.
    fn packed_read(&mut self, reg: Reg, ty: Type) -> Result<ValueId, LowerError> {
        let bits = self.read_v(reg)?;
        Ok(self.builder.bitcast(bits, ty)?)
    }

    /// Writes a packed value into V`reg`, replacing the whole 128-bit container.
    fn packed_write(&mut self, reg: Reg, value: ValueId) -> Result<(), LowerError> {
        let bits = self.builder.bitcast(value, Type::I128)?;
        self.write_v(reg, bits)
    }

    fn read_sp(&mut self, is_64: bool) -> Result<ValueId, LowerError> {
        let value = match self.env.get(StateKey::Sp) {
            Some(value) => value,
            None => self.builder.get_state(StateKey::Sp)?,
        };
        if is_64 {
            Ok(value)
        } else {
            Ok(self.builder.cast(CastOp::Trunc, value, Type::I32)?)
        }
    }

    fn read_nzcv(&mut self) -> Result<ValueId, LowerError> {
        match self.env.nzcv {
            Some(value) => Ok(value),
            None => Ok(self.builder.get_state(StateKey::Nzcv)?),
        }
    }

    fn write_gpr(&mut self, reg: Reg, value: ValueId, is_64: bool) -> Result<(), LowerError> {
        if reg >= 31 {
            return Ok(());
        }
        let committed = self.commit_width(value, is_64)?;
        self.write_key(StateKey::Reg(reg), committed)
    }

    fn write_gpr_or_sp(&mut self, reg: Reg, value: ValueId, is_64: bool) -> Result<(), LowerError> {
        if reg >= 31 {
            self.write_sp(value, is_64)
        } else {
            self.write_gpr(reg, value, is_64)
        }
    }

    fn write_sp(&mut self, value: ValueId, is_64: bool) -> Result<(), LowerError> {
        let committed = self.commit_width(value, is_64)?;
        self.write_key(StateKey::Sp, committed)
    }

    fn commit_width(&mut self, value: ValueId, is_64: bool) -> Result<ValueId, LowerError> {
        if is_64 {
            Ok(value)
        } else {
            Ok(self.builder.cast(CastOp::Zext, value, Type::I64)?)
        }
    }

    fn write_link_register(&mut self, value: u64) -> Result<(), LowerError> {
        let link = self.konst(Type::I64, value as u128)?;
        self.write_key(StateKey::Reg(30), link)?;
        Ok(())
    }

    fn commit_nzcv(&mut self, value: ValueId) -> Result<(), LowerError> {
        self.builder.set_state(StateKey::Nzcv, value)?;
        self.env.set(StateKey::Nzcv, value);
        Ok(())
    }

    // ----- arithmetic helpers -----

    fn add_sub(&mut self, op: AddSubOp, lhs: ValueId, rhs: ValueId) -> Result<ValueId, LowerError> {
        let binary = if op.is_sub() { BinOp::Sub } else { BinOp::Add };
        let result = self.builder.binary(binary, lhs, rhs)?;
        if op.sets_flags() {
            let flag_op = if op.is_sub() {
                FlagBinOp::Sub
            } else {
                FlagBinOp::Add
            };
            let carry = if op.is_sub() {
                Some(self.konst(Type::I1, 1)?)
            } else {
                None
            };
            let flags = self.builder.nzcv_from_bin(flag_op, lhs, rhs, carry)?;
            self.commit_nzcv(flags)?;
        }
        Ok(result)
    }

    fn set_logic_flags(&mut self, value: ValueId) -> Result<(), LowerError> {
        let flags = self.builder.nzcv_from_logic(value)?;
        self.commit_nzcv(flags)
    }

    fn apply_shift(
        &mut self,
        value: ValueId,
        shift: rox_a64::Shift,
        is_64: bool,
    ) -> Result<ValueId, LowerError> {
        if shift.amount == 0 && shift.kind == ShiftType::Lsl {
            return Ok(value);
        }
        let amount = self.konst(width_ty(is_64), shift.amount as u128)?;
        let op = match shift.kind {
            ShiftType::Lsl => ShiftOp::Shl,
            ShiftType::Lsr => ShiftOp::Lshr,
            ShiftType::Asr => ShiftOp::Ashr,
            ShiftType::Ror => {
                return Ok(self.builder.rotate(RotateOp::Rotr, value, amount)?);
            }
        };
        Ok(self.builder.shift(op, value, amount)?)
    }
}

// ---------------------------------------------------------------------------
// Internal lowering machinery
// ---------------------------------------------------------------------------

/// Internal error: an IR failure, an unsupported instruction or a violated lifter invariant.
enum LowerError {
    Decode,
    Unsupported(&'static str),
    Ir(IrError),
    Internal(&'static str),
}

impl From<IrError> for LowerError {
    fn from(error: IrError) -> Self {
        LowerError::Ir(error)
    }
}

/// How an instruction ended.
enum Lowered {
    Continue,
    Term(Term),
}

/// A lowered control transfer, before blocks/state maps are materialised.
enum Term {
    /// Unconditional direct branch.
    Branch { target: u64 },
    /// Conditional direct branch; the taken PC is target, the false edge is the next PC.
    Cond { cond: ValueId, target: u64 },
    /// A direct call: a dispatch exit to the callee PC with the link register already written.
    Call { target: u64 },
    /// A block-ending stop with no static continuation.
    Stop(StopKind),
    /// An exit with a known resume PC but no CFG edge (SVC).
    Exit { next: u64 },
    /// The instruction cap; the next PC may be another block in the region.
    Cap { next: u64 },
}

/// Per-key SSA view of guest state for the block under construction.
#[derive(Clone)]
struct StateEnv {
    regs: [Option<ValueId>; 31],
    sp: Option<ValueId>,
    nzcv: Option<ValueId>,
    /// The 128-bit values currently held for v0..v31.
    v: [Option<ValueId>; 32],
}

impl StateEnv {
    const fn new() -> Self {
        StateEnv {
            regs: [None; 31],
            sp: None,
            nzcv: None,
            v: [None; 32],
        }
    }

    fn get(&self, key: StateKey) -> Option<ValueId> {
        match key {
            StateKey::Reg(reg) => self.regs.get(reg as usize).copied().flatten(),
            StateKey::Sp => self.sp,
            StateKey::Nzcv => self.nzcv,
            StateKey::V(reg) => self.v.get(reg as usize).copied().flatten(),
            _ => None,
        }
    }

    fn set(&mut self, key: StateKey, value: ValueId) {
        match key {
            StateKey::Reg(reg) if (reg as usize) < self.regs.len() => {
                self.regs[reg as usize] = Some(value);
            }
            StateKey::Sp => self.sp = Some(value),
            StateKey::Nzcv => self.nzcv = Some(value),
            StateKey::V(reg) if (reg as usize) < self.v.len() => {
                self.v[reg as usize] = Some(value);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// The [`VectorLane`] a 2-bit A64 SIMD `size` field selects.
/// One Advanced SIMD instruction that T2 lifts, decoded from its raw word.
///
/// The rox-a64 decoder has no structured variants for the SIMD data-processing space, so the
/// lifter decodes the encodings it executes itself. Both the lowering and the guest-state
/// read/write analysis use this one decoder, so a lifted instruction can never be missing from
/// the region's live-out set.
/// The three by-element multiply forms (A64 `MUL`, `MLA` and `MLS` (by element)).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MulElementKind {
    /// `Vd = Vn * Vm[Ts]`.
    Mul,
    /// `Vd = Vd + Vn * Vm[Ts]`.
    Mla,
    /// `Vd = Vd - Vn * Vm[Ts]`.
    Mls,
}

/// The three-same bitwise forms whose second operand, or the destination, takes part in a
/// select or an inversion (A64 `BIC`/`ORN`/`BSL`/`BIT`/`BIF`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BitwiseKind {
    /// `Vd = Vn & ~Vm`.
    Bic,
    /// `Vd = Vn | ~Vm`.
    Orn,
    /// `Vd = Vd ? Vn : Vm` (bit select).
    Bsl,
    /// `Vd = Vn ? Vm : Vd` (bit insert if true).
    Bit,
    /// `Vd = Vn ? Vd : Vm` (bit insert if false).
    Bif,
}

enum SimdLift {
    /// BIC/ORN/BSL/BIT/BIF, the three-same forms that invert or select with the destination.
    Bitwise3 {
        kind: BitwiseKind,
        q: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// ADDP/SMAXP/UMAXP/SMINP/UMINP: adjacent lanes of each source are reduced pairwise.
    Pairwise {
        op: VectorPairwiseOp,
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// The lane-wise three-same arithmetic and the bitwise forms: ADD, SUB, MUL, the
    /// signed/unsigned minimum/maximum, absolute difference, saturating add/subtract, halving
    /// add/subtract, and AND/ORR/EOR.
    Binary {
        op: VectorBinOp,
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// SABA/UABA: add the absolute difference of the two sources to the destination.
    AbdAccumulate {
        signed: bool,
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// ADDV/SMAXV/UMAXV/SMINV/UMINV: reduce every live lane to one scalar lane.
    Reduce {
        op: VectorReduceOp,
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rd: Reg,
    },
    /// MUL/MLA/MLS (by element): multiply every lane by one element of the second source.
    MulElement {
        kind: MulElementKind,
        lane: VectorLane,
        index: u8,
        q: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// MOVI/MVNI with a modified immediate, already expanded to 128 bits.
    Immediate { q: bool, value: u128, rd: Reg },
    /// ORR/BIC with a modified immediate: `Vd = Vd | mask` (ORR) or `Vd = Vd & ~mask` (BIC).
    BitwiseImmediate {
        q: bool,
        invert: bool,
        mask: u128,
        rd: Reg,
    },
    /// DUP (general).
    Broadcast {
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rd: Reg,
    },
    /// DUP (element): one lane of the source V register replicated.
    DupElement {
        lane: VectorLane,
        index: u8,
        q: bool,
        rn: Reg,
        rd: Reg,
    },
    /// CMEQ/CMGT/CMGE/CMLE/CMLT/CMHI/CMHS with a register second operand.
    Compare {
        pred: CmpPred,
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// CMTST: set a lane when the bitwise AND of the two sources is nonzero there.
    TestBits {
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// SMULL/SMULL2/UMULL/UMULL2: a widening lane-wise multiply, low or high source half.
    /// With `accumulate`, SMLAL/UMLAL (`Some(false)`) or SMLSL/UMLSL (`Some(true)`): the wide
    /// products are added to (subtracted from) the destination's wide lanes.
    MulLong {
        lane: VectorLane,
        high: bool,
        signed: bool,
        accumulate: Option<bool>,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// CMEQ/CMGT/CMGE/CMLE/CMLT against the constant zero.
    CompareZero {
        pred: CmpPred,
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rd: Reg,
    },
    /// UMOV/SMOV: one lane to a GPR, zero- or sign-extended.
    LaneToGpr {
        lane: VectorLane,
        index: u8,
        signed: bool,
        q: bool,
        rn: Reg,
        rd: Reg,
    },
    /// CNT: the population count of every byte lane.
    PopCount { q: bool, rn: Reg, rd: Reg },
    /// DUP (element, scalar) / `MOV Bd/Hd/Sd/Dd, Vn.T[i]`: one lane into the low bits of a V
    /// register, the rest zeroed.
    ScalarDupElement {
        lane: VectorLane,
        index: u8,
        rn: Reg,
        rd: Reg,
    },
    /// INS (general): a GPR into one lane.
    InsertGeneral {
        lane: VectorLane,
        index: u8,
        q: bool,
        rn: Reg,
        rd: Reg,
    },
    /// INS (element): one V lane into another V lane.
    InsertElement {
        lane: VectorLane,
        dst: u8,
        src: u8,
        q: bool,
        rn: Reg,
        rd: Reg,
    },
    /// TBL/TBX: byte table lookup over one to four consecutive registers.
    Table {
        q: bool,
        extend: bool,
        count: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// EXT: byte-granular alignment of two containers.
    Ext {
        q: bool,
        imm: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// ZIP/UZP/TRN.
    Permute {
        op: VectorPermuteOp,
        lane: VectorLane,
        q: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// SHLL/SSHLL/USHLL: widen every lane of one 64-bit source half and shift left.
    ShiftLong {
        lane: VectorLane,
        high: bool,
        signed: bool,
        amount: u8,
        rn: Reg,
        rd: Reg,
    },
    /// SHRN/SHRN2/RSHRN/RSHRN2: shift wide lanes right and narrow them into one destination
    /// half. `lane` is the *destination* lane; the source lanes are twice as wide.
    NarrowShift {
        lane: VectorLane,
        q: bool,
        round: bool,
        shift: u8,
        rn: Reg,
        rd: Reg,
    },
    /// SSHL/USHL: shift every lane by a signed byte from the second source.
    ShiftReg {
        lane: VectorLane,
        q: bool,
        signed: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// SHL/USHR/SSHR/SRI, and with `accumulate` SSRA/USRA (the shifted lanes added to the
    /// destination's).
    ShiftImm {
        op: VectorShiftOp,
        lane: VectorLane,
        q: bool,
        accumulate: bool,
        amount: u8,
        rn: Reg,
        rd: Reg,
    },
    /// LD1/ST1 (multiple structures): one to four consecutive registers, each a whole
    /// 8- or 16-byte access, with optional post-index.
    StructMultiple {
        q: bool,
        load: bool,
        count: u8,
        /// Element size in bytes for the interleaved LD2/LD3/LD4/ST2/ST3/ST4 forms, whose
        /// `count` registers each take every `count`-th element; `None` for the consecutive LD1/
        /// ST1 layout.
        interleave: Option<u8>,
        rt: Reg,
        rn: Reg,
        rm: Reg,
        /// The A64 post-index bit (bit 23). With `rm == 0` it distinguishes "no writeback"
        /// from "post-index by X0", matching the interpreter's rule.
        post_index: bool,
    },
    /// LD1R: load one element and replicate it across the destination register.
    LoadReplicate {
        lane: VectorLane,
        q: bool,
        rt: Reg,
        rn: Reg,
        /// Post-index register: 31 for the implied element-size increment, otherwise the
        /// register added to the base.
        rm: Reg,
        /// The A64 post-index bit (bit 23).
        post_index: bool,
    },
    /// LD1/ST1 (single structure): one lane of one register, with optional post-index.
    StructSingle {
        q: bool,
        load: bool,
        lane: VectorLane,
        index: u8,
        rt: Reg,
        rn: Reg,
        rm: Reg,
    },
    /// MLA/MLS over 8-, 16- or 32-bit lanes.
    MulAdd {
        lane: VectorLane,
        q: bool,
        subtract: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// FADD/FSUB/FMUL/FMULX/FDIV/FMAX/FMIN/FMAXNM/FMINNM over the packed lanes.
    FpBinary {
        op: FpBinaryOp,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// FMLA/FMLS: a fused multiply-add into the destination register.
    FpFma {
        op: FpFmaOp,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// FABS/FNEG/FSQRT over the packed lanes.
    FpUnary {
        op: FpUnaryOp,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// A scalar floating-point two-register miscellaneous form that arrives as a raw
    /// `Op::Simd` word (the scalar FRECPE/FRSQRTE/FRECPX encodings share the Advanced SIMD
    /// space). The scalar write zeroes the rest of the V container.
    FpScalarUnary {
        op: FpUnaryOp,
        is_double: bool,
        rn: Reg,
        rd: Reg,
    },
    /// FADDP (vector): adjacent pairs of each source, concatenated into the destination.
    FpPairwiseAdd {
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// FADDP (scalar): the sum of the two lanes of the one source.
    FpScalarPairwiseAdd { is_double: bool, rn: Reg, rd: Reg },
    /// FABD (vector): `|Vn - Vm|` in every active lane.
    FpAbd {
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// FABD (scalar).
    FpScalarAbd {
        is_double: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// FRECPS/FRSQRTS: the fused reciprocal step `2 - a*b`, or `(3 - a*b)/2`.
    FpRecipStep {
        rsqrt: bool,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// FCVTL2/FCVTN2: the high-half widening or narrowing conversion.
    FpConvertHigh { widen: bool, rn: Reg, rd: Reg },
    /// FCVTXN/FCVTXN2: narrowing with round-to-odd, with Q selecting the destination half.
    FpConvertOdd { q: bool, rn: Reg, rd: Reg },
    /// A non-truncating conversion: round to integral first, then convert to an integer.
    FpConvertRounded {
        round: FpUnaryOp,
        unsigned: bool,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// A scalar non-truncating conversion that arrives as a raw `Op::Simd` word; the integer
    /// result lands in V`rd`.
    FpScalarConvertRounded {
        round: Option<FpUnaryOp>,
        unsigned: bool,
        is_double: bool,
        rn: Reg,
        rd: Reg,
    },
    /// A scalar three-same binary form that arrives as a raw `Op::Simd` word (FMULX and the
    /// two reciprocal steps).
    FpScalarBinary {
        op: FpBinaryOp,
        is_double: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// A scalar FMUL/FMULX reading one indexed lane of the second source.
    FpScalarBinaryIndexed {
        op: FpBinaryOp,
        is_double: bool,
        index: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// The scalar FRECPS/FRSQRTS fused step `2 - a*b` or `(3 - a*b)/2`.
    FpScalarRecipStep {
        rsqrt: bool,
        is_double: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// A scalar FMLA/FMLS reading one indexed lane of the second source.
    FpScalarFmaIndexed {
        op: FpFmaOp,
        is_double: bool,
        index: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// A scalar FCMEQ/FCMGT/FCMGE/FACGE/FACGT producing a lane mask.
    FpScalarCmp {
        pred: FpCmpPred,
        absolute: bool,
        is_double: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// A scalar FCMEQ/FCMGT/FCMGE/FCMLE/FCMLT against `#0.0`.
    FpScalarCmpZero {
        pred: FpCmpPred,
        is_double: bool,
        rn: Reg,
        rd: Reg,
    },
    /// The scalar FCVTXN `Sd, Dn` round-to-odd narrowing.
    FpScalarConvertOdd { rn: Reg, rd: Reg },
    /// A scalar fixed-point VCVT that arrives as a raw `Op::Simd` word: SCVTF/UCVTF (GPR
    /// source, FP destination) or FCVTZS/FCVTZU (FP source, GPR destination), with a `#fbits`
    /// scale.
    FpScalarFixedConvert {
        op: FpConvertOp,
        fbits: u8,
        is_double: bool,
        is_64: bool,
        rn: Reg,
        rd: Reg,
    },
    /// Fixed-point VCVT: SCVTF/UCVTF/FCVTZS/FCVTZU with a `#fbits` scale.
    FpFixedConvert {
        op: FpConvertOp,
        fbits: u8,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// FCMEQ/FCMGE/FCMGT/FACGE/FACGT: a lane mask in the destination register.
    FpCmp {
        pred: FpCmpPred,
        absolute: bool,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// FCMEQ/FCMGT/FCMGE/FCMLE/FCMLT against #0.0.
    FpCmpZero {
        pred: FpCmpPred,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// SCVTF/UCVTF/FCVTZS/FCVTZU/FCVTL/FCVTN.
    FpConvert {
        op: FpConvertOp,
        lane: VectorLane,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// A scalar binary16 binary form that arrives as a raw `Op::Simd` word (FDIV; the
    /// add/subtract/multiply encodings decode as `Op::FpBinary` instead).
    FpScalarHalfBinary {
        op: FpBinaryOp,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// A scalar binary16 unary form (`FABS`, `FNEG`, `FSQRT`).
    FpScalarHalfUnary { op: FpUnaryOp, rn: Reg, rd: Reg },
    /// `FCVT` between binary16 and binary32/binary64.
    ///
    /// `widen` selects binary16 -> binary32 (`to_double` then widens that to binary64,
    /// which is exact); the narrowing direction goes through the round-to-odd binary64 ->
    /// binary32 step when `to_double` names a binary64 source, which makes the pair a
    /// correctly rounded binary64 -> binary16 conversion.
    FpScalarHalfConvert {
        widen: bool,
        to_double: bool,
        rn: Reg,
        rd: Reg,
    },
    /// `FMOV Hd, #imm`.
    FpScalarHalfImm { bits: u16, rd: Reg },
    /// `FMOV Hd, Hn`.
    FpScalarHalfMov { rn: Reg, rd: Reg },
    /// `FMOV Hd, Wn` (`wide = false`) or `FMOV Hd, Xn` (`wide = true`): the low 16 bits
    /// of a GPR into a binary16 register.
    FpScalarHalfFromGpr { wide: bool, rn: Reg, rd: Reg },
    /// `FMOV Wd, Hn` (`wide = false`) or `FMOV Xd, Hn` (`wide = true`): the zero-extended
    /// binary16 lane into a GPR.
    FpScalarHalfToGpr { wide: bool, rn: Reg, rd: Reg },
    /// `BFCVT Hd, Sn`: binary32 to BFloat16, round to nearest even.
    FpScalarBf16Convert { rn: Reg, rd: Reg },
    /// `BFCVTN`/`BFCVTN2`: four binary32 lanes to four BFloat16 lanes, with `Q` selecting the
    /// destination half and zeroing the other half for `Q = 0`.
    FpBf16Convert { high: bool, rn: Reg, rd: Reg },
    /// `BFDOT`: unfused BFloat16 pair dot product into binary32 lanes.
    BfDot {
        q: bool,
        index: Option<u8>,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// `BFMMLA`: 2x4 by 4x2 BFloat16 matrix multiply-accumulate into binary32 lanes.
    BfMmla { rn: Reg, rm: Reg, rd: Reg },
    /// `FCVTL`/`FCVTN` between binary16 and binary32 lanes, with `Q` selecting the half.
    FpConvertHalf {
        widen: bool,
        high: bool,
        rn: Reg,
        rd: Reg,
    },
    /// Packed `FMIN`/`FMAX`/`FMINNM`/`FMAXNM`, lowered one lane at a time through the
    /// scalar half form so every lane keeps the half-encoding NaN and zero rules.
    FpHalfMinMax {
        op: FpBinaryOp,
        lanes: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// Scalar `FCMEQ`/`FCMGE`/`FCMGT`/`FACGE`/`FACGT`.
    FpScalarHalfCmp {
        pred: FpCmpPred,
        absolute: bool,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// Scalar `FCMGT`/`FCMGE`/`FCMEQ`/`FCMLE`/`FCMLT` against `#0.0`.
    FpScalarHalfCmpZero { pred: FpCmpPred, rn: Reg, rd: Reg },
    /// Packed binary16 compare, one lane at a time.
    FpHalfCmp {
        pred: FpCmpPred,
        absolute: bool,
        lanes: u8,
        rn: Reg,
        rm: Reg,
        rd: Reg,
    },
    /// Packed binary16 compare against zero, one lane at a time.
    FpHalfCmpZero {
        pred: FpCmpPred,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// Scalar `FADDP` of the two half lanes of one V register.
    FpScalarHalfPairwiseAdd { rn: Reg, rd: Reg },
    /// Scalar `FABD`.
    FpScalarHalfAbd { rn: Reg, rm: Reg, rd: Reg },
    /// Packed `FRINT*`, lowered one lane at a time.
    FpHalfRound {
        op: FpUnaryOp,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// Scalar half-to-integer `FCVT` with an optional round-to-integral step.
    FpScalarHalfToInt {
        round: Option<FpUnaryOp>,
        unsigned: bool,
        is_64: bool,
        rn: Reg,
        rd: Reg,
    },
    /// Packed half-to-16-bit-integer `FCVT`, including the 16-bit saturation the packed
    /// destination needs.
    FpHalfToInt {
        round: Option<FpUnaryOp>,
        unsigned: bool,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// Scalar signed/unsigned integer to half `SCVTF`/`UCVTF`.
    FpScalarHalfFromInt {
        unsigned: bool,
        is_64: bool,
        rn: Reg,
        rd: Reg,
    },
    /// Packed 16-bit integer to half `SCVTF`/`UCVTF`.
    FpHalfFromInt {
        unsigned: bool,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// Scalar fixed-point `SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU` with a `#fbits` scale.
    FpScalarHalfFixed {
        op: FpConvertOp,
        fbits: u8,
        is_64: bool,
        rn: Reg,
        rd: Reg,
    },
    /// Packed fixed-point half conversion with a `#fbits` scale; the integer lanes are 16 bits.
    FpHalfFixed {
        op: FpConvertOp,
        fbits: u8,
        lanes: u8,
        rn: Reg,
        rd: Reg,
    },
    /// Move one half lane of a V register to a scalar half register (the `MOV (scalar)` /
    /// `FMOV Hd, Vn.H[i]` lane transfer).
    FpHalfMovLane { index: u8, rn: Reg, rd: Reg },
}

/// Decodes the Advanced SIMD integer families T2 executes, or None for everything else.
///
/// The families and their encodings are:
///
/// | family | shape |
/// |---|---|
/// | three-same ADD/SUB | 0 Q U 01110 size 1 Rm 10000 Rn Rd |
/// | three-same AND/ORR/EOR | 0 Q U 01110 00 1 Rm 00011 Rn Rd |
/// | MOVI/MVNI, ORR/BIC (modified immediate) | 0 Q op 0 1111 0000 0 abc cmode 0 1 defgh Rd |
/// | DUP (general) | 0 Q 0 01110000 imm5 0 001 Rn Rd |
/// | CMEQ/CMGT/CMGE/CMLE/CMLT #0 | 0 Q U 01110 size 10000 opcode 10 Rn Rd |
/// | UMOV/SMOV | 0 Q 0 01110000 imm5 0 001111/001011 Rn Rd |
/// | INS (general) | 0 Q 0 01110000 imm5 0 000111 Rn Rd |
/// | INS (element) | 0 Q 1 01110000 0 0 imm5 0 imm4 1 Rn Rd |
/// | EXT | 0 Q 101110 0 00 0 Rm 0 imm4 0 Rn Rd |
/// | ZIP/UZP/TRN | 0 Q 0 01110 size 0 Rm opcode 1 Rn Rd |
/// | SHL/USHR/SSHR/SRI | 0 Q U 01111 0 immh immb opcode 1 Rn Rd |
/// | SHRN/RSHRN | 0 Q 0 01111 0 immh immb 10000/10001 1 Rn Rd |
/// | MLA/MLS | 0 Q U 01110 size 1 Rm 10010 1 Rn Rd |
///
/// Anything not named here - FP arithmetic, structure loads, the remaining widening/narrowing,
/// saturating forms, crypto and SVE - returns None and stays in T0.
fn decode_simd(word: u32) -> Option<SimdLift> {
    if let Some(lift) = decode_simd_fp(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_fp_fixed(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_ld1r(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_struct_single(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_struct_multiple(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_lane_to_gpr(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_insert_general(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_insert_element(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_table(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_ext(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_permute(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_shift_long(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_shll(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_shrn(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_shift_imm(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_shift_reg(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_mul_add(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_mul_element(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_reduce(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_pairwise(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_three_reg_diff(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_three_same(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_cmp_reg(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_modified_immediate(word) {
        return Some(lift);
    }
    if (word & 0xBFFF_FC00) == 0x0E20_5800 {
        // CNT Vd.8B/16B, Vn (size must be 00).
        return Some(SimdLift::PopCount {
            q: word & (1 << 30) != 0,
            rn: ((word >> 5) & 0x1f) as Reg,
            rd: (word & 0x1f) as Reg,
        });
    }
    if let Some(lift) = decode_simd_scalar_dup_element(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_dup_element(word) {
        return Some(lift);
    }
    if let Some(lift) = decode_simd_dup(word) {
        return Some(lift);
    }
    decode_simd_cmp_zero(word)
}

/// Decodes CASP/CASPA/CASPL/CASPAL, which rox-a64's decoder leaves unallocated.
///
/// The pair compare-and-swap encoding is `0 0 1 0 0 0 1 0 0 0 Rs 1 1 1 1 1 Rn Rt` for the
/// 32-bit form and the same word with bit 30 set for the 64-bit form; bits 22 and 15 are the
/// acquire and release attributes. The operation is expressed through the existing
/// [`Op::Atomic`] shape so the rest of the lifter (state access, lowering, disassembly name)
/// handles it like CAS.
fn decode_casp(word: u32) -> Option<Op> {
    let key = word & 0xFFE0_FC00;
    let size = match key {
        0x0820_7C00 | 0x0860_7C00 | 0x0820_FC00 | 0x0860_FC00 => 4,
        0x4820_7C00 | 0x4860_7C00 | 0x4820_FC00 | 0x4860_FC00 => 8,
        _ => return None,
    };
    Some(Op::Atomic {
        rs: ((word >> 16) & 31) as Reg,
        rt: (word & 31) as Reg,
        rn: ((word >> 5) & 31) as Reg,
        size,
        op: AtomicOp::Casp,
        acquire: word & 0x0040_0000 != 0,
        release: word & 0x0000_8000 != 0,
    })
}

/// The lane size and index encoded by an `imm5` field, when it is a valid one.
///
/// `imm5` has exactly one set bit for the element size (bit 0 = B, 1 = H, 2 = S, 3 = D) and the
/// remaining high bits are the lane index, so the trailing-zero count picks the size and the
/// shifted field picks the index. `None` means the field is not a lane encoding.
fn imm5_lane(imm5: u32) -> Option<(VectorLane, u8)> {
    if imm5 == 0 {
        return None;
    }
    let tz = imm5.trailing_zeros();
    if tz >= 4 {
        return None;
    }
    let lane = match tz {
        0 => VectorLane::B,
        1 => VectorLane::H,
        2 => VectorLane::S,
        _ => VectorLane::D,
    };
    let index = imm5 >> (tz + 1);
    if index >= u32::from(lane.lanes()) {
        return None;
    }
    Some((lane, index as u8))
}

/// Whether a lane index is inside the architectural container selected by `q`.
const fn lane_in_container(lane: VectorLane, index: u8, q: bool) -> bool {
    let lanes = if q { lane.lanes() } else { lane.lanes() / 2 };
    (index as u16) < lanes
}

/// LD1/ST1 (multiple structures): `0 Q 001100 L ... opcode size Rn Rt`.
///
/// The opcode selects the register count: 7 is one register, 0xa two, 0x6 three and 0x2 four
/// (the consecutive, non-interleaved "LD1" layout). LD2/LD3/LD4 and the interleaved store forms
/// occupy the other opcodes and stay in T0. `size` is only a validity constraint here: a
/// structure access moves whole 8- or 16-byte registers whatever the element size is.
fn decode_simd_struct_multiple(word: u32) -> Option<SimdLift> {
    if (word & 0xBF20_0000) != 0x0C00_0000 {
        return None;
    }
    let size = (word >> 10) & 0x3;
    let q = word & (1 << 30) != 0;
    let (count, interleave) = match (word >> 12) & 0xf {
        0x7 => (1, None),
        0xa => (2, None),
        0x6 => (3, None),
        0x2 => (4, None),
        // LD4/ST4, LD3/ST3, LD2/ST2: interleaved elements of `8 << size` bits. A 64-bit element
        // needs the 128-bit form (`.1d` structures are reserved).
        0x0 if size != 3 || q => (4, Some(1u8 << size)),
        0x4 if size != 3 || q => (3, Some(1u8 << size)),
        0x8 if size != 3 || q => (2, Some(1u8 << size)),
        _ => return None,
    };
    // LD1/ST1 with 64-bit elements (`.1d`/`.2d`, one to four registers) are valid and move
    // whole registers like every other non-interleaved form.
    Some(SimdLift::StructMultiple {
        q,
        load: word & (1 << 22) != 0,
        count,
        interleave,
        rt: (word & 0x1f) as Reg,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        post_index: word & (1 << 23) != 0,
    })
}

/// LD1/ST1 (single structure): `0 Q 0011010 L R 00000 index/size Rn Rt`.
///
/// `shape` and the index bits name one lane of one register. LD1R (`R = 1`) is not lifted and
/// stays in T0. The index and size rules are exactly the interpreter's, including refusing a
/// size/index combination that does not name a lane.
fn decode_simd_struct_single(word: u32) -> Option<SimdLift> {
    if (word & 0xBF20_0000) != 0x0D00_0000 {
        return None;
    }
    // A post-index by X0 (bit 23 set, Rm = 0) is architecturally a register post-index; it is
    // rare enough to leave to the interpreter.
    if word & (1 << 23) != 0 && (word >> 16) & 0x1f == 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let imm = (word >> 10) & 0xf;
    let shape = (word >> 14) & 0x3;
    let bit10 = word & 0x400 != 0;
    let (lane, index) = match shape {
        0 => {
            if imm & 0x8 != 0 {
                return None;
            }
            (VectorLane::B, (u32::from(q) << 3) | imm)
        }
        1 => {
            if imm & 0x9 != 0 {
                return None;
            }
            (VectorLane::H, (u32::from(q) << 2) | (imm >> 1))
        }
        2 if !bit10 => {
            if imm & 0xb != 0 {
                return None;
            }
            (VectorLane::S, (u32::from(q) << 1) | (imm >> 2))
        }
        2 => {
            if imm != 1 {
                return None;
            }
            (VectorLane::D, u32::from(q))
        }
        _ => return None,
    };
    Some(SimdLift::StructSingle {
        q,
        load: word & (1 << 22) != 0,
        lane,
        index: index as u8,
        rt: (word & 0x1f) as Reg,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
    })
}

/// The UMOV (zero-extend) and SMOV (sign-extend) lane-to-GPR forms.
///
/// The encoding is `0 Q 0 01110000 imm5 0 0 0 1 1 1 Rn Rd`; bits 15:10 select UMOV (`001111`)
/// or SMOV (`001011`). `Q` here selects the destination width as well as the source container:
/// UMOV is 32-bit for B/H/S and 64-bit only for D with Q = 1, while SMOV is 32-bit for B/H and
/// 64-bit for B/H/S with Q = 1. The lane index must be inside the selected container.
fn decode_simd_lane_to_gpr(word: u32) -> Option<SimdLift> {
    if (word & 0xBFE0_0000) != 0x0E00_0000 {
        return None;
    }
    let sel = (word >> 10) & 0x3f;
    let signed = match sel {
        0x0f => false,
        0x0b => true,
        _ => return None,
    };
    let q = word & (1 << 30) != 0;
    let (lane, index) = imm5_lane((word >> 16) & 0x1f)?;
    // The lane index always addresses the full 128-bit vector, whatever Q says: Q selects the
    // *destination* width (W for 0, X for 1) and the legal lane sizes, not the source container.
    // That is why `UMOV Wd, Vn.S[3]` (word 0x0e1c3c01) is valid even though Q = 0.
    if u16::from(index) >= lane.lanes() {
        return None;
    }
    match (signed, lane) {
        // SMOV has no 64-bit source element.
        (true, VectorLane::D) => return None,
        // SMOV Xd from S needs Q = 1; the Wd form does not exist.
        (true, VectorLane::S) if !q => return None,
        // UMOV Wd exists for B/H/S (Q = 0) and Xd only for D (Q = 1).
        (false, VectorLane::D) if !q => return None,
        (false, _) if q && lane != VectorLane::D => return None,
        _ => {}
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    Some(SimdLift::LaneToGpr {
        lane,
        index,
        signed,
        q,
        rn,
        rd,
    })
}

/// DUP (element, scalar): `01 0 11110000 imm5 0 0000 1 Rn Rd`.
fn decode_simd_scalar_dup_element(word: u32) -> Option<SimdLift> {
    if (word & 0xFFE0_FC00) != 0x5E00_0400 {
        return None;
    }
    let (lane, index) = imm5_lane((word >> 16) & 0x1f)?;
    if u16::from(index) >= lane.lanes() {
        return None;
    }
    Some(SimdLift::ScalarDupElement {
        lane,
        index,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// INS (general): `0 Q 0 01110000 imm5 0 0 0 1 1 1 Rn Rd` with bits 15:10 = `000111`.
fn decode_simd_insert_general(word: u32) -> Option<SimdLift> {
    if (word & 0xBFE0_FC00) != 0x0E00_1C00 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let (lane, index) = imm5_lane((word >> 16) & 0x1f)?;
    if !lane_in_container(lane, index, q) {
        return None;
    }
    if lane == VectorLane::D && !q {
        return None;
    }
    Some(SimdLift::InsertGeneral {
        lane,
        index,
        q,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// INS (element): `0 Q 1 01110000 0 0 imm5 0 imm4 1 Rn Rd`.
///
/// `imm5` names the destination lane and the element size, and `imm4` names the source lane at
/// the same size. Both indices must be inside the container selected by `Q`. The family mask
/// checks only the fixed bit 15 = 0 and bit 10 = 1; `imm4` occupies bits 14:11.
fn decode_simd_insert_element(word: u32) -> Option<SimdLift> {
    if (word & 0xBFE0_8400) != 0x2E00_0400 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let imm5 = (word >> 16) & 0x1f;
    let (lane, dst) = imm5_lane(imm5)?;
    if lane == VectorLane::D && !q {
        return None;
    }
    if !lane_in_container(lane, dst, q) {
        return None;
    }
    let tz = imm5.trailing_zeros();
    let src = ((word >> 11) & 0xf) >> tz;
    if src >= u32::from(lane.lanes()) || !lane_in_container(lane, src as u8, q) {
        return None;
    }
    Some(SimdLift::InsertElement {
        lane,
        dst,
        src: src as u8,
        q,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// TBL/TBX: `0 Q 001110 0 0 Rm 0 len op 00 Rn Rd`.
///
/// `len` is the number of consecutive table registers minus one (bits 14:13), `op` (bit 12)
/// selects `TBX` (merge with the destination) over `TBL` (out-of-range bytes read as zero), and
/// bits 11:10 are the `00` that separates this group from the permutations. The register
/// numbers wrap modulo 32, so a table may straddle v31 -> v0; the lifter passes the actual
/// values in architectural order, so the wrap is explicit rather than implicit.
fn decode_simd_table(word: u32) -> Option<SimdLift> {
    if word & (1 << 31) != 0 || word & (1 << 29) != 0 {
        return None;
    }
    let masked = word & 0xBFE0_9C00;
    if masked != 0x0E00_0000 && masked != 0x0E00_1000 {
        return None;
    }
    Some(SimdLift::Table {
        q: word & (1 << 30) != 0,
        extend: word & (1 << 12) != 0,
        count: (((word >> 13) & 0x3) + 1) as u8,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// EXT: `0 Q 101110 0 00 0 Rm 0 imm4 0 Rn Rd`.
///
/// The byte offset must be inside the architectural source: a 128-bit EXT takes 0..=15 and a
/// 64-bit EXT takes 0..=7 (a larger offset is unpredictable in A64 and refused here).
fn decode_simd_ext(word: u32) -> Option<SimdLift> {
    if (word & 0xBFE0_8400) != 0x2E00_0000 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let imm = ((word >> 11) & 0xf) as u8;
    if !q && imm >= 8 {
        return None;
    }
    Some(SimdLift::Ext {
        q,
        imm,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2: `0 Q 0 01110 size 0 Rm opcode Rn Rd`.
///
/// `opcode` 3/7 are ZIP1/ZIP2, 1/5 are UZP1/UZP2 and 2/6 are TRN1/TRN2. The `1d` forms do not
/// exist: a 64-bit lane requires Q = 1, so `size = 3` with Q = 0 is refused before any lane
/// arithmetic (the assembler rejects `.1d` for all six operations).
fn decode_simd_permute(word: u32) -> Option<SimdLift> {
    // The group has bit 29 = 0 and the fixed `1 0` at bits 11:10 after its three-bit opcode;
    // requiring those bits is what separates it from TBL/TBX, whose words occupy the same upper
    // fields (TBX with opcode bits 15:12 = 1 would otherwise decode as UZP1).
    if (word & 0x0F20_0000) != 0x0E00_0000
        || word & (1 << 29) != 0
        || word & 0x0000_0C00 != 0x0000_0800
    {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let size = (word >> 22) & 0x3;
    if size == 3 && !q {
        return None;
    }
    let lane = vector_lane(size);
    let op = match (word >> 12) & 0xf {
        1 => VectorPermuteOp::Uzp1,
        2 => VectorPermuteOp::Trn1,
        3 => VectorPermuteOp::Zip1,
        5 => VectorPermuteOp::Uzp2,
        6 => VectorPermuteOp::Trn2,
        7 => VectorPermuteOp::Zip2,
        _ => return None,
    };
    Some(SimdLift::Permute {
        op,
        lane,
        q,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// SSHLL/USHLL: the widening shift-left-immediate group.
///
/// The encoding is `0 Q U 01111 0 immh immb 10100 1 Rn Rd`: `U` selects `USHLL` (unsigned
/// source) or `SSHLL` (signed), `Q` selects the low or high 64 bits of the source, and
/// `immh:immb` encodes the source element size together with the shift: `esize` is the highest
/// set bit of `immh` and `shift = imm - esize` must be below `esize`. Everything outside that
/// range is refused rather than clamped.
fn decode_simd_shift_long(word: u32) -> Option<SimdLift> {
    if (word & 0x0F80_0400) != 0x0F00_0400 || (word >> 11) & 0x1f != 0x14 {
        return None;
    }
    let immh = (word >> 19) & 0xf;
    if immh == 0 || immh & 0x8 != 0 {
        return None;
    }
    let esize = 8u32 << (31 - immh.leading_zeros());
    let imm = (immh << 3) | ((word >> 16) & 0x7);
    if imm < esize || imm >= 2 * esize {
        return None;
    }
    Some(SimdLift::ShiftLong {
        lane: vector_lane_from_width(esize),
        high: word & (1 << 30) != 0,
        signed: word & (1 << 29) == 0,
        amount: (imm - esize) as u8,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// SHLL: `0 Q 1 01110 size 10000 10011 10 Rn Rd`.
///
/// The widening "shift left long by element size" form lives in the two-register miscellaneous
/// group rather than the shift-immediate one: it has no shift field, because the amount is
/// always the source element size (`8 << size`). The low element bits are shifted out, so the
/// source extension is unobservable and the lifter widens with zero extension.
fn decode_simd_shll(word: u32) -> Option<SimdLift> {
    if word & 0x8000_0000 != 0
        || word & 0x2000_0000 == 0
        || (word >> 24) & 0x1f != 0x0e
        || (word >> 17) & 0x1f != 0x10
        || (word >> 12) & 0x1f != 0x13
        || (word >> 10) & 0x3 != 0x2
    {
        return None;
    }
    let size = (word >> 22) & 0x3;
    if size == 3 {
        return None;
    }
    let lane = vector_lane(size);
    Some(SimdLift::ShiftLong {
        lane,
        high: word & (1 << 30) != 0,
        signed: false,
        amount: lane.bits() as u8,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// SHRN/SHRN2/RSHRN/RSHRN2: `0 Q 0 01111 0 immh immb 10000/10001 1 Rn Rd`.
///
/// The destination element is `dsize = 8 << (31 - clz(immh))` and the source elements are twice
/// as wide. `imm = 2 * dsize - shift` with `1 <= shift <= dsize`; `immh = 0` and the
/// `immh & 8` range (which would name a 64-bit destination) are unallocated. `U = 1` with the
/// same opcodes is the saturating `SQSHRUN`/`SQRSHRUN` pair, which this decoder deliberately
/// does not claim.
///
/// `Q` selects the destination half, exactly as it does for every other multi-register A64
/// SIMD write: `Q = 0` writes the low half and zeroes the high half, `Q = 1` writes the high
/// half and keeps the low lanes of `Vd`.
fn decode_simd_shrn(word: u32) -> Option<SimdLift> {
    if (word & 0x0F80_0400) != 0x0F00_0400 || word & (1 << 29) != 0 {
        return None;
    }
    let round = match (word >> 11) & 0x1f {
        0x10 => false,
        0x11 => true,
        _ => return None,
    };
    let immh = (word >> 19) & 0xf;
    if immh == 0 || immh & 0x8 != 0 {
        return None;
    }
    let dsize = 8u32 << (31 - immh.leading_zeros());
    let imm = (immh << 3) | ((word >> 16) & 0x7);
    if imm < dsize || imm >= 2 * dsize {
        return None;
    }
    Some(SimdLift::NarrowShift {
        lane: vector_lane_from_width(dsize),
        q: word & (1 << 30) != 0,
        round,
        shift: (2 * dsize - imm) as u8,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// SSHL/USHL: the register forms of the vector shifts (`opcode = 01000` of the three-same
/// group).
///
/// `U` selects `USHL` over `SSHL`. The amount of each lane is the *low byte* of the second
/// source's lane, interpreted as a signed 8-bit integer, which is why the operation is a separate
/// IR form and not an immediate shift. AVX2 has per-lane variable shifts only at 32- and 64-bit
/// lanes, so the 8- and 16-bit forms stay in T0 instead of being approximated.
fn decode_simd_shift_reg(word: u32) -> Option<SimdLift> {
    if (word & 0x9F20_0400) != 0x0E20_0400 || (word >> 11) & 0x1f != 0x08 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let size = (word >> 22) & 0x3;
    let lane = vector_lane(size);
    if matches!(lane, VectorLane::B | VectorLane::H) {
        return None;
    }
    if size == 3 && !q {
        return None;
    }
    Some(SimdLift::ShiftReg {
        lane,
        q,
        signed: word & (1 << 29) == 0,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// SHL/USHR/SSHR/SRI: `0 Q U 01111 0 immh immb opcode 1 Rn Rd`.
///
/// The A64 immediate encodes the element size and the shift together: for the left shifts
/// `imm = esize + shift` with `0 <= shift < esize`, and for the right shifts
/// `imm = 2 * esize - shift` with `0 <= shift <= esize`. Anything outside those ranges is
/// refused rather than clamped.
fn decode_simd_shift_imm(word: u32) -> Option<SimdLift> {
    // Bit 28 clear: the vector form. The scalar form (bit 28 set) zeroes bits 127:64 and is not
    // this lowering.
    if (word & 0x1F80_0400) != 0x0F00_0400 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let immh = (word >> 19) & 0xf;
    if immh == 0 {
        return None;
    }
    if immh & 0x8 != 0 && !q {
        return None;
    }
    let imm = (immh << 3) | ((word >> 16) & 0x7);
    let width = if imm >= 64 {
        64
    } else if imm >= 32 {
        32
    } else if imm >= 16 {
        16
    } else {
        8
    };
    let opcode = (word >> 11) & 0x1f;
    let (op, accumulate) = match (u, opcode) {
        (false, 0x0a) => (VectorShiftOp::Shl, false),
        (false, 0x00) => (VectorShiftOp::Sshr, false),
        (true, 0x00) => (VectorShiftOp::Ushr, false),
        (true, 0x08) => (VectorShiftOp::Sri, false),
        (false, 0x02) => (VectorShiftOp::Sshr, true),
        (true, 0x02) => (VectorShiftOp::Ushr, true),
        _ => return None,
    };
    let amount = if op == VectorShiftOp::Shl {
        if imm < width || imm >= 2 * width {
            return None;
        }
        imm - width
    } else {
        if imm < width || imm > 2 * width {
            return None;
        }
        2 * width - imm
    };
    Some(SimdLift::ShiftImm {
        op,
        lane: vector_lane_from_width(width),
        q,
        accumulate,
        amount: amount as u8,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// MLA/MLS: the three-same encoding with `opcode = 10010` and `U` selecting the subtract.
///
/// Every A64 lane size has an exact lowering (byte lanes widen to halfword products and are
/// packed back), and A64 has no `.2d` form of MLA/MLS.
fn decode_simd_mul_add(word: u32) -> Option<SimdLift> {
    // The three-same shape has `1` in bit 10; the MLA/MLS opcode is 10010.
    if (word & 0x0F20_0400) != 0x0E20_0400 || (word >> 11) & 0x1f != 0x12 {
        return None;
    }
    let lane = match (word >> 22) & 0x3 {
        0 => VectorLane::B,
        1 => VectorLane::H,
        2 => VectorLane::S,
        _ => return None,
    };
    Some(SimdLift::MulAdd {
        lane,
        q: word & (1 << 30) != 0,
        subtract: word & (1 << 29) != 0,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// The lane a shift-immediate width selects.
const fn vector_lane_from_width(width: u32) -> VectorLane {
    match width {
        8 => VectorLane::B,
        16 => VectorLane::H,
        32 => VectorLane::S,
        _ => VectorLane::D,
    }
}

/// SMULL/SMULL2/UMULL/UMULL2 and the accumulating SMLAL/UMLAL/SMLSL/UMLSL (and their `2`
/// forms): the three-register different-length widening multiplies.
///
/// The encoding is `0 Q U 01110 size 1 Rm opcode 00 Rn Rd` with opcode 1100 (multiply), 1000
/// (multiply-add) or 1010 (multiply-subtract). `Q` selects the high 64 bits of the sources and
/// `U` selects unsigned; the result lanes are twice the source width, so the result always fills
/// the whole 128-bit container.
fn decode_simd_three_reg_diff(word: u32) -> Option<SimdLift> {
    if (word & 0x9F20_0C00) != 0x0E20_0000 {
        return None;
    }
    let size = (word >> 22) & 0x3;
    let accumulate = match (word >> 12) & 0xf {
        0xc => None,
        0x8 => Some(false),
        0xa => Some(true),
        _ => return None,
    };
    if size == 3 {
        return None;
    }
    Some(SimdLift::MulLong {
        lane: vector_lane(size),
        high: word & (1 << 30) != 0,
        signed: word & (1 << 29) == 0,
        accumulate,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// ADDP/SMAXP/UMAXP/SMINP/UMINP: the pairwise forms of the three-same group.
///
/// The encoding is `0 Q U 01110 size 1 Rm opcode 1 Rn Rd` with `opcode` 10111 for `ADDP` and
/// 10100/10101 for the maximum/minimum forms (`U` selects signed or unsigned). The vector forms
/// take every lane size, but a 64-bit lane only exists with `Q = 1`, and A64 encodes
/// `SMAXP`/`UMAXP`/`SMINP`/`UMINP` only at 8-, 16- and 32-bit lanes; a `.2d` maximum or
/// minimum is refused rather than executed as something else.
///
/// The **scalar** `ADDP Dd, Vn.2D` form is a different encoding group (bit 28 is set) and stays
/// in T0. So does every other scalar pairwise reduction: this decoder's mask requires bit 28 = 0,
/// so it can never claim one of those words.
fn decode_simd_pairwise(word: u32) -> Option<SimdLift> {
    if (word & 0x9F20_0400) != 0x0E20_0400 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let inverted = word & (1 << 29) != 0;
    let size = (word >> 22) & 0x3;
    let opcode = (word >> 11) & 0x1f;
    let op = match (inverted, opcode) {
        (false, 0x17) => VectorPairwiseOp::Add,
        (false, 0x14) => VectorPairwiseOp::Smax,
        (true, 0x14) => VectorPairwiseOp::Umax,
        (false, 0x15) => VectorPairwiseOp::Smin,
        (true, 0x15) => VectorPairwiseOp::Umin,
        _ => return None,
    };
    // A 64-bit lane needs Q = 1, and only ADDP has a .2d form.
    if size == 3 && (!q || op != VectorPairwiseOp::Add) {
        return None;
    }
    Some(SimdLift::Pairwise {
        op,
        lane: vector_lane(size),
        q,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// The lane-wise arithmetic and the bitwise forms of the three-same group.
///
/// The encoding is `0 Q U 01110 size 1 Rm opcode 1 Rn Rd`. `U` selects the signed or unsigned
/// half of every signed/unsigned pair, and the opcode names the operation:
///
/// | opcode | U = 0 | U = 1 |
/// |---|---|---|
/// | 00000 | `SHADD` | `UHADD` |
/// | 00001 | `SQADD` | `UQADD` |
/// | 00010 | `SRHADD` | `URHADD` |
/// | 00100 | `SHSUB` | `UHSUB` |
/// | 00101 | `SQSUB` | `UQSUB` |
/// | 01100 | `SMAX` | `UMAX` |
/// | 01101 | `SMIN` | `UMIN` |
/// | 01110 | `SABD` | `UABD` |
/// | 01111 | `SABA` | `UABA` |
/// | 10000 | `ADD` | `SUB` |
/// | 10011 | `MUL` | - |
///
/// Only the saturating add/subtract forms exist at 64-bit lanes; a `size = 3` word for any
/// other operation is unallocated and stays in T0 with the rest of the SIMD space. The bitwise
/// selectors (opcode 00011) and the pairwise opcodes are decoded by their own functions.
fn decode_simd_three_same(word: u32) -> Option<SimdLift> {
    // Bit 28 is 0 for the vector three-same group and 1 for the scalar groups, which occupy
    // the same bits 27-24; without it a scalar FP word such as `FCSEL h0, h1, h2, eq` would
    // decode as a vector operation.
    if (word & 0x9F20_0400) != 0x0E20_0400 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let inverted = word & (1 << 29) != 0;
    let size = (word >> 22) & 0x3;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let opcode = (word >> 11) & 0x1f;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    // The logical operations take their selector in size (it is not a lane width). Size 0/2 and
    // U=0 are AND/ORR, U=1 size 0 is EOR, and the remaining selectors are the inverted (BIC/ORN)
    // and bit-select (BSL/BIT/BIF) forms, which read the destination as well.
    if opcode == 0x03 {
        let bitwise = match (inverted, size) {
            (false, 0) => (VectorBinOp::And, VectorLane::B),
            (false, 2) => (VectorBinOp::Orr, VectorLane::B),
            (true, 0) => (VectorBinOp::Eor, VectorLane::B),
            _ => {
                let kind = match (inverted, size) {
                    (false, 1) => BitwiseKind::Bic,
                    (false, 3) => BitwiseKind::Orn,
                    (true, 1) => BitwiseKind::Bsl,
                    (true, 2) => BitwiseKind::Bit,
                    (true, 3) => BitwiseKind::Bif,
                    _ => return None,
                };
                return Some(SimdLift::Bitwise3 {
                    kind,
                    q,
                    rn,
                    rm,
                    rd,
                });
            }
        };
        return Some(SimdLift::Binary {
            op: bitwise.0,
            lane: bitwise.1,
            q,
            rn,
            rm,
            rd,
        });
    }
    // SABA/UABA accumulate into the destination, so they are their own lift kind.
    if opcode == 0x0f && size != 3 {
        return Some(SimdLift::AbdAccumulate {
            signed: !inverted,
            lane: vector_lane(size),
            q,
            rn,
            rm,
            rd,
        });
    }
    // The remaining three-same arithmetic. Every form except the saturating add/subtract
    // exists only at 8-, 16- and 32-bit lanes; A64 encodes `SQADD`/`UQADD`/`SQSUB`/
    // `UQSUB` at 64-bit lanes too, which is the `size = 3` case they alone accept.
    // Only the wrapping add/subtract (whose .2d forms A64 encodes) and the saturating forms
    // exist at 64-bit lanes; every other opcode at size 3 is unallocated.
    if size == 3 && (!q || !matches!(opcode, 0x10 | 0x01 | 0x05)) {
        return None;
    }
    let op = match (inverted, opcode) {
        (false, 0x10) => VectorBinOp::Add,
        (true, 0x10) => VectorBinOp::Sub,
        (false, 0x13) => VectorBinOp::Mul,
        (false, 0x00) => VectorBinOp::Shadd,
        (true, 0x00) => VectorBinOp::Uhadd,
        (false, 0x01) => VectorBinOp::Sqadd,
        (true, 0x01) => VectorBinOp::Uqadd,
        (false, 0x02) => VectorBinOp::Srhadd,
        (true, 0x02) => VectorBinOp::Urhadd,
        (false, 0x04) => VectorBinOp::Shsub,
        (true, 0x04) => VectorBinOp::Uhsub,
        (false, 0x05) => VectorBinOp::Sqsub,
        (true, 0x05) => VectorBinOp::Uqsub,
        (false, 0x0c) => VectorBinOp::Smax,
        (true, 0x0c) => VectorBinOp::Umax,
        (false, 0x0d) => VectorBinOp::Smin,
        (true, 0x0d) => VectorBinOp::Umin,
        (false, 0x0e) => VectorBinOp::Sabd,
        (true, 0x0e) => VectorBinOp::Uabd,
        _ => return None,
    };
    Some(SimdLift::Binary {
        op,
        lane: vector_lane(size),
        q,
        rn,
        rm,
        rd,
    })
}

/// ADDV/SMAXV/UMAXV/SMINV/UMINV: the across-lane reductions.
///
/// The encoding is `0 Q U 01110 size 11000 opcode 11000 Rn Rd` with `opcode` 11011 for `ADDV`
/// (U = 0 only) and 01010/11010 for the maximum/minimum forms (U selects unsigned). Every form
/// exists at 8-, 16- and 32-bit lanes; A64 encodes no 64-bit across-lane integer reduction, and
/// a 32-bit reduction only with the full 128-bit source, so `size = 3` and `size = 2` with
/// `Q = 0` return None.
fn decode_simd_reduce(word: u32) -> Option<SimdLift> {
    if (word & 0x9F3E_0C00) != 0x0E30_0800 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let inverted = word & (1 << 29) != 0;
    let size = (word >> 22) & 0x3;
    if size == 3 || (size == 2 && !q) {
        return None;
    }
    let op = match (inverted, (word >> 12) & 0x1f) {
        (false, 0x1b) => VectorReduceOp::Addv,
        (false, 0x0a) => VectorReduceOp::Smaxv,
        (true, 0x0a) => VectorReduceOp::Umaxv,
        (false, 0x1a) => VectorReduceOp::Sminv,
        (true, 0x1a) => VectorReduceOp::Uminv,
        _ => return None,
    };
    Some(SimdLift::Reduce {
        op,
        lane: vector_lane(size),
        q,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// MUL/MLA/MLS (by element): one element of the second source multiplies every lane.
///
/// The encoding is `0 Q U 01111 size L M Rm opcode H 0 Rn Rd` (bit 10 is 0, which is what
/// separates this group from the shift-immediate group that shares the `01111` prefix).
/// Only 16- and 32-bit lanes exist, and the indexed register is `V0`-`V15` because the
/// encoding gives `Rm` four bits. The integer forms are `U = 0` with opcode 1000 (`MUL`) and
/// `U = 1` with opcode 0000/0100 (`MLA`/`MLS`); every other `U`/opcode pair is an FP,
/// widening, dot-product or saturating indexed form that stays in T0.
///
/// The index is `H:L:M` at 16-bit lanes and `H:L` at 32-bit lanes, where `H` is bit 11, `L`
/// bit 21 and `M` bit 20 (which must be 0 for 32-bit lanes, since only two index bits exist).
fn decode_simd_mul_element(word: u32) -> Option<SimdLift> {
    if (word & 0x9F00_0400) != 0x0F00_0000 {
        return None;
    }
    // `U` splits the group: the widening, dot-product and FP forms take 0 and the integer
    // MLA/MLS take 1, so the opcode alone is not enough to name the operation.
    let kind = match (word & (1 << 29) != 0, (word >> 12) & 0xf) {
        (false, 0x8) => MulElementKind::Mul,
        (true, 0x0) => MulElementKind::Mla,
        (true, 0x4) => MulElementKind::Mls,
        _ => return None,
    };
    let q = word & (1 << 30) != 0;
    let lane = match (word >> 22) & 0x3 {
        1 => VectorLane::H,
        2 => VectorLane::S,
        _ => return None,
    };
    let l = (word >> 21) & 1;
    let m = (word >> 20) & 1;
    let h = (word >> 11) & 1;
    let index = match lane {
        VectorLane::H => (h << 2) | (l << 1) | m,
        VectorLane::S => {
            if m != 0 {
                return None;
            }
            (h << 1) | l
        }
        _ => return None,
    } as u8;
    if !lane_in_container(lane, index, q) {
        return None;
    }
    Some(SimdLift::MulElement {
        kind,
        lane,
        index,
        q,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0xf) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// LD1R: load one element and replicate it across the whole destination register.
///
/// The encoding is `0 Q 0011010 1 0 00000 110 size 0 Rn Rt` (bit 21 = 0 selects one
/// register, `LD2R`/`LD3R`/`LD4R` are the other opcodes and stay in T0). Bit 23 is the
/// post-index bit: with it clear `Rm` is unused, and with it set `Rm` is 31 for the implied
/// element-size increment or a register whose value is added to the base. `size` selects the
/// element width and `Q` the container the element is replicated into (two 64-bit or two
/// 128-bit halves), so a `Q = 0` load writes 64 bits and zeroes the high half exactly like
/// every other `Q = 0` write.
///
/// The `.1d` encoding (`size = 3`, `Q = 0`) is refused here because rox-interp refuses it
/// too: the reference decoder requires `Q = 1` for a 64-bit element, so lifting the form would
/// diverge from T0 rather than speed it up.
fn decode_simd_ld1r(word: u32) -> Option<SimdLift> {
    if (word & 0xBF60_F000) != 0x0D40_C000 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let size = (word >> 10) & 0x3;
    if size == 3 && !q {
        return None;
    }
    Some(SimdLift::LoadReplicate {
        lane: vector_lane(size),
        q,
        rt: (word & 0x1f) as Reg,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        post_index: word & (1 << 23) != 0,
    })
}

/// The register forms of CMEQ/CMGT/CMGE/CMHI/CMHS (U=1 with opcode 10001 is CMEQ).
///
/// CMLE and CMLT are assembler aliases that swap the operands of CMGE and CMGT, so the same
/// words arrive here with the predicate of the swapped form. CMTST (U=0, opcode 10001) is a
/// bitwise test, not a compare, and stays in T0.
fn decode_simd_cmp_reg(word: u32) -> Option<SimdLift> {
    if (word & 0x0F20_0000) != 0x0E20_0000 || word & 0x0000_0400 == 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let inverted = word & (1 << 29) != 0;
    let size = (word >> 22) & 0x3;
    let opcode = (word >> 11) & 0x1f;
    let pred = match (inverted, opcode) {
        (true, 0x11) => CmpPred::Eq,
        (false, 0x06) => CmpPred::Sgt,
        (false, 0x07) => CmpPred::Sge,
        (true, 0x06) => CmpPred::Ugt,
        (true, 0x07) => CmpPred::Uge,
        // CMTST shares the CMEQ opcode with U = 0: set a lane where the AND is nonzero.
        (false, 0x11) => {
            if size == 3 && !q {
                return None;
            }
            return Some(SimdLift::TestBits {
                lane: vector_lane(size),
                q,
                rn: ((word >> 5) & 0x1f) as Reg,
                rm: ((word >> 16) & 0x1f) as Reg,
                rd: (word & 0x1f) as Reg,
            });
        }
        _ => return None,
    };
    if size == 3 && !q {
        return None;
    }
    Some(SimdLift::Compare {
        pred,
        lane: vector_lane(size),
        q,
        rn: ((word >> 5) & 0x1f) as Reg,
        rm: ((word >> 16) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// The Advanced SIMD modified-immediate group: `MOVI`/`MVNI` and the `ORR`/`BIC` forms.
///
/// All of them share the encoding `0 Q op 0 1111 0000 0 abc cmode 0 1 defgh Rd`; `cmode` selects
/// the pattern and the low bit of `cmode` selects the family:
///
/// | `cmode` | `op = 0` | `op = 1` |
/// |---|---|---|
/// | 0, 2, 4, 6 | `MOVI Vd.2S/4S, #imm8, LSL #0/8/16/24` | `MVNI` |
/// | 1, 3, 5, 7 | `ORR Vd.2S/4S, #imm8, LSL #0/8/16/24` | `BIC` |
/// | 8, 10 | `MOVI Vd.4H/8H, #imm8, LSL #0/8` | `MVNI` |
/// | 9, 11 | `ORR Vd.4H/8H, #imm8, LSL #0/8` | `BIC` |
/// | 12, 13 | `MOVI Vd.2S/4S, #imm8, MSL #8/#16` | `MVNI` |
/// | 14 | `MOVI Vd.16B, #imm8` | `MOVI Vd.2D, #imm64` (with `Q = 0`: `MOVI Dd`) |
/// | 15 | `FMOV` FP immediate (lifted as a replicated constant) | same |
///
/// The `cmode` 16-bit forms (8/9/10/11) replicate the halfword; `Q` then selects 4H or 8H. The
/// `ORR`/`BIC` forms read the destination as their first operand, so they are a separate
/// [SimdLift::BitwiseImmediate] rather than a constant write.
///
/// `Q = 0` is not a different immediate: the same 128-bit pattern is written and the
/// architectural `V` write rule zeroes the high half (the caller's `VectorBin`/`Immediate`
/// carries `q`).
fn decode_simd_modified_immediate(word: u32) -> Option<SimdLift> {
    let low_bits = word & 0x0000_0C00;
    if (word & 0x1F00_0000) != 0x0F00_0000
        || (word & 0x00F8_0000) != 0
        || (low_bits != 0x0000_0400 && low_bits != 0x0000_0C00)
    {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let inverted = word & (1 << 29) != 0;
    let rd = (word & 0x1f) as Reg;
    let cmode = ((word >> 12) & 0xf) as u8;
    let imm8 = ((((word >> 16) & 0x7) << 5) | ((word >> 5) & 0x1f)) as u8;
    // `cmode` 15 with bits 11:10 = 11 is the binary16 `FMOV` immediate (FEAT_FP16): the
    // same expansion as the scalar form, replicated into `.4h` or `.8h` by `Q`. U = 1 is
    // unallocated there.
    if low_bits == 0x0000_0C00 {
        if cmode != 15 || inverted {
            return None;
        }
        let value = replicate16(fp_expand_imm_half(imm8));
        return Some(SimdLift::Immediate { q, value, rd });
    }
    if cmode == 15 {
        // FMOV (vector, immediate): the eight-bit VFPExpandImm pattern, replicated into every
        // lane of the selected width. U = 1 selects the binary64 form, which exists only as
        // .2d (Q = 1); U = 0 is binary32 and Q selects .2s or .4s.
        if inverted {
            if !q {
                return None;
            }
            let bits = fp_expand_imm(imm8, true);
            let value = u128::from(bits) | (u128::from(bits) << 64);
            return Some(SimdLift::Immediate { q, value, rd });
        }
        let value = replicate32(fp_expand_imm(imm8, false) as u32);
        return Some(SimdLift::Immediate { q, value, rd });
    }
    if let Some(mask) = bitwise_immediate_mask(cmode, imm8) {
        return Some(SimdLift::BitwiseImmediate {
            q,
            invert: inverted,
            mask,
            rd,
        });
    }
    let value = modified_immediate(inverted, cmode, imm8)?;
    Some(SimdLift::Immediate { q, value, rd })
}

/// DUP (element): `0 Q 0 01110 000 imm5 0 0000 1 Rn Rd`.
///
/// `imm5` names the source lane and its width, and the index may be anywhere in the whole
/// 128-bit source register: `Q` only selects whether the destination is 64 or 128 bits wide.
/// The `.1d` destination does not exist, so a 64-bit lane with `Q = 0` is refused.
fn decode_simd_dup_element(word: u32) -> Option<SimdLift> {
    if (word & 0xBFE0_FC00) != 0x0E00_0400 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let (lane, index) = imm5_lane((word >> 16) & 0x1f)?;
    if lane == VectorLane::D && !q {
        return None;
    }
    Some(SimdLift::DupElement {
        lane,
        index,
        q,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// DUP (general).
fn decode_simd_dup(word: u32) -> Option<SimdLift> {
    if (word & 0xBFE0_FC00) != 0x0E00_0C00 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let lane = match (word >> 16) & 0x1f {
        1 => VectorLane::B,
        2 => VectorLane::H,
        4 => VectorLane::S,
        8 => VectorLane::D,
        _ => return None,
    };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    Some(SimdLift::Broadcast { lane, q, rn, rd })
}

/// The packed floating-point instruction an Advanced SIMD word encodes, or `None`.
///
/// Two encoding groups carry the forms the lifter executes:
///
/// | family | shape |
/// |---|---|
/// | three-same FADD/FSUB/FMUL/FMULX/FDIV/FMAX/FMIN/FMAXNM/FMINNM | 0 Q U 01110 0 sz 1 Rm opcode 1 Rn Rd |
/// | three-same FMLA/FMLS | opcode 10011, U selecting FMLS |
/// | three-same FCMEQ/FCMGE/FCMGT/FACGE/FACGT | opcode 11100/11101 |
/// | two-register misc FABS/FNEG/FSQRT | 0 Q U 01110 1 sz 10000 opcode 10 Rn Rd |
/// | two-register misc FCMxx #0 | opcodes 01100..01110 |
/// | two-register misc SCVTF/UCVTF, FCVTZS/FCVTZU | opcodes 11101/11011 |
/// | two-register misc FCVTL/FCVTN | opcodes 00111/00110 with sz = 1 |
///
/// The `sz` bit is bit 22 (single or double); for the compares bit 23 is the second half of
/// the operation encoding, exactly as the architecture splits FCMEQ from FCMGE/FCMGT.
/// Anything else - the rounding-mode family, the estimates, the high-half conversions, the
/// non-truncating integer conversions, the scalar forms and the fixed-point family - returns
/// `None` here and is claimed by one of the group decoders that [decode_simd_fp] tries.
/// The binary16 floating-point encodings that arrive as a raw `Op::Simd` word.
///
/// rox-a64 leaves the whole scalar-and-SIMD FP16 space raw (only the scalar FADD/FSUB/FMUL
/// words decode as `Op::FpBinary`), so every form here is recognised by an exact encoding
/// mask. The slice is:
///
/// * scalar `FDIV`, `FABS`, `FNEG`, `FSQRT`, `FMOV` (register, immediate and the two GPR
///   transfers) and `FCVT` between binary16 and binary32/binary64;
/// * the packed arithmetic `FADD`/`FSUB`/`FMUL`/`FDIV` at `.4h` and `.8h`, and the packed
///   `FABS`/`FNEG`/`FSQRT`;
/// * `FCVTL`/`FCVTL2`/`FCVTN`/`FCVTN2` between binary16 and binary32 lanes.
///
/// Everything else in FP16 returns `None` and stays in T0, including the fused forms (one
/// binary16 rounding cannot be reproduced through binary32) and the flag-setting compares.
/// The min/max, compare and integer-conversion families are claimed by the group decoders
/// [decode_simd_fp] tries after this one. `BFCVT` is not here: it converts to BFloat16, a
/// different format, and [decode_simd_fp_bf16] owns it.
fn decode_simd_fp_half(word: u32) -> Option<SimdLift> {
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    // Scalar forms: bit 28 is set and the type field is 11 (binary16). The first match covers
    // the forms whose whole 16-bit key is fixed; the conversions ignore bit 31 (the GPR width)
    // and carry it as a flag instead.
    match word & 0xFFFF_FC00 {
        0x1EE2_0800 => {
            return Some(SimdLift::FpScalarHalfBinary {
                op: FpBinaryOp::Mul,
                rn,
                rm,
                rd,
            });
        }
        0x1EE2_2800 => {
            return Some(SimdLift::FpScalarHalfBinary {
                op: FpBinaryOp::Add,
                rn,
                rm,
                rd,
            });
        }
        0x1EE2_3800 => {
            return Some(SimdLift::FpScalarHalfBinary {
                op: FpBinaryOp::Sub,
                rn,
                rm,
                rd,
            });
        }
        0x1EE2_4800 => {
            return Some(SimdLift::FpScalarHalfBinary {
                op: FpBinaryOp::Max,
                rn,
                rm,
                rd,
            });
        }
        0x1EE2_5800 => {
            return Some(SimdLift::FpScalarHalfBinary {
                op: FpBinaryOp::Min,
                rn,
                rm,
                rd,
            });
        }
        0x1EE2_6800 => {
            return Some(SimdLift::FpScalarHalfBinary {
                op: FpBinaryOp::MaxNum,
                rn,
                rm,
                rd,
            });
        }
        0x1EE2_7800 => {
            return Some(SimdLift::FpScalarHalfBinary {
                op: FpBinaryOp::MinNum,
                rn,
                rm,
                rd,
            });
        }
        0x1EE2_1800 => {
            return Some(SimdLift::FpScalarHalfBinary {
                op: FpBinaryOp::Div,
                rn,
                rm,
                rd,
            });
        }
        0x1EE0_C000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::Abs,
                rn,
                rd,
            });
        }
        0x1EE1_4000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::Neg,
                rn,
                rd,
            });
        }
        0x1EE1_C000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::Sqrt,
                rn,
                rd,
            });
        }
        0x1EE0_4000 => return Some(SimdLift::FpScalarHalfMov { rn, rd }),
        0x1EE7_0000 => {
            return Some(SimdLift::FpScalarHalfFromGpr {
                wide: false,
                rn,
                rd,
            });
        }
        0x1EE6_0000 => {
            return Some(SimdLift::FpScalarHalfToGpr {
                wide: false,
                rn,
                rd,
            });
        }
        0x9EE7_0000 => {
            return Some(SimdLift::FpScalarHalfFromGpr { wide: true, rn, rd });
        }
        0x9EE6_0000 => {
            return Some(SimdLift::FpScalarHalfToGpr { wide: true, rn, rd });
        }
        // The four FCVT directions. The type field names the source format; `opc` selects the
        // destination, so `h <- d` and `h <- s` are the two narrowing keys.
        0x1EE2_4000 => {
            return Some(SimdLift::FpScalarHalfConvert {
                widen: true,
                to_double: false,
                rn,
                rd,
            });
        }
        0x1EE2_C000 => {
            return Some(SimdLift::FpScalarHalfConvert {
                widen: true,
                to_double: true,
                rn,
                rd,
            });
        }
        0x1E23_C000 => {
            return Some(SimdLift::FpScalarHalfConvert {
                widen: false,
                to_double: false,
                rn,
                rd,
            });
        }
        0x1E63_C000 => {
            return Some(SimdLift::FpScalarHalfConvert {
                widen: false,
                to_double: true,
                rn,
                rd,
            });
        }
        // Scalar FRINT*.
        0x1EE4_4000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::RoundN,
                rn,
                rd,
            });
        }
        0x1EE4_C000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::RoundP,
                rn,
                rd,
            });
        }
        0x1EE5_4000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::RoundM,
                rn,
                rd,
            });
        }
        0x1EE5_C000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::RoundZ,
                rn,
                rd,
            });
        }
        0x1EE6_4000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::RoundA,
                rn,
                rd,
            });
        }
        0x1EE7_4000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::RoundX,
                rn,
                rd,
            });
        }
        0x1EE7_C000 => {
            return Some(SimdLift::FpScalarHalfUnary {
                op: FpUnaryOp::RoundI,
                rn,
                rd,
            });
        }
        // Scalar register compares.
        0x5E42_2400 => {
            return Some(SimdLift::FpScalarHalfCmp {
                pred: FpCmpPred::Eq,
                absolute: false,
                rn,
                rm,
                rd,
            });
        }
        0x7E42_2400 => {
            return Some(SimdLift::FpScalarHalfCmp {
                pred: FpCmpPred::Ge,
                absolute: false,
                rn,
                rm,
                rd,
            });
        }
        0x7EC2_2400 => {
            return Some(SimdLift::FpScalarHalfCmp {
                pred: FpCmpPred::Gt,
                absolute: false,
                rn,
                rm,
                rd,
            });
        }
        0x7E42_2C00 => {
            return Some(SimdLift::FpScalarHalfCmp {
                pred: FpCmpPred::Ge,
                absolute: true,
                rn,
                rm,
                rd,
            });
        }
        0x7EC2_2C00 => {
            return Some(SimdLift::FpScalarHalfCmp {
                pred: FpCmpPred::Gt,
                absolute: true,
                rn,
                rm,
                rd,
            });
        }
        // Scalar compares against #0.0.
        0x5EF8_C800 => {
            return Some(SimdLift::FpScalarHalfCmpZero {
                pred: FpCmpPred::Gt,
                rn,
                rd,
            });
        }
        0x7EF8_C800 => {
            return Some(SimdLift::FpScalarHalfCmpZero {
                pred: FpCmpPred::Ge,
                rn,
                rd,
            });
        }
        0x5EF8_D800 => {
            return Some(SimdLift::FpScalarHalfCmpZero {
                pred: FpCmpPred::Eq,
                rn,
                rd,
            });
        }
        0x7EF8_D800 => {
            return Some(SimdLift::FpScalarHalfCmpZero {
                pred: FpCmpPred::Le,
                rn,
                rd,
            });
        }
        0x5EF8_E800 => {
            return Some(SimdLift::FpScalarHalfCmpZero {
                pred: FpCmpPred::Lt,
                rn,
                rd,
            });
        }
        // Scalar FADDP and FABD.
        0x5E30_D800 => return Some(SimdLift::FpScalarHalfPairwiseAdd { rn, rd }),
        0x7EC2_1400 => {
            return Some(SimdLift::FpScalarHalfAbd { rn, rm, rd });
        }
        _ => {}
    }
    // Scalar half <-> integer conversions: bit 31 selects a 64-bit GPR and the opcode lives in
    // bits 20:16. FCVTZS/FCVTZU are the truncating forms; the others first round to an integral
    // value under the named mode.
    let conversion = match word & 0x7FFF_FC00 {
        0x1EE0_0000 => Some((Some(FpUnaryOp::RoundN), false, true)),
        0x1EE1_0000 => Some((Some(FpUnaryOp::RoundN), true, true)),
        0x1EE8_0000 => Some((Some(FpUnaryOp::RoundP), false, true)),
        0x1EE9_0000 => Some((Some(FpUnaryOp::RoundP), true, true)),
        0x1EF0_0000 => Some((Some(FpUnaryOp::RoundM), false, true)),
        0x1EF1_0000 => Some((Some(FpUnaryOp::RoundM), true, true)),
        0x1EE4_0000 => Some((Some(FpUnaryOp::RoundA), false, true)),
        0x1EE5_0000 => Some((Some(FpUnaryOp::RoundA), true, true)),
        0x1EF8_0000 => Some((None, false, true)),
        0x1EF9_0000 => Some((None, true, true)),
        0x1EE2_0000 => Some((None, false, false)),
        0x1EE3_0000 => Some((None, true, false)),
        _ => None,
    };
    if let Some((round, unsigned, from_half)) = conversion {
        let is_64 = word & 0x8000_0000 != 0;
        if from_half {
            return Some(SimdLift::FpScalarHalfToInt {
                round,
                unsigned,
                is_64,
                rn,
                rd,
            });
        }
        return Some(SimdLift::FpScalarHalfFromInt {
            unsigned,
            is_64,
            rn,
            rd,
        });
    }
    // Scalar fixed-point conversions: the high half of the word names the operation and the
    // scale field in bits 15:10 is `64 - fbits`. A 32-bit integer side cannot name more than
    // 32 fractional bits (the encoding is undefined there).
    let fixed = match word & 0x7FFF_0000 {
        0x1EC2_0000 => Some(FpConvertOp::SCvtf),
        0x1EC3_0000 => Some(FpConvertOp::UCvtf),
        0x1ED8_0000 => Some(FpConvertOp::FCvtzs),
        0x1ED9_0000 => Some(FpConvertOp::FCvtzu),
        _ => None,
    };
    if let Some(op) = fixed {
        let is_64 = word & 0x8000_0000 != 0;
        let fbits = 64 - ((word >> 10) & 0x3f);
        if fbits == 0 || (!is_64 && fbits > 32) {
            return None;
        }
        // The 64-bit integer -> half direction above 32 fractional bits would need the sticky
        // bits below binary64's 53-bit significand to decide the binary16 rounding; it stays in
        // T0 rather than double-rounding (the other directions are exact at every fbits).
        if is_64 && fbits > 32 && matches!(op, FpConvertOp::SCvtf | FpConvertOp::UCvtf) {
            return None;
        }
        return Some(SimdLift::FpScalarHalfFixed {
            op,
            fbits: fbits as u8,
            is_64,
            rn,
            rd,
        });
    }
    // MOV (scalar) / the half-lane transfer: the scalar copy group duplicates one H lane into
    // the scalar destination and zeroes the rest of the register.
    if word & 0xFFE0_FC00 == 0x5E00_0400 {
        let imm5 = (word >> 16) & 0x1f;
        if imm5 & 0x3 == 0x2 {
            return Some(SimdLift::FpHalfMovLane {
                index: (imm5 >> 2) as u8,
                rn,
                rd,
            });
        }
        return None;
    }
    // FMOV (immediate): the eight-bit pattern is in bits 20:13 and Rd in 4:0.
    if word & 0xFFE0_1FE0 == 0x1EE0_1000 {
        let imm8 = ((word >> 13) & 0xff) as u8;
        return Some(SimdLift::FpScalarHalfImm {
            bits: fp_expand_imm_half(imm8),
            rd,
        });
    }
    // Packed three-same: bit 28 clear, bit 22 set, bit 21 clear and bit 10 set is the
    // binary16 arrangement, and bit 23 is the operation variant.
    if word & 0x9F60_0400 == 0x0E40_0400 {
        let q = word & (1 << 30) != 0;
        let u = word & (1 << 29) != 0;
        let variant = word & (1 << 23) != 0;
        let opcode = (word >> 11) & 0x1f;
        let lanes = if q { 8 } else { 4 };
        let binary = |op| {
            Some(SimdLift::FpBinary {
                op,
                lane: VectorLane::H,
                lanes,
                rn,
                rm,
                rd,
            })
        };
        let compare = |pred, absolute| {
            Some(SimdLift::FpHalfCmp {
                pred,
                absolute,
                lanes,
                rn,
                rm,
                rd,
            })
        };
        return match (opcode, u, variant) {
            (0b00010, false, false) => binary(FpBinaryOp::Add),
            (0b00010, false, true) => binary(FpBinaryOp::Sub),
            (0b00011, true, false) => binary(FpBinaryOp::Mul),
            (0b00111, true, false) => binary(FpBinaryOp::Div),
            (0b00110, false, false) => Some(SimdLift::FpHalfMinMax {
                op: FpBinaryOp::Max,
                lanes,
                rn,
                rm,
                rd,
            }),
            (0b00110, false, true) => Some(SimdLift::FpHalfMinMax {
                op: FpBinaryOp::Min,
                lanes,
                rn,
                rm,
                rd,
            }),
            (0b00000, false, false) => Some(SimdLift::FpHalfMinMax {
                op: FpBinaryOp::MaxNum,
                lanes,
                rn,
                rm,
                rd,
            }),
            (0b00000, false, true) => Some(SimdLift::FpHalfMinMax {
                op: FpBinaryOp::MinNum,
                lanes,
                rn,
                rm,
                rd,
            }),
            (0b00100, false, false) => compare(FpCmpPred::Eq, false),
            (0b00100, true, false) => compare(FpCmpPred::Ge, false),
            (0b00100, true, true) => compare(FpCmpPred::Gt, false),
            (0b00101, true, false) => compare(FpCmpPred::Ge, true),
            (0b00101, true, true) => compare(FpCmpPred::Gt, true),
            (0b00010, true, false) => Some(SimdLift::FpPairwiseAdd {
                lane: VectorLane::H,
                lanes,
                rn,
                rm,
                rd,
            }),
            (0b00010, true, true) => Some(SimdLift::FpAbd {
                lane: VectorLane::H,
                lanes,
                rn,
                rm,
                rd,
            }),
            _ => None,
        };
    }
    // Packed two-register miscellaneous: FRINT*, the compares against #0.0 and the
    // integer<->half conversions (plus the SCVTF/UCVTF lane forms).
    let q = word & (1 << 30) != 0;
    let lanes = if q { 8 } else { 4 };
    match word & 0xBFFF_FC00 {
        0x0E79_8800 => {
            return Some(SimdLift::FpHalfRound {
                op: FpUnaryOp::RoundN,
                lanes,
                rn,
                rd,
            });
        }
        0x0EF9_8800 => {
            return Some(SimdLift::FpHalfRound {
                op: FpUnaryOp::RoundP,
                lanes,
                rn,
                rd,
            });
        }
        0x0E79_9800 => {
            return Some(SimdLift::FpHalfRound {
                op: FpUnaryOp::RoundM,
                lanes,
                rn,
                rd,
            });
        }
        0x0EF9_9800 => {
            return Some(SimdLift::FpHalfRound {
                op: FpUnaryOp::RoundZ,
                lanes,
                rn,
                rd,
            });
        }
        0x2E79_8800 => {
            return Some(SimdLift::FpHalfRound {
                op: FpUnaryOp::RoundA,
                lanes,
                rn,
                rd,
            });
        }
        0x2E79_9800 => {
            return Some(SimdLift::FpHalfRound {
                op: FpUnaryOp::RoundX,
                lanes,
                rn,
                rd,
            });
        }
        0x2EF9_9800 => {
            return Some(SimdLift::FpHalfRound {
                op: FpUnaryOp::RoundI,
                lanes,
                rn,
                rd,
            });
        }
        0x0EF8_C800 => {
            return Some(SimdLift::FpHalfCmpZero {
                pred: FpCmpPred::Gt,
                lanes,
                rn,
                rd,
            });
        }
        0x2EF8_C800 => {
            return Some(SimdLift::FpHalfCmpZero {
                pred: FpCmpPred::Ge,
                lanes,
                rn,
                rd,
            });
        }
        0x0EF8_D800 => {
            return Some(SimdLift::FpHalfCmpZero {
                pred: FpCmpPred::Eq,
                lanes,
                rn,
                rd,
            });
        }
        0x2EF8_D800 => {
            return Some(SimdLift::FpHalfCmpZero {
                pred: FpCmpPred::Le,
                lanes,
                rn,
                rd,
            });
        }
        0x0EF8_E800 => {
            return Some(SimdLift::FpHalfCmpZero {
                pred: FpCmpPred::Lt,
                lanes,
                rn,
                rd,
            });
        }
        0x0E79_A800 => {
            return Some(SimdLift::FpHalfToInt {
                round: Some(FpUnaryOp::RoundN),
                unsigned: false,
                lanes,
                rn,
                rd,
            });
        }
        0x2E79_A800 => {
            return Some(SimdLift::FpHalfToInt {
                round: Some(FpUnaryOp::RoundN),
                unsigned: true,
                lanes,
                rn,
                rd,
            });
        }
        0x0EF9_A800 => {
            return Some(SimdLift::FpHalfToInt {
                round: Some(FpUnaryOp::RoundP),
                unsigned: false,
                lanes,
                rn,
                rd,
            });
        }
        0x2EF9_A800 => {
            return Some(SimdLift::FpHalfToInt {
                round: Some(FpUnaryOp::RoundP),
                unsigned: true,
                lanes,
                rn,
                rd,
            });
        }
        0x0E79_B800 => {
            return Some(SimdLift::FpHalfToInt {
                round: Some(FpUnaryOp::RoundM),
                unsigned: false,
                lanes,
                rn,
                rd,
            });
        }
        0x2E79_B800 => {
            return Some(SimdLift::FpHalfToInt {
                round: Some(FpUnaryOp::RoundM),
                unsigned: true,
                lanes,
                rn,
                rd,
            });
        }
        0x0E79_C800 => {
            return Some(SimdLift::FpHalfToInt {
                round: Some(FpUnaryOp::RoundA),
                unsigned: false,
                lanes,
                rn,
                rd,
            });
        }
        0x2E79_C800 => {
            return Some(SimdLift::FpHalfToInt {
                round: Some(FpUnaryOp::RoundA),
                unsigned: true,
                lanes,
                rn,
                rd,
            });
        }
        0x0EF9_B800 => {
            return Some(SimdLift::FpHalfToInt {
                round: None,
                unsigned: false,
                lanes,
                rn,
                rd,
            });
        }
        0x2EF9_B800 => {
            return Some(SimdLift::FpHalfToInt {
                round: None,
                unsigned: true,
                lanes,
                rn,
                rd,
            });
        }
        0x0E79_D800 => {
            return Some(SimdLift::FpHalfFromInt {
                unsigned: false,
                lanes,
                rn,
                rd,
            });
        }
        0x2E79_D800 => {
            return Some(SimdLift::FpHalfFromInt {
                unsigned: true,
                lanes,
                rn,
                rd,
            });
        }
        _ => {}
    }
    // Fixed-point conversions: bits 20:16 hold `32 - fbits`; the half arrangement only
    // allocates 1..=16 fractional bits.
    let fixed_op = match word & 0xBFE0_FC00 {
        0x0F00_E400 => Some(FpConvertOp::SCvtf),
        0x2F00_E400 => Some(FpConvertOp::UCvtf),
        0x0F00_FC00 => Some(FpConvertOp::FCvtzs),
        0x2F00_FC00 => Some(FpConvertOp::FCvtzu),
        _ => None,
    };
    if let Some(op) = fixed_op {
        let scale = (word >> 16) & 0x1f;
        if scale < 16 {
            return None;
        }
        return Some(SimdLift::FpHalfFixed {
            op,
            fbits: (32 - scale) as u8,
            lanes,
            rn,
            rd,
        });
    }
    // Packed two-register miscellaneous: FABS/FNEG share opcode 11000 and FSQRT is 11001.
    let unary = match word & 0x9FDF_FC00 {
        0x0ED8_F800 => {
            if word & (1 << 29) != 0 {
                FpUnaryOp::Neg
            } else {
                FpUnaryOp::Abs
            }
        }
        0x0ED9_F800 => {
            if word & (1 << 29) == 0 {
                return None;
            }
            FpUnaryOp::Sqrt
        }
        _ => return decode_simd_fp_half_convert(word, rn, rd),
    };
    Some(SimdLift::FpUnary {
        op: unary,
        lane: VectorLane::H,
        lanes: if word & (1 << 30) != 0 { 8 } else { 4 },
        rn,
        rd,
    })
}

/// FCVTL/FCVTL2/FCVTN/FCVTN2 between binary16 and binary32 lanes.
///
/// Both forms share the two-register shape with a clear bit 22 and set bit 21; opcode 01111
/// is the widening form and 01101 the narrowing one. `Q` selects the source half for
/// `FCVTL2` and the destination half for `FCVTN2`.
fn decode_simd_fp_half_convert(word: u32, rn: Reg, rd: Reg) -> Option<SimdLift> {
    let widen = match word & 0x9FFF_FC00 {
        0x0E21_7800 => true,
        0x0E21_6800 => false,
        _ => return None,
    };
    Some(SimdLift::FpConvertHalf {
        widen,
        high: word & (1 << 30) != 0,
        rn,
        rd,
    })
}

/// The FEAT_BF16 Advanced SIMD forms T2 lifts, decoded from the raw word.
///
/// rox-a64 does not allocate the BF16 space yet, so the lifter recognises the four
/// assembler-pinned families directly. The masks are the fixed fields of each encoding group and
/// are checked against the assembler-pinned words in `tests/fp_bf16.rs`:
///
/// * `BFCVT Hd, Sn` - the scalar single-to-BFloat16 conversion;
/// * `BFCVTN/BFCVTN2 Vd.4H/8H, Vn.4S` - four binary32 lanes to BFloat16;
/// * `BFDOT Vd.2S/4S, Vn.4H/8H, Vm.4H/8H` (vector and by element);
/// * `BFMMLA Vd.4S, Vn.8H, Vm.8H`.
///
/// Everything else in the BF16 space - `BFMLALB/BFMLALT` and the SVE forms - stays in T0.
fn decode_simd_fp_bf16(word: u32) -> Option<SimdLift> {
    let rd = (word & 0x1f) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let q = word & (1 << 30) != 0;
    if word & 0xffff_fc00 == 0x1e63_4000 {
        return Some(SimdLift::FpScalarBf16Convert { rn, rd });
    }
    if word & 0xbfff_fc00 == 0x0ea1_6800 {
        return Some(SimdLift::FpBf16Convert { high: q, rn, rd });
    }
    if word & 0xffe0_f800 == 0x6e40_e800 {
        let rm = ((word >> 16) & 0x1f) as Reg;
        return Some(SimdLift::BfMmla { rn, rm, rd });
    }
    if word & 0xbfe0_f800 == 0x2e40_f800 {
        let rm = ((word >> 16) & 0x1f) as Reg;
        return Some(SimdLift::BfDot {
            q,
            index: None,
            rn,
            rm,
            rd,
        });
    }
    if word & 0xffc0_f000 == 0x4f40_f000 || word & 0xffc0_f000 == 0x0f40_f000 {
        // The by-element form places index bit 0 in bit 21, index bit 1 in bit 11 and the
        // five-bit source register in 20:16.
        let index = (((word >> 21) & 1) | (((word >> 11) & 1) << 1)) as u8;
        let rm = ((word >> 16) & 0x1f) as Reg;
        return Some(SimdLift::BfDot {
            q,
            index: Some(index),
            rn,
            rm,
            rd,
        });
    }
    None
}

fn decode_simd_fp(word: u32) -> Option<SimdLift> {
    // FCCMP/FCCMPE reach the SIMD path as raw words but read and write NZCV, which no SIMD
    // lift models; they also alias the scalar three-same mask below (bit 30 is not tested
    // there). Refuse them so the interpreter executes them.
    if rox_a64::is_fccmp_word(word) {
        return None;
    }
    decode_simd_fp_bf16(word)
        .or_else(|| decode_simd_fp_half(word))
        .or_else(|| decode_simd_fp_scalar(word))
        .or_else(|| decode_simd_fp_scalar_three_same(word))
        .or_else(|| decode_simd_fp_scalar_indexed(word))
        .or_else(|| decode_simd_fp_three_same(word))
        .or_else(|| decode_simd_fp_two_reg(word))
}

/// The scalar three-same floating-point forms that share `0101 1110 1 sz 1 Rm opcode 1 Rn Rd`
/// with the vector group: FMULX, FRECPS/FRSQRTS and the register compares. The scalar encoding
/// sets bit 28, which the vector forms leave clear.
fn decode_simd_fp_scalar_three_same(word: u32) -> Option<SimdLift> {
    if (word & 0x9F20_0400) != 0x1E20_0400 {
        return None;
    }
    let u = word & (1 << 29) != 0;
    let variant = word & (1 << 23) != 0;
    let is_double = word & (1 << 22) != 0;
    let opcode = (word >> 11) & 0x1f;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let binary = |op| {
        Some(SimdLift::FpScalarBinary {
            op,
            is_double,
            rn,
            rm,
            rd,
        })
    };
    let compare = |pred, absolute| {
        Some(SimdLift::FpScalarCmp {
            pred,
            absolute,
            is_double,
            rn,
            rm,
            rd,
        })
    };
    let step = |rsqrt| {
        Some(SimdLift::FpScalarRecipStep {
            rsqrt,
            is_double,
            rn,
            rm,
            rd,
        })
    };
    match (opcode, variant, u) {
        (0x1B, false, false) => binary(FpBinaryOp::MulX),
        (0x1F, false, false) => step(false),
        (0x1F, true, false) => step(true),
        (0x1C, false, false) => compare(FpCmpPred::Eq, false),
        (0x1C, false, true) => compare(FpCmpPred::Ge, false),
        (0x1C, true, true) => compare(FpCmpPred::Gt, false),
        (0x1D, false, true) => compare(FpCmpPred::Ge, true),
        (0x1D, true, true) => compare(FpCmpPred::Gt, true),
        _ => None,
    }
}

/// The scalar indexed-source group: FMLA/FMLS and FMUL/FMULX with one lane of the second
/// source. This is the scalar form of the vector three-different encoding. `H` (bit 11) is the
/// high and `L` (bit 21) the low index bit, so a `.d` source has only the one-bit index and the
/// low bit must be clear.
fn decode_simd_fp_scalar_indexed(word: u32) -> Option<SimdLift> {
    enum Indexed {
        Fma(FpFmaOp),
        Binary(FpBinaryOp),
    }
    let op = match word & 0xFF80_F400 {
        0x5F80_1000 => Indexed::Fma(FpFmaOp::Madd),
        0x5F80_5000 => Indexed::Fma(FpFmaOp::Msub),
        0x5F80_9000 => Indexed::Binary(FpBinaryOp::Mul),
        0x7F80_9000 => Indexed::Binary(FpBinaryOp::MulX),
        _ => return None,
    };
    let is_double = word & (1 << 22) != 0;
    let high = ((word >> 11) & 1) as u8;
    let low = ((word >> 21) & 1) as u8;
    let index = if is_double {
        if low != 0 {
            return None;
        }
        high
    } else {
        (high << 1) | low
    };
    if index >= if is_double { 2 } else { 4 } {
        return None;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    Some(match op {
        Indexed::Fma(op) => SimdLift::FpScalarFmaIndexed {
            op,
            is_double,
            index,
            rn,
            rm,
            rd,
        },
        Indexed::Binary(op) => SimdLift::FpScalarBinaryIndexed {
            op,
            is_double,
            index,
            rn,
            rm,
            rd,
        },
    })
}

/// The scalar fixed-point `VCVT` family (`SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU` with `#fbits`).
///
/// The encoding is `sf 0 0 1 1110 1 type 1 0000 0 opcode imm6 0 Rn Rd`: `sf` selects the
/// 32- or 64-bit **integer** side, `type` the single or double FP format, `opcode` 2/3 is
/// SCVTF/UCVTF and 24/25 is FCVTZS/FCVTZU, and `imm6 = 64 - fbits`. The architecture limits
/// `fbits` to 32 when the integer side is 32 bits, so a word naming a larger scale is refused
/// rather than executed with a wrapped one.
fn decode_simd_fp_scalar_fixed(word: u32) -> Option<SimdLift> {
    if (word & 0x7FA0_0000) != 0x1E00_0000 {
        return None;
    }
    let is_64 = word & (1 << 31) != 0;
    let is_double = word & (1 << 22) != 0;
    let op = match (word >> 16) & 0x1f {
        2 => FpConvertOp::SCvtf,
        3 => FpConvertOp::UCvtf,
        24 => FpConvertOp::FCvtzs,
        25 => FpConvertOp::FCvtzu,
        _ => return None,
    };
    let fbits = 64 - ((word >> 10) & 0x3f) as u8;
    if !is_64 && fbits > 32 {
        return None;
    }
    Some(SimdLift::FpScalarFixedConvert {
        op,
        fbits,
        is_double,
        is_64,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// The scalar two-register miscellaneous group: the estimates (`FRECPE`, `FRSQRTE`,
/// `FRECPX`), the `#0.0` compares and `FCVTXN`.
///
/// These share the Advanced SIMD encoding space but write a single lane: bit 28 is set (the
/// vector forms have it clear), and `sz` selects binary32 or binary64. The encoding is
/// `0101 1110 1 sz 10000 opcode 10 Rn Rd`, with `U` selecting FRSQRTE over FRECPE and
/// opcode 11111 selecting FRECPX. The compare-against-zero opcodes are `1100`/`1101`/`1110`
/// (GT/GE, EQ/LE, LT) and `FCVTXN` is opcode `10110` with `U = 1`. The fixed-point family is
/// checked first because it has its own `0x1E`/`0x9E` prefix.
fn decode_simd_fp_scalar(word: u32) -> Option<SimdLift> {
    if let Some(lift) = decode_simd_fp_scalar_fixed(word) {
        return Some(lift);
    }
    let is_double = word & (1 << 22) != 0;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    match word & 0xDFBF_FC00 {
        0x5EA1_D800 => {
            let op = if word & (1 << 29) != 0 {
                FpUnaryOp::Rsqrte
            } else {
                FpUnaryOp::Recpe
            };
            Some(SimdLift::FpScalarUnary {
                op,
                is_double,
                rn,
                rd,
            })
        }
        0x5EA1_F800 => Some(SimdLift::FpScalarUnary {
            op: FpUnaryOp::Recpx,
            is_double,
            rn,
            rd,
        }),
        // The scalar compare-against-zero forms: U and the opcode select the relation
        // (U=1 with opcode 0b1110 is unallocated).
        0x5EA0_C800 => Some(SimdLift::FpScalarCmpZero {
            pred: if word & (1 << 29) != 0 {
                FpCmpPred::Ge
            } else {
                FpCmpPred::Gt
            },
            is_double,
            rn,
            rd,
        }),
        0x5EA0_D800 => Some(SimdLift::FpScalarCmpZero {
            pred: if word & (1 << 29) != 0 {
                FpCmpPred::Le
            } else {
                FpCmpPred::Eq
            },
            is_double,
            rn,
            rd,
        }),
        0x5EA0_E800 => {
            if word & (1 << 29) != 0 {
                return None;
            }
            Some(SimdLift::FpScalarCmpZero {
                pred: FpCmpPred::Lt,
                is_double,
                rn,
                rd,
            })
        }
        // Scalar FCVTXN round-to-odd narrows binary64 to binary32 only.
        0x5E21_6800 => {
            if !is_double || word & (1 << 29) == 0 {
                return None;
            }
            Some(SimdLift::FpScalarConvertOdd { rn, rd })
        }
        0x5E30_D800 => Some(SimdLift::FpScalarPairwiseAdd { is_double, rn, rd }),
        0x5EA2_D400 => Some(SimdLift::FpScalarAbd {
            is_double,
            rn,
            rm: ((word >> 16) & 0x1f) as Reg,
            rd,
        }),
        // The scalar FCVTN(S/U)/FCVTP/FCVTM/FCVTZ/FCVTA forms: the round mode and the
        // destination width come from the opcode and sz; U selects the unsigned conversion.
        0x5E21_A800 | 0x5EA1_A800 | 0x5E21_B800 | 0x5EA1_B800 | 0x5E21_C800 => {
            let round = match word & 0xDFBF_FC00 {
                0x5E21_A800 => Some(FpUnaryOp::RoundN),
                0x5EA1_A800 => Some(FpUnaryOp::RoundP),
                0x5E21_B800 => Some(FpUnaryOp::RoundM),
                0x5EA1_B800 => None,
                0x5E21_C800 => Some(FpUnaryOp::RoundA),
                _ => unreachable!(),
            };
            Some(SimdLift::FpScalarConvertRounded {
                round,
                unsigned: word & (1 << 29) != 0,
                is_double,
                rn,
                rd,
            })
        }
        _ => None,
    }
}

/// The three-same floating-point group: arithmetic, fused multiply-add and compares.
///
/// The encoding is `0 Q U 01110 size 1 Rm opcode 1 Rn Rd`. For the floating-point forms the
/// two-bit `size` field carries both the operation variant (bit 23) and the lane format
/// (bit 22): `size = 0b00` is FADD/FMAX/... at 2S/4S, `0b01` the same at 2D, `0b10` the
/// second variant (FSUB/FMIN/FMLS/FCMGT) at 2S/4S and `0b11` that variant at 2D. `U` is a
/// separate modifier: it selects FMUL over FMULX, FCMGE over FCMEQ, FACGE over FACGT, and the
/// FADDP/FCMEQ-against-zero-style forms that stay in T0.
fn decode_simd_fp_three_same(word: u32) -> Option<SimdLift> {
    if (word & 0x9F20_0400) != 0x0E20_0400 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let variant = word & (1 << 23) != 0;
    let double = word & (1 << 22) != 0;
    let opcode = (word >> 11) & 0x1f;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    // A binary64 vector form exists only as .2d (Q = 1). Q = 0 with the double format bit is
    // the scalar encoding, which arrives as Op::FpBinary and never as Op::Simd.
    if double && !q {
        return None;
    }
    let lane = if double { VectorLane::D } else { VectorLane::S };
    let lanes = if double {
        2
    } else if q {
        4
    } else {
        2
    };
    let binary = |op| {
        Some(SimdLift::FpBinary {
            op,
            lane,
            lanes,
            rn,
            rm,
            rd,
        })
    };
    let fma = |op| {
        Some(SimdLift::FpFma {
            op,
            lane,
            lanes,
            rn,
            rm,
            rd,
        })
    };
    let compare = |pred, absolute| {
        Some(SimdLift::FpCmp {
            pred,
            absolute,
            lane,
            lanes,
            rn,
            rm,
            rd,
        })
    };
    let pairwise = || {
        Some(SimdLift::FpPairwiseAdd {
            lane,
            lanes,
            rn,
            rm,
            rd,
        })
    };
    let abd = || {
        Some(SimdLift::FpAbd {
            lane,
            lanes,
            rn,
            rm,
            rd,
        })
    };
    let step = |rsqrt| {
        Some(SimdLift::FpRecipStep {
            rsqrt,
            lane,
            lanes,
            rn,
            rm,
            rd,
        })
    };
    match (opcode, variant, u) {
        (0x1A, false, false) => binary(FpBinaryOp::Add),
        // FADDP shares the opcode with U set; FABD uses the second variant.
        (0x1A, false, true) => pairwise(),
        (0x1A, true, false) => binary(FpBinaryOp::Sub),
        (0x1A, true, true) => abd(),
        (0x1B, false, false) => binary(FpBinaryOp::MulX),
        (0x1B, false, true) => binary(FpBinaryOp::Mul),
        (0x1F, false, true) => binary(FpBinaryOp::Div),
        (0x1F, false, false) => step(false),
        (0x1F, true, false) => step(true),
        (0x1E, false, false) => binary(FpBinaryOp::Max),
        (0x1E, true, false) => binary(FpBinaryOp::Min),
        (0x18, false, false) => binary(FpBinaryOp::MaxNum),
        (0x18, true, false) => binary(FpBinaryOp::MinNum),
        (0x19, false, false) => fma(FpFmaOp::Madd),
        // FMLS negates the multiplicand before the fused operation, which is exactly the
        // scalar FMSUB mapping (and what a qemu-aarch64 probe of the A64 NaN sign shows).
        (0x19, true, false) => fma(FpFmaOp::Msub),
        (0x1C, false, false) => compare(FpCmpPred::Eq, false),
        (0x1C, false, true) => compare(FpCmpPred::Ge, false),
        (0x1C, true, true) => compare(FpCmpPred::Gt, false),
        (0x1D, false, true) => compare(FpCmpPred::Ge, true),
        (0x1D, true, true) => compare(FpCmpPred::Gt, true),
        _ => None,
    }
}

/// The two-register miscellaneous floating-point group: unary operations, compares against
/// zero and the conversions.
fn decode_simd_fp_two_reg(word: u32) -> Option<SimdLift> {
    if (word & 0x9F3E_0C00) != 0x0E20_0800 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let high = word & (1 << 23) != 0;
    let double = word & (1 << 22) != 0;
    let opcode = (word >> 12) & 0x1f;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    // FCVTL/FCVTN (and their 2 forms) move between .2s and .2d and are the one group here that
    // uses the sz bit with Q on the source side: Q = 0 converts the low half, Q = 1 the high
    // half. FCVTXN shares the narrowing opcode with U set and narrows with round-to-odd.
    if double && !high {
        match (opcode, u, q) {
            (0x17, false, false) => {
                return Some(SimdLift::FpConvert {
                    op: FpConvertOp::Widen,
                    lane: VectorLane::S,
                    lanes: 2,
                    rn,
                    rd,
                });
            }
            (0x17, false, true) => {
                return Some(SimdLift::FpConvertHigh {
                    widen: true,
                    rn,
                    rd,
                });
            }
            (0x16, false, false) => {
                return Some(SimdLift::FpConvert {
                    op: FpConvertOp::Narrow,
                    lane: VectorLane::D,
                    lanes: 2,
                    rn,
                    rd,
                });
            }
            (0x16, false, true) => {
                return Some(SimdLift::FpConvertHigh {
                    widen: false,
                    rn,
                    rd,
                });
            }
            (0x16, true, q) => return Some(SimdLift::FpConvertOdd { q, rn, rd }),
            _ => {}
        }
    }
    if double && !q {
        return None;
    }
    let lane = if double { VectorLane::D } else { VectorLane::S };
    let lanes = if double {
        2
    } else if q {
        4
    } else {
        2
    };
    let unary = |op| {
        Some(SimdLift::FpUnary {
            op,
            lane,
            lanes,
            rn,
            rd,
        })
    };
    let cmp_zero = |pred| {
        Some(SimdLift::FpCmpZero {
            pred,
            lane,
            lanes,
            rn,
            rd,
        })
    };
    let convert = |op| {
        Some(SimdLift::FpConvert {
            op,
            lane,
            lanes,
            rn,
            rd,
        })
    };
    let rounded = |round, unsigned| {
        Some(SimdLift::FpConvertRounded {
            round,
            unsigned,
            lane,
            lanes,
            rn,
            rd,
        })
    };
    match (opcode, high, u) {
        (0x0F, true, false) => unary(FpUnaryOp::Abs),
        (0x0F, true, true) => unary(FpUnaryOp::Neg),
        (0x1F, true, true) => unary(FpUnaryOp::Sqrt),
        (0x0C, true, false) => cmp_zero(FpCmpPred::Gt),
        (0x0C, true, true) => cmp_zero(FpCmpPred::Ge),
        (0x0D, true, false) => cmp_zero(FpCmpPred::Eq),
        (0x0D, true, true) => cmp_zero(FpCmpPred::Le),
        (0x0E, true, false) => cmp_zero(FpCmpPred::Lt),
        (0x1D, false, false) => convert(FpConvertOp::SCvtf),
        (0x1D, false, true) => convert(FpConvertOp::UCvtf),
        (0x1B, true, false) => convert(FpConvertOp::FCvtzs),
        (0x1B, true, true) => convert(FpConvertOp::FCvtzu),
        // FCVTN(S/U), FCVTP(S/U), FCVTM(S/U) and FCVTA(S/U) round to integral with the named
        // mode and then convert toward zero (the FCVTZS/FCVTZU core).
        (0x1A, false, false) => rounded(FpUnaryOp::RoundN, false),
        (0x1A, false, true) => rounded(FpUnaryOp::RoundN, true),
        (0x1A, true, false) => rounded(FpUnaryOp::RoundP, false),
        (0x1A, true, true) => rounded(FpUnaryOp::RoundP, true),
        (0x1B, false, false) => rounded(FpUnaryOp::RoundM, false),
        (0x1B, false, true) => rounded(FpUnaryOp::RoundM, true),
        (0x1C, false, false) => rounded(FpUnaryOp::RoundA, false),
        (0x1C, false, true) => rounded(FpUnaryOp::RoundA, true),
        // FRINTN/P/M/Z/A/X/I: opcode 11000/11001 with U and bit 23 selecting the mode.
        (0x18, false, false) => unary(FpUnaryOp::RoundN),
        (0x18, true, false) => unary(FpUnaryOp::RoundP),
        (0x19, false, false) => unary(FpUnaryOp::RoundM),
        (0x19, true, false) => unary(FpUnaryOp::RoundZ),
        (0x18, false, true) => unary(FpUnaryOp::RoundA),
        (0x19, false, true) => unary(FpUnaryOp::RoundX),
        (0x19, true, true) => unary(FpUnaryOp::RoundI),
        // FRECPE / FRSQRTE: U selects the square-root estimate.
        (0x1D, true, false) => unary(FpUnaryOp::Recpe),
        (0x1D, true, true) => unary(FpUnaryOp::Rsqrte),
        _ => None,
    }
}

/// The fixed-point `VCVT` family: `0 Q U 011110 immh immb opcode Rn Rd`.
///
/// `opcode = 111001` is SCVTF/UCVTF and `111111` is FCVTZS/FCVTZU, with `U` selecting the
/// unsigned form. The scale is `fbits = 64 - UInt(immh:immb)` for 32-bit lanes and
/// `128 - UInt(immh:immb)` for 64-bit lanes; `immh` below 4 would name an 8- or 16-bit lane,
/// which the architecture does not encode for this family, so such a word is refused. The
/// scalar encodings share the operation with the `0x1E`/`0x9E` prefix and are decoded by
/// [decode_simd_fp_scalar_fixed].
fn decode_simd_fp_fixed(word: u32) -> Option<SimdLift> {
    if (word & 0x1F00_0400) != 0x0F00_0400 || word & 0x0000_0400 == 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let unsigned = word & (1 << 29) != 0;
    let immh = (word >> 19) & 0xf;
    if immh == 0 {
        return None;
    }
    let imm = (immh << 3) | ((word >> 16) & 0x7);
    let (lane, fbits) = if immh & 0x8 != 0 {
        if !q {
            return None;
        }
        (VectorLane::D, 128 - imm)
    } else {
        if imm < 32 {
            return None;
        }
        (VectorLane::S, 64 - imm)
    };
    if fbits == 0 {
        return None;
    }
    let op = match (word >> 10) & 0x3f {
        0x39 if unsigned => FpConvertOp::UCvtf,
        0x39 => FpConvertOp::SCvtf,
        0x3f if unsigned => FpConvertOp::FCvtzu,
        0x3f => FpConvertOp::FCvtzs,
        _ => return None,
    };
    let lanes = if lane == VectorLane::D {
        2
    } else if q {
        4
    } else {
        2
    };
    Some(SimdLift::FpFixedConvert {
        op,
        fbits: fbits as u8,
        lane,
        lanes,
        rn: ((word >> 5) & 0x1f) as Reg,
        rd: (word & 0x1f) as Reg,
    })
}

/// CMEQ, CMGT, CMGE, CMLE and CMLT against the constant zero.
fn decode_simd_cmp_zero(word: u32) -> Option<SimdLift> {
    if (word & 0x9F3E_0C00) != 0x0E20_0800 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let inverted = word & (1 << 29) != 0;
    let size = (word >> 22) & 0x3;
    let opcode = (word >> 12) & 0x1f;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    // CMGT, CMEQ and CMLT are the U=0 forms of opcodes 8, 9 and 10; CMGE and CMLE are the U=1
    // forms of 8 and 9. Opcode 10 with U=1 is FACGT, an FP operation, so it stays in T0.
    let pred = match (opcode, inverted) {
        (0x8, false) => CmpPred::Sgt,
        (0x8, true) => CmpPred::Sge,
        (0x9, false) => CmpPred::Eq,
        (0x9, true) => CmpPred::Sle,
        (0xa, false) => CmpPred::Slt,
        _ => return None,
    };
    // A single 64-bit lane only exists with Q = 1.
    if size == 3 && !q {
        return None;
    }
    Some(SimdLift::CompareZero {
        pred,
        lane: vector_lane(size),
        q,
        rn,
        rd,
    })
}
const fn vector_lane(size: u32) -> VectorLane {
    match size {
        0 => VectorLane::B,
        1 => VectorLane::H,
        2 => VectorLane::S,
        _ => VectorLane::D,
    }
}

/// The 32-bit pattern an Advanced SIMD modified immediate selects, before `op` complements it.
///
/// `cmode` 0..=13 pairs an even/odd encoding of the same immediate. The even member is the
/// `MOVI`/`MVNI` immediate; the odd member is the `ORR`/`BIC` immediate with the same 32-bit
/// mask. The two 16-bit forms (8 and 10) replicate the halfword into both halves of the 32-bit
/// pattern, which is exactly how the architecture replicates them into 128 bits. `cmode` 12 and
/// 13 are the `MSL #8`/`MSL #16` ones-filled forms (`(imm8 << 8) | 0xff` and
/// `(imm8 << 16) | 0xffff`).
fn modified_immediate_pattern(cmode: u8, imm8: u8) -> Option<u32> {
    let imm = u32::from(imm8);
    Some(match cmode {
        0 | 1 => imm,
        2 | 3 => imm << 8,
        4 | 5 => imm << 16,
        6 | 7 => imm << 24,
        8 | 9 => imm | (imm << 16),
        10 | 11 => (imm << 8) | (imm << 24),
        12 => (imm << 8) | 0xff,
        13 => (imm << 16) | 0xffff,
        _ => return None,
    })
}

/// Replicates a 32-bit pattern into every 32-bit lane of the 128-bit register.
const fn replicate32(pattern: u32) -> u128 {
    let wide = pattern as u128;
    wide | (wide << 32) | (wide << 64) | (wide << 96)
}

/// Replicates a 16-bit pattern into every halfword lane of the 128-bit register.
const fn replicate16(pattern: u16) -> u128 {
    let wide = pattern as u128;
    wide | (wide << 16)
        | (wide << 32)
        | (wide << 48)
        | (wide << 64)
        | (wide << 80)
        | (wide << 96)
        | (wide << 112)
}

/// Expands a `MOVI`/`MVNI` modified immediate into the 128-bit register value.
///
/// `op` complements the immediate (`MVNI`), `cmode` selects the shift/width, and `cmode` 14 is
/// the special pair: `op = 0` replicates the byte into all sixteen lanes, while `op = 1` builds
/// the 64-bit `MOVI Vd.2D` bit pattern (with `Q = 0` that is the architectural `MOVI Dd`
/// scalar form, whose 64-bit result the caller writes into the low half). `cmode` 15 is the FP
/// immediate `FMOV` and returns `None`.
///
/// The table below is pinned by the qemu-derived cases in `tests/vector_immediate.rs`: every
/// `cmode` 0..=14 and both `Q` settings are checked against values captured from
/// qemu-aarch64.
fn modified_immediate(op: bool, cmode: u8, imm8: u8) -> Option<u128> {
    let imm = u64::from(imm8);
    if cmode == 14 {
        if op {
            // MOVI Vd.2D, #imm64: one bit per byte, 0xff for a set bit.
            let mut out = 0u64;
            for bit in 0..8 {
                if imm8 & (1 << bit) != 0 {
                    out |= 0xffu64 << (bit * 8);
                }
            }
            return Some(u128::from(out) | (u128::from(out) << 64));
        }
        // MOVI Vd.16B: the byte replicated into all sixteen lanes.
        let word = imm * 0x0101_0101_0101_0101u64;
        let mut wide = u128::from(word);
        wide |= wide << 64;
        return Some(wide);
    }
    if cmode == 15 {
        return None;
    }
    let pattern = modified_immediate_pattern(cmode, imm8)?;
    let imm32 = if op { !pattern } else { pattern };
    Some(replicate32(imm32))
}

/// The 128-bit mask of an `ORR`/`BIC` modified immediate.
///
/// Only the odd `cmode` values 1, 3, 5, 7, 9 and 11 encode this family: they take the pattern of
/// the even value below them (`cmode & !1`), replicated into every lane, and the caller
/// complements it for `BIC`.
fn bitwise_immediate_mask(cmode: u8, imm8: u8) -> Option<u128> {
    if cmode > 11 || cmode & 1 == 0 {
        return None;
    }
    Some(replicate32(modified_immediate_pattern(cmode & !1, imm8)?))
}
/// The 128-bit floating-point vector type of one lane format.
/// Whether an Arm lane compare with relation `pred` is a signalling compare: `FCMGE`/`FCMGT`/
/// `FCMLE`/`FCMLT`/`FACGE`/`FACGT` raise Invalid Operation on any NaN, `FCMEQ` only on a
/// signalling one.
const fn signalling(pred: FpCmpPred) -> bool {
    matches!(
        pred,
        FpCmpPred::Lt | FpCmpPred::Le | FpCmpPred::Gt | FpCmpPred::Ge
    )
}

const fn fp_vector_ty(lane: VectorLane) -> Type {
    match lane {
        VectorLane::D => Type::V128_F64,
        VectorLane::H => Type::V128_F16,
        _ => Type::V128_F32,
    }
}

const fn width_ty(is_64: bool) -> Type {
    if is_64 { Type::I64 } else { Type::I32 }
}

/// The IR type of a scalar A64 floating-point operation.
const fn fp_ty(is_double: bool) -> Type {
    if is_double { Type::F64 } else { Type::F32 }
}

/// The IR scalar type of one lane of an A64 floating-point arrangement.
const fn lane_fp_ty(lane: VectorLane) -> Type {
    match lane {
        VectorLane::H => Type::F16,
        VectorLane::D => Type::F64,
        _ => Type::F32,
    }
}

/// Expands an 8-bit scalar FP immediate (VFPExpandImm), exactly as rox-interp does.
/// The bit pattern of the exact power of two `2^exponent` in the selected FP format.
///
/// The fixed-point `VCVT` scale is always a normal number: the 32-bit integer side bounds the
/// exponent to `-32..=32` and the 64-bit side to `-64..=64`.
const fn pow2_bits(exponent: i32, is_double: bool) -> u64 {
    if is_double {
        ((1023 + exponent) as u64) << 52
    } else {
        (((127 + exponent) as u32) << 23) as u64
    }
}

fn fp_expand_imm(imm8: u8, is_double: bool) -> u64 {
    let sign = u64::from((imm8 >> 7) & 1);
    let b = u64::from((imm8 >> 6) & 1);
    let two = u64::from((imm8 >> 4) & 3);
    let low = u64::from(imm8 & 0xf);
    if is_double {
        let exponent = ((b ^ 1) << 10) | (if b != 0 { 0xffu64 << 2 } else { 0 }) | two;
        (sign << 63) | (exponent << 52) | (low << 48)
    } else {
        let exponent = ((b ^ 1) << 7) | (if b != 0 { 0x1fu64 << 2 } else { 0 }) | two;
        (sign << 31) | (exponent << 23) | (low << 19)
    }
}

/// Expands an 8-bit scalar binary16 FP immediate (VFPExpandImm with N = 16).
///
/// The layout is the same as [fp_expand_imm] with the format's exponent width: the sign is
/// bit 7, `b` bit 6, `two` bits 5:4 and the fraction bits 3:0, and the exponent is
/// `NOT(b) : Replicate(b, 2) : two`. The fraction occupies the top four bits of the ten-bit
/// fraction field.
fn fp_expand_imm_half(imm8: u8) -> u16 {
    let sign = u16::from((imm8 >> 7) & 1);
    let b = u16::from((imm8 >> 6) & 1);
    let two = u16::from((imm8 >> 4) & 3);
    let low = u16::from(imm8 & 0xf);
    let exponent = ((b ^ 1) << 4) | (if b != 0 { 0x3u16 << 2 } else { 0 }) | two;
    (sign << 15) | (exponent << 10) | (low << 6)
}

/// Whether a decoded region contains an instruction whose result depends on FPCR.
///
/// Such a region needs the entry guard; a region that only moves FP bit patterns (FMOV, the
/// load/store class, lane extract/insert) or that uses no FP at all does not, so the guard costs
/// nothing on integer code.
fn region_uses_fp(guest: &[GuestBlock]) -> bool {
    guest.iter().any(|block| {
        block.insts.iter().any(|inst| {
            matches!(
                inst.op,
                Op::FpUnary { .. }
                    | Op::FpBinary { .. }
                    | Op::FpTernary { .. }
                    | Op::FpCompare { .. }
                    | Op::FpToInt { .. }
                    | Op::IntToFp { .. }
                    | Op::FpConvert { .. }
            ) || matches!(inst.op, Op::Simd { word } if decode_simd_fp(word).is_some())
        })
    })
}

const fn width_mask(is_64: bool) -> u64 {
    if is_64 { u64::MAX } else { 0xffff_ffff }
}

/// A mask of the low `count` bits (`count <= 64`).
const fn ones(count: u32) -> u64 {
    if count >= 64 {
        u64::MAX
    } else {
        (1u64 << count) - 1
    }
}

const fn cond_code(cond: Cond) -> CondCode {
    CondCode::from_bits(cond.bits())
}

const fn logical_bin(op: LogicalOp) -> BinOp {
    match op {
        LogicalOp::And | LogicalOp::AndS | LogicalOp::Bic | LogicalOp::Bics => BinOp::And,
        LogicalOp::Orr | LogicalOp::Orn => BinOp::Or,
        LogicalOp::Eor | LogicalOp::Eon => BinOp::Xor,
    }
}

/// Bytes zeroed by one `DC ZVA`.
///
/// `DCZID_EL0` reports `BS`, the log2 of the block size in words, so the block is
/// `4 << BS` bytes: `BS = 4` gives 64 bytes. `DZ = 0` means `DC ZVA` is permitted. That is the same
/// 64 bytes rox-interp zeroes, and it agrees with the 64-byte `DminLine` this CPU model reports in
/// `CTR_EL0`.
pub const DC_ZVA_BYTES: u64 = 64;

/// Bytes per store in the `DC ZVA` lowering: the widest access the IR and the backend share.
const DC_ZVA_CHUNK: u8 = 16;

/// `ID_AA64PFR0_EL1` (AArch64 Processor Feature Register 0).
///
/// rox-a64 names only the system registers the integer subset needs, so the `ID_AA64*` encodings are
/// spelled out here; the field layout is `(op0, op1, CRn, CRm, op2) = (3, 0, 0, 4, 0)`, the same
/// const rox-system defines.
const ID_AA64PFR0_EL1: SysReg = SysReg::new(3, 0, 0, 4, 0);
/// `ID_AA64ISAR0_EL1` (AArch64 Instruction Set Attribute Register 0).
const ID_AA64ISAR0_EL1: SysReg = SysReg::new(3, 0, 0, 6, 0);
/// `ID_AA64MMFR0_EL1` (AArch64 Memory Model Feature Register 0).
const ID_AA64MMFR0_EL1: SysReg = SysReg::new(3, 0, 0, 7, 0);

/// The value a read-only system register has on this CPU model, when the IR can represent it.
///
/// A lifted `MRS Xt, <reg>` becomes one IR `i64` constant. That is exact for these registers: none
/// of them is writable from the lifted subset, none has a read side effect, and none depends on the
/// guest's mode or on time. The values are **not invented here** - each is the value another tier
/// already reports:
///
/// | register | value | provenance |
/// |---|---|---|
/// | `MIDR_EL1` | `0x410f_d0c0` | `rox_interp`'s `MIDR`: implementer `0x41` (Arm), part `0xd0c` (Neoverse N1) |
/// | `CTR_EL0` | `0x8444_c004` | `rox_interp`'s `CTR_EL0`: `IminLine` = `DminLine` = 4, i.e. 64-byte lines |
/// | `DCZID_EL0` | `0x4` | `rox_interp`'s `DCZID_EL0`: `DZ` = 0 (permitted), `BS` = 4 (64-byte block) |
/// | `CNTFRQ_EL0` | `1_000_000_000` | `rox_interp`'s `CNTFRQ`: a 1 GHz counter |
/// | `ID_AA64PFR0_EL1` | `0x22` | `rox_system::cpu`'s `fallback_mrs`: EL0 and EL1 present, FP and AdvSIMD present |
/// | `ID_AA64ISAR0_EL1` | `0x1_1120` | `rox_system::cpu`'s `fallback_mrs` (QEMU `cortex-a57` values) |
/// | `ID_AA64MMFR0_EL1` | `0x1124` | `rox_system::cpu`'s `fallback_mrs`: `PARange` 44-bit, 16-bit ASIDs |
///
/// # Tier differences, documented rather than hidden
///
/// * `rox_interp` does not implement `MRS` of the three `ID_AA64*` registers, so on T0 a guest that
///   reads one traps as unimplemented while T2 returns the rox-system value. When rox-interp grows
///   these registers it must adopt these same values; the constants are the single source of truth
///   for that.
/// * The S executor (`rox_system`) uses its own `CNTFRQ_EL0` = 62,500,000 for the `virt` generic
///   timer and `MIDR_EL1` = `0x411f_d070`. T2 follows the **user-mode** interpreter, because the T2
///   dispatcher only runs user-mode guests and T0 is both its fallback and its differential oracle.
///
/// Everything else is deliberately refused rather than approximated:
///
/// * `SCTLR_EL1`, `TTBR0_EL1`, `TCR_EL1` and the other EL1 control registers are mutable and
///   mode-dependent, and the IR has no key for them; `MRS SCTLR_EL1` also traps in rox-interp.
/// * `FPCR` and `FPSR` are FP state, which the IR models only as `StateKey::Fpcr` (a 32-bit control
///   word, not an `MRS` result) and which this slice does not lift.
/// * `NZCV` and `DAIF` are not plain 64-bit integers: `nzcv` is a typed flag tuple in the IR.
/// * `TPIDRRO_EL0` is architecturally a different register from the thread pointer the IR holds,
///   even though rox-interp currently returns the same value for both.
/// * `CNTVCT_EL0` and `CNTPCT_EL0` are not constant.
/// * `MPIDR_EL1`, `CURRENT_EL` and `SPSEL` are constant in user mode, but they are not part of this
///   slice's register set; leaving them in T0 keeps one behaviour per register rather than two
///   subtly different ones.
pub fn system_register_constant(reg: SysReg) -> Option<u64> {
    if reg == SysReg::MIDR_EL1 {
        Some(0x410f_d0c0)
    } else if reg == SysReg::CTR_EL0 {
        Some(0x8444_c004)
    } else if reg == SysReg::DCZID_EL0 {
        Some(0x4)
    } else if reg == SysReg::CNTFRQ_EL0 {
        Some(1_000_000_000)
    } else if reg == ID_AA64PFR0_EL1 {
        Some(0x22)
    } else if reg == ID_AA64ISAR0_EL1 {
        Some(0x1_1120)
    } else if reg == ID_AA64MMFR0_EL1 {
        Some(0x1124)
    } else {
        None
    }
}

fn system_name(op: SysOp) -> &'static str {
    match op {
        SysOp::Nop => "nop",
        SysOp::Hint(_) => "hint",
        SysOp::Yield => "yield",
        SysOp::Wfe => "wfe",
        SysOp::Wfi => "wfi",
        SysOp::Sev => "sev",
        SysOp::Sevl => "sevl",
        SysOp::Dmb(_) => "dmb",
        SysOp::Dsb(_) => "dsb",
        SysOp::Isb => "isb",
        SysOp::Clrex => "clrex",
        SysOp::Mrs { .. } => "mrs",
        SysOp::Msr { .. } => "msr",
        SysOp::Svc(_) => "svc",
        SysOp::Hvc(_) => "hvc",
        SysOp::Smc(_) => "smc",
        SysOp::Brk(_) => "brk",
        SysOp::Hlt(_) => "hlt",
        SysOp::Cache { .. } => "cache maintenance",
    }
}

/// A CCMP/CCMN flag-image witness: the carry input plus the two operands of one add (or
/// subtract) whose NZCV result is exactly the encoded 4-bit image.
type FlagWitness = Option<(u8, u64, u64)>;

/// Witnesses for the CCMN (add) form, 32-bit operands. Index i produces image i.
const ADD_WITNESS_32: [FlagWitness; 16] = [
    Some((0, 0x0, 0x1)),
    None,
    Some((0, 0x80, 0xffff_fffc)),
    Some((0, 0x8000_0000, 0x8000_0001)),
    Some((0, 0x0, 0x0)),
    None,
    Some((0, 0x100, 0xffff_ff00)),
    Some((0, 0x8000_0000, 0x8000_0000)),
    Some((0, 0x0, 0x8000_0000)),
    Some((0, 0x1, 0x7fff_ffff)),
    Some((0, 0x8000_0005, 0xffff_fffc)),
    None,
    None,
    None,
    None,
    None,
];

/// Witnesses for the CCMP (subtract) form, 32-bit operands.
const SUB_WITNESS_32: [FlagWitness; 16] = [
    Some((1, 0x0, 0x8000_0001)),
    None,
    Some((1, 0x1, 0x0)),
    Some((1, 0x8000_0000, 0x1)),
    Some((0, 0x0, 0xffff_ffff)),
    None,
    Some((1, 0x0, 0x0)),
    Some((0, 0x8000_0000, 0x7fff_ffff)),
    Some((1, 0x0, 0x1)),
    Some((1, 0x0, 0x8000_0000)),
    Some((1, 0x8000_0000, 0x0)),
    None,
    None,
    None,
    None,
    None,
];

/// Witnesses for the CCMN (add) form, 64-bit operands.
const ADD_WITNESS_64: [FlagWitness; 16] = [
    Some((0, 0x0, 0x1)),
    None,
    Some((0, 0x80, 0xffff_ffff_ffff_fffc)),
    Some((0, 0x8000_0000_0000_0000, 0x8000_0000_0000_0001)),
    Some((0, 0x0, 0x0)),
    None,
    Some((0, 0x100, 0xffff_ffff_ffff_ff00)),
    Some((0, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000)),
    Some((0, 0x0, 0x8000_0000_0000_0000)),
    Some((0, 0x1, 0x7fff_ffff_ffff_ffff)),
    Some((0, 0x8000_0000_0000_0005, 0xffff_ffff_ffff_fffc)),
    None,
    None,
    None,
    None,
    None,
];

/// Witnesses for the CCMP (subtract) form, 64-bit operands.
const SUB_WITNESS_64: [FlagWitness; 16] = [
    Some((1, 0x0, 0x8000_0000_0000_0001)),
    None,
    Some((1, 0x1, 0x0)),
    Some((1, 0x8000_0000_0000_0000, 0x1)),
    Some((0, 0x0, 0xffff_ffff_ffff_ffff)),
    None,
    Some((1, 0x0, 0x0)),
    Some((0, 0x8000_0000_0000_0000, 0x7fff_ffff_ffff_ffff)),
    Some((1, 0x0, 0x1)),
    Some((1, 0x0, 0x8000_0000_0000_0000)),
    Some((1, 0x8000_0000_0000_0000, 0x0)),
    None,
    None,
    None,
    None,
    None,
];

/// The witness for an encoded CCMP/CCMN flag image, when one exists.
///
/// An nzcv value can only be produced by NzcvFromBin/NzcvFromLogic, and the flag image of an
/// add or subtract is constrained: Z implies N = 0, and V = 1 implies either (C = 0 and N = 1)
/// or (C = 1 and N = 0). Images 0b0001, 0b0101, 0b1011 and 0b11xx are therefore
/// unrepresentable, and the lifter keeps those instructions in T0. The other nine images each
/// have a witness, so their conditional compares lower to one flag producer.
const fn flag_image_witness(image: u8, is_64: bool, subtract: bool) -> FlagWitness {
    let table = match (subtract, is_64) {
        (false, false) => &ADD_WITNESS_32,
        (true, false) => &SUB_WITNESS_32,
        (false, true) => &ADD_WITNESS_64,
        (true, true) => &SUB_WITNESS_64,
    };
    table[(image & 0xf) as usize]
}

/// A diagnostic family name for unsupported operations.
fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Unallocated => "unallocated",
        Op::Nop => "nop",
        Op::Halt => "halt",
        Op::AddSubImm { .. } => "add/sub immediate",
        Op::AddSubReg { .. } => "add/sub register",
        Op::AddSubExtended { .. } => "add/sub extended",
        Op::AddSubCarry { .. } => "add/sub with carry",
        Op::LogicalImm { .. } => "logical immediate",
        Op::LogicalReg { .. } => "logical register",
        Op::MoveWide { .. } => "move wide",
        Op::Bitfield { .. } => "bitfield",
        Op::Extract { .. } => "extract",
        Op::CondSelect { .. } => "conditional select",
        Op::CondCompare { .. } => "conditional compare",
        Op::PcRel { .. } => "pc-relative address",
        Op::Madd { .. } => "multiply-add",
        Op::MulLong { .. } => "multiply long",
        Op::MulHigh { .. } => "multiply high",
        Op::Div { .. } => "divide",
        Op::VarShift { .. } => "variable shift",
        Op::Count { .. } => "count/reverse",
        Op::Crc32 { .. } => "crc32",
        Op::Branch { .. } => "branch",
        Op::BranchLink { .. } => "branch with link",
        Op::BranchReg { .. } => "branch register",
        Op::BranchLinkReg { .. } => "branch with link register",
        Op::Ret { .. } => "return",
        Op::CondBranch { .. } => "conditional branch",
        Op::CompareBranch { .. } => "compare branch",
        Op::TestBranch { .. } => "test branch",
        Op::LoadStore { .. } => "load/store",
        Op::LoadStorePair { .. } => "load/store pair",
        Op::LoadStoreExclusive { .. } => "exclusive load/store",
        Op::Atomic { .. } => "atomic",
        Op::System { .. } => "system",
        Op::FpCompare { .. } => "fp compare",
        Op::FpUnary { .. } => "fp unary",
        Op::FpBinary { .. } => "fp binary",
        Op::FpTernary { .. } => "fp ternary",
        Op::FpCondSelect { .. } => "fp conditional select",
        Op::FpToInt { .. } => "fp to integer",
        Op::IntToFp { .. } => "integer to fp",
        Op::FpConvert { .. } => "fp convert",
        Op::FpMov { .. } => "fp move",
        Op::FpMovGpr { .. } => "fp/gpr move",
        Op::FpMovImm { .. } => "fp immediate",
        Op::Simd { .. } => "simd",
        // SVE has no T2 translation yet; name it rather than failing the exhaustive match.
        _ => "sve",
    }
}
