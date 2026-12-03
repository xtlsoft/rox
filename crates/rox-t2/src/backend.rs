//! The executable T2 x86-64 backend for the integer subset.
//!
//! The backend lowers a verified region to a short x86-64 sequence per SSA value. Two register
//! allocation strategies share one emitter, selected by [BackendConfig::alloc]:
//!
//! * [AllocKind::StackSlots] is the reference path: every SSA value gets its own 8-byte frame
//!   slot and nothing is allocated. It is deliberately slow, and it is the kill switch.
//! * [AllocKind::LinearScan] runs the linear-scan allocator in [crate::regalloc_linear] over the
//!   region's live intervals and keeps the five callee-saved registers (RBX, R12-R15) full of
//!   values; everything else still lives in its slot. [BackendConfig::from_lifted_region], the
//!   constructor the dispatcher (and therefore the CLI) uses, selects it, so the production path
//!   is the allocated one; [BackendConfig::default] and [BackendConfig::new] stay on the
//!   reference path for hand-built IR, and [BackendConfig::with_alloc] switches any config.
//!
//! The allocator never changes the ABI, the frame layout rules or the exit/state-map
//! materialisation: a value's home is either a register or its slot, and every lowering sequence
//! reads and writes homes through the same two helpers. Unsupported IR is rejected instead of
//! miscompiled.
//!
//! # ABI
//!
//! ```text
//! extern "sysv64" fn(state: *mut CpuState, guest_base: *mut u8) -> u64
//!     RDI = state       (the guest CpuState, see rox-state)
//!     RSI = guest_base  (host address added to every guest address)
//!     RAX = return value, the exit encoding below
//! ```
//!
//! The generated code:
//!
//! * preserves every callee-saved register (RBX, RBP, R12-R15). There is no frame pointer: the
//!   frame is addressed from RSP, so linear scan may use RBX, R12-R15 and RBP for values (and
//!   RSI too, for [BackendConfig::identity_base]). Every region saves the same fixed set
//!   ([ALLOCATABLE]) whatever it uses, because chained regions share one set of saves;
//! * keeps RSP balanced: the external entry is "push <ALLOCATABLE>" (plus the guard's generation
//!   check), then the *chained entry* ([CompiledFunction::chain_entry_offset]) is
//!   "sub rsp, frame + 8" with the guard address stored in the word above the frame. The
//!   epilogue is "lea rsp, [rsp + frame + 8]; pop <ALLOCATABLE, reversed>; ret"; a chained exit
//!   only releases the frame ("lea rsp, [rsp + frame + 8]") and jumps to the target's chained
//!   entry. Call sequences move RSP temporarily and never touch a frame slot while they do;
//! * uses only the caller-saved registers RAX, RCX, RDX and R8-R11 as scratch, XMM0-XMM6 as
//!   vector scratch, and RDI/RSI as read-only inputs (RSI is an allocatable register instead
//!   when the region is compiled for an identity guest base). No allocated value ever lives in a scratch
//!   register (the allocator hands out GPRs only), so every lowering sequence can pick scratch
//!   without consulting the allocation. Every SSE instruction is the 128-bit VEX form, which
//!   zeroes bits 255:128 of its destination, so generated code never dirties the upper YMM
//!   halves and needs no `vzeroupper` before it returns;
//! * performs no host calls, so it never needs 16-byte stack alignment inside the body (the
//!   prologue still leaves RSP 16-byte aligned after the frame allocation).
//!
//! Guest memory is addressed as "RSI + guest_address". A true identity mapping (guest virtual
//! address == host virtual address, docs/design/05) passes "guest_base = 0"; the slice-based
//! entry point on [CompiledRunner] passes the slice base instead, so tests can use guest
//! addresses as offsets into a plain allocation.
//!
//! ## Exit encoding
//!
//! **Exit ABI version 3** ([EXIT_ABI_VERSION]). The u64 return value is
//!
//! ```text
//! return = (region_id << 32) | (exit_site_index << 8) | reason
//! ```
//!
//! The reason is [ExitReason] in the low byte, "exit_site_index" indexes
//! [CompiledFunction::exits] and `region_id` is [BackendConfig::region_id]. Version 2 added
//! reason 3 and the computed target below; version 3 adds the region tag, because a chained
//! exit belongs to the last region of the chain and its site index is local to *that* function.
//! A single-region compile with region 0 keeps the version-2 bit pattern. The site record names
//! the IR block, its state map, the reason, the optional guest PC bound in [BackendConfig] and
//! the optional target register. Generated code writes the next guest PC to "state.pc" whenever
//! it knows it, so a dispatcher may simply continue from "state.pc". The reasons are:
//!
//! | value | meaning |
//! |---|---|
//! | 0 Dispatch | return to the dispatcher; "state.pc" is written when the site has a PC |
//! | 1 Syscall | a supervisor call; "state.pc" is the bound resumption PC |
//! | 2 Halt | a halt / stop; "state.pc" is written when the site has a PC |
//! | 3 Indirect | a BR/BLR/RET whose target was computed from the guest state; "state.pc" is written |
//!
//! The lifter emits a region exit for every out-of-region edge and for BR/BLR/RET/SVC/HLT.
//! Because the IR does not carry guest PCs, the PC of a statically known exit is supplied by
//! [BackendConfig] (keyed by the block that holds the exit terminator);
//! [BackendConfig::from_lifted_region] builds that table from a [crate::lifter::LiftedRegion].
//! Without a binding the site still exists (so the dispatcher can map it), but no PC is written.
//!
//! An indirect branch or a return has no statically known target, but it does have an
//! architectural one: the value of Rn for BR/BLR (the link register is already written, so the
//! target is whatever Rn holds at the exit) and of Rn for RET (x30 for the common form). The
//! lifter records that register in [crate::lifter::RegionExit::target_reg] and
//! [BackendConfig::from_lifted_region] turns it into [ExitTarget::Register]; the exit sequence
//! loads the register from "CpuState" and stores it to "state.pc", and the exit reports
//! [ExitReason::Indirect]. The dispatcher can therefore continue at the returned PC without
//! re-executing the branch.
//!
//! ## Chaining
//!
//! With [BackendConfig::chain_table] set to a [DispatchTable] base, the same exit first probes
//! that table. It hashes the target PC (a Knuth multiplicative hash of `pc >> 2`, masked to the
//! table size), loads the slot's full 64-bit tag, and compares it against the target. On a match
//! with a nonzero entry it increments the table's hit counter, releases its own frame and jumps
//! straight into the target region's **chained entry** (after the register saves, which the
//! region the caller entered made once for the whole chain). The target therefore runs with the
//! same ABI state (RDI = `CpuState`, RSI = guest base), builds its own frame, and its eventual
//! `ret` restores the saves and returns to the original Rust caller of the first region. On a miss the exit increments the table's miss counter and returns
//! [ExitReason::Indirect] with the target in "state.pc", so the dispatcher can compile it and
//! retry; the next visit hits. The probe uses only caller-saved scratch registers (R10, R11 and
//! RAX) and never touches RDI/RSI or an allocator home.
//!
//! A region is published in the table (guest PC -> chained entry,
//! [CompiledRunner::chain_entry_address]) by its owner after
//! [compile_function] and [CompiledRunner::new] have succeeded. A target compiled later is
//! therefore a miss first and a hit afterwards. The table base is an immediate in the generated
//! code: the table must outlive the code, must not move, and must be cleared in place before its
//! executable memory is retired. [BackendConfig::clear_chain_table] (or simply never setting a
//! table) is the kill switch, which keeps the version-2 behaviour exactly.
//!
//! The one case with no architectural target left in the state is `BLR x30`, whose link write
//! overwrites the only copy of the target. Its exit carries no target at all, so it cannot probe
//! the table: the dispatcher finishes that single instruction in the interpreter, exactly as in
//! version 1.
//!
//! A guest call is not a call in the IR: the lifter writes the link register and turns a BL into
//! an ordinary bound dispatch exit whose PC is the callee, so a region that contains a call
//! compiles without any backend support for call terminators. A BLR stops the region as an
//! indirect exit carrying its computed target.
//!
//! Exits materialise the terminator's [rox_ir::StateMap] into "CpuState" first: every
//! "StateLocation::Value" entry is stored into its architectural home, while "Home" entries are
//! left untouched (the region's "SetState" instructions write guest state as they execute, so a
//! home entry is already current). In-region branches and conditional branches do **not**
//! materialise their state maps, because no observation can happen between them and the next
//! exit; every exit map is complete for "live_out", so the exit is still precise.
//!
//! # Frame and value slots
//!
//! The frame is allocated once, after the register saves, and never changes. Writing `top` for
//! `rsp + frame` (the address just above the frame, where the saved registers start):
//!
//! ```text
//! top + 0        the saved registers
//! top - 8        first stack-resident SSA value
//! top - 16       next stack-resident SSA value
//! ...            one 8-byte slot per value that is not in a register
//! top - 8*N      edge-copy staging area (two 8-byte units per block parameter)
//! ...            frame size is a multiple of 16
//! ```
//!
//! On the stack-slot path every value has a slot and the slot of value `v` is
//! `top - 8*(v+1)`, exactly as before. On the linear-scan path only values that are spilled (or
//! never allocated, including dead ones) have a slot, numbered in value order.
//!
//! An `i128` value is always stack-resident and owns a **16-byte slot pair**: an even slot unit
//! `s`, appended after the allocator's narrow slots, holding the **low** word at `top - 8*(s+2)`
//! and the **high** word at `top - 8*(s+1)`. The pair is therefore little-endian in memory and
//! the 16 bytes starting at the low word are exactly the architectural value, which lets the
//! vector lowerings load and store a whole V register with one unaligned 16-byte SSE move. The
//! allocator's own (8-byte) slot numbering and register choices are untouched: a register home the
//! allocator may have reserved for an `i128` value is simply never used. An edge copy treats the
//! pair as two independent 8-byte moves, so wide values take part in the same
//! parallel-copy/cycle-breaking machinery as narrow ones.
//!
//! A value in a register and a value in a slot obey the same invariant: it is **zero-extended to
//! 64 bits and masked to its IR type width**, so it never contains bits outside its type. "i1"
//! values are 0 or 1; "nzcv" values are the 4-bit tuple "N<<3 | Z<<2 | C<<1 | V" used throughout
//! rox-ir. Because every value has exactly one home, an edge copy is a parallel assignment over
//! homes: the emitter orders the copies (skipping those whose source and destination are the same
//! location), breaks cycles through R11, and stages any source that is read twice in a staging
//! slot first. Swaps such as "bb(v1, v0)" and rotations therefore cannot clobber an argument.
//!
//! # Supported IR
//!
//! * "Constant(Int)" for widths 1..=64;
//! * "Binary" Add, Sub, Mul, SDiv, UDiv, SRem, URem, SMulHigh, UMulHigh, And, Or, Xor;
//! * "Unary" Not, Neg, Clz (zero yields the width) and Rbit (bit reversal of the type width);
//! * "ReverseBytes" for 2-, 4- and 8-byte groups, i.e. A64 REV16/REV32/REV64;
//! * "Shift" Shl, Lshr, Ashr (with the IR's saturating "amount >= width" semantics);
//! * "Rotate" Rotl, Rotr for widths 8, 16, 32 and 64;
//! * "Compare" with every [CmpPred], signed and unsigned, at every width 1..=64;
//! * "Select"; "Cast" Zext/Sext/Trunc; "Bitcast" between equal-width integers;
//! * "Constant(Int)" for widths up to 64 and the 128-bit scalar; `i128` is a **storage** type;
//! * "Load"/"Store" of 1, 2, 4, 8 and 16 bytes, signed and unsigned loads,
//!   "AliasClass::GuestMemory" and "MemoryOrder::Relaxed" only. A 16-byte access moves an
//!   `i128` as two little-endian words, with the low word at the guest address and the high
//!   word at guest address + 8;
//! * "AtomicRmw" for LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN/SWP/CAS/CASP at
//!   1/2/4/8-byte elements (CASP packs two 4- or 8-byte elements into an `i128`), and
//!   "ExclusiveLoad"/"ExclusiveStore" for LDXR/LDAXR/STXR/STLXR at 1/2/4/8 bytes. The
//!   generated code uses plain loads/stores plus x86 `cmov` because the guest model is
//!   single-threaded; every operation still performs the same linear read-modify-write T0
//!   does. The exclusive monitor is the `CpuState::exclusive_*` state shared with rox-interp;
//!   any `MemoryOrder` is accepted because x86 TSO orders one thread's accesses already;
//! * "GetState"/"SetState" for x0..x30, SP, NZCV, TPIDR_EL0 (the TLS thread pointer) and
//!   v0..v31. A V register is the architectural 128-bit container as a scalar `i128`: both
//!   halves are copied through RAX, so no allocatable register is involved;
//! * "Cast" between the integer widths including `i64 <-> i128` (a zero/sign-extending widening
//!   or a low-word truncation) and "Bitcast" at equal width, where `i128` is a 16-byte slot copy;
//! * "VectorBin" (lane-wise `vpaddb/w/d/q`, `vpsubb/w/d/q`, the wrapping halfword/dword
//!   multiply `vpmullw`/`vpmulld`, and an 8-bit multiply emulated from two 16-bit products, one
//!   per byte parity, since AVX2 has no byte multiply; plus the bitwise `vpand`/`vpor`/
//!   `vpxor`), "VectorDup" (`vpbroadcastb/w/d/q` from one scalar lane) and "VectorCmpZero"
//!   (`vpcmpeq*`/`vcmpgt*` plus an all-ones xor, for every [CmpPred] against zero) over `i128`
//!   containers at every [VectorLane] and both `Q` settings. A `Q = 0` operation zeroes bits
//!   127:64 with `vmovq`, exactly as the architectural D-register write rule requires;
//! * "VectorLaneExtract"/"VectorLaneInsert" (`vpextrb/w/d/q` and `vpinsrb/w/d/q`), "VectorExt"
//!   (`vpalignr`; a 64-bit EXT first packs the two low words with `vpunpcklqdq`), "VectorPermute"
//!   (two `vpshufb` selections from compile-time masks and one `vpor`), "VectorShiftImm"
//!   (`vpsll*`/`vpsrl*`/`vpsra*` per lane, with an unpack/shift/mask/`vpackuswb` sequence for
//!   byte lanes and a compare/mask sequence for the 64-bit arithmetic shift), "VectorCmp"
//!   (`vpcmpeq*`/`vpcmpgt*` plus an operand swap or all-ones xor, and a sign-bit bias for the
//!   unsigned predicates), "VectorMulLong" (`vpmullw`/`vpmulld` after a widening unpack, or
//!   `vpmuldq`/`vpmuludq` after a `vpshufd` that moves the selected dword pair into the even
//!   positions), "VectorMulAdd" (`vpmullw`/`vpmulld` plus `vpadd*`/`vpsub*`, with an
//!   unpack/multiply/accumulate/mask/`vpackuswb` sequence for byte lanes), "VectorPairwise"
//!   (one `vpshufb` + `vpshufd` per source separates even and odd lanes, the lane-wise
//!   add/min/max pairs them, and a qword/dword unpack joins the two sources; a `.2d` `ADDP`
//!   uses two `vpshufd` swaps and `vpaddq`), "VectorTable" (`psubusb`/`pcmpeqb` index windows,
//!   one `vpshufb` per table register, `vpor` accumulation and `vpandn` for the `TBX` merge),
//!   "VectorShiftLong" (a widening unpack with a zero register or a lane sign mask, then
//!   `vpsllw/d/q`) and "VectorShiftReg" (sign-extend each amount's low byte, compute the left
//!   shift and the negated right shift at once, and select by the count's sign; `SSHL .2d`
//!   builds AVX2's missing 64-bit arithmetic shift from the logical shift and the lane sign);
//! * "NzcvFromBin" (native x86 flags for widths 8/16/32/64 in the common lifted cases, a
//!   width-generic bit formula for every other width and carry input), "NzcvFromLogic",
//!   "NzcvTest" and "Cond";
//! * terminators "Br", "CondBr", "Unreachable" and value-less "Ret", including block parameters
//!   and parallel copies at every edge.
//!
//! Integer division and remainder follow the rox-ir contract exactly: a zero divisor yields
//! zero (both quotient and remainder), a signed minimum divided by -1 yields the minimum (and a
//! remainder of zero) as AArch64 SDIV does, and the operands are widened to 64-bit slots before
//! an x86-64 `idiv`/`div`. The explicit divisor-zero and INT64_MIN/-1 guards keep the host
//! `#DE` trap out of generated code; narrower signed widths cannot overflow 64-bit `idiv` once
//! sign-extended, so they need no overflow guard.
//!
//! High multiply is exact at every supported width: one-operand `mul`/`imul` forms the full
//! 128-bit product in RDX:RAX and `shrd` extracts the high half at widths below 64. CLZ
//! special-cases zero because x86 `bsr` leaves its destination undefined for a zero source;
//! RBIT and byte reversal use shift-and-mask ladders, so the backend needs no host feature
//! beyond the x86-64-v3 baseline.
//!
//! The 128-bit vector lowerings are exact, not approximate: the lane sizes and the `Q` bit are the
//! host forms, `vpadd*`/`vpsub*` wrap within the lane exactly as A64 does, and every compare
//! predicate against the constant zero has an exact host sequence (only `vpcmpeq*`, `vpcmpgt*` and
//! an all-ones xor are needed because the right-hand side is zero). An `i128` value is never
//! register-allocated, so a vector operation reads and writes slot pairs; XMM0-XMM6 are scratch.
//!
//! # Scalar floating point
//!
//! Floating-point values (`f32` and `f64`) live in their own 8-byte frame slots - never in an
//! allocated GPR - and every lowering moves one operand pair through XMM0-XMM3 with VEX.128
//! scalar forms: `vaddss`/`vaddsd`, `vsubss/sd`, `vmulss/sd`, `vdivss/sd`, `vsqrtss/sd`,
//! `vminss/sd`, `vmaxss/sd`, `vandps`/`vxorps` for FABS/FNEG, `vucomiss/sd`/`vcomiss/sd`
//! for compares, the `vcvtsi2ss/sd`, `vcvttss/sd2si`, `vcvtss2sd`/`vcvtsd2ss` conversion
//! family and `vfmadd231ss/sd` for the fused multiply-add. FMA3 is part of the x86-64-v3
//! baseline this backend already requires (AVX2 is used unconditionally), so no runtime feature
//! check is involved.
//!
//! Binary16 (`f16`/`v128<8xf16>`) is lowered through the F16C pair `vcvtph2ps`/`vcvtps2ph`,
//! which is part of the same x86-64-v3 baseline: scalar and packed `FADD`/`FSUB`/`FMUL`/`FDIV`
//! and `FSQRT` promote to binary32, compute there and narrow back, which is correctly rounded
//! because 24 >= 2 * 11 + 2 (the promotion and the narrowing are exact and the only rounding
//! that can differ is the final one). `FABS`/`FNEG` are 16-bit sign operations and never leave
//! the half format, so they do not quieten a NaN; `FCVT` uses the hardware conversion, with
//! binary16<->binary64 composed as the exact widenings and the round-to-odd narrowing. The
//! packed forms work four lanes at a time and carry the same explicit repair for AArch64's
//! signalling-NaN priority, which `vcvtph2ps` would otherwise hide by quietening the operand.
//! The rounding-to-integral forms promote, round in binary32 and narrow (the integral result is
//! always representable). `FMIN`/`FMAX`/`FMINNM`/`FMAXNM` never round their decision
//! through another format: the backend compares the promoted values for the numeric order but
//! selects the raw half encodings, so the half-format NaN propagation and signed-zero rules are
//! exact. Half compares promote both operands, which is exact and order-preserving. The scalar
//! integer<->half and fixed-point conversions are composed by the lifter from the exact half
//! widen/narrow conversions and the binary32/binary64 integer conversions. Fused half
//! arithmetic is rejected: one rounding of a half expression is not two roundings through
//! binary32, and the IR verifier already refuses it (see `rox_ir::InstKind::FpFma`).
//!
//! BFloat16 conversions do not use F16C. The single-to-BFloat16 narrowing is the integer rule
//! `(x + 0x7fff + ((x >> 16) & 1)) >> 16` on the binary32 encoding, with the NaN payload and
//! quiet bit repaired separately; the widening is a 16-bit shift into the high half. Both are
//! exact expressions of `BFCVT`'s round-to-nearest-even rule and its subnormal range, and the
//! packed form compacts four rounded lanes with one `vpshufb`. The BFloat16 dot-product forms
//! are composed by the lifter from these conversions and ordinary binary32 arithmetic, so the
//! backend needs no BF16 arithmetic instruction.
//!
//! The lowering is exact under the **AArch64 default FP environment** (round to nearest ties to
//! even, no flush-to-zero, no default NaN, no alternative half-precision): every A64 rounding,
//! NaN-propagation and saturation rule is reproduced, including the default NaN of an invalid
//! operation, the signalling-NaN-first `FPProcessNaNs` order, the FMIN/FMAX zero-sign rule and
//! the saturating `FCVTZS`/`FCVTZU` conversions. The IR cannot name a different environment,
//! so a guest that changes FPCR must not be executed by this backend: the lifter emits an
//! FP-environment guard at region entry (see `crate::lifter`) that sends such a region back to
//! T0. FPSR is carried as guest state and read/written exactly, but the FP instructions do not
//! accumulate exception flags, so a program that observes FPSR after T2 floating point is a
//! documented gap rather than a silent difference.
//!
//! Everything else is rejected with [BackendError::Unsupported]: calls, lane-typed vector/SVE
//! values and state, memory orders other than relaxed, non-guest alias classes, integer widths
//! between 65 and 127, rotates at unusual widths, and every **scalar** 128-bit operation
//! (arithmetic, compares, selects, flag producers and shifts). A function that fails the rox-ir
//! verifier is rejected with [BackendError::InvalidIr] before any code is emitted.
//!
//! # Documented gaps
//!
//! * No coalescing beyond the first-operand and edge-argument hints, no live-range splitting and
//!   no rematerialisation: a spilled value is reloaded and stored at every use and definition.
//!   The code is still several times larger than a T1 template block, so T2 is not yet a hot-path
//!   win; the allocator exists to make the region compiler's output measurable and correct.
//! * Calls: the only `Terminator::Call` the backend lowers is `CallTarget::Helper { id }`, with
//!   id 0 the single-instruction SVE/SME interpreter helper (crate::helper) and id 1 the native
//!   SVE step (crate::sve). Both are real host calls, so that one sequence aligns RSP and
//!   preserves RDI/RSI; every other call target stays unsupported. The lifter turns a guest BL
//!   into an ordinary bound dispatch exit, so no guest call reaches here.
//! * The vector slice is integer add/subtract/and/orr/eor, a scalar broadcast, compares against
//!   zero and against another container, lane extract/insert, `EXT`, `ZIP`/`UZP`/`TRN`,
//!   immediate shifts, widening multiplies, `MLA`/`MLS` at 8/16/32-bit lanes, the pairwise
//!   `ADDP`/`SMAXP`/`UMAXP`/`SMINP`/`UMINP` reductions, `TBL`/`TBX`, the widening shifts and
//!   the 32/64-bit register shifts, plus V state and 16-byte memory. There is no saturating or
//!   narrowing form, no sub-dword variable shift, no SIMD FP arithmetic and no CRC. Pair
//!   and vector exclusives are refused. Permutations are exact but use the general two-`vpshufb` lowering rather than the
//!   shorter `vpunpck*` forms some of them have, because the compile-time mask is uniform across
//!   every operation, lane width and `Q`.
//! * An `i128` value is never register-allocated, even when the linear-scan allocator reserved a
//!   register for its interval; it is a slot pair by construction.
//! * Guarded memory access is opt-in. With [BackendConfig::with_memory_guard] every ordinary
//!   load and store first probes the guest range through the [MemoryGuard] page map; a missing
//!   page branches to a cold stub that materialises the access's recovery map, writes the
//!   faulting guest PC to "state.pc" and returns [DATA_ABORT_REASON]. [CompiledRunner::run_guarded]
//!   reports that as [GuardedExit::DataAbort], so a dispatcher can re-execute the instruction in
//!   T0 and report the architectural abort instead of the host taking a SIGSEGV. The helper call
//!   probes its identity memory through the same guard and keeps its existing unbound dispatch
//!   exit. Atomics and exclusives are refused in guarded mode (the dispatcher keeps them in T0),
//!   and [BackendConfig::from_lifted_region] leaves the guard off, so the production dispatcher
//!   keeps the direct path. Unguarded code is byte-for-byte unchanged.
//! * A 16-byte SIMD access is one unaligned move at the architectural address, so its fault
//!   granularity differs from the two 8-byte moves it replaces; the guarded probe accepts a
//!   16-byte range that crosses no unmapped page, exactly where the unaligned move would fault.
//! * No state-map execution other than materialising exit maps; no safepoints and no persistent
//!   cache. Indirect exits chain through a caller-owned [DispatchTable] when one is configured,
//!   but there is no invalidation: a guest that rewrites its own code keeps running the stale
//!   region and can chain to stale targets. Clearing the table and evicting every region is a
//!   full-cache operation the dispatcher must perform itself; `BLR x30` still falls back to T0.
//! * The executable-memory runner is Linux/x86-64 only (anonymous mmap, mprotect to RX).
//!   [compile_function] itself is platform independent.
//! * "Ret" values are not returned: only state maps cross an exit. A "Ret" with values is
//!   rejected rather than silently dropping them.
//!
//! # Example
//!
//! ```ignore
//! let region = lift_region(&mem, pc, persona, RegionConfig::default())?;
//! let config = BackendConfig::from_lifted_region(&region);
//! let compiled = compile_function(&region.function, &config)?;
//! let runner = CompiledRunner::new(&compiled)?;
//! let exit = runner.run(&mut state, &mut guest_memory);
//! ```

#![allow(unsafe_code)] // mmap/mprotect and the indirect call in the runner

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use rox_asm::{
    AluOp, Assembler, Cond, Label, Mem, Reg, ShiftCount, ShiftOp as AsmShiftOp, Size, Xmm,
};
use rox_ir::{
    AliasClass, AtomicRmwOp, BinOp, BlockId, CallTarget, CastOp, CmpPred, CondCode, Constant,
    FlagBinOp, FlagField, FpBinaryOp, FpCmpPred, FpConvertOp, FpFmaOp, FpUnaryOp, Function,
    InstKind, MemoryOrder, RecoveryMapId, StateEntry, StateKey, StateLocation, StateMapId,
    Terminator, Type, UnaryOp, ValueId, VectorBinOp, VectorLane, VectorPairwiseOp, VectorPermuteOp,
    VectorReduceOp, VectorShiftOp,
};
use rox_state::CpuState;

use crate::guard::{
    GUARD_CACHE_WAYS, GUARD_GEN_OFF, GUARD_GEN_PTR_OFF, GUARD_MAX_ACCESS, GUARD_PROBE_OFF,
    GUARD_READ_OFF, GUARD_WRITE_OFF, MemoryGuard, RANGE_LIMIT_OFF, RANGE_SIZE,
};
use crate::lifter::{ExitKind, LiftedRegion};
use crate::regalloc_linear::Allocation;

pub use crate::regalloc_linear::{ALLOCATABLE, AllocKind, AllocStats, ValueHome};

/// Mask of the exit reason in the u64 returned by generated code.
pub const EXIT_REASON_MASK: u64 = 0xff;
/// Shift of the exit-site index in the u64 returned by generated code.
pub const EXIT_SITE_SHIFT: u32 = 8;
/// Mask of the exit-site index in the u64 returned by generated code.
pub const EXIT_SITE_MASK: u64 = 0x00ff_ffff;
/// Shift of the compiled-region id in the u64 returned by generated code.
pub const EXIT_REGION_SHIFT: u32 = 32;

/// The reason byte a guarded memory access writes on a probe failure.
///
/// It is deliberately not an [ExitReason] variant: an existing dispatcher that decodes the exit
/// with [Exit::decode] sees it as [ExitReason::Dispatch] and stays source-compatible. A
/// recovery-aware dispatcher uses [CompiledRunner::run_guarded], which reports the fault as
/// [GuardedExit::DataAbort] and finds the recovery map in [CompiledExit::recovery]. Guarded
/// code must therefore be run through the guarded entry points; the plain ones panic rather
/// than misreport a data abort as an ordinary dispatch exit.
pub const DATA_ABORT_REASON: u8 = 4;

/// Version of the exit encoding and the [CompiledExit] contract (see the module documentation).
///
/// * Version 1: `(site << 8) | reason` with reasons 0 [ExitReason::Dispatch],
///   1 [ExitReason::Syscall] and 2 [ExitReason::Halt]. BR/BLR/RET exits reported Dispatch with
///   no bound PC and the dispatcher re-executed the branch under T0 to discover its target.
/// * Version 2: adds reason 3 [ExitReason::Indirect], the "generated code wrote the computed
///   target PC to `state.pc`" exit, plus [ExitTarget] and [CompiledExit::target_reg]. The
///   encoding is unchanged, so a version-1 dispatcher decodes reason 3 as
///   [ExitReason::Dispatch] with no bound PC and takes its T0 fallback: correct, only slower.
/// * Version 3: tags the encoding with the [BackendConfig::region_id] of the function that
///   actually returned, `(region << 32) | (site << 8) | reason`. Chained regions enter each
///   other's bodies directly ([DispatchTable]), so the returned exit site belongs to the last
///   region of the chain, not to the region the dispatcher called. Region 0 keeps the version-2
///   bit pattern, so an untagged single-region compile is unchanged.
/// * Version 4: adds reason 4 ([DATA_ABORT_REASON]) for a guarded memory fault. The encoding is
///   unchanged; a version-3 dispatcher decodes reason 4 as [ExitReason::Dispatch], which is why
///   guarded code must be run through [CompiledRunner::run_guarded] or the plain entry points'
///   panic. Unguarded code never emits reason 4.
pub const EXIT_ABI_VERSION: u32 = 4;

/// Why generated code returned control to its caller.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum ExitReason {
    /// Ordinary return to the dispatcher. "state.pc" is written when the exit has a bound PC.
    Dispatch = 0,
    /// A guest supervisor call. "state.pc" is the bound resumption PC.
    Syscall = 1,
    /// A guest halt or other terminal stop.
    Halt = 2,
    /// A BR/BLR/RET exit whose architectural target the generated code wrote to "state.pc".
    ///
    /// Added in exit ABI version 2. [CompiledExit::target_reg] names the guest GPR the value came
    /// from, and the dispatcher can continue at "state.pc" without a T0 step.
    Indirect = 3,
}

impl ExitReason {
    /// The reason encoded in the low byte of a return value.
    pub const fn as_u64(self) -> u64 {
        self as u64
    }

    /// Decodes a reason from its low-byte encoding.
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(ExitReason::Dispatch),
            1 => Some(ExitReason::Syscall),
            2 => Some(ExitReason::Halt),
            3 => Some(ExitReason::Indirect),
            _ => None,
        }
    }
}

impl fmt::Display for ExitReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ExitReason::Dispatch => "dispatch",
            ExitReason::Syscall => "syscall",
            ExitReason::Halt => "halt",
            ExitReason::Indirect => "indirect",
        })
    }
}

/// A decoded exit: the reason, the index of the exit site in [CompiledFunction::exits] and the
/// [BackendConfig::region_id] of the function that actually returned.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Exit {
    /// Why the function returned.
    pub reason: ExitReason,
    /// Index into [CompiledFunction::exits] of the region that returned.
    pub site: u32,
    /// [BackendConfig::region_id] of the region that returned.
    ///
    /// A chained exit belongs to the last region of the chain, not to the region the dispatcher
    /// called, so a dispatcher that chains must use this id to find the right exit table.
    pub region: u32,
}

impl Exit {
    /// Decodes the u64 returned by generated code.
    pub const fn decode(raw: u64) -> Self {
        let reason = match ExitReason::from_raw((raw & EXIT_REASON_MASK) as u8) {
            Some(reason) => reason,
            None => ExitReason::Dispatch,
        };
        Exit {
            reason,
            site: ((raw >> EXIT_SITE_SHIFT) & EXIT_SITE_MASK) as u32,
            region: (raw >> EXIT_REGION_SHIFT) as u32,
        }
    }

    /// The encoding of this exit.
    pub const fn encode(self) -> u64 {
        ((self.region as u64) << EXIT_REGION_SHIFT)
            | (((self.site as u64) & EXIT_SITE_MASK) << EXIT_SITE_SHIFT)
            | self.reason.as_u64()
    }
}

/// One exit site in a [CompiledFunction].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CompiledExit {
    /// The IR block whose exit terminator this is.
    pub block: BlockId,
    /// The state map materialised before the exit, or `None` for a guarded data-abort site
    /// (which materialises its [CompiledExit::recovery] map instead).
    pub state_map: Option<StateMapId>,
    /// The reason reported in the return value.
    pub reason: ExitReason,
    /// The constant guest PC written to "state.pc", when the configuration bound one.
    pub pc: Option<u64>,
    /// The guest GPR whose architectural value the exit wrote to "state.pc", for a BR/BLR/RET
    /// exit ([ExitReason::Indirect]).
    ///
    /// Exactly one of `pc` and `target_reg` is `Some` for an exit that writes "state.pc"; both
    /// are `None` for an exit that cannot know the next PC (`BLR x30`) and for a bindable halt.
    pub target_reg: Option<u8>,
    /// Byte offset of the exit sequence in [CompiledFunction::code].
    pub code_offset: usize,
    /// The recovery map this site materialises before returning, for a guarded memory fault.
    ///
    /// None for every ordinary exit. For a data-abort site it names the access's recovery map
    /// and [CompiledExit::pc] is the faulting guest instruction's PC; the return value's reason
    /// byte is [DATA_ABORT_REASON], which [Exit::decode] deliberately folds into
    /// [ExitReason::Dispatch] for dispatchers that do not know about guarded regions.
    pub recovery: Option<RecoveryMapId>,
}

/// The result of compiling one verified function.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CompiledFunction {
    /// The emitted x86-64 code, including the prologue.
    pub code: Vec<u8>,
    /// Offset of the function entry (the prologue) inside [CompiledFunction::code].
    ///
    /// A single-function compilation always emits the entry at offset 0; the field exists so a
    /// later multi-function code buffer can share one "Vec<u8>".
    pub entry_offset: usize,
    /// Offset of the *chained* entry: the point after the prologue's register saves.
    ///
    /// Every region saves the same fixed set of callee-saved registers ([ALLOCATABLE]) at its
    /// external entry and restores them only when it returns to its caller. A chained exit
    /// releases its own frame and jumps here, so the target reuses the saves of the region the
    /// caller entered; this is the address a [DispatchTable] entry names.
    pub chain_entry_offset: usize,
    /// Every exit terminator, in emission order, indexed by the encoded site id.
    pub exits: Vec<CompiledExit>,
    /// Where every SSA value lives in this compilation, indexed by value.
    pub homes: Vec<ValueHome>,
    /// What the register allocator decided.
    pub alloc: AllocStats,
    /// Whether the code was compiled with [BackendConfig::with_memory_guard].
    ///
    /// A guarded function is only safe to run through [CompiledRunner::run_guarded] or
    /// [CompiledRunner::run_raw_guarded]; the plain entry points panic on a data abort so a
    /// fault is never silently misreported.
    pub guarded: bool,
}

impl CompiledFunction {
    /// The exit record a return value refers to.
    pub fn exit_for(&self, raw: u64) -> Option<&CompiledExit> {
        let exit = Exit::decode(raw);
        self.exits.get(exit.site as usize)
    }

    /// Where one SSA value lives in this compilation, or `None` when the value does not exist.
    pub fn value_home(&self, value: ValueId) -> Option<ValueHome> {
        self.homes.get(value.index()).copied()
    }
}

/// Where an exit's next guest PC comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExitTarget {
    /// A constant guest PC written by generated code (a direct branch, a call, a syscall resume).
    Pc(u64),
    /// The architectural value of the guest GPR `x0..x30` at the exit (BR/BLR/RET).
    ///
    /// Generated code loads the register from "CpuState" and stores it to "state.pc". This is
    /// exact because the lifter commits every guest state write with `SetState`, so the
    /// architectural home is current at every exit.
    Register(u8),
}

impl ExitTarget {
    /// The constant PC, when the target is one.
    pub const fn pc(self) -> Option<u64> {
        match self {
            ExitTarget::Pc(pc) => Some(pc),
            ExitTarget::Register(_) => None,
        }
    }

    /// The guest GPR, when the target is a register.
    pub const fn register(self) -> Option<u8> {
        match self {
            ExitTarget::Pc(_) => None,
            ExitTarget::Register(reg) => Some(reg),
        }
    }
}

/// How one block's exit terminator is reported.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExitBinding {
    /// The block whose terminator is "Unreachable" or "Ret".
    pub block: BlockId,
    /// The reason reported for this exit.
    pub reason: ExitReason,
    /// Where the next guest PC comes from, or "None" to leave "state.pc" alone.
    ///
    /// A [ExitTarget::Register] target is only valid with [ExitReason::Indirect], and
    /// [ExitReason::Indirect] requires one; [compile_function] rejects any other combination.
    pub target: Option<ExitTarget>,
}

impl ExitBinding {
    /// Builds a binding with an optional constant guest PC.
    pub const fn new(block: BlockId, reason: ExitReason, pc: Option<u64>) -> Self {
        let target = match pc {
            Some(pc) => Some(ExitTarget::Pc(pc)),
            None => None,
        };
        ExitBinding {
            block,
            reason,
            target,
        }
    }

    /// Builds a binding whose guest PC is the architectural value of `reg` at the exit.
    pub const fn indirect(block: BlockId, reg: u8) -> Self {
        ExitBinding {
            block,
            reason: ExitReason::Indirect,
            target: Some(ExitTarget::Register(reg)),
        }
    }

    /// The constant guest PC this binding writes, if any.
    pub const fn pc(self) -> Option<u64> {
        match self.target {
            Some(target) => target.pc(),
            None => None,
        }
    }

    /// The guest GPR this binding's exit reads, if any.
    pub const fn target_reg(self) -> Option<u8> {
        match self.target {
            Some(target) => target.register(),
            None => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Indirect-exit dispatch table
// ---------------------------------------------------------------------------

/// log2 of the number of slots in the [DispatchTable].
pub const CHAIN_TABLE_BITS: u32 = 16;

/// Number of slots in the [DispatchTable] (64 Ki).
pub const CHAIN_TABLE_ENTRIES: usize = 1 << CHAIN_TABLE_BITS;

/// Mask applied to the hashed slot index, `CHAIN_TABLE_ENTRIES - 1`.
pub const CHAIN_TABLE_MASK: u64 = (CHAIN_TABLE_ENTRIES as u64) - 1;

/// The hash multiplier, as the sign-extended `imm32` the generated probe emits.
///
/// `0x9E37_79B1` is Knuth's 32-bit golden-ratio constant, the same one T1 uses. Emitted as an
/// `imul r64, r64, imm32` the CPU sign-extends it to `0xFFFF_FFFF_9E37_79B1`, so
/// [chain_index] multiplies by the same sign-extended value. The mask keeps only the low 16 bits,
/// which the sign extension does not disturb.
pub const CHAIN_MULTIPLIER: i64 = 0x9E37_79B1u32 as i32 as i64;

/// Byte offset of the tag array from the table base (it comes first).
pub const CHAIN_TAGS_OFF: i32 = 0;

/// Byte offset of the entry array from the table base (the tag array comes first).
pub const CHAIN_ENTRIES_OFF: i32 = (CHAIN_TABLE_ENTRIES * 8) as i32;

/// Byte offset of the chain-hit counter from the table base.
pub const CHAIN_HITS_OFF: i32 = CHAIN_ENTRIES_OFF + (CHAIN_TABLE_ENTRIES * 8) as i32;

/// Byte offset of the chain-miss counter from the table base.
pub const CHAIN_MISSES_OFF: i32 = CHAIN_HITS_OFF + 8;

/// Number of `u64` words the table owns: tags, entries and the two counters.
const CHAIN_TABLE_WORDS: usize = 2 * CHAIN_TABLE_ENTRIES + 2;

/// The dispatch slot a guest PC hashes to.
///
/// This is the exact function the generated probe evaluates, so tests and diagnostics can predict
/// (and deliberately collide) slots. `pc >> 2` spreads 4 KiB-aligned code across the table, and
/// the multiplier mixes the high PC bits into the low index bits.
pub fn chain_index(pc: u64) -> usize {
    ((pc >> 2).wrapping_mul(CHAIN_MULTIPLIER as u64) & CHAIN_TABLE_MASK) as usize
}

/// A direct-mapped guest-PC to compiled-region-body dispatch table.
///
/// Generated code at an [ExitReason::Indirect] exit writes the computed target PC to
/// `state.pc`, hashes it into this table, compares the **full 64-bit PC** against the slot's tag
/// and, on a match with a nonzero entry, jumps straight into the target region's chained entry
/// (skipping the Rust dispatcher). On a miss it falls through to the ordinary exit, returning
/// the computed target to the dispatcher, which compiles it and retries.
///
/// # Geometry
///
/// The table is a direct-mapped, power-of-two array of [CHAIN_TABLE_ENTRIES] (64 Ki) slots. Each
/// slot is a *(tag, entry)* pair held in two parallel `u64` arrays addressed by one base
/// pointer: tags at `base + 8 * index`, entries at `base + CHAIN_ENTRIES_OFF + 8 * index`. Two
/// `u64` counters follow the entry array at [CHAIN_HITS_OFF] and [CHAIN_MISSES_OFF]; generated
/// code increments them on the hit and miss paths (they are ordinary writable memory, so no code
/// patching is needed). A tag is the full 64-bit guest PC, so a hit is exact for *any* PC,
/// aligned or not; a slot holding a different PC misses and never jumps into the wrong region.
/// Collisions are resolved by replacement: the newest published region owns the slot and the
/// older one is reachable through the dispatcher again.
///
/// # Lifetime and rebinding
///
/// The base address is baked into every region compiled with [BackendConfig::set_chain_table].
/// The table must therefore outlive every region that probes it, and it must **not move**: a
/// [DispatchTable] owns its slots in a heap allocation, so moving the `DispatchTable` value is
/// harmless, but dropping it leaves the embedded base dangling, and clearing must happen in
/// place with [DispatchTable::clear]. Rebinding the cache to a *different* table requires
/// recompiling every region (the old code still probes the old allocation). The dispatcher must
/// also clear the table before it retires or evicts executable memory, because an entry is a raw
/// host code address and a stale one is a wild jump. This mirrors T1's dispatch table lifetime
/// rules.
///
/// # Publication order
///
/// [DispatchTable::publish] stores the entry **before** the tag. Generated code loads the tag,
/// compares it, and only then loads the entry, so a reader that sees a new tag also sees the new
/// entry, and a reader that sees the old tag misses. A zero entry is never a valid code address,
/// so a zeroed slot always misses, even for a guest target of PC 0.
///
/// # Self-modifying code
///
/// There is no invalidation: a guest that rewrites code after a region has been compiled keeps
/// executing the stale region and can still chain to stale targets. T2 never invalidates
/// compiled regions today, so SMC needs a full cache and dispatch-table reset first (see the
/// dispatcher's documented cache policy).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DispatchTable {
    /// `[tags..][entries..][hits][misses]` (see the type documentation for the layout).
    slots: Vec<u64>,
    /// Slots whose entry is nonzero (a usable published region).
    filled: u64,
}

impl Default for DispatchTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DispatchTable {
    /// Allocates an empty table (64 Ki slots plus the two counters, about 1 MiB).
    pub fn new() -> DispatchTable {
        DispatchTable {
            slots: vec![0u64; CHAIN_TABLE_WORDS],
            filled: 0,
        }
    }

    /// The stable base address generated code bakes in.
    pub fn base(&self) -> u64 {
        self.slots.as_ptr() as u64
    }

    /// The number of slots with a published (nonzero) entry.
    pub fn entries(&self) -> u64 {
        self.filled
    }

    /// The entry published for `guest_pc`, if the slot still names exactly that PC.
    pub fn entry(&self, guest_pc: u64) -> Option<u64> {
        let index = chain_index(guest_pc);
        if self.slots[index] != guest_pc {
            return None;
        }
        let entry = self.slots[CHAIN_TABLE_ENTRIES + index];
        (entry != 0).then_some(entry)
    }

    /// Publishes `entry` (a host body-entry address) for `guest_pc`.
    ///
    /// Replaces whatever PC previously owned the slot. Storing the entry before the tag keeps a
    /// concurrent probe from pairing a new tag with an old entry; T2 is single-threaded, but the
    /// order costs nothing and matches T1.
    pub fn publish(&mut self, guest_pc: u64, entry: u64) {
        let index = chain_index(guest_pc);
        let old_entry = self.slots[CHAIN_TABLE_ENTRIES + index];
        if old_entry == 0 && entry != 0 {
            self.filled += 1;
        } else if old_entry != 0 && entry == 0 {
            self.filled -= 1;
        }
        self.slots[CHAIN_TABLE_ENTRIES + index] = entry;
        self.slots[index] = guest_pc;
    }

    /// Drops every entry and both counters, keeping the allocation (and therefore the base
    /// address embedded in live regions).
    pub fn clear(&mut self) {
        self.slots.fill(0);
        self.filled = 0;
    }

    /// Chain probes that jumped straight into a compiled region, as counted by generated code.
    pub fn hits(&self) -> u64 {
        self.slots[2 * CHAIN_TABLE_ENTRIES]
    }

    /// Chain probes that fell through to the dispatcher, as counted by generated code.
    pub fn misses(&self) -> u64 {
        self.slots[2 * CHAIN_TABLE_ENTRIES + 1]
    }
}

/// Backend options.
///
/// The exit table exists because guest PCs are not part of the IR: a caller that wants
/// "state.pc" updated (or the correct [ExitReason::Syscall] reason) binds the block that holds
/// each exit terminator. [BackendConfig::alloc] selects the register allocation strategy.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct BackendConfig {
    /// Exit bindings, at most one per block.
    pub exits: Vec<ExitBinding>,
    /// Register allocation strategy (see [AllocKind]). The default is [AllocKind::StackSlots],
    /// the reference path; [BackendConfig::from_lifted_region] selects [AllocKind::LinearScan].
    pub alloc: AllocKind,
    /// [Exit::region] tag of the compiled function.
    ///
    /// A chained dispatch returns an exit encoding from the last region in the chain, so the
    /// dispatcher needs to know which region that was. Single-region users (tests, hand-built IR,
    /// the stable [BackendConfig::new]) leave it at zero.
    pub region_id: u32,
    /// Base address of the [DispatchTable] probed by indirect exits, or `None` for no chaining.
    ///
    /// This is the **kill switch** for chaining: with `None`, an [ExitReason::Indirect] exit
    /// computes its target into "state.pc" and returns to the dispatcher exactly as in exit ABI
    /// version 2. With `Some(base)`, the exit also probes that table and jumps straight into a
    /// published target body on a hit. The address is embedded in generated code, so the table
    /// must stay alive and in place (see [DispatchTable]).
    pub chain_table: Option<u64>,
    /// Whether statically bound [ExitReason::Dispatch] exits also probe [BackendConfig::chain_table].
    ///
    /// With a table set and this on, a direct exit whose target PC is known at compile time
    /// probes the table at that PC's precomputed slot and, on a hit, jumps straight into the
    /// target body like a chained indirect exit (without touching the hit/miss counters, which
    /// keep counting indirect exits only). Off by default: a chain of direct exits can loop
    /// without ever returning to the dispatcher, so a caller that relies on dispatcher safe
    /// points between regions (preemption of guest threads) leaves it off.
    pub chain_direct: bool,
    /// Whether every run passes a zero guest base (guest addresses are host addresses).
    ///
    /// The generated code then never adds RSI to a guest address, passes a zero base to helpers
    /// and gives RSI to the register allocator as a sixth home. Every region that can chain into
    /// another (one [DispatchTable]) must agree on this setting, and the runner must pass a zero
    /// base: RSI is not a guest base inside such a region.
    pub identity_base: bool,
    /// Whether a V register write must also clear bits 128 and up of the matching Z register.
    ///
    /// The architecture requires it whenever SVE or SME state exists. The generated code does
    /// it lazily: the write marks the register in `CpuState::z_stale` (one byte store) and
    /// `CpuState::sync_z` clears the storage before anything reads Z, which every helper call
    /// and every runner entry point here does first. A caller whose CPU persona implements
    /// neither SVE nor SME can turn it off and drop the mark as well. Defaults to on.
    pub zero_z_upper: bool,
    /// Address of the [MemoryGuard] probed by every guest load/store, or `None` for the
    /// unguarded path.
    ///
    /// With `Some(address)` the backend emits a page probe before every ordinary guest load and
    /// store; a failed probe takes a cold recovery exit that materialises the access's recovery
    /// map and reports [DATA_ABORT_REASON]. The address is embedded in generated code, so the
    /// guard must stay alive and in place (see [MemoryGuard]). Atomics and exclusives are
    /// refused in guarded mode rather than compiled without a check.
    pub memory_guard: Option<u64>,
}

impl BackendConfig {
    /// An empty configuration on the reference path: every exit reports [ExitReason::Dispatch],
    /// no PC is written and every value is stack-resident.
    pub const fn new() -> Self {
        BackendConfig {
            exits: Vec::new(),
            alloc: AllocKind::StackSlots,
            region_id: 0,
            chain_table: None,
            chain_direct: false,
            identity_base: false,
            zero_z_upper: true,
            memory_guard: None,
        }
    }

    /// Sets the [Exit::region] tag (builder style).
    #[must_use]
    pub fn with_region_id(mut self, region_id: u32) -> Self {
        self.region_id = region_id;
        self
    }

    /// Sets the [Exit::region] tag in place.
    pub fn set_region_id(&mut self, region_id: u32) {
        self.region_id = region_id;
    }

    /// Enables indirect-exit chaining through `table` (builder style).
    ///
    /// The table's allocation outlives this configuration only if the caller keeps it alive; see
    /// [DispatchTable] for the lifetime rules.
    #[must_use]
    pub fn with_chain_table(mut self, table: &DispatchTable) -> Self {
        self.chain_table = Some(table.base());
        self
    }

    /// Enables indirect-exit chaining through `table` in place.
    pub fn set_chain_table(&mut self, table: &DispatchTable) {
        self.chain_table = Some(table.base());
    }

    /// Disables chaining (the kill switch).
    pub fn clear_chain_table(&mut self) {
        self.chain_table = None;
    }

    /// Sets [BackendConfig::zero_z_upper].
    pub fn set_zero_z_upper(&mut self, zero: bool) {
        self.zero_z_upper = zero;
    }

    /// Declares that every run passes a zero guest base (see [BackendConfig::identity_base]).
    pub fn set_identity_base(&mut self, identity: bool) {
        self.identity_base = identity;
    }

    /// Lets statically bound dispatch exits chain too (see [BackendConfig::chain_direct]).
    pub fn set_chain_direct(&mut self, enabled: bool) {
        self.chain_direct = enabled;
    }

    /// Enables guarded memory access through `guard` (builder style).
    ///
    /// Every ordinary guest load and store then probes its range through the guard before it
    /// touches the host address. The guard must outlive the compiled code and every run; see
    /// [MemoryGuard] for the lifetime rules. This is opt-in: [BackendConfig::from_lifted_region]
    /// leaves it off, so the production dispatcher keeps the direct (unguarded) path.
    #[must_use]
    pub fn with_memory_guard(mut self, guard: &MemoryGuard) -> Self {
        self.memory_guard = Some(guard.base());
        self
    }

    /// Enables guarded memory access in place.
    pub fn set_memory_guard(&mut self, guard: &MemoryGuard) {
        self.memory_guard = Some(guard.base());
    }

    /// Disables guarded memory access (the kill switch).
    pub fn clear_memory_guard(&mut self) {
        self.memory_guard = None;
    }

    /// Selects a register allocation strategy (builder style).
    ///
    /// `AllocKind::StackSlots` is the kill switch: it turns any configuration, including one
    /// built by [BackendConfig::from_lifted_region], back into the reference backend.
    #[must_use]
    pub fn with_alloc(mut self, alloc: AllocKind) -> Self {
        self.alloc = alloc;
        self
    }

    /// Selects a register allocation strategy in place.
    pub fn set_alloc(&mut self, alloc: AllocKind) {
        self.alloc = alloc;
    }

    /// Adds a binding (builder style).
    pub fn with_exit(mut self, block: BlockId, reason: ExitReason, pc: Option<u64>) -> Self {
        self.exits.push(ExitBinding::new(block, reason, pc));
        self
    }

    /// Adds a binding in place.
    pub fn bind_exit(&mut self, block: BlockId, reason: ExitReason, pc: Option<u64>) {
        self.exits.push(ExitBinding::new(block, reason, pc));
    }

    /// Adds a binding whose guest PC is the architectural value of a guest GPR (builder style).
    ///
    /// This is the [ExitReason::Indirect] exit: generated code writes the register's value to
    /// "state.pc" and the dispatcher continues there.
    pub fn with_indirect(mut self, block: BlockId, reg: u8) -> Self {
        self.exits.push(ExitBinding::indirect(block, reg));
        self
    }

    /// Adds a register-target binding in place.
    pub fn bind_indirect(&mut self, block: BlockId, reg: u8) {
        self.exits.push(ExitBinding::indirect(block, reg));
    }

    /// Builds the exit table for a lifted region.
    ///
    /// Every branch-like, call, syscall and stop exit of the region is bound to the block that
    /// holds its exit terminator: the exit pad for out-of-region edges (including a BL callee
    /// pad) and the source block for "Unreachable"-terminated stops. A call exit without an exit
    /// pad is skipped, because no generated code would ever reach a binding for it. When several
    /// exits name the same block, the first binding wins.
    ///
    /// A BR/BLR/RET exit that names an architectural target register becomes a
    /// [ExitReason::Indirect] binding with [ExitTarget::Register]: the generated code reads that
    /// register at the exit and writes it to "state.pc", so continuing there needs no T0 step.
    /// `BLR x30`, whose link write destroys the target, and a halt keep a plain no-PC
    /// [ExitReason::Dispatch] / [ExitReason::Halt] binding.
    pub fn from_lifted_region(region: &LiftedRegion) -> Self {
        let mut config = BackendConfig {
            exits: Vec::new(),
            // This is the constructor the dispatcher and the CLI use, so it selects the code
            // generator the project actually ships: linear scan with the stack-slot path as the
            // kill switch (BackendConfig::with_alloc).
            alloc: AllocKind::LinearScan,
            region_id: 0,
            chain_table: None,
            chain_direct: false,
            identity_base: false,
            zero_z_upper: true,
            memory_guard: None,
        };
        for exit in &region.exits {
            let block = match exit.block {
                Some(pad) => pad,
                None => match exit.kind {
                    ExitKind::Call | ExitKind::CallReturn => continue,
                    _ => exit.from,
                },
            };
            let binding = match exit.target_reg {
                Some(reg) => ExitBinding::indirect(block, reg),
                None => {
                    let reason = match exit.kind {
                        ExitKind::Syscall => ExitReason::Syscall,
                        ExitKind::Halt => ExitReason::Halt,
                        _ => ExitReason::Dispatch,
                    };
                    ExitBinding::new(block, reason, exit.pc)
                }
            };
            if !config.exits.iter().any(|binding| binding.block == block) {
                config.exits.push(binding);
            }
        }
        config
    }
}

/// Why [compile_function] failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum BackendError {
    /// The input failed the rox-ir verifier. Nothing was emitted.
    InvalidIr(rox_ir::VerifyErrors),
    /// The input is valid IR but uses an operation this backend does not implement yet.
    Unsupported(String),
    /// The input is structurally malformed in a way the verifier should have rejected.
    MalformedIr(String),
    /// An exit binding is invalid (unknown block, wrong terminator, or a duplicate).
    InvalidExitBinding(String),
    /// The frame would be too large to address with 32-bit displacements.
    FrameTooLarge(usize),
    /// The x86 encoder rejected an emission.
    Encode(rox_asm::Error),
    /// Executable memory could not be allocated or protected.
    Memory(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendError::InvalidIr(errors) => write!(f, "invalid IR: {errors}"),
            BackendError::Unsupported(what) => write!(f, "unsupported: {what}"),
            BackendError::MalformedIr(what) => write!(f, "malformed IR: {what}"),
            BackendError::InvalidExitBinding(what) => write!(f, "invalid exit binding: {what}"),
            BackendError::FrameTooLarge(bytes) => {
                write!(
                    f,
                    "frame of {bytes} bytes exceeds the 32-bit displacement range"
                )
            }
            BackendError::Encode(error) => write!(f, "x86 encoder error: {error}"),
            BackendError::Memory(what) => write!(f, "executable memory: {what}"),
        }
    }
}

impl core::error::Error for BackendError {}

impl From<rox_asm::Error> for BackendError {
    fn from(error: rox_asm::Error) -> Self {
        BackendError::Encode(error)
    }
}

/// Compiles one verified function into x86-64 code.
///
/// The function is verified first; unsupported operations are rejected before emission. The
/// emitted entry is at [CompiledFunction::entry_offset] (currently always 0) and follows the ABI
/// documented in the [module docs](self).
pub fn compile_function(
    function: &Function,
    config: &BackendConfig,
) -> Result<CompiledFunction, BackendError> {
    function.verify().map_err(BackendError::InvalidIr)?;
    compile_verified_function(function, config)
}

/// [compile_function] without the up-front IR verification.
///
/// For a caller that has just verified `function` and has not changed it since (the lifter
/// verifies every region it returns), so verifying again is pure overhead. Every other check the
/// backend makes (unsupported operations, exit bindings, operand types) still runs. Passing a
/// function that does not verify is a caller bug: the backend may then reject it with a less
/// precise error or emit code for malformed IR.
pub fn compile_verified_function(
    function: &Function,
    config: &BackendConfig,
) -> Result<CompiledFunction, BackendError> {
    let layout = Layout::new(function, config)?;
    Emitter::new(function, layout).compile()
}

// ---------------------------------------------------------------------------
// Validation and frame layout
// ---------------------------------------------------------------------------

const STACK_ALIGN: usize = 16;

fn align_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

/// A repeating mask of `shift` set bits followed by `shift` clear bits, limited to `bits`.
///
/// This is the mask for one stage of a byte/word reversal: with `shift = 8` it selects the low
/// byte of every 16-bit chunk, with `shift = 16` the low halfword of every 32-bit chunk, and so
/// on.
fn swap_mask(bits: u16, shift: u8) -> u64 {
    let chunk = (1u64 << shift) - 1;
    let period = u64::from(shift) * 2;
    let mut mask = 0u64;
    let mut offset = 0u64;
    while offset < u64::from(bits) {
        mask |= chunk << offset;
        offset += period;
    }
    mask
}

struct Layout {
    frame_size: usize,
    /// Block-parameter slots reserved for edge-copy staging, in 8-byte units.
    stage_count: usize,
    /// First frame slot of the edge-copy staging area, in 8-byte units.
    stage_base: u32,
    /// First frame slot of every value, in 8-byte units. An i128 value occupies the two units
    /// `slot` and `slot + 1`; the low half is at `slot` (the higher address) and the high half at
    /// `slot + 1`, which keeps the pair 16-byte aligned because the slot is even.
    value_slots: Vec<u32>,
    allocation: Allocation,
    bindings: Vec<Option<ExitBinding>>,
    /// [BackendConfig::region_id] baked into every exit encoding.
    region_id: u32,
    /// [BackendConfig::chain_table], when indirect exits probe a dispatch table.
    chain_table: Option<u64>,
    /// [BackendConfig::chain_direct].
    chain_direct: bool,
    /// [BackendConfig::identity_base].
    identity_base: bool,
    /// [BackendConfig::zero_z_upper].
    zero_z_upper: bool,
    /// The fusion hints the allocation was built with.
    hints: crate::fuse::Hints,
    /// [BackendConfig::memory_guard], when guest accesses probe a page map.
    memory_guard: Option<u64>,
    /// Frame slot holding the guard address, when guarded.
    guard_slot: Option<u32>,
}

impl Layout {
    fn new(function: &Function, config: &BackendConfig) -> Result<Self, BackendError> {
        if !function
            .block_params(function.entry())
            .map(<[ValueId]>::is_empty)
            .unwrap_or(false)
        {
            return Err(BackendError::Unsupported(
                "entry-block parameters (the backend ABI passes only CpuState and the memory base)"
                    .into(),
            ));
        }
        for index in 0..function.value_count() {
            let value = ValueId::from_raw(index as u32);
            let ty = function
                .value_type(value)
                .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
            check_value_type(value, ty)?;
        }
        for block in function.blocks() {
            for inst_id in block.insts() {
                let inst = function
                    .inst(*inst_id)
                    .ok_or_else(|| BackendError::MalformedIr(format!("{inst_id} is removed")))?;
                check_inst(function, inst.kind(), inst.result())?;
            }
            if let Some(term) = block.terminator() {
                check_terminator(function, block.id(), term)?;
            }
        }
        let max_params = function
            .blocks()
            .iter()
            .map(|block| block.params().len())
            .max()
            .unwrap_or(0);
        let mut bindings = vec![None; function.block_count()];
        for binding in &config.exits {
            let index = binding.block.index();
            if index >= function.block_count() {
                return Err(BackendError::InvalidExitBinding(format!(
                    "{} does not exist",
                    binding.block
                )));
            }
            if bindings[index].is_some() {
                return Err(BackendError::InvalidExitBinding(format!(
                    "duplicate binding for {}",
                    binding.block
                )));
            }
            match (binding.reason, binding.target) {
                (ExitReason::Indirect, Some(ExitTarget::Register(reg))) => {
                    if reg >= 31 {
                        return Err(BackendError::InvalidExitBinding(format!(
                            "{} names x{reg} as an indirect target, but only x0..x30 are GPRs",
                            binding.block
                        )));
                    }
                }
                (ExitReason::Indirect, target) => {
                    return Err(BackendError::InvalidExitBinding(format!(
                        "{} is an indirect exit but its target is {target:?}",
                        binding.block
                    )));
                }
                (_, Some(ExitTarget::Register(reg))) => {
                    return Err(BackendError::InvalidExitBinding(format!(
                        "{} reads its target from x{reg} but reports reason {}, not indirect",
                        binding.block, binding.reason
                    )));
                }
                _ => {}
            }
            match function.terminator(binding.block) {
                Some(Terminator::Unreachable { .. }) | Some(Terminator::Ret { .. }) => {}
                Some(other) => {
                    return Err(BackendError::InvalidExitBinding(format!(
                        "{} terminates with {}, which is not an exit",
                        binding.block,
                        terminator_name(other)
                    )));
                }
                None => {
                    return Err(BackendError::InvalidExitBinding(format!(
                        "{} has no terminator",
                        binding.block
                    )));
                }
            }
            bindings[index] = Some(*binding);
        }
        let exit_regs: Vec<(BlockId, u8)> = bindings
            .iter()
            .flatten()
            .filter_map(|binding| match binding.target {
                Some(ExitTarget::Register(reg)) => Some((binding.block, reg)),
                _ => None,
            })
            .collect();
        let hints = crate::fuse::analyse_with_exits(function, &exit_regs);
        let mut pool = ALLOCATABLE.to_vec();
        if config.identity_base {
            // RSI carries no guest base, every call sequence already saves and restores it, and
            // no lowering uses it as scratch, so it can hold a value like a callee-saved register.
            pool.push(Reg::RSI);
        }
        let allocation = Allocation::build_with_hints(function, config.alloc, &pool, &hints);
        // Wide values are never register-resident: the allocator's home and slot are ignored for
        // them and each gets an aligned 16-byte slot pair appended after the allocator's narrow
        // slots. That reuses every slot the allocator already owns for narrow values and needs no
        // change to the allocator's own (8-byte) slot numbering.
        let mut value_slots = vec![0u32; function.value_count()];
        let mut next = allocation.slot_count();
        for (index, slot) in value_slots.iter_mut().enumerate() {
            let value = ValueId::from_raw(index as u32);
            if value_is_wide(function, value) {
                next = align_up(next, 2);
                *slot = next as u32;
                next += 2;
            } else if value_is_float(function, value) {
                // A floating-point value is never register-resident: the FP lowerings keep it
                // in an XMM register while they compute and in this private 8-byte slot
                // otherwise, so it needs a slot even when the allocator reserved a register
                // for its interval (a register-homed value has no slot of its own).
                *slot = next as u32;
                next += 1;
            } else {
                *slot = allocation.slot(value);
            }
        }
        let stage_base = next;
        // Every block parameter may be staged as two independent 8-byte units (a wide parameter
        // is expanded into a pair of plain copies), so reserve two units per parameter.
        let stage_count = max_params
            .checked_mul(2)
            .ok_or(BackendError::FrameTooLarge(usize::MAX))?;
        let mut slots = stage_base
            .checked_add(stage_count)
            .ok_or(BackendError::FrameTooLarge(usize::MAX))?;
        // A guarded function parks the guard address in one extra frame slot for the whole
        // body: loading it per probe is shorter than a 10-byte movabs at every access.
        let guard_slot = if config.memory_guard.is_some() {
            let slot = slots as u32;
            slots = slots
                .checked_add(1)
                .ok_or(BackendError::FrameTooLarge(usize::MAX))?;
            Some(slot)
        } else {
            None
        };
        let bytes = slots
            .checked_mul(8)
            .ok_or(BackendError::FrameTooLarge(usize::MAX))?;
        if bytes > (i32::MAX as usize) - STACK_ALIGN {
            return Err(BackendError::FrameTooLarge(bytes));
        }
        Ok(Layout {
            frame_size: align_up(bytes, STACK_ALIGN),
            stage_count,
            stage_base: stage_base as u32,
            value_slots,
            allocation,
            bindings,
            region_id: config.region_id,
            chain_table: config.chain_table,
            chain_direct: config.chain_direct,
            identity_base: config.identity_base,
            zero_z_upper: config.zero_z_upper,
            hints,
            memory_guard: config.memory_guard,
            guard_slot,
        })
    }
}

fn check_value_type(value: ValueId, ty: Type) -> Result<(), BackendError> {
    if ty.is_float() {
        return Ok(());
    }
    // A 128-bit vector is the same 16-byte slot as an i128 and is what the packed
    // floating-point operations compute on; every other vector width stays unsupported.
    if ty.is_vector() {
        return match ty.vector_bits() {
            Some(128) => Ok(()),
            _ => Err(BackendError::Unsupported(format!(
                "{value} has type {ty}; only 128-bit vectors are supported"
            ))),
        };
    }
    match ty.int_bits() {
        Some(bits) if bits <= 64 || bits == 128 => Ok(()),
        Some(_) => Err(BackendError::Unsupported(format!(
            "{value} has type {ty}; the backend supports integers up to 64 bits and i128"
        ))),
        None => {
            if ty.is_nzcv() {
                Ok(())
            } else {
                Err(BackendError::Unsupported(format!(
                    "{value} has type {ty}; only integer, floating-point and nzcv values are supported"
                )))
            }
        }
    }
}

/// Whether a type is the 128-bit scalar that a V register and a 16-byte access use.
///
/// A 128-bit vector is wide in exactly the same sense: it lives in a 16-byte slot pair, is
/// loaded and stored whole with the unaligned SSE moves, and never has a GPR home.
const fn is_wide_type(ty: Type) -> bool {
    matches!(ty.int_bits(), Some(128)) || matches!(ty.vector_bits(), Some(128))
}

fn value_is_wide(function: &Function, value: ValueId) -> bool {
    function.value_type(value).is_some_and(is_wide_type)
}

/// Whether a type is one of the scalar floating-point types.
const fn is_float_type(ty: Type) -> bool {
    ty.is_float()
}

fn value_is_float(function: &Function, value: ValueId) -> bool {
    function.value_type(value).is_some_and(is_float_type)
}

/// The floating-point vector type of a packed operand.
fn packed_fp_operand(
    function: &Function,
    value: ValueId,
    what: &str,
) -> Result<Type, BackendError> {
    let ty = function
        .value_type(value)
        .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
    if ty.is_fp_vector() {
        Ok(ty)
    } else {
        Err(BackendError::MalformedIr(format!(
            "{what} operand is {ty}, not a floating-point vector"
        )))
    }
}

/// Checks that a packed operation's active lane count fits its container.
fn check_packed_lanes(ty: Type, lanes: u8, what: &str) -> Result<(), BackendError> {
    if ty.accepts_fp_lanes(lanes) {
        Ok(())
    } else {
        Err(BackendError::MalformedIr(format!(
            "{what} lane count {lanes} is not valid for {ty}"
        )))
    }
}

/// Checks that a packed operation's result is its operand's vector type.
fn check_packed_result(
    function: &Function,
    result: Option<ValueId>,
    ty: Type,
    what: &str,
) -> Result<(), BackendError> {
    let result =
        result.ok_or_else(|| BackendError::MalformedIr(format!("a {what} needs a result")))?;
    if function.value_type(result) == Some(ty) {
        Ok(())
    } else {
        Err(BackendError::MalformedIr(format!(
            "{what} result is not {ty}"
        )))
    }
}

/// Whether a packed conversion's type pair and lane count are one the backend can emit.
fn packed_convert_shape(op: FpConvertOp, lanes: u8, src: Type, dst: Type) -> bool {
    let valid = |ty: Type| ty.is_fp_vector() && ty.accepts_fp_lanes(lanes);
    match op {
        FpConvertOp::SCvtf | FpConvertOp::UCvtf => {
            ((src == Type::V128_I32 && dst == Type::V128_F32)
                || (src == Type::V128_I64 && dst == Type::V128_F64))
                && valid(dst)
        }
        FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => {
            ((src == Type::V128_F32 && dst == Type::V128_I32)
                || (src == Type::V128_F64 && dst == Type::V128_I64))
                && valid(src)
        }
        FpConvertOp::Widen => src == Type::V128_F32 && dst == Type::V128_F64 && valid(src),
        FpConvertOp::Narrow | FpConvertOp::NarrowOdd => {
            src == Type::V128_F64 && dst == Type::V128_F32 && valid(src)
        }
        FpConvertOp::WidenHalf => {
            src == Type::V128_F16 && dst == Type::V128_F32 && valid(src) && valid(dst)
        }
        FpConvertOp::NarrowHalf => {
            src == Type::V128_F32 && dst == Type::V128_F16 && valid(src) && valid(dst)
        }
        FpConvertOp::NarrowBf16 => {
            lanes == 4 && src == Type::V128_F32 && dst == Type::V128_BF16 && valid(dst)
        }
        FpConvertOp::WidenBf16 => {
            lanes == 4 && src == Type::V128_BF16 && dst == Type::V128_F32 && valid(dst)
        }
    }
}

fn check_mem(attrs: &rox_ir::MemAttrs) -> Result<(), BackendError> {
    if attrs.alias != AliasClass::GuestMemory {
        return Err(BackendError::Unsupported(format!(
            "memory alias class {:?} (only GuestMemory is supported)",
            attrs.alias
        )));
    }
    if attrs.order != MemoryOrder::Relaxed {
        return Err(BackendError::Unsupported(format!(
            "memory order {:?} (only Relaxed is supported)",
            attrs.order
        )));
    }
    if !matches!(attrs.size, 1 | 2 | 4 | 8 | 16) {
        return Err(BackendError::Unsupported(format!(
            "memory access size {} (only 1, 2, 4, 8 and 16 are supported)",
            attrs.size
        )));
    }
    Ok(())
}

/// Checks the memory attributes of an atomic or exclusive access.
///
/// Unlike ordinary loads/stores, any [MemoryOrder] is accepted: the generated code only has to
/// be correct for the single-threaded guest model, and x86-64's TSO already orders every access
/// in program order on one thread. Sizes are restricted to the single-register atomic widths.
fn check_atomic_mem(attrs: &rox_ir::MemAttrs) -> Result<(), BackendError> {
    if attrs.alias != AliasClass::GuestMemory {
        return Err(BackendError::Unsupported(format!(
            "atomic alias class {:?} (only GuestMemory is supported)",
            attrs.alias
        )));
    }
    if !matches!(attrs.size, 1 | 2 | 4 | 8) {
        return Err(BackendError::Unsupported(format!(
            "atomic access size {} (only 1, 2, 4 and 8 are supported)",
            attrs.size
        )));
    }
    if attrs.signed {
        return Err(BackendError::Unsupported("signed atomic access".into()));
    }
    Ok(())
}

fn check_state_key(key: StateKey) -> Result<(), BackendError> {
    match key {
        StateKey::Reg(reg) if reg < 31 => Ok(()),
        StateKey::Sp | StateKey::Nzcv | StateKey::TpidrEl0 => Ok(()),
        // FPCR and FPSR are plain 32-bit guest fields; T2 never writes them itself, but a
        // region may read or restore either one exactly.
        StateKey::Fpcr | StateKey::Fpsr => Ok(()),
        // A V register is a 128-bit i128 slot pair; it is read and written by the wide helpers.
        StateKey::V(reg) if reg < 32 => Ok(()),
        other => Err(BackendError::Unsupported(format!(
            "guest state {} (only x0..x30, SP, NZCV, TPIDR_EL0, FPCR, FPSR and v0..v31 are supported)",
            other.name()
        ))),
    }
}

fn check_inst(
    function: &Function,
    kind: InstKind,
    result: Option<ValueId>,
) -> Result<(), BackendError> {
    check_wide_operands(function, kind, result)?;
    match kind {
        InstKind::Constant(Constant::Int(_)) => Ok(()),
        InstKind::Constant(Constant::Float(bits)) => {
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a constant must produce a result".into())
            })?;
            let ty = function
                .value_type(result)
                .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
            if !ty.is_float() {
                return Err(BackendError::MalformedIr(format!(
                    "a floating-point constant must produce f32 or f64, not {ty}"
                )));
            }
            if ty.float_bits() == Some(32) && (bits >> 32) != 0 {
                return Err(BackendError::MalformedIr(format!(
                    "an f32 constant carries the 64-bit payload {bits:#x}"
                )));
            }
            Ok(())
        }
        InstKind::Constant(other) => Err(BackendError::Unsupported(format!(
            "non-integer constant {other:?}"
        ))),
        InstKind::Binary { op, .. } => match op {
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::SDiv
            | BinOp::UDiv
            | BinOp::SRem
            | BinOp::URem
            | BinOp::SMulHigh
            | BinOp::UMulHigh
            | BinOp::And
            | BinOp::Or
            | BinOp::Xor => Ok(()),
        },
        InstKind::Unary { .. } => Ok(()),
        InstKind::ReverseBytes { .. } => Ok(()),
        InstKind::Shift { .. } => Ok(()),
        InstKind::Rotate { .. } => Ok(()),
        InstKind::Compare { .. } | InstKind::Select { .. } => Ok(()),
        InstKind::Cast { .. } | InstKind::Bitcast { .. } => Ok(()),
        InstKind::Load { mem, .. } => {
            check_mem(&mem)?;
            let wide = result.is_some_and(|value| value_is_wide(function, value));
            if mem.size == 16 && !wide {
                return Err(BackendError::Unsupported(
                    "a 16-byte load must produce an i128 value".into(),
                ));
            }
            if wide && mem.size != 16 {
                return Err(BackendError::Unsupported(format!(
                    "an i128 load needs a 16-byte access, not {}",
                    mem.size
                )));
            }
            Ok(())
        }
        InstKind::Store { mem, value, .. } => {
            check_mem(&mem)?;
            let wide = value_is_wide(function, value);
            if mem.size == 16 && !wide {
                return Err(BackendError::Unsupported(
                    "a 16-byte store must store an i128 value".into(),
                ));
            }
            if wide && mem.size != 16 {
                return Err(BackendError::Unsupported(format!(
                    "an i128 store needs a 16-byte access, not {}",
                    mem.size
                )));
            }
            Ok(())
        }
        InstKind::AtomicRmw {
            op,
            addr,
            operand,
            operand2,
            mem,
        } => {
            check_atomic_mem(&mem)?;
            let addr_ty = function.value_type(addr);
            if addr_ty != Some(Type::I64) {
                return Err(BackendError::MalformedIr(format!(
                    "atomic address {addr} is {addr_ty:?}, not i64"
                )));
            }
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("an atomic RMW must produce a result".into())
            })?;
            if op.is_pair() {
                if !matches!(mem.size, 4 | 8) {
                    return Err(BackendError::Unsupported(format!(
                        "CASP element size {} (only 4 and 8)",
                        mem.size
                    )));
                }
                if function.value_type(result) != Some(Type::I128)
                    || function.value_type(operand) != Some(Type::I128)
                    || operand2.and_then(|value| function.value_type(value)) != Some(Type::I128)
                {
                    return Err(BackendError::MalformedIr(
                        "CASP operands and result must be i128 pairs".into(),
                    ));
                }
            } else {
                if function.value_type(result) != Some(Type::I64)
                    || function.value_type(operand) != Some(Type::I64)
                {
                    return Err(BackendError::MalformedIr(
                        "an atomic RMW operand and result must be i64".into(),
                    ));
                }
                match (op.is_compare_swap(), operand2) {
                    (true, Some(value)) if function.value_type(value) == Some(Type::I64) => {}
                    (true, _) => {
                        return Err(BackendError::MalformedIr(
                            "CAS needs an i64 replacement value".into(),
                        ));
                    }
                    (false, None) => {}
                    (false, Some(_)) => {
                        return Err(BackendError::MalformedIr(
                            "only CAS/CASP carry a second operand".into(),
                        ));
                    }
                }
            }
            Ok(())
        }
        InstKind::ExclusiveLoad { addr, mem } => {
            check_atomic_mem(&mem)?;
            if function.value_type(addr) != Some(Type::I64) {
                return Err(BackendError::MalformedIr(
                    "exclusive address must be i64".into(),
                ));
            }
            if result.is_none_or(|value| function.value_type(value) != Some(Type::I64)) {
                return Err(BackendError::MalformedIr(
                    "load-exclusive result must be i64".into(),
                ));
            }
            Ok(())
        }
        InstKind::ExclusiveStore { addr, value, mem } => {
            check_atomic_mem(&mem)?;
            if function.value_type(addr) != Some(Type::I64)
                || function.value_type(value) != Some(Type::I64)
            {
                return Err(BackendError::MalformedIr(
                    "store-exclusive address and value must be i64".into(),
                ));
            }
            if result.is_none_or(|status| function.value_type(status) != Some(Type::I32)) {
                return Err(BackendError::MalformedIr(
                    "store-exclusive status must be i32".into(),
                ));
            }
            Ok(())
        }
        InstKind::GetState { key } => {
            check_state_key(key)?;
            if let StateKey::V(_) = key
                && !result.is_some_and(|value| value_is_wide(function, value))
            {
                return Err(BackendError::Unsupported(
                    "GetState of a V register must produce i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::SetState { key, value } => {
            check_state_key(key)?;
            if let StateKey::V(_) = key
                && !value_is_wide(function, value)
            {
                return Err(BackendError::Unsupported(
                    "SetState of a V register must store i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::NzcvFromBin { lhs, .. } => {
            let bits = function
                .value_type(lhs)
                .and_then(Type::int_bits)
                .ok_or_else(|| {
                    BackendError::MalformedIr("NZCV producer operand is not an integer".into())
                })?;
            if bits > 64 {
                return Err(BackendError::Unsupported(format!(
                    "NZCV producer at width {bits} (only up to 64)"
                )));
            }
            Ok(())
        }
        InstKind::NzcvFromLogic { .. } | InstKind::NzcvTest { .. } | InstKind::Cond { .. } => {
            Ok(())
        }
        // Scalar floating point. Every form below has an exact VEX.128 scalar lowering under
        // the AArch64 default FP environment; the shapes are re-checked here because the
        // emitter depends on them.
        InstKind::FpUnary { value, .. } => {
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a floating-point unary operation needs a result".into())
            })?;
            let ty = function
                .value_type(result)
                .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
            if !ty.is_float() {
                return Err(BackendError::MalformedIr(format!(
                    "floating-point unary result is {ty}"
                )));
            }
            if function.value_type(value) != Some(ty) {
                return Err(BackendError::MalformedIr(
                    "floating-point unary operand and result types differ".into(),
                ));
            }
            Ok(())
        }
        InstKind::FpBinary { op, lhs, rhs } => {
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a floating-point binary operation needs a result".into())
            })?;
            let ty = function
                .value_type(result)
                .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
            if !ty.is_float()
                || function.value_type(lhs) != Some(ty)
                || function.value_type(rhs) != Some(ty)
            {
                return Err(BackendError::MalformedIr(format!(
                    "floating-point {} operands are not all the result type",
                    op.name()
                )));
            }
            Ok(())
        }
        InstKind::FpFma { a, b, c, .. } => {
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a floating-point multiply-add needs a result".into())
            })?;
            let ty = function
                .value_type(result)
                .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
            if !ty.is_float()
                || [a, b, c]
                    .into_iter()
                    .any(|value| function.value_type(value) != Some(ty))
            {
                return Err(BackendError::MalformedIr(
                    "floating-point multiply-add operands are not all the result type".into(),
                ));
            }
            Ok(())
        }
        InstKind::FpCmp { lhs, rhs, .. } => {
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a floating-point compare needs a result".into())
            })?;
            if function.value_type(result) != Some(Type::I1) {
                return Err(BackendError::MalformedIr(
                    "a floating-point compare produces i1".into(),
                ));
            }
            let Some(ty) = function.value_type(lhs) else {
                return Err(BackendError::MalformedIr(format!("{lhs} has no type")));
            };
            if !ty.is_float() || function.value_type(rhs) != Some(ty) {
                return Err(BackendError::MalformedIr(
                    "floating-point compare operands are not both f32 or both f64".into(),
                ));
            }
            Ok(())
        }
        InstKind::FpConvert { op, value } => {
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a floating-point conversion needs a result".into())
            })?;
            let src_ty = function
                .value_type(value)
                .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
            let dst_ty = function
                .value_type(result)
                .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
            let int_ty = |ty: Type| matches!(ty.int_bits(), Some(32 | 64));
            let ok = match op {
                FpConvertOp::SCvtf | FpConvertOp::UCvtf => int_ty(src_ty) && dst_ty.is_float(),
                FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => src_ty.is_float() && int_ty(dst_ty),
                FpConvertOp::Widen => {
                    src_ty.float_bits() == Some(32) && dst_ty.float_bits() == Some(64)
                }
                FpConvertOp::Narrow => {
                    src_ty.float_bits() == Some(64) && dst_ty.float_bits() == Some(32)
                }
                FpConvertOp::NarrowOdd => {
                    src_ty.float_bits() == Some(64) && dst_ty.float_bits() == Some(32)
                }
                FpConvertOp::WidenHalf => src_ty.is_f16() && dst_ty.float_bits() == Some(32),
                FpConvertOp::NarrowHalf => src_ty.float_bits() == Some(32) && dst_ty.is_f16(),
                FpConvertOp::NarrowBf16 => src_ty.float_bits() == Some(32) && dst_ty.is_bf16(),
                FpConvertOp::WidenBf16 => src_ty.is_bf16() && dst_ty.float_bits() == Some(32),
            };
            if !ok {
                return Err(BackendError::MalformedIr(format!(
                    "conversion {} does not accept {src_ty} -> {dst_ty}",
                    op.name()
                )));
            }
            Ok(())
        }
        // Packed floating point. The emitters depend on the shapes checked here: an fp vector
        // operand, a lane count its format supports, and the exact result type of each family.
        InstKind::FpVectorUnary { lanes, value, .. } => {
            let ty = packed_fp_operand(function, value, "packed unary")?;
            check_packed_lanes(ty, lanes, "packed unary")?;
            check_packed_result(function, result, ty, "packed unary")
        }
        InstKind::FpVectorBinary {
            lanes, lhs, rhs, ..
        } => {
            let ty = packed_fp_operand(function, lhs, "packed binary")?;
            check_packed_lanes(ty, lanes, "packed binary")?;
            if function.value_type(rhs) != Some(ty) {
                return Err(BackendError::MalformedIr(
                    "packed binary operands are not the same vector type".into(),
                ));
            }
            check_packed_result(function, result, ty, "packed binary")
        }
        InstKind::FpVectorFma { lanes, a, b, c, .. } => {
            let ty = packed_fp_operand(function, a, "packed multiply-add")?;
            check_packed_lanes(ty, lanes, "packed multiply-add")?;
            for value in [b, c] {
                if function.value_type(value) != Some(ty) {
                    return Err(BackendError::MalformedIr(
                        "packed multiply-add operands are not the same vector type".into(),
                    ));
                }
            }
            check_packed_result(function, result, ty, "packed multiply-add")
        }
        InstKind::FpVectorCmp {
            lanes, lhs, rhs, ..
        } => {
            let ty = packed_fp_operand(function, lhs, "packed compare")?;
            check_packed_lanes(ty, lanes, "packed compare")?;
            if function.value_type(rhs) != Some(ty) {
                return Err(BackendError::MalformedIr(
                    "packed compare operands are not the same vector type".into(),
                ));
            }
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a packed compare needs a result".into())
            })?;
            let expected = ty
                .fp_cmp_result()
                .ok_or_else(|| BackendError::MalformedIr(format!("{ty} has no integer sibling")))?;
            if function.value_type(result) != Some(expected) {
                return Err(BackendError::MalformedIr(format!(
                    "packed compare result is not {expected}"
                )));
            }
            Ok(())
        }
        InstKind::FpVectorConvert { op, lanes, value } => {
            let src = function
                .value_type(value)
                .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a packed conversion needs a result".into())
            })?;
            let dst = function
                .value_type(result)
                .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
            if !packed_convert_shape(op, lanes, src, dst) {
                return Err(BackendError::MalformedIr(format!(
                    "packed conversion {} with {lanes} lane(s) does not accept {src} -> {dst}",
                    op.name()
                )));
            }
            Ok(())
        }
        InstKind::FpVectorFixedConvert {
            op,
            fbits,
            lanes,
            value,
        } => {
            let src = function
                .value_type(value)
                .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
            let result = result.ok_or_else(|| {
                BackendError::MalformedIr("a fixed-point conversion needs a result".into())
            })?;
            let dst = function
                .value_type(result)
                .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
            if !packed_convert_shape(op, lanes, src, dst) {
                return Err(BackendError::MalformedIr(format!(
                    "fixed-point conversion {} with {lanes} lane(s) does not accept {src} -> {dst}",
                    op.name()
                )));
            }
            let width = src
                .int_bits()
                .or_else(|| src.float_bits())
                .or_else(|| src.lane().map(|lane| lane.bits()))
                .or_else(|| dst.int_bits())
                .or_else(|| dst.float_bits())
                .or_else(|| dst.lane().map(|lane| lane.bits()))
                .unwrap_or(0);
            if fbits == 0 || u16::from(fbits) > width {
                return Err(BackendError::MalformedIr(format!(
                    "fixed-point conversion fraction {fbits} is out of range"
                )));
            }
            Ok(())
        }
        InstKind::NzcvFromBits { n, z, c, v } => {
            for value in [n, z, c, v] {
                if function.value_type(value) != Some(Type::I1) {
                    return Err(BackendError::MalformedIr(
                        "flag assembly operands must be i1".into(),
                    ));
                }
            }
            let result = result
                .ok_or_else(|| BackendError::MalformedIr("flag assembly needs a result".into()))?;
            if !function.value_type(result).is_some_and(|ty| ty.is_nzcv()) {
                return Err(BackendError::MalformedIr(
                    "flag assembly produces nzcv".into(),
                ));
            }
            Ok(())
        }
        // The 128-bit integer vector forms. Every lane size, both `Q` settings and every compare
        // predicate have an exact host lowering, so nothing is refused here beyond a malformed
        // shape (a non-i128 container, a broadcast source that is not one lane wide, or a 64-bit
        // lane multiply, which A64 cannot encode), which the verifier rejects before this point.
        InstKind::VectorBin {
            op, lane, lhs, rhs, ..
        } => {
            for (value, what) in [(lhs, "lhs"), (rhs, "rhs")] {
                if !value_is_wide(function, value) {
                    return Err(BackendError::MalformedIr(format!(
                        "vector binary {what} {value} is not i128"
                    )));
                }
            }
            if !op.supports_lane(lane) {
                return Err(BackendError::Unsupported(format!(
                    "{} at 64-bit lanes (A64 encodes no .2d form)",
                    op.name()
                )));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector binary result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorReduce {
            op, lane, value, ..
        } => {
            if !value_is_wide(function, value) {
                return Err(BackendError::MalformedIr(format!(
                    "vector reduce input {value} is not i128"
                )));
            }
            if !op.supports_lane(lane) {
                return Err(BackendError::Unsupported(format!(
                    "{} at 64-bit lanes (A64 encodes no .2d form)",
                    op.name()
                )));
            }
            if result.is_none_or(|value| function.value_type(value) != Some(lane.int_type())) {
                return Err(BackendError::MalformedIr(
                    "vector reduce result is not one lane".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorPairwise {
            op, lane, lhs, rhs, ..
        } => {
            for (value, what) in [(lhs, "lhs"), (rhs, "rhs")] {
                if !value_is_wide(function, value) {
                    return Err(BackendError::MalformedIr(format!(
                        "vector pairwise {what} {value} is not i128"
                    )));
                }
            }
            if lane == VectorLane::D && op.is_extreme() {
                return Err(BackendError::Unsupported(
                    "pairwise maximum/minimum at 64-bit lanes (AVX2 has no 64-bit lane min/max)"
                        .into(),
                ));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector pairwise result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorDup { lane, value, .. } => {
            if function.value_type(value) != Some(lane.int_type()) {
                return Err(BackendError::MalformedIr(format!(
                    "vector broadcast source {value} is not one {}-lane",
                    lane.name()
                )));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector broadcast result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorCmpZero { value, .. } => {
            if !value_is_wide(function, value) {
                return Err(BackendError::MalformedIr(format!(
                    "vector zero-compare input {value} is not i128"
                )));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector zero-compare result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorCmp { lhs, rhs, .. } => {
            for (value, what) in [(lhs, "lhs"), (rhs, "rhs")] {
                if !value_is_wide(function, value) {
                    return Err(BackendError::MalformedIr(format!(
                        "vector compare {what} {value} is not i128"
                    )));
                }
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector compare result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorMulLong { lane, lhs, rhs, .. } => {
            if lane == VectorLane::D {
                return Err(BackendError::Unsupported(
                    "widening multiply from 64-bit lanes".into(),
                ));
            }
            for (value, what) in [(lhs, "lhs"), (rhs, "rhs")] {
                if !value_is_wide(function, value) {
                    return Err(BackendError::MalformedIr(format!(
                        "vector multiply-long {what} {value} is not i128"
                    )));
                }
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector multiply-long result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorTable {
            count,
            table,
            index,
            merge,
            ..
        } => {
            if !(1..=4).contains(&count) {
                return Err(BackendError::MalformedIr(format!(
                    "a table lookup needs 1..=4 registers, got {count}"
                )));
            }
            for (slot, entry) in table.iter().enumerate() {
                match entry {
                    Some(value) => {
                        if !value_is_wide(function, *value) {
                            return Err(BackendError::MalformedIr(format!(
                                "vector table register {slot} {value} is not i128"
                            )));
                        }
                    }
                    None if slot < usize::from(count) => {
                        return Err(BackendError::MalformedIr(format!(
                            "vector table register {slot} is missing for count {count}"
                        )));
                    }
                    None => {}
                }
            }
            if table
                .iter()
                .skip(usize::from(count))
                .any(|entry| entry.is_some())
            {
                return Err(BackendError::MalformedIr(
                    "a vector table register is set beyond the count".into(),
                ));
            }
            if !value_is_wide(function, index) {
                return Err(BackendError::MalformedIr(format!(
                    "vector table index {index} is not i128"
                )));
            }
            if let Some(merge) = merge
                && !value_is_wide(function, merge)
            {
                return Err(BackendError::MalformedIr(format!(
                    "vector table merge {merge} is not i128"
                )));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector table result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorLaneExtract { lane, index, value } => {
            if !value_is_wide(function, value) {
                return Err(BackendError::MalformedIr(format!(
                    "vector lane-extract input {value} is not i128"
                )));
            }
            if function.value_type(value).is_some() && u16::from(index) >= lane.lanes() {
                return Err(BackendError::MalformedIr(format!(
                    "vector lane index {index} is outside {} {} lanes",
                    lane.lanes(),
                    lane.name()
                )));
            }
            Ok(())
        }
        InstKind::VectorLaneInsert {
            lane,
            index,
            vector,
            value,
            ..
        } => {
            if !value_is_wide(function, vector) {
                return Err(BackendError::MalformedIr(format!(
                    "vector lane-insert container {vector} is not i128"
                )));
            }
            if function.value_type(value) != Some(lane.int_type()) {
                return Err(BackendError::MalformedIr(format!(
                    "vector lane-insert value {value} is not one {}-lane",
                    lane.name()
                )));
            }
            if u16::from(index) >= lane.lanes() {
                return Err(BackendError::MalformedIr(format!(
                    "vector lane index {index} is outside {} {} lanes",
                    lane.lanes(),
                    lane.name()
                )));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector lane-insert result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorExt { q, imm, lhs, rhs } => {
            for (value, what) in [(lhs, "lhs"), (rhs, "rhs")] {
                if !value_is_wide(function, value) {
                    return Err(BackendError::MalformedIr(format!(
                        "vector extend {what} {value} is not i128"
                    )));
                }
            }
            if imm > 15 || (!q && imm > 7) {
                return Err(BackendError::MalformedIr(format!(
                    "vector extend offset {imm} is invalid for Q = {q}"
                )));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector extend result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorPermute {
            op,
            lane,
            q,
            lhs,
            rhs,
        } => {
            for (value, what) in [(lhs, "lhs"), (rhs, "rhs")] {
                if !value_is_wide(function, value) {
                    return Err(BackendError::MalformedIr(format!(
                        "vector permute {what} {value} is not i128"
                    )));
                }
            }
            if !q && lane == VectorLane::D && op == VectorPermuteOp::Trn2 {
                return Err(BackendError::Unsupported(
                    "TRN2 at 1d with Q = 0 has no second source lane".into(),
                ));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector permute result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorShiftImm {
            op,
            lane,
            value,
            insert,
            amount,
            ..
        } => {
            if !value_is_wide(function, value) {
                return Err(BackendError::MalformedIr(format!(
                    "vector shift input {value} is not i128"
                )));
            }
            match (op, insert) {
                (VectorShiftOp::Sri, Some(insert)) => {
                    if !value_is_wide(function, insert) {
                        return Err(BackendError::MalformedIr(format!(
                            "vector shift destination {insert} is not i128"
                        )));
                    }
                }
                (VectorShiftOp::Sri, None) => {
                    return Err(BackendError::MalformedIr(
                        "SRI needs a destination container".into(),
                    ));
                }
                (_, Some(_)) => {
                    return Err(BackendError::MalformedIr(
                        "only SRI takes a destination container".into(),
                    ));
                }
                (_, None) => {}
            }
            if amount > lane.bits() as u8 {
                return Err(BackendError::MalformedIr(format!(
                    "vector shift amount {amount} exceeds the {} lane width",
                    lane.bits()
                )));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector shift result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorShiftLong {
            lane,
            amount,
            value,
            ..
        } => {
            if lane == VectorLane::D {
                return Err(BackendError::Unsupported(
                    "widening shift from 64-bit lanes".into(),
                ));
            }
            if !value_is_wide(function, value) {
                return Err(BackendError::MalformedIr(format!(
                    "vector widening shift input {value} is not i128"
                )));
            }
            if amount > lane.bits() as u8 {
                return Err(BackendError::MalformedIr(format!(
                    "vector widening shift amount {amount} exceeds the {} source lane width",
                    lane.bits()
                )));
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector widening shift result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorShiftReg {
            lane,
            value,
            amount,
            ..
        } => {
            if matches!(lane, VectorLane::B | VectorLane::H) {
                return Err(BackendError::Unsupported(
                    "per-lane register shift at 8- or 16-bit lanes (AVX2 has no sub-dword                      variable shift)"
                        .into(),
                ));
            }
            for (value, what) in [(value, "input"), (amount, "amount")] {
                if !value_is_wide(function, value) {
                    return Err(BackendError::MalformedIr(format!(
                        "vector register shift {what} {value} is not i128"
                    )));
                }
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector register shift result is not i128".into(),
                ));
            }
            Ok(())
        }
        InstKind::VectorMulAdd {
            lane,
            addend,
            lhs,
            rhs,
            ..
        } => {
            if lane == VectorLane::D {
                return Err(BackendError::Unsupported(
                    "lane-wise multiply at .d (A64 has no 64-bit MLA/MLS)".into(),
                ));
            }
            for (value, what) in [(addend, "addend"), (lhs, "lhs"), (rhs, "rhs")] {
                if !value_is_wide(function, value) {
                    return Err(BackendError::MalformedIr(format!(
                        "vector multiply-add {what} {value} is not i128"
                    )));
                }
            }
            if result.is_none_or(|value| !value_is_wide(function, value)) {
                return Err(BackendError::MalformedIr(
                    "vector multiply-add result is not i128".into(),
                ));
            }
            Ok(())
        }
    }
}

/// Rejects 128-bit operands outside the load/store, state, cast and bitcast subset.
///
/// I128 is a storage type in this slice, not an arithmetic type: a V register, a 16-byte memory
/// slot and a block parameter can carry one, but no ALU, compare, select or flag producer may
/// consume one (there is no host instruction and no lane semantics yet). Rejecting here keeps the
/// failure a clean [BackendError::Unsupported] instead of a miscompile deep in the emitter.
fn check_wide_operands(
    function: &Function,
    kind: InstKind,
    result: Option<ValueId>,
) -> Result<(), BackendError> {
    let mut wide = result.is_some_and(|value| value_is_wide(function, value));
    kind.for_each_use(|value| wide |= value_is_wide(function, value));
    if !wide {
        return Ok(());
    }
    match kind {
        InstKind::Constant(Constant::Int(_))
        | InstKind::GetState { .. }
        | InstKind::SetState { .. }
        | InstKind::Cast { .. }
        | InstKind::Bitcast { .. } => Ok(()),
        InstKind::Load { .. } | InstKind::Store { .. } => Ok(()),
        // CASP moves an i128 pair through memory; the other atomics are 64-bit.
        InstKind::AtomicRmw { .. } => Ok(()),
        // The integer vector forms are the only 128-bit arithmetic this backend executes.
        InstKind::VectorBin { .. }
        | InstKind::VectorReduce { .. }
        | InstKind::VectorPairwise { .. }
        | InstKind::VectorDup { .. }
        | InstKind::VectorCmpZero { .. }
        | InstKind::VectorLaneExtract { .. }
        | InstKind::VectorTable { .. }
        | InstKind::VectorShiftLong { .. }
        | InstKind::VectorShiftReg { .. }
        | InstKind::VectorLaneInsert { .. }
        | InstKind::VectorExt { .. }
        | InstKind::VectorPermute { .. }
        | InstKind::VectorShiftImm { .. }
        | InstKind::VectorMulAdd { .. }
        | InstKind::VectorCmp { .. }
        | InstKind::VectorMulLong { .. }
        | InstKind::FpVectorUnary { .. }
        | InstKind::FpVectorBinary { .. }
        | InstKind::FpVectorFma { .. }
        | InstKind::FpVectorCmp { .. }
        | InstKind::FpVectorConvert { .. }
        | InstKind::FpVectorFixedConvert { .. } => Ok(()),
        other => Err(BackendError::Unsupported(format!(
            "128-bit {} (I128 is storage-only here: loads, stores, V state, casts and bitcasts are \
             allowed; arithmetic, compares and selects are not)",
            inst_name(&other)
        ))),
    }
}

fn inst_name(kind: &InstKind) -> &'static str {
    match kind {
        InstKind::Constant(_) => "constant",
        InstKind::Binary { .. } => "binary operation",
        InstKind::Unary { .. } => "unary operation",
        InstKind::ReverseBytes { .. } => "byte reversal",
        InstKind::Shift { .. } => "shift",
        InstKind::Rotate { .. } => "rotate",
        InstKind::Compare { .. } => "compare",
        InstKind::Select { .. } => "select",
        InstKind::Cast { .. } => "cast",
        InstKind::Bitcast { .. } => "bitcast",
        InstKind::Load { .. } => "load",
        InstKind::Store { .. } => "store",
        InstKind::AtomicRmw { .. } => "atomic RMW",
        InstKind::ExclusiveLoad { .. } => "load-exclusive",
        InstKind::ExclusiveStore { .. } => "store-exclusive",
        InstKind::GetState { .. } => "state read",
        InstKind::SetState { .. } => "state write",
        InstKind::NzcvFromBin { .. } => "NZCV producer",
        InstKind::NzcvFromLogic { .. } => "NZCV producer",
        InstKind::NzcvTest { .. } => "NZCV test",
        InstKind::Cond { .. } => "condition evaluation",
        InstKind::FpUnary { .. } => "floating-point unary operation",
        InstKind::FpBinary { .. } => "floating-point binary operation",
        InstKind::FpFma { .. } => "floating-point multiply-add",
        InstKind::FpCmp { .. } => "floating-point compare",
        InstKind::FpConvert { .. } => "floating-point conversion",
        InstKind::FpVectorUnary { .. } => "packed floating-point unary operation",
        InstKind::FpVectorBinary { .. } => "packed floating-point binary operation",
        InstKind::FpVectorFma { .. } => "packed floating-point multiply-add",
        InstKind::FpVectorCmp { .. } => "packed floating-point compare",
        InstKind::FpVectorConvert { .. } => "packed floating-point conversion",
        InstKind::FpVectorFixedConvert { .. } => "packed fixed-point conversion",
        InstKind::NzcvFromBits { .. } => "flag assembly",
        InstKind::VectorBin { .. } => "vector binary operation",
        InstKind::VectorReduce { .. } => "vector reduce operation",
        InstKind::VectorPairwise { .. } => "vector pairwise operation",
        InstKind::VectorDup { .. } => "vector broadcast",
        InstKind::VectorCmpZero { .. } => "vector zero-compare",
        InstKind::VectorTable { .. } => "vector table lookup",
        InstKind::VectorLaneExtract { .. } => "vector lane extract",
        InstKind::VectorLaneInsert { .. } => "vector lane insert",
        InstKind::VectorExt { .. } => "vector byte extend",
        InstKind::VectorPermute { .. } => "vector permute",
        InstKind::VectorShiftImm { .. } => "vector shift",
        InstKind::VectorMulAdd { .. } => "vector multiply-add",
        InstKind::VectorShiftLong { .. } => "vector widening shift",
        InstKind::VectorShiftReg { .. } => "vector register shift",
        InstKind::VectorCmp { .. } => "vector compare",
        InstKind::VectorMulLong { .. } => "vector multiply-long",
    }
}

fn check_terminator(
    function: &Function,
    block: BlockId,
    term: &Terminator,
) -> Result<(), BackendError> {
    match term {
        Terminator::Unreachable { state } => check_exit_state_map(function, block, *state),
        Terminator::Br { target, args, .. } => check_edge_args(function, block, *target, args),
        Terminator::CondBr {
            then_block,
            then_args,
            else_block,
            else_args,
            ..
        } => {
            check_edge_args(function, block, *then_block, then_args)?;
            check_edge_args(function, block, *else_block, else_args)
        }
        Terminator::Ret { values, state } => {
            if !values.is_empty() {
                return Err(BackendError::Unsupported(format!(
                    "{block} returns {} value(s); the exit ABI carries only guest state",
                    values.len()
                )));
            }
            check_exit_state_map(function, block, *state)
        }
        Terminator::Call {
            target: CallTarget::Helper { id },
            args,
            next,
            next_args,
            state,
        } => {
            if *id != crate::helper::STEP_HELPER_ID && *id != crate::sve::NATIVE_HELPER_ID {
                return Err(BackendError::Unsupported(format!(
                    "{block} calls helper {id}, which this backend does not implement"
                )));
            }
            if args.len() != 2 {
                return Err(BackendError::MalformedIr(format!(
                    "{block} passes {} argument(s) to the step helper; it takes two constants",
                    args.len()
                )));
            }
            for arg in args {
                let constant = function
                    .def_inst(*arg)
                    .and_then(|inst| function.inst(inst))
                    .is_some_and(|inst| {
                        matches!(inst.kind(), InstKind::Constant(Constant::Int(_)))
                    });
                if !constant {
                    return Err(BackendError::MalformedIr(format!(
                        "{block} passes a non-constant argument to the step helper"
                    )));
                }
            }
            check_edge_args(function, block, *next, next_args)?;
            check_exit_state_map(function, block, *state)
        }
        Terminator::Call { .. } => Err(BackendError::Unsupported(format!(
            "{block} calls guest code; only the single-instruction helper is supported"
        ))),
    }
}

fn check_edge_args(
    function: &Function,
    block: BlockId,
    target: BlockId,
    args: &[ValueId],
) -> Result<(), BackendError> {
    let params = function.block_params(target).ok_or_else(|| {
        BackendError::MalformedIr(format!("{block} branches to missing block {target}"))
    })?;
    if params.len() != args.len() {
        return Err(BackendError::MalformedIr(format!(
            "{block} passes {} argument(s) to {target}, which expects {}",
            args.len(),
            params.len()
        )));
    }
    Ok(())
}

fn check_exit_state_map(
    function: &Function,
    block: BlockId,
    state: StateMapId,
) -> Result<(), BackendError> {
    let map = function.state_map(state).ok_or_else(|| {
        BackendError::MalformedIr(format!("{block} names missing state map {state}"))
    })?;
    for entry in map.entries() {
        if let StateLocation::Value(_) = entry.location {
            check_state_key(entry.key)?;
        }
    }
    Ok(())
}

fn terminator_name(term: &Terminator) -> &'static str {
    match term {
        Terminator::Unreachable { .. } => "unreachable",
        Terminator::Br { .. } => "a branch",
        Terminator::CondBr { .. } => "a conditional branch",
        Terminator::Ret { .. } => "a return",
        Terminator::Call { .. } => "a call",
    }
}

// ---------------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------------

/// A physical location an edge copy can address: a host register or a frame slot index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Loc {
    /// A host register.
    Register(Reg),
    /// A frame slot, by slot index.
    Slot(u32),
}

/// The register used to park one destination while breaking a copy cycle. It is not allocatable
/// and no value is live in it across an edge, so it is free inside edge-copy code.
const CYCLE_TEMP: Reg = Reg::R11;

/// The register used to move a value between two frame slots, for the same reason.
const SLOT_TEMP: Reg = Reg::RAX;

struct Emitter<'a> {
    function: &'a Function,
    bindings: Vec<Option<ExitBinding>>,
    asm: Assembler,
    block_labels: Vec<Label>,
    exits: Vec<CompiledExit>,
    allocation: Allocation,
    /// Callee-saved registers that must be saved, in [ALLOCATABLE] order.
    saved: Vec<Reg>,
    stage_count: usize,
    stage_base: u32,
    value_slots: Vec<u32>,
    frame_size: usize,
    /// [BackendConfig::region_id] baked into every exit encoding.
    region_id: u32,
    /// [BackendConfig::chain_table], when indirect exits probe a dispatch table.
    chain_table: Option<u64>,
    /// [BackendConfig::chain_direct].
    chain_direct: bool,
    /// [BackendConfig::identity_base].
    /// [BackendConfig::zero_z_upper].
    zero_z_upper: bool,
    identity_base: bool,
    /// [BackendConfig::memory_guard], when guest accesses probe a page map.
    memory_guard: Option<u64>,
    /// Frame slot holding the guard address, when guarded.
    guard_slot: Option<u32>,
    /// Cold recovery stubs to emit after every block, in discovery order.
    pending_recoveries: Vec<PendingRecovery>,
    /// Out-of-line slow paths of guarded probes whose inline range check missed.
    /// Known values of the scalar integer constants (see [crate::regalloc_linear::scalar_int_constants]).
    constants: Vec<Option<u64>>,
    /// Constants whose definition must still write their home (a use reads it directly).
    constant_def_needed: Vec<bool>,
    /// Roundings whose every use is an integer conversion (see [Emitter::emit_fp_round]).
    conversion_rounds: Vec<RoundUse>,
    /// Fused branches and sunk state loads (shared with the allocator, see [crate::fuse]).
    hints: crate::fuse::Hints,
    /// The prologue's cold guard-revalidation stub (stale label, resume label), if any.
    pending_revalidate: Option<(Label, Label)>,
    /// The block emitted after the current one (a jump to it falls through).
    next_block: Option<BlockId>,
    /// Offset of the chained entry (after the register saves).
    chain_entry_offset: usize,
    /// XMM register homes of block-local `f64` values (see [fp_xmm_homes]).
    fp_home: Vec<Option<u8>>,
    /// The older-ways routines (read, write), when some probe uses them.
    ways_routines: [Option<Label>; 2],
    pending_probes: Vec<PendingProbe>,
    /// The block whose instructions are being emitted, for recovery-site attribution.
    current_block: BlockId,
}

/// The cold half of one guarded probe: the thunk call taken when the inline range check misses.
struct PendingProbe {
    /// Label the inline check branches to on a miss (guest address still in RCX).
    slow: Label,
    /// Label after the inline check, where a successful thunk call resumes.
    resume: Label,
    /// Label of the access's recovery stub.
    fail: Label,
    /// Access size in bytes.
    len: u8,
    /// Whether the access is a store.
    write: bool,
}

/// The N, Z and C bits of an NZCV nibble (N=8, Z=4, C=2) for each LAHF image of the flags after
/// an addition (C is CF).
static NZC_FROM_AH_ADD: [u32; 256] = nzc_table(false);

/// [NZC_FROM_AH_ADD] after a subtraction, where AArch64 C is the complement of the x86 borrow.
static NZC_FROM_AH_SUB: [u32; 256] = nzc_table(true);

const fn nzc_table(sub: bool) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut ah = 0usize;
    while ah < 256 {
        let mut nibble = 0u32;
        if ah & 0x80 != 0 {
            nibble |= 8;
        }
        if ah & 0x40 != 0 {
            nibble |= 4;
        }
        if (ah & 1 != 0) != sub {
            nibble |= 2;
        }
        table[ah] = nibble;
        ah += 1;
    }
    table
}

/// Scratch registers an edge copy moves i128 parameters through.
const WIDE_EDGE_XMMS: [Xmm; 8] = [
    Xmm::X0,
    Xmm::X1,
    Xmm::X2,
    Xmm::X3,
    Xmm::X4,
    Xmm::X5,
    Xmm::X6,
    Xmm::X7,
];

/// The XMM registers block-local `f64` values may live in. Every lowering's vector scratch is
/// XMM0-XMM9, so these are never clobbered inside a block that only contains the instruction
/// kinds [fp_xmm_homes] admits; the guarded-access slow path saves them around its call.
const FP_HOME_XMMS: [u8; 6] = [10, 11, 12, 13, 14, 15];

/// XMM homes for `f64` values that live and die inside one block.
///
/// A candidate is defined by an instruction and used only as instruction operands in its own
/// block (no edge, terminator, state-map or recovery-map use), and the block contains only
/// scalar instruction kinds whose lowerings stay within XMM0-XMM9. A per-block linear scan over
/// [FP_HOME_XMMS] assigns them; everything else keeps its frame slot. Without this every scalar
/// FP result went through memory between consecutive instructions.
fn fp_xmm_homes(function: &Function) -> Vec<Option<u8>> {
    let mut homes = vec![None; function.value_count()];
    let uses = function.use_table();
    for block in function.blocks() {
        let insts = block.insts();
        let safe = insts.iter().all(|inst_id| {
            function.inst(*inst_id).is_none_or(|inst| {
                matches!(
                    inst.kind(),
                    InstKind::Constant(_)
                        | InstKind::Binary { .. }
                        | InstKind::Unary { .. }
                        | InstKind::Shift { .. }
                        | InstKind::Rotate { .. }
                        | InstKind::Compare { .. }
                        | InstKind::Select { .. }
                        | InstKind::Cast { .. }
                        | InstKind::Bitcast { .. }
                        | InstKind::Load { .. }
                        | InstKind::Store { .. }
                        | InstKind::GetState { .. }
                        | InstKind::SetState { .. }
                        | InstKind::NzcvFromBin { .. }
                        | InstKind::NzcvFromLogic { .. }
                        | InstKind::NzcvTest { .. }
                        | InstKind::Cond { .. }
                        | InstKind::FpUnary { .. }
                        | InstKind::FpBinary { .. }
                        | InstKind::FpFma { .. }
                        | InstKind::FpCmp { .. }
                        | InstKind::FpConvert { .. }
                        | InstKind::VectorLaneExtract { .. }
                )
            })
        });
        if !safe {
            continue;
        }
        // Position of each instruction in the block.
        let position = |inst: rox_ir::InstId| insts.iter().position(|id| *id == inst);
        let mut intervals: Vec<(usize, usize, ValueId)> = Vec::new();
        for (index, inst_id) in insts.iter().enumerate() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let Some(result) = inst.result() else {
                continue;
            };
            if function.value_type(result) != Some(Type::F64) {
                continue;
            }
            let sites = uses.sites(result);
            let mut last = None;
            let local = !sites.is_empty()
                && sites.iter().all(|site| match site {
                    rox_ir::UseSite::InstOperand { inst, .. } => match position(*inst) {
                        Some(at) => {
                            last = Some(last.map_or(at, |l: usize| l.max(at)));
                            true
                        }
                        None => false,
                    },
                    _ => false,
                });
            if let (true, Some(last)) = (local, last) {
                intervals.push((index, last, result));
            }
        }
        // Linear scan: a register frees once its value's last use has been emitted (a result
        // may take the register of an operand that dies at the same instruction, because every
        // FP lowering reads its operands into scratch before writing the result).
        let mut busy: Vec<(u8, usize)> = Vec::new();
        let mut free: Vec<u8> = FP_HOME_XMMS.iter().rev().copied().collect();
        for (start, end, value) in intervals {
            busy.retain(|(xmm, until)| {
                if *until <= start {
                    free.push(*xmm);
                    false
                } else {
                    true
                }
            });
            if let Some(xmm) = free.pop() {
                homes[value.index()] = Some(xmm);
                busy.push((xmm, end));
            }
        }
    }
    homes
}

/// The x86 condition code of a fused branch.
fn host_cond(cond: crate::fuse::HostCond) -> Cond {
    use crate::fuse::HostCond;
    match cond {
        HostCond::E => Cond::E,
        HostCond::Ne => Cond::Ne,
        HostCond::B => Cond::B,
        HostCond::Ae => Cond::Ae,
        HostCond::S => Cond::S,
        HostCond::Ns => Cond::Ns,
        HostCond::O => Cond::O,
        HostCond::No => Cond::No,
        HostCond::A => Cond::A,
        HostCond::Be => Cond::Be,
        HostCond::L => Cond::L,
        HostCond::Ge => Cond::Ge,
        HostCond::G => Cond::G,
        HostCond::Le => Cond::Le,
    }
}

/// The x86 condition that holds exactly when `cond` does not.
fn host_cond_inverted(cond: crate::fuse::HostCond) -> Cond {
    use crate::fuse::HostCond;
    host_cond(match cond {
        HostCond::E => HostCond::Ne,
        HostCond::Ne => HostCond::E,
        HostCond::B => HostCond::Ae,
        HostCond::Ae => HostCond::B,
        HostCond::S => HostCond::Ns,
        HostCond::Ns => HostCond::S,
        HostCond::O => HostCond::No,
        HostCond::No => HostCond::O,
        HostCond::A => HostCond::Be,
        HostCond::Be => HostCond::A,
        HostCond::L => HostCond::Ge,
        HostCond::Ge => HostCond::L,
        HostCond::G => HostCond::Le,
        HostCond::Le => HostCond::G,
    })
}

/// The 16-entry truth table of an AArch64 condition: bit `i` is set when the condition holds for
/// the NZCV nibble `i` (N=8, Z=4, C=2, V=1).
fn cond_truth_table(cond: CondCode) -> u16 {
    let mut table = 0u16;
    for nibble in 0u16..16 {
        let n = nibble & 8 != 0;
        let z = nibble & 4 != 0;
        let c = nibble & 2 != 0;
        let v = nibble & 1 != 0;
        let holds = match cond {
            CondCode::Eq => z,
            CondCode::Ne => !z,
            CondCode::Cs => c,
            CondCode::Cc => !c,
            CondCode::Mi => n,
            CondCode::Pl => !n,
            CondCode::Vs => v,
            CondCode::Vc => !v,
            CondCode::Hi => c && !z,
            CondCode::Ls => !c || z,
            CondCode::Ge => n == v,
            CondCode::Lt => n != v,
            CondCode::Gt => !z && n == v,
            CondCode::Le => z || n != v,
            CondCode::Al | CondCode::Nv => true,
        };
        if holds {
            table |= 1 << nibble;
        }
    }
    table
}

/// Which scalar integer constants still need their definition to write the value's home.
///
/// The emitter rematerialises a constant at every use it knows how to (operand loads, immediate
/// operands, stores, state writes, edge copies), and those uses never read the home. A constant
/// consumed by anything else keeps its definition, because that consumer may read the home
/// directly.
/// How a rounding's value is used (see [Emitter::emit_fp_round]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RoundUse {
    /// The architectural result of an `FRINT*` (or anything else).
    Result,
    /// Only the operand of signed integer conversions (`FCVTNS`, `FCVTAS`, ...).
    Signed,
    /// Only the operand of unsigned integer conversions (`FCVTNU`, `FCVTAU`, ...).
    Unsigned,
}

/// The values used only as the operand of an integer conversion: the rounding half of an
/// `FCVTN*`/`FCVTP*`/`FCVTM*`/`FCVTA*` conversion, whose Inexact the rounding must raise.
fn conversion_rounds(function: &Function) -> Vec<RoundUse> {
    let mut uses = vec![0u32; function.value_count()];
    let mut conversions = vec![0u32; function.value_count()];
    let mut unsigned = vec![0u32; function.value_count()];
    for block in function.blocks() {
        for inst_id in block.insts() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let kind = inst.kind();
            kind.for_each_use(|value| {
                if let Some(count) = uses.get_mut(value.index()) {
                    *count += 1;
                }
            });
            if let InstKind::FpConvert { op, value } | InstKind::FpVectorConvert { op, value, .. } =
                kind
                && matches!(op, FpConvertOp::FCvtzs | FpConvertOp::FCvtzu)
                && let Some(count) = conversions.get_mut(value.index())
            {
                *count += 1;
                if op == FpConvertOp::FCvtzu {
                    unsigned[value.index()] += 1;
                }
            }
        }
        if let Some(term) = block.terminator() {
            term.for_each_use(|value| {
                if let Some(count) = uses.get_mut(value.index()) {
                    *count += 1;
                }
            });
        }
    }
    uses.iter()
        .zip(&conversions)
        .zip(&unsigned)
        .map(|((&all, &conv), &unsigned)| {
            if conv == 0 || conv != all {
                RoundUse::Result
            } else if unsigned == conv {
                RoundUse::Unsigned
            } else if unsigned == 0 {
                RoundUse::Signed
            } else {
                RoundUse::Result
            }
        })
        .collect()
}

fn constant_defs_needed(function: &Function) -> Vec<bool> {
    let constants = crate::regalloc_linear::scalar_int_constants(function);
    let mut needed = vec![false; function.value_count()];
    let mark = |value: ValueId, needed: &mut Vec<bool>| {
        if constants.get(value.index()).copied().flatten().is_some()
            && let Some(flag) = needed.get_mut(value.index())
        {
            *flag = true;
        }
    };
    for block in function.blocks() {
        for inst_id in block.insts() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let kind = inst.kind();
            let remats = matches!(
                kind,
                InstKind::Binary { .. }
                    | InstKind::Shift { .. }
                    | InstKind::Rotate { .. }
                    | InstKind::Compare { .. }
                    | InstKind::Select { .. }
                    | InstKind::Cast { .. }
                    | InstKind::Load { .. }
                    | InstKind::Store { .. }
                    | InstKind::SetState { .. }
                    | InstKind::NzcvFromBin { .. }
            );
            if !remats {
                kind.for_each_use(|value| mark(value, &mut needed));
            }
        }
        if let Some(term) = block.terminator()
            && !matches!(
                term,
                Terminator::Br { .. } | Terminator::CondBr { .. } | Terminator::Unreachable { .. }
            )
        {
            term.for_each_use(|value| mark(value, &mut needed));
        }
    }
    needed
}

/// The moves of one edge: register/slot copies, then constants and CpuState reads.
struct EdgeMoves {
    moves: Vec<(Loc, Loc)>,
    constant_moves: Vec<(Loc, u64)>,
    state_moves: Vec<(Loc, StateKey)>,
    wide_moves: Vec<(ValueId, ValueId)>,
}

/// One guarded access whose probe can fail.
struct PendingRecovery {
    /// Label the probe branches to on failure.
    label: Label,
    /// The access's recovery map.
    recovery: RecoveryMapId,
    /// The IR block that contains the access.
    block: BlockId,
}

impl<'a> Emitter<'a> {
    fn new(function: &'a Function, layout: Layout) -> Self {
        // A fixed save set, whatever this region allocates: chained regions share the saves of
        // the region the caller entered, so every region must save and restore the same set.
        let saved: Vec<Reg> = ALLOCATABLE.to_vec();
        Emitter {
            function,
            bindings: layout.bindings,
            asm: Assembler::with_capacity(function.inst_count() * 24 + 64),
            block_labels: Vec::new(),
            exits: Vec::new(),
            allocation: layout.allocation,
            saved,
            stage_count: layout.stage_count,
            stage_base: layout.stage_base,
            value_slots: layout.value_slots,
            frame_size: layout.frame_size,
            region_id: layout.region_id,
            chain_table: layout.chain_table,
            chain_direct: layout.chain_direct,
            identity_base: layout.identity_base,
            zero_z_upper: layout.zero_z_upper,
            memory_guard: layout.memory_guard,
            guard_slot: layout.guard_slot,
            pending_recoveries: Vec::new(),
            pending_probes: Vec::new(),
            ways_routines: [None, None],
            fp_home: fp_xmm_homes(function),
            chain_entry_offset: 0,
            next_block: None,
            pending_revalidate: None,
            constants: crate::regalloc_linear::scalar_int_constants(function),
            constant_def_needed: constant_defs_needed(function),
            conversion_rounds: conversion_rounds(function),
            hints: layout.hints.clone(),
            current_block: function.entry(),
        }
    }

    fn compile(mut self) -> Result<CompiledFunction, BackendError> {
        let block_ids: Vec<BlockId> = self
            .function
            .blocks()
            .iter()
            .map(|block| block.id())
            .collect();
        self.block_labels = block_ids.iter().map(|_| self.asm.label()).collect();
        self.emit_prologue()?;
        for (position, block) in block_ids.iter().copied().enumerate() {
            self.next_block = block_ids.get(position + 1).copied();
            let label = self
                .block_labels
                .get(block.index())
                .copied()
                .ok_or_else(|| BackendError::MalformedIr(format!("{block} has no label")))?;
            self.asm.bind(label)?;
            self.current_block = block;
            let inst_ids: Vec<rox_ir::InstId> = self
                .function
                .insts(block)
                .ok_or_else(|| BackendError::MalformedIr(format!("{block} is missing")))?
                .to_vec();
            for inst_id in inst_ids {
                if self.hints.skips(inst_id) {
                    // A `set-state nzcv` whose producer already wrote CpuState.
                    continue;
                }
                let inst = self
                    .function
                    .inst(inst_id)
                    .ok_or_else(|| BackendError::MalformedIr(format!("{inst_id} is removed")))?;
                self.emit_inst(inst.kind(), inst.result())?;
            }
            if let Some(term) = self.function.terminator(block).cloned() {
                self.emit_term(block, &term)?;
            }
        }
        // Cold guarded-access recovery stubs, after every block so they never fall through
        // into the normal flow. Each stub materialises its recovery map and returns the
        // data-abort reason.
        if let Some((stale, checked)) = self.pending_revalidate.take() {
            self.emit_guard_revalidate(stale, checked)?;
        }
        for probe in core::mem::take(&mut self.pending_probes) {
            self.emit_probe_slow_path(&probe)?;
        }
        for write in [false, true] {
            if let Some(label) = self.ways_routines[usize::from(write)] {
                self.emit_ways_routine(label, write)?;
            }
        }
        while !self.pending_recoveries.is_empty() {
            let pending = self.pending_recoveries.remove(0);
            self.asm.bind(pending.label)?;
            self.emit_recovery_exit(pending.block, pending.recovery)?;
        }
        let code = self.asm.finish()?;
        // The public home table must describe where values really live: an i128 value is always
        // in its slot pair even when the allocator reserved a register for its interval.
        let homes = self
            .allocation
            .homes()
            .iter()
            .enumerate()
            .map(|(index, home)| {
                let value = ValueId::from_raw(index as u32);
                if value_is_wide(self.function, value) {
                    ValueHome::StackSlot
                } else {
                    *home
                }
            })
            .collect();
        Ok(CompiledFunction {
            code: code.into_bytes(),
            entry_offset: 0,
            chain_entry_offset: self.chain_entry_offset,
            exits: self.exits,
            homes,
            alloc: self.allocation.stats(),
            guarded: self.memory_guard.is_some(),
        })
    }

    // ----- homing: registers and slots -----

    /// The frame slot at `slot`, counting down from the top of the frame.
    ///
    /// The frame is addressed from RSP (RBP is an ordinary allocatable register), so a slot may
    /// only be accessed while RSP is at its frame position: never inside a call sequence, which
    /// moves RSP temporarily.
    fn slot_mem(&self, slot: u32) -> Mem {
        Mem::base_disp(Reg::RSP, self.frame_size as i32 - 8 * (slot as i32 + 1))
    }

    /// The slot unit of one value.
    fn value_slot(&self, value: ValueId) -> u32 {
        self.value_slots
            .get(value.index())
            .copied()
            .unwrap_or_default()
    }

    /// The frame slot of one value: the only word of a narrow value, and the **low** 64-bit word
    /// of an i128 value's slot pair.
    ///
    /// Frame slots count down from RBP, so the two units of a pair are laid out little-endian:
    /// the low word at the higher address (`slot`) and the high word at the lower address
    /// (`slot + 1`). The pair therefore reads as one architectural 128-bit little-endian value
    /// across the 16 bytes starting at [`Emitter::value_mem_hi`], which is what the 16-byte SSE
    /// moves in the vector lowerings rely on.
    fn value_mem(&self, value: ValueId) -> Mem {
        let value = self.resolve(value);
        debug_assert!(
            self.fp_xmm(value).is_none(),
            "{value} lives in an XMM register, not its slot"
        );
        let slot = self.value_slot(value);
        if self.value_is_wide(value) {
            self.slot_mem(slot + 1)
        } else {
            self.slot_mem(slot)
        }
    }

    /// The high 64-bit word of an i128 value's slot pair, which is also the low address of its
    /// 16-byte span.
    fn value_mem_hi(&self, value: ValueId) -> Mem {
        self.slot_mem(self.value_slot(value))
    }

    /// Whether a value is the 128-bit scalar type.
    fn value_is_wide(&self, value: ValueId) -> bool {
        value_is_wide(self.function, value)
    }

    /// Whether a value is a scalar floating-point value.
    fn value_is_float(&self, value: ValueId) -> bool {
        value_is_float(self.function, value)
    }

    /// Where a value lives.
    ///
    /// I128 values are always stack-resident, whatever the allocator decided: a 64-bit register
    /// home cannot hold one, so the wide helpers read and write the value's 16-byte slot pair and
    /// the allocator's home for it is ignored (it may still have reserved a register, which is
    /// harmless but wasted).
    fn home(&self, value: ValueId) -> ValueHome {
        let value = self.resolve(value);
        if self.value_is_wide(value) || self.value_is_float(value) {
            ValueHome::StackSlot
        } else {
            self.allocation.home(value)
        }
    }

    /// The value's register home, if it has one.
    ///
    /// An i128 value never has one: the allocator may have reserved a register for it, but the
    /// emitter only ever accesses its 16-byte slot pair.
    fn reg_home(&self, value: ValueId) -> Option<Reg> {
        let value = self.resolve(value);
        if self.value_is_wide(value) || self.value_is_float(value) {
            return None;
        }
        self.allocation.home(value).register()
    }

    /// The register a result should be computed in: its home when it has one, otherwise RAX.
    ///
    /// No allocated value ever lives in a scratch register, so this is always safe to clobber
    /// once the operands have been read.
    fn dst_reg(&self, value: ValueId) -> Reg {
        self.reg_home(value).unwrap_or(Reg::RAX)
    }

    /// The physical location of a value, for edge-copy code.
    fn loc(&self, value: ValueId) -> Loc {
        match self.home(value) {
            ValueHome::Register(reg) => Loc::Register(reg),
            ValueHome::StackSlot => Loc::Slot(self.value_slot(value)),
        }
    }

    /// Reads a value into `reg`.
    ///
    /// An allocated value only needs a register-to-register move (and none at all when it is
    /// already in `reg`); a stacked value needs its slot load. This is the "reload at use" half of
    /// spilling.
    fn load_value(&mut self, reg: Reg, value: ValueId) -> Result<(), BackendError> {
        let value = self.resolve(value);
        if let Some(home) = self.fp_xmm(value) {
            // The raw bits of an XMM-homed f64 (a bitcast reads them this way).
            return self.vex(VEX_MOVQ_TO_GPR, home, 0, VexRm::Reg(reg.num()));
        }
        if self.value_is_wide(value) {
            return Err(BackendError::MalformedIr(format!(
                "{value} is i128 and cannot be read into one 64-bit register"
            )));
        }
        if let Some(constant) = self.constant(value) {
            // Rematerialise: an immediate is cheaper than the slot load.
            if constant == 0 {
                let narrow = reg.with_size(Size::D32);
                self.asm.xor_rr(narrow, narrow)?;
            } else {
                self.asm.mov_ri(reg, constant as i64)?;
            }
            return Ok(());
        }
        match self.reg_home(value) {
            Some(home) => {
                if home != reg {
                    self.asm.mov_rr(reg, home)?;
                }
            }
            None => {
                let mem = self.value_mem(value);
                self.asm.mov_rm(reg, &mem)?;
            }
        }
        Ok(())
    }

    /// Loads the guest address `addr` into `reg` (not RAX), computing a folded address mode
    /// ([crate::fuse::AddrMode]) with one `lea`. Clobbers RAX.
    fn emit_address(&mut self, reg: Reg, addr: ValueId) -> Result<(), BackendError> {
        let Some(mode) = self.hints.addr_mode.get(addr.index()).copied().flatten() else {
            return self.load_value(reg, addr);
        };
        if mode.extend == crate::fuse::Extend::None
            && let Some(constant) = self.constant(mode.index)
            && let Some(disp) = constant.checked_shl(u32::from(mode.shift)).filter(|disp| {
                (*disp as i64) == (*disp as i64 as i32 as i64) && disp >> mode.shift == constant
            })
        {
            // base + constant: one `lea` with a displacement.
            match self.reg_home(mode.base) {
                Some(home) => self
                    .asm
                    .lea(reg, &Mem::base_disp(home, disp as i64 as i32))?,
                None => {
                    self.load_value(reg, mode.base)?;
                    self.asm
                        .lea(reg, &Mem::base_disp(reg, disp as i64 as i32))?;
                }
            }
            return Ok(());
        }
        // The base goes to a register first: the index load may overwrite `reg`.
        let base = match self.reg_home(mode.base) {
            Some(home) if home != reg => home,
            _ => {
                self.load_value(Reg::RAX, mode.base)?;
                Reg::RAX
            }
        };
        self.load_value(reg, mode.index)?;
        match mode.extend {
            crate::fuse::Extend::None => {}
            crate::fuse::Extend::Zero32 => {
                let narrow = reg.with_size(Size::D32);
                self.asm.mov_rr(narrow, narrow)?;
            }
            crate::fuse::Extend::Sign32 => {
                self.asm.movsxd_rr(reg, reg.with_size(Size::D32))?;
            }
        }
        self.asm
            .lea(reg, &Mem::base(base).index(reg, 1u8 << mode.shift)?)?;
        Ok(())
    }

    /// Turns the guest address in `reg` into a host address (adds the RSI guest base, unless the
    /// region was compiled for an identity base).
    fn add_guest_base(&mut self, reg: Reg) -> Result<(), BackendError> {
        if !self.identity_base {
            self.asm.add_rr(reg, Reg::RSI)?;
        }
        Ok(())
    }

    /// Whether bits 32..63 of `value` are known to be zero in its home.
    fn upper32_zero(&self, value: ValueId) -> bool {
        if self
            .function
            .value_type(value)
            .and_then(|ty| ty.int_bits())
            .is_some_and(|bits| bits <= 32)
        {
            return true;
        }
        if let Some(constant) = self.constant(value) {
            return constant >> 32 == 0;
        }
        let Some(rox_ir::ValueDef::Inst(inst)) = self.function.value_def(value) else {
            return false;
        };
        let Some(inst) = self.function.inst(inst) else {
            return false;
        };
        match inst.kind() {
            InstKind::Cast {
                op: CastOp::Zext,
                value: source,
            } => self
                .function
                .value_type(source)
                .and_then(|ty| ty.int_bits())
                .is_some_and(|bits| bits <= 32),
            InstKind::Load { mem, .. } => !mem.signed && mem.size <= 4,
            InstKind::Binary {
                op: BinOp::And,
                lhs,
                rhs,
            } => [lhs, rhs]
                .iter()
                .any(|operand| self.constant(*operand).is_some_and(|c| c >> 32 == 0)),
            InstKind::Shift {
                op: rox_ir::ShiftOp::Lshr,
                amount,
                ..
            } => self.constant(amount).is_some_and(|amount| amount >= 32),
            _ => false,
        }
    }

    /// The XMM home of a block-local `f64` value, if it has one.
    fn fp_xmm(&self, value: ValueId) -> Option<u8> {
        self.fp_home.get(value.index()).copied().flatten()
    }

    /// The value of a scalar integer constant (masked to its width), if `value` is one.
    fn constant(&self, value: ValueId) -> Option<u64> {
        let value = self.resolve(value);
        self.constants.get(value.index()).copied().flatten()
    }

    /// The value an operand is really read from: the source of a lazy truncation
    /// ([crate::fuse::Hints::alias]), otherwise the value itself. Only the consumers the
    /// analysis admitted (which read the low 32 bits) ever see an aliased operand.
    fn resolve(&self, value: ValueId) -> ValueId {
        self.hints
            .alias
            .get(value.index())
            .copied()
            .flatten()
            .unwrap_or(value)
    }

    /// An `imm32` that can stand for the constant `value` as the right operand of an operation
    /// whose result is masked to `bits` afterwards (only the low `bits` of the operand matter).
    fn masked_imm32(&self, value: ValueId, bits: u16) -> Option<i64> {
        let constant = self.constant(value)?;
        let imm = constant as u32 as i32 as i64;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        ((imm as u64) & mask == constant & mask).then_some(imm)
    }

    /// Writes `reg` into a value's home.
    ///
    /// "Spill at def": an allocated value already in `reg` needs no code, an allocated value in
    /// another register needs one move, and a stacked value needs its slot store.
    fn store_value(&mut self, value: ValueId, reg: Reg) -> Result<(), BackendError> {
        if let Some(home) = self.fp_xmm(value) {
            return self.vex(VEX_MOVQ_FROM_GPR, home, 0, VexRm::Reg(reg.num()));
        }
        if self.value_is_wide(value) {
            return Err(BackendError::MalformedIr(format!(
                "{value} is i128 and cannot be written from one 64-bit register"
            )));
        }
        match self.reg_home(value) {
            Some(home) => {
                if home != reg {
                    self.asm.mov_rr(home, reg)?;
                }
            }
            None => {
                let mem = self.value_mem(value);
                self.asm.mov_mr(&mem, reg)?;
            }
        }
        Ok(())
    }

    /// Applies a two-operand ALU operation between two registers.
    fn alu_reg(&mut self, op: BinOp, dst: Reg, src: Reg) -> Result<(), BackendError> {
        match op {
            BinOp::Add => self.asm.add_rr(dst, src)?,
            BinOp::Sub => self.asm.sub_rr(dst, src)?,
            BinOp::Mul => self.asm.imul_rr(dst, src)?,
            BinOp::And => self.asm.and_rr(dst, src)?,
            BinOp::Or => self.asm.or_rr(dst, src)?,
            BinOp::Xor => self.asm.xor_rr(dst, src)?,
            other => {
                return Err(BackendError::Unsupported(format!(
                    "binary operation {}",
                    other.name()
                )));
            }
        }
        Ok(())
    }

    /// Applies a two-operand ALU operation with the right operand read from its home.
    fn alu_value(&mut self, op: BinOp, dst: Reg, rhs: ValueId) -> Result<(), BackendError> {
        // `dst` may be a 32-bit register name; the source is read at the same width.
        let width = dst.size();
        if self.constant(rhs).is_some() && dst.num() != Reg::R11.num() {
            self.load_value(Reg::R11, rhs)?;
            return self.alu_reg(op, dst, Reg::R11.with_size(width));
        }
        if let Some(reg) = self.reg_home(rhs) {
            self.alu_reg(op, dst, reg.with_size(width))?;
        } else {
            let mem = self.value_mem(rhs);
            match op {
                BinOp::Add => self.asm.add_rm(dst, &mem)?,
                BinOp::Sub => self.asm.sub_rm(dst, &mem)?,
                BinOp::Mul => self.asm.imul_rm(dst, &mem)?,
                BinOp::And => self.asm.and_rm(dst, &mem)?,
                BinOp::Or => self.asm.or_rm(dst, &mem)?,
                BinOp::Xor => self.asm.xor_rm(dst, &mem)?,
                other => {
                    return Err(BackendError::Unsupported(format!(
                        "binary operation {}",
                        other.name()
                    )));
                }
            }
        }
        Ok(())
    }

    fn shl_imm(&mut self, reg: Reg, amount: u8) -> Result<(), BackendError> {
        self.asm
            .shift_r(AsmShiftOp::Shl, reg, ShiftCount::Imm(amount))?;
        Ok(())
    }

    fn shr_imm(&mut self, reg: Reg, amount: u8) -> Result<(), BackendError> {
        self.asm
            .shift_r(AsmShiftOp::Shr, reg, ShiftCount::Imm(amount))?;
        Ok(())
    }

    fn sar_imm(&mut self, reg: Reg, amount: u8) -> Result<(), BackendError> {
        self.asm
            .shift_r(AsmShiftOp::Sar, reg, ShiftCount::Imm(amount))?;
        Ok(())
    }

    /// Masks "reg" to "bits". R11 is scratch for widths 33..63.
    fn mask_reg(&mut self, reg: Reg, bits: u16) -> Result<(), BackendError> {
        match bits {
            64 => Ok(()),
            32 => {
                let narrow = reg.with_size(Size::D32);
                self.asm.mov_rr(narrow, narrow)?;
                Ok(())
            }
            1..=31 => {
                let mask = (1u64 << bits) - 1;
                self.asm.and_ri(reg, mask as i64)?;
                Ok(())
            }
            33..=63 => {
                let mask = (1u64 << bits) - 1;
                self.asm.movabs(Reg::R11, mask)?;
                self.asm.and_rr(reg, Reg::R11)?;
                Ok(())
            }
            _ => Err(BackendError::MalformedIr(format!(
                "cannot mask to {bits} bits"
            ))),
        }
    }

    /// Sign-extends the low "bits" bits of a 64-bit register into all 64 bits.
    fn sign_extend_reg(&mut self, reg: Reg, bits: u16) -> Result<(), BackendError> {
        if bits >= 64 {
            return Ok(());
        }
        let shift = (64 - bits) as u8;
        self.shl_imm(reg, shift)?;
        self.sar_imm(reg, shift)?;
        Ok(())
    }

    fn bits_of_type(ty: Type) -> Result<u16, BackendError> {
        if let Some(bits) = ty.int_bits()
            && (bits <= 64 || bits == 128)
        {
            return Ok(bits);
        }
        if let Some(bits) = ty.float_bits() {
            return Ok(bits);
        }
        if let Some(bits) = ty.vector_bits() {
            return Ok(bits);
        }
        if ty.is_nzcv() {
            return Ok(4);
        }
        Err(BackendError::Unsupported(format!(
            "value type {ty} (only integers up to 64 bits, i128, 128-bit vectors, f32, f64 and \
             nzcv)"
        )))
    }

    fn bits_of_value(&self, value: ValueId) -> Result<u16, BackendError> {
        let ty = self
            .function
            .value_type(value)
            .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
        Self::bits_of_type(ty)
    }

    fn result_value(&self, result: Option<ValueId>) -> Result<ValueId, BackendError> {
        result.ok_or_else(|| {
            BackendError::MalformedIr("an instruction that must produce a value has none".into())
        })
    }

    // ----- state access -----

    fn state_x_mem(reg: u8) -> Mem {
        let offset = core::mem::offset_of!(CpuState, x) + 8 * reg as usize;
        Mem::base_disp(Reg::RDI, offset as i32)
    }

    fn state_sp_mem() -> Mem {
        Mem::base_disp(Reg::RDI, core::mem::offset_of!(CpuState, sp) as i32)
    }

    fn state_pc_mem() -> Mem {
        Mem::base_disp(Reg::RDI, core::mem::offset_of!(CpuState, pc) as i32)
    }

    fn state_nzcv_mem() -> Mem {
        Mem::base_disp(Reg::RDI, core::mem::offset_of!(CpuState, nzcv) as i32)
    }

    fn state_fpcr_mem() -> Mem {
        Mem::base_disp(Reg::RDI, core::mem::offset_of!(CpuState, fpcr) as i32)
    }

    fn state_fpsr_mem() -> Mem {
        Mem::base_disp(Reg::RDI, core::mem::offset_of!(CpuState, fpsr) as i32)
    }

    fn state_tpidr_mem() -> Mem {
        Mem::base_disp(Reg::RDI, core::mem::offset_of!(CpuState, tpidr_el0) as i32)
    }

    /// The guest V`reg` container: 16 little-endian bytes inside `CpuState`.
    fn state_v_mem(reg: u8) -> Mem {
        let offset = core::mem::offset_of!(CpuState, v) + 16 * reg as usize;
        Mem::base_disp(Reg::RDI, offset as i32)
    }

    /// The guest Z`reg` container: 256 little-endian bytes inside `CpuState`.
    fn state_z_mem(reg: u8) -> Mem {
        let offset = core::mem::offset_of!(CpuState, z) + 256 * reg as usize;
        Mem::base_disp(Reg::RDI, offset as i32)
    }

    /// The exclusive monitor fields of `CpuState` (see rox-state).
    fn state_exclusive_addr_mem() -> Mem {
        Mem::base_disp(
            Reg::RDI,
            core::mem::offset_of!(CpuState, exclusive_addr) as i32,
        )
    }

    fn state_exclusive_value_mem() -> Mem {
        Mem::base_disp(
            Reg::RDI,
            core::mem::offset_of!(CpuState, exclusive_value) as i32,
        )
    }

    fn state_exclusive_size_mem() -> Mem {
        Mem::base_disp(
            Reg::RDI,
            core::mem::offset_of!(CpuState, exclusive_size) as i32,
        )
    }

    fn state_exclusive_valid_mem() -> Mem {
        Mem::base_disp(
            Reg::RDI,
            core::mem::offset_of!(CpuState, exclusive_valid) as i32,
        )
    }

    /// Writes the 4-bit NZCV tuple in RAX to "state.nzcv", preserving the other bits.
    fn store_nzcv_from_rax(&mut self) -> Result<(), BackendError> {
        // CpuState::nzcv holds only the flags (bits 31..28; T1 and the interpreter's flag
        // writers agree), so a plain store replaces it: no read-modify-write, and therefore no
        // store-to-load dependency between consecutive flag writes.
        self.shl_imm(Reg::EAX, 28)?;
        self.asm.mov_mr(&Self::state_nzcv_mem(), Reg::EAX)?;
        Ok(())
    }

    fn emit_write_state(&mut self, key: StateKey, value: ValueId) -> Result<(), BackendError> {
        match key {
            StateKey::Reg(reg) if reg < 31 => {
                let mem = Self::state_x_mem(reg);
                self.write_state_mem(mem, value)?;
            }
            StateKey::Sp => {
                let mem = Self::state_sp_mem();
                self.write_state_mem(mem, value)?;
            }
            StateKey::Nzcv => {
                self.load_value(Reg::RAX, value)?;
                self.store_nzcv_from_rax()?;
            }
            StateKey::Fpcr => {
                let mem = Self::state_fpcr_mem();
                self.write_state_mem(mem, value)?;
            }
            StateKey::Fpsr => {
                let mem = Self::state_fpsr_mem();
                self.write_state_mem(mem, value)?;
            }
            StateKey::TpidrEl0 => {
                let mem = Self::state_tpidr_mem();
                self.write_state_mem(mem, value)?;
            }
            // A V register is a 16-byte slot pair, and the architectural container is a 16-byte
            // little-endian span, so one unaligned 16-byte move covers the whole register.
            StateKey::V(reg) if reg < 32 => {
                if !self.value_is_wide(value) {
                    return Err(BackendError::MalformedIr(format!(
                        "SetState v{reg} of the 64-bit value {value}"
                    )));
                }
                self.load_wide(Xmm::X0, value)?;
                self.store_v_alias(reg)?;
            }
            other => {
                return Err(BackendError::Unsupported(format!(
                    "guest state write of {}",
                    other.name()
                )));
            }
        }
        Ok(())
    }

    /// Writes a value into one of the guest-state fields. A register-resident value is stored
    /// straight from its home; a stacked one goes through RAX.
    fn write_state_mem(&mut self, mem: Mem, value: ValueId) -> Result<(), BackendError> {
        match self.reg_home(value) {
            Some(reg) => self.asm.mov_mr(&mem, reg)?,
            None => {
                self.load_value(Reg::RAX, value)?;
                self.asm.mov_mr(&mem, Reg::RAX)?;
            }
        }
        Ok(())
    }

    fn materialise_state_map(&mut self, state: StateMapId) -> Result<(), BackendError> {
        let entries: Vec<StateEntry> = self
            .function
            .state_map(state)
            .ok_or_else(|| BackendError::MalformedIr(format!("missing state map {state}")))?
            .entries()
            .to_vec();
        for entry in entries {
            if let StateLocation::Value(value) = entry.location {
                self.emit_write_state(entry.key, value)?;
            }
        }
        Ok(())
    }

    // ----- prologue / epilogue -----

    fn emit_prologue(&mut self) -> Result<(), BackendError> {
        for index in 0..self.saved.len() {
            let reg = self.saved[index];
            self.asm.push_r(reg)?;
        }
        if let Some(guard) = self.memory_guard {
            // The validated-range cache is only good under the generation it was filled in. The
            // guest map changes only in the runtime (syscalls), never while generated code runs:
            // the probe thunk and the helpers called from a region do not map or protect memory,
            // and every entry into generated code from the runtime is an external entry like
            // this one (chained jumps stay inside generated code). So one check here covers every
            // access until control returns to the runtime; a stale cache is emptied in place.
            self.asm.movabs(Reg::RAX, guard)?;
            let stale = self.asm.label();
            let checked = self.asm.label();
            self.asm
                .mov_rm(Reg::RDX, &Mem::base(Reg::RAX).disp(GUARD_GEN_PTR_OFF))?;
            self.asm.mov_rm(Reg::RDX, &Mem::base(Reg::RDX))?;
            self.asm.alu_rm(
                AluOp::Cmp,
                Reg::RDX,
                &Mem::base(Reg::RAX).disp(GUARD_GEN_OFF),
            )?;
            self.asm.jcc(Cond::Ne, stale)?;
            self.asm.bind(checked)?;
            self.pending_revalidate = Some((stale, checked));
        }
        // Chained jumps enter here, with the saves (and the guard word) of the region the caller
        // entered in place.
        self.chain_entry_offset = self.asm.len();
        // The frame, plus one word above it that holds the memory guard's address: probes load
        // it from a fixed place, `[rsp + frame]`, and each region names its own guard.
        self.asm.sub_ri(Reg::RSP, self.frame_size as i64 + 8)?;
        if let Some(guard) = self.memory_guard {
            self.asm.movabs(Reg::RAX, guard)?;
            let mem = self.guard_mem();
            self.asm.mov_mr(&mem, Reg::RAX)?;
        }
        Ok(())
    }

    /// The word above the frame that holds the memory guard's address.
    fn guard_mem(&self) -> Mem {
        Mem::base_disp(Reg::RSP, self.frame_size as i32)
    }

    /// The cold half of the prologue's generation check: empty every cached range and adopt the
    /// live generation (in RDX), then resume. RAX is the guard.
    fn emit_guard_revalidate(&mut self, stale: Label, checked: Label) -> Result<(), BackendError> {
        self.asm.bind(stale)?;
        for base in [GUARD_READ_OFF, GUARD_WRITE_OFF] {
            for way in 0..GUARD_CACHE_WAYS {
                let lo = base + way as i32 * RANGE_SIZE;
                self.asm
                    .mov_mi(&Mem::base(Reg::RAX).disp(lo), 0, Size::Q64)?;
                self.asm.mov_mi(
                    &Mem::base(Reg::RAX).disp(lo + RANGE_LIMIT_OFF),
                    0,
                    Size::Q64,
                )?;
            }
        }
        self.asm
            .mov_mr(&Mem::base(Reg::RAX).disp(GUARD_GEN_OFF), Reg::RDX)?;
        self.asm.jmp(checked)?;
        Ok(())
    }

    /// Restores RSP and every callee-saved register, leaving the return address on the stack.
    ///
    /// A normal exit follows this with `ret`. (A chained exit only releases the frame, see
    /// [Emitter::emit_frame_release], so the saves stay for the target.)
    fn emit_epilogue_open(&mut self) -> Result<(), BackendError> {
        self.emit_frame_release()?;
        for index in (0..self.saved.len()).rev() {
            let reg = self.saved[index];
            self.asm.pop_r(reg)?;
        }
        Ok(())
    }

    /// Releases this region's frame, leaving RSP at the fixed register saves: the state a chained
    /// jump into another region's chained entry expects.
    fn emit_frame_release(&mut self) -> Result<(), BackendError> {
        self.asm.lea(
            Reg::RSP,
            &Mem::base_disp(Reg::RSP, self.frame_size as i32 + 8),
        )?;
        Ok(())
    }

    fn emit_epilogue(&mut self) -> Result<(), BackendError> {
        self.emit_epilogue_open()?;
        self.asm.ret()?;
        Ok(())
    }

    // ----- instructions -----

    fn emit_inst(&mut self, kind: InstKind, result: Option<ValueId>) -> Result<(), BackendError> {
        if let Some(value) = result
            && self
                .hints
                .skip_def
                .get(value.index())
                .copied()
                .unwrap_or(false)
        {
            // A fused-away condition or a sunk state load: no use reads this definition.
            return Ok(());
        }
        match kind {
            InstKind::Constant(Constant::Int(value)) => {
                let result = self.result_value(result)?;
                let bits = self.bits_of_value(result)?;
                if bits == 128 {
                    // An i128 constant is built in XMM0 and stored with one 16-byte store, so a
                    // later 16-byte reload of the slot pair is forwarded from it.
                    self.load_constant(Xmm::X0.num(), value)?;
                    self.store_wide(result, Xmm::X0)?;
                } else if self.constant(result).is_some()
                    && !self
                        .constant_def_needed
                        .get(result.index())
                        .copied()
                        .unwrap_or(true)
                {
                    // Every use rematerialises the constant; its home is never read.
                } else {
                    let masked = if bits >= 64 {
                        value
                    } else {
                        value & ((1u128 << bits) - 1)
                    };
                    let dst = self.dst_reg(result);
                    // mov_ri picks the shortest form that preserves the 64-bit pattern: a
                    // zero-extended imm32, a sign-extended imm32, or the full imm64.
                    self.asm.mov_ri(dst, masked as i64)?;
                    self.store_value(result, dst)?;
                }
            }
            InstKind::Constant(Constant::Float(bits)) => {
                let result = self.result_value(result)?;
                let ty = self.fp_type(result)?;
                self.fp_imm(Xmm::X0.num(), ty, bits)?;
                self.fp_store(result, Xmm::X0.num())?;
            }
            InstKind::Constant(other) => {
                return Err(BackendError::Unsupported(format!("constant {other:?}")));
            }
            InstKind::FpVectorUnary { op, lanes, value } => {
                let result = self.result_value(result)?;
                self.emit_fp_vector_unary(op, lanes, value, result)?;
            }
            InstKind::FpVectorBinary {
                op,
                lanes,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_fp_vector_binary(op, lanes, lhs, rhs, result)?;
            }
            InstKind::FpVectorFma { op, lanes, a, b, c } => {
                let result = self.result_value(result)?;
                self.emit_fp_vector_fma(op, lanes, a, b, c, result)?;
            }
            InstKind::FpVectorCmp {
                pred,
                absolute,
                lanes,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_fp_vector_cmp(pred, absolute, lanes, lhs, rhs, result)?;
            }
            InstKind::FpVectorConvert { op, lanes, value } => {
                let result = self.result_value(result)?;
                self.emit_fp_vector_convert(op, lanes, value, result)?;
            }
            InstKind::FpVectorFixedConvert {
                op,
                fbits,
                lanes,
                value,
            } => {
                let result = self.result_value(result)?;
                self.emit_fp_vector_fixed_convert(op, fbits, lanes, value, result)?;
            }
            InstKind::FpUnary { op, value } => {
                let result = self.result_value(result)?;
                self.emit_fp_unary(op, value, result)?;
            }
            InstKind::FpBinary { op, lhs, rhs } => {
                let result = self.result_value(result)?;
                self.emit_fp_binary(op, lhs, rhs, result)?;
            }
            InstKind::FpFma { op, a, b, c } => {
                let result = self.result_value(result)?;
                self.emit_fp_fma(op, a, b, c, result)?;
            }
            InstKind::FpCmp {
                pred,
                signal,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_fp_cmp(pred, signal, lhs, rhs, result)?;
            }
            InstKind::FpConvert { op, value } => {
                let result = self.result_value(result)?;
                self.emit_fp_convert(op, value, result)?;
            }
            InstKind::NzcvFromBits { n, z, c, v } => {
                let result = self.result_value(result)?;
                self.emit_nzcv_from_bits(n, z, c, v, result)?;
            }
            InstKind::Binary { op, lhs, rhs } => {
                let result = self.result_value(result)?;
                self.emit_binary(op, lhs, rhs, result)?;
            }
            InstKind::Unary { op, operand } => {
                let result = self.result_value(result)?;
                self.emit_unary(op, operand, result)?;
            }
            InstKind::Shift { op, value, amount } => {
                let result = self.result_value(result)?;
                self.emit_shift(op, value, amount, result)?;
            }
            InstKind::Rotate { op, value, amount } => {
                let result = self.result_value(result)?;
                self.emit_rotate(op, value, amount, result)?;
            }
            InstKind::ReverseBytes { value, group } => {
                let result = self.result_value(result)?;
                self.emit_reverse_bytes(value, group, result)?;
            }
            InstKind::Compare { pred, lhs, rhs } => {
                let result = self.result_value(result)?;
                self.emit_compare(pred, lhs, rhs, result)?;
            }
            InstKind::Select {
                cond,
                then_value,
                else_value,
            } => {
                let result = self.result_value(result)?;
                self.emit_select(cond, then_value, else_value, result)?;
            }
            InstKind::Cast { op, value } => {
                let result = self.result_value(result)?;
                self.emit_cast(op, value, result)?;
            }
            InstKind::Bitcast { value } => {
                let result = self.result_value(result)?;
                self.emit_bitcast(value, result)?;
            }
            InstKind::Load { addr, mem } => {
                let result = self.result_value(result)?;
                self.emit_load(result, addr, &mem)?;
            }
            InstKind::Store { addr, value, mem } => {
                self.emit_store(addr, value, &mem)?;
            }
            InstKind::AtomicRmw {
                op,
                addr,
                operand,
                operand2,
                mem,
            } => {
                let result = self.result_value(result)?;
                self.emit_atomic_rmw(op, addr, operand, operand2, &mem, result)?;
            }
            InstKind::ExclusiveLoad { addr, mem } => {
                let result = self.result_value(result)?;
                self.emit_exclusive_load(addr, &mem, result)?;
            }
            InstKind::ExclusiveStore { addr, value, mem } => {
                let result = self.result_value(result)?;
                self.emit_exclusive_store(addr, value, &mem, result)?;
            }
            InstKind::GetState { key } => {
                let result = self.result_value(result)?;
                self.emit_get_state(key, result)?;
            }
            InstKind::SetState { key, value } => {
                self.emit_write_state(key, value)?;
            }
            InstKind::NzcvFromBin {
                op,
                lhs,
                rhs,
                carry_in,
                ..
            } => {
                let result = self.result_value(result)?;
                self.emit_nzcv_from_bin(op, lhs, rhs, carry_in, result)?;
            }
            InstKind::NzcvFromLogic { value } => {
                let result = self.result_value(result)?;
                self.emit_nzcv_from_logic(value, result)?;
            }
            InstKind::NzcvTest { nzcv, field } => {
                let result = self.result_value(result)?;
                self.emit_nzcv_test(nzcv, field, result)?;
            }
            InstKind::Cond { nzcv, cond } => {
                let result = self.result_value(result)?;
                self.emit_cond(nzcv, cond, result)?;
            }
            InstKind::VectorBin {
                op,
                lane,
                q,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_bin(op, lane, q, lhs, rhs, result)?;
            }
            InstKind::VectorReduce { op, lane, q, value } => {
                let result = self.result_value(result)?;
                self.emit_vector_reduce(op, lane, q, value, result)?;
            }
            InstKind::VectorPairwise {
                op,
                lane,
                q,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_pairwise(op, lane, q, lhs, rhs, result)?;
            }
            InstKind::VectorDup { lane, q, value } => {
                let result = self.result_value(result)?;
                self.emit_vector_dup(lane, q, value, result)?;
            }
            InstKind::VectorCmpZero {
                pred,
                lane,
                q,
                value,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_cmp_zero(pred, lane, q, value, result)?;
            }
            InstKind::VectorCmp {
                pred,
                lane,
                q,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_cmp(pred, lane, q, lhs, rhs, result)?;
            }
            InstKind::VectorMulLong {
                lane,
                high,
                signed,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_mul_long(lane, high, signed, lhs, rhs, result)?;
            }
            InstKind::VectorTable {
                q,
                count,
                table,
                index,
                merge,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_table(q, count, &table, index, merge, result)?;
            }
            InstKind::VectorLaneExtract { lane, index, value } => {
                let result = self.result_value(result)?;
                self.emit_vector_lane_extract(lane, index, value, result)?;
            }
            InstKind::VectorLaneInsert {
                lane,
                index,
                q,
                vector,
                value,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_lane_insert(lane, index, q, vector, value, result)?;
            }
            InstKind::VectorExt { q, imm, lhs, rhs } => {
                let result = self.result_value(result)?;
                self.emit_vector_ext(q, imm, lhs, rhs, result)?;
            }
            InstKind::VectorPermute {
                op,
                lane,
                q,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_permute(op, lane, q, lhs, rhs, result)?;
            }
            InstKind::VectorShiftImm {
                op,
                lane,
                q,
                value,
                insert,
                amount,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_shift_imm(op, lane, q, value, insert, amount, result)?;
            }
            InstKind::VectorMulAdd {
                lane,
                q,
                subtract,
                addend,
                lhs,
                rhs,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_mul_add(lane, q, subtract, addend, lhs, rhs, result)?;
            }
            InstKind::VectorShiftLong {
                lane,
                high,
                signed,
                amount,
                value,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_shift_long(lane, high, signed, amount, value, result)?;
            }
            InstKind::VectorShiftReg {
                lane,
                q,
                signed,
                value,
                amount,
            } => {
                let result = self.result_value(result)?;
                self.emit_vector_shift_reg(lane, q, signed, value, amount, result)?;
            }
        }
        Ok(())
    }

    fn emit_binary(
        &mut self,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if matches!(op, BinOp::SDiv | BinOp::UDiv | BinOp::SRem | BinOp::URem) {
            return self.emit_divrem(op, lhs, rhs, result);
        }
        if matches!(op, BinOp::SMulHigh | BinOp::UMulHigh) {
            return self.emit_mul_high(op, lhs, rhs, result);
        }
        // Accumulate in the result's register when possible. A result may share a register with
        // an operand only when that operand dies at this instruction, so the destination is never
        // the home of a value that is still needed. The one hazard is the *read order* of a right
        // operand that lives in the destination register itself: it would be read after the
        // destination is overwritten, so it is saved in the scratch register first.
        let dst = self.dst_reg(result);
        let bits = self.bits_of_value(result)?;
        let commutative = matches!(
            op,
            BinOp::Add | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor
        );
        let (lhs, rhs) =
            if commutative && self.constant(lhs).is_some() && self.constant(rhs).is_none() {
                (rhs, lhs)
            } else {
                (lhs, rhs)
            };
        // A zero-extending mask is a narrow move.
        if op == BinOp::And
            && let Some(constant) = self.constant(rhs)
        {
            let width = match constant {
                0xff => Some(Size::B8),
                0xffff => Some(Size::W16),
                0xffff_ffff => Some(Size::D32),
                _ => None,
            };
            if let Some(width) = width {
                self.load_value(dst, lhs)?;
                match width {
                    Size::D32 => {
                        let narrow = dst.with_size(Size::D32);
                        self.asm.mov_rr(narrow, narrow)?;
                    }
                    _ => self.asm.movzx_rr(dst, dst.with_size(width))?,
                }
                self.mask_reg(dst, bits)?;
                self.store_value(result, dst)?;
                return Ok(());
            }
        }
        if let Some(imm) = self.masked_imm32(rhs, bits)
            && matches!(
                op,
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor
            )
        {
            let identity = match op {
                BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor => imm == 0,
                BinOp::Mul => imm == 1,
                _ => false,
            };
            // A 32-bit operation on the 32-bit register names zero-extends its result, which is
            // exactly the mask the value needs.
            let narrow = |reg: Reg| {
                if bits == 32 {
                    reg.with_size(Size::D32)
                } else {
                    reg
                }
            };
            if op == BinOp::Mul {
                if identity {
                    self.load_value(dst, lhs)?;
                } else if let Some(reg) = self.reg_home(lhs) {
                    self.asm.imul_rri(narrow(dst), narrow(reg), imm)?;
                } else {
                    self.load_value(dst, lhs)?;
                    self.asm.imul_rri(narrow(dst), narrow(dst), imm)?;
                }
            } else {
                self.load_value(dst, lhs)?;
                if !identity {
                    let alu = match op {
                        BinOp::Add => AluOp::Add,
                        BinOp::Sub => AluOp::Sub,
                        BinOp::And => AluOp::And,
                        BinOp::Or => AluOp::Or,
                        _ => AluOp::Xor,
                    };
                    self.asm.alu_ri(alu, narrow(dst), imm)?;
                }
            }
            if bits != 32 || identity {
                self.mask_reg(dst, bits)?;
            }
            self.store_value(result, dst)?;
            return Ok(());
        }
        // A 32-bit operation on the 32-bit register names zero-extends its result, which is
        // exactly the mask the value needs.
        let narrow = |reg: Reg| {
            if bits == 32 {
                reg.with_size(Size::D32)
            } else {
                reg
            }
        };
        if self.reg_home(rhs) == Some(dst) {
            self.load_value(Reg::RAX, rhs)?;
            self.load_value(dst, lhs)?;
            self.alu_reg(op, narrow(dst), narrow(Reg::RAX))?;
        } else {
            self.load_value(dst, lhs)?;
            self.alu_value(op, narrow(dst), rhs)?;
        }
        if bits != 32 {
            self.mask_reg(dst, bits)?;
        }
        self.store_value(result, dst)?;
        Ok(())
    }

    /// Integer division and remainder with the rox-ir total semantics.
    ///
    /// Both operands are widened into 64-bit registers: unsigned values are already
    /// zero-extended in their slots, signed values are sign-extended explicitly. Because every
    /// width below 64 then divides inside i64, only the 64-bit signed case can overflow, and it
    /// is guarded explicitly (INT64_MIN / -1) instead of trapping the host. A zero divisor is
    /// the other guard; both leave zero (or INT_MIN for the overflowing quotient) in RAX.
    fn emit_divrem(
        &mut self,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let bits = self.bits_of_value(result)?;
        let signed = matches!(op, BinOp::SDiv | BinOp::SRem);
        let remainder = matches!(op, BinOp::SRem | BinOp::URem);
        let zero = self.asm.label();
        let done = self.asm.label();

        self.load_value(Reg::RAX, lhs)?;
        self.load_value(Reg::RCX, rhs)?;
        if bits < 64 {
            // Slots already hold only the low "bits" bits; re-mask so emitted code does not
            // depend on that invariant.
            self.mask_reg(Reg::RAX, bits)?;
            self.mask_reg(Reg::RCX, bits)?;
        }
        if signed {
            self.sign_extend_reg(Reg::RAX, bits)?;
            self.sign_extend_reg(Reg::RCX, bits)?;
        }

        self.asm.test_rr(Reg::RCX, Reg::RCX)?;
        self.asm.jcc(Cond::E, zero)?;

        if signed && bits == 64 {
            let not_overflow = self.asm.label();
            self.asm.movabs(Reg::RDX, i64::MIN as u64)?;
            self.asm.cmp_rr(Reg::RAX, Reg::RDX)?;
            self.asm.jcc(Cond::Ne, not_overflow)?;
            self.asm.cmp_ri(Reg::RCX, -1)?;
            self.asm.jcc(Cond::Ne, not_overflow)?;
            // AArch64 SDIV returns INT_MIN; the remainder is zero. x86 idiv would raise #DE.
            if remainder {
                self.asm.xor_rr(Reg::RAX, Reg::RAX)?;
            } else {
                self.asm.movabs(Reg::RAX, i64::MIN as u64)?;
            }
            self.asm.jmp(done)?;
            self.asm.bind(not_overflow)?;
        }

        if signed {
            self.asm.raw(&[0x48, 0x99])?; // cqo: sign-extend RAX into RDX:RAX
            self.asm.raw(&[0x48, 0xf7, 0xf9])?; // idiv rcx
        } else {
            self.asm.xor_rr(Reg::EDX, Reg::EDX)?;
            self.asm.raw(&[0x48, 0xf7, 0xf1])?; // div rcx
        }
        if remainder {
            self.asm.mov_rr(Reg::RAX, Reg::RDX)?;
        }
        self.asm.jmp(done)?;

        self.asm.bind(zero)?;
        self.asm.xor_rr(Reg::RAX, Reg::RAX)?;
        self.asm.bind(done)?;
        self.mask_reg(Reg::RAX, bits)?;
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    fn emit_unary(
        &mut self,
        op: UnaryOp,
        operand: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        match op {
            UnaryOp::Clz => return self.emit_clz(operand, result),
            UnaryOp::Rbit => return self.emit_bit_reverse(operand, result),
            UnaryOp::Not | UnaryOp::Neg => {}
        }
        let dst = self.dst_reg(result);
        self.load_value(dst, operand)?;
        match op {
            UnaryOp::Not => self.asm.not_r(dst)?,
            UnaryOp::Neg => self.asm.neg_r(dst)?,
            UnaryOp::Clz | UnaryOp::Rbit => unreachable!(),
        }
        let bits = self.bits_of_value(result)?;
        self.mask_reg(dst, bits)?;
        self.store_value(result, dst)?;
        Ok(())
    }

    /// CLZ at the value's type width: BSR finds the highest set bit, and zero is special-cased
    /// because x86 leaves BSR's destination undefined for a zero source.
    fn emit_clz(&mut self, operand: ValueId, result: ValueId) -> Result<(), BackendError> {
        let bits = self.bits_of_value(result)?;
        if bits > 64 {
            return Err(BackendError::Unsupported(format!(
                "CLZ at width {bits} (only up to 64)"
            )));
        }
        let zero = self.asm.label();
        let done = self.asm.label();
        self.load_value(Reg::RAX, operand)?;
        self.mask_reg(Reg::RAX, bits)?;
        self.asm.test_rr(Reg::RAX, Reg::RAX)?;
        self.asm.jcc(Cond::E, zero)?;
        self.asm.raw(&[0x48, 0x0f, 0xbd, 0xc8])?; // bsr rcx, rax
        self.asm.mov_ri(Reg::RAX, i64::from(bits) - 1)?;
        self.asm.sub_rr(Reg::RAX, Reg::RCX)?;
        self.asm.jmp(done)?;
        self.asm.bind(zero)?;
        self.asm.mov_ri(Reg::RAX, i64::from(bits))?;
        self.asm.bind(done)?;
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    /// RBIT at the value's type width via the standard 64-bit swap ladder plus a final BSWAP.
    /// Reversing the zero-extended 64-bit value and then shifting right by `64 - width` reverses
    /// exactly the width's bits.
    fn emit_bit_reverse(&mut self, operand: ValueId, result: ValueId) -> Result<(), BackendError> {
        let bits = self.bits_of_value(result)?;
        if bits > 64 {
            return Err(BackendError::Unsupported(format!(
                "RBIT at width {bits} (only up to 64)"
            )));
        }
        self.load_value(Reg::RAX, operand)?;
        self.mask_reg(Reg::RAX, bits)?;
        self.swap_bit_groups(Reg::RAX, 1, 0x5555_5555_5555_5555)?;
        self.swap_bit_groups(Reg::RAX, 2, 0x3333_3333_3333_3333)?;
        self.swap_bit_groups(Reg::RAX, 4, 0x0f0f_0f0f_0f0f_0f0f)?;
        self.asm.raw(&[0x48, 0x0f, 0xc8])?; // bswap rax
        if bits < 64 {
            self.shr_imm(Reg::RAX, (64 - bits) as u8)?;
        }
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    /// `reg = ((reg & mask) << shift) | ((reg >> shift) & mask)`; both halves fit the width
    /// because `mask` only names bits below it.
    fn swap_bit_groups(&mut self, reg: Reg, shift: u8, mask: u64) -> Result<(), BackendError> {
        self.asm.mov_rr(Reg::R10, reg)?;
        self.asm.movabs(Reg::R11, mask)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;
        self.shl_imm(Reg::R10, shift)?;
        self.shr_imm(reg, shift)?;
        self.asm.and_rr(reg, Reg::R11)?;
        self.asm.or_rr(reg, Reg::R10)?;
        Ok(())
    }

    /// Reverse the byte order inside every `group`-byte chunk by swapping adjacent bytes, then
    /// adjacent 2-byte chunks, then adjacent 4-byte chunks (stopping below the group size).
    fn emit_reverse_bytes(
        &mut self,
        value: ValueId,
        group: u8,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let bits = self.bits_of_value(result)?;
        if !matches!(group, 2 | 4 | 8) {
            return Err(BackendError::MalformedIr(format!(
                "byte reversal group {group}"
            )));
        }
        let unit = u16::from(group) * 8;
        if bits > 64 || !bits.is_multiple_of(unit) {
            return Err(BackendError::Unsupported(format!(
                "byte reversal of {bits} bits in {group}-byte groups"
            )));
        }
        self.load_value(Reg::RAX, value)?;
        self.mask_reg(Reg::RAX, bits)?;
        let mut shift = 8u8;
        while u16::from(shift) < unit {
            let mask = swap_mask(bits, shift);
            self.swap_bit_groups(Reg::RAX, shift, mask)?;
            shift *= 2;
        }
        self.mask_reg(Reg::RAX, bits)?;
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    /// SMULH/UMULH: the high half of the exact 2*width-bit product.
    ///
    /// Both operands are widened into 64-bit registers (zero- or sign-extended to the operation
    /// width first), one-operand `mul`/`imul` produces the full 128-bit product in RDX:RAX, and a
    /// width below 64 shifts the pair right by the width with `shrd` before masking. The 64-bit
    /// form is simply RDX.
    fn emit_mul_high(
        &mut self,
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let bits = self.bits_of_value(result)?;
        if bits > 64 {
            return Err(BackendError::Unsupported(format!(
                "high multiply at width {bits} (only up to 64)"
            )));
        }
        let signed = op == BinOp::SMulHigh;
        self.load_value(Reg::RAX, lhs)?;
        self.load_value(Reg::RCX, rhs)?;
        if bits < 64 {
            self.mask_reg(Reg::RAX, bits)?;
            self.mask_reg(Reg::RCX, bits)?;
        }
        if signed {
            self.sign_extend_reg(Reg::RAX, bits)?;
            self.sign_extend_reg(Reg::RCX, bits)?;
            self.asm.raw(&[0x48, 0xf7, 0xe9])?; // imul rcx -> rdx:rax
        } else {
            self.asm.raw(&[0x48, 0xf7, 0xe1])?; // mul rcx -> rdx:rax
        }
        if bits == 64 {
            self.asm.mov_rr(Reg::RAX, Reg::RDX)?;
        } else {
            self.asm.mov_ri(Reg::RCX, i64::from(bits))?;
            self.asm.raw(&[0x48, 0x0f, 0xad, 0xd0])?; // shrd rax, rdx, cl
            self.mask_reg(Reg::RAX, bits)?;
        }
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    fn emit_shift(
        &mut self,
        op: rox_ir::ShiftOp,
        value: ValueId,
        amount: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let bits = self.bits_of_value(result)?;
        let dst = self.dst_reg(result);
        if let Some(amount) = self.constant(amount) {
            self.load_value(dst, value)?;
            if op == rox_ir::ShiftOp::Ashr {
                self.sign_extend_reg(dst, bits)?;
            }
            if amount >= u64::from(bits) {
                match op {
                    rox_ir::ShiftOp::Ashr => self.sar_imm(dst, 63)?,
                    _ => {
                        let narrow = dst.with_size(Size::D32);
                        self.asm.xor_rr(narrow, narrow)?;
                    }
                }
            } else if amount != 0 {
                let asm_op = match op {
                    rox_ir::ShiftOp::Shl => AsmShiftOp::Shl,
                    rox_ir::ShiftOp::Lshr => AsmShiftOp::Shr,
                    rox_ir::ShiftOp::Ashr => AsmShiftOp::Sar,
                };
                self.asm
                    .shift_r(asm_op, dst, ShiftCount::Imm(amount as u8))?;
            }
            self.mask_reg(dst, bits)?;
            self.store_value(result, dst)?;
            return Ok(());
        }
        let saturated = self.asm.label();
        let done = self.asm.label();
        // The amount goes to CL first: the destination may be the amount's own register when the
        // amount dies here, and reading it first keeps that legal.
        self.load_value(Reg::RCX, amount)?;
        self.load_value(dst, value)?;
        if op == rox_ir::ShiftOp::Ashr {
            self.sign_extend_reg(dst, bits)?;
        }
        self.asm.cmp_ri(Reg::RCX, i64::from(bits))?;
        self.asm.jcc(Cond::Ae, saturated)?;
        let asm_op = match op {
            rox_ir::ShiftOp::Shl => AsmShiftOp::Shl,
            rox_ir::ShiftOp::Lshr => AsmShiftOp::Shr,
            rox_ir::ShiftOp::Ashr => AsmShiftOp::Sar,
        };
        self.asm.shift_r(asm_op, dst, ShiftCount::Cl)?;
        self.asm.jmp(done)?;
        self.asm.bind(saturated)?;
        match op {
            rox_ir::ShiftOp::Ashr => {
                // The value was sign-extended above; all-ones or zero is the saturation value.
                self.sar_imm(dst, 63)?;
            }
            _ => {
                self.asm.xor_rr(dst, dst)?;
            }
        }
        self.asm.bind(done)?;
        self.mask_reg(dst, bits)?;
        self.store_value(result, dst)?;
        Ok(())
    }

    fn emit_rotate(
        &mut self,
        op: rox_ir::RotateOp,
        value: ValueId,
        amount: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let bits = self.bits_of_value(result)?;
        let size = Size::from_bits(bits).ok_or_else(|| {
            BackendError::Unsupported(format!("rotate at width {bits} (only 8, 16, 32 and 64)"))
        })?;
        let dst = self.dst_reg(result);
        self.load_value(Reg::RCX, amount)?;
        self.load_value(dst, value)?;
        let narrow = dst.with_size(size);
        match op {
            rox_ir::RotateOp::Rotl => self.asm.rol_r(narrow, ShiftCount::Cl)?,
            rox_ir::RotateOp::Rotr => self.asm.ror_r(narrow, ShiftCount::Cl)?,
        }
        self.mask_reg(dst, bits)?;
        self.store_value(result, dst)?;
        Ok(())
    }

    fn emit_compare(
        &mut self,
        pred: CmpPred,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let bits = self.bits_of_value(lhs)?;
        let dst = self.dst_reg(result);
        self.load_value(Reg::RAX, lhs)?;
        if pred.is_signed() {
            self.sign_extend_reg(Reg::RAX, bits)?;
        }
        let rhs_imm = self.constant(rhs).and_then(|constant| {
            let extended = if pred.is_signed() && bits < 64 {
                let shift = 64 - u32::from(bits);
                (((constant << shift) as i64) >> shift) as u64
            } else {
                constant
            };
            let imm = extended as i64;
            (imm == imm as i32 as i64).then_some(imm)
        });
        if let Some(imm) = rhs_imm {
            self.asm.cmp_ri(Reg::RAX, imm)?;
        } else {
            self.load_value(Reg::RCX, rhs)?;
            if pred.is_signed() {
                self.sign_extend_reg(Reg::RCX, bits)?;
            }
            self.asm.cmp_rr(Reg::RAX, Reg::RCX)?;
        }
        let cond = match pred {
            CmpPred::Eq => Cond::E,
            CmpPred::Ne => Cond::Ne,
            CmpPred::Slt => Cond::L,
            CmpPred::Sle => Cond::Le,
            CmpPred::Sgt => Cond::G,
            CmpPred::Sge => Cond::Ge,
            CmpPred::Ult => Cond::B,
            CmpPred::Ule => Cond::Be,
            CmpPred::Ugt => Cond::A,
            CmpPred::Uge => Cond::Ae,
        };
        self.asm.setcc(cond, dst.with_size(Size::B8))?;
        self.asm.movzx_rr(dst, dst.with_size(Size::B8))?;
        self.store_value(result, dst)?;
        Ok(())
    }

    fn emit_select(
        &mut self,
        cond: ValueId,
        then_value: ValueId,
        else_value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        // cmovne moves when the condition is non-zero, so the true arm goes in the source. The
        // false arm is loaded into the destination last, so the destination may be the false
        // arm's own home without reading a clobbered value.
        let dst = self.dst_reg(result);
        self.load_value(Reg::RCX, then_value)?;
        self.load_value(Reg::RDX, cond)?;
        self.load_value(dst, else_value)?;
        self.asm.test_rr(Reg::RDX, Reg::RDX)?;
        self.asm.cmovcc(Cond::Ne, dst, Reg::RCX)?;
        self.store_value(result, dst)?;
        Ok(())
    }

    /// Bit-preserving move at equal width. Every width the IR verifier admits here (1..=128) is
    /// either a masked 64-bit move or a two-word copy for `i128`.
    fn emit_bitcast(&mut self, value: ValueId, result: ValueId) -> Result<(), BackendError> {
        let bits = self.bits_of_value(result)?;
        if bits == 128 {
            self.load_wide(Xmm::X0, value)?;
            return self.store_wide(result, Xmm::X0);
        }
        let dst = self.dst_reg(result);
        self.load_value(dst, value)?;
        self.mask_reg(dst, bits)?;
        self.store_value(result, dst)?;
        Ok(())
    }

    fn emit_cast(
        &mut self,
        op: CastOp,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let src_bits = self.bits_of_value(value)?;
        let dst_bits = self.bits_of_value(result)?;
        if dst_bits == 128 {
            // Widening into i128: the source is a narrow integer (the verifier rejects i128 ->
            // i128 as a cast), so its slot holds the zero-extended value. Sign extension fills
            // the high word with the source sign; every other op leaves the high word zero.
            self.load_value(Reg::RAX, value)?;
            match op {
                CastOp::Sext => self.sign_extend_reg(Reg::RAX, src_bits)?,
                CastOp::Zext | CastOp::Trunc => self.mask_reg(Reg::RAX, src_bits)?,
            }
            // Built in XMM0 and written with one 16-byte store (`vmovq` zero-extends): the
            // 16-byte reload that usually follows (a V-register write) can then be forwarded
            // from it, which two 8-byte stores cannot.
            self.vex(
                VEX_MOVQ_FROM_GPR,
                Xmm::X0.num(),
                0,
                VexRm::Reg(Reg::RAX.num()),
            )?;
            if op == CastOp::Sext {
                self.asm.mov_rr(Reg::RDX, Reg::RAX)?;
                self.sar_imm(Reg::RDX, 63)?;
                self.vex_imm(
                    VEX_PINSRQ,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Reg::RDX.num()),
                    Some(1),
                )?;
            }
            return self.store_wide(result, Xmm::X0);
        }
        if src_bits == 128 {
            // Narrowing from i128: only the low 64 bits can be observed, exactly as the IR's
            // truncation contract says. Any narrower destination is masked afterwards.
            let low = self.value_mem(value);
            self.asm.mov_rm(Reg::RAX, &low)?;
            self.mask_reg(Reg::RAX, dst_bits)?;
            self.store_value(result, Reg::RAX)?;
            return Ok(());
        }
        let dst = self.dst_reg(result);
        self.load_value(dst, value)?;
        match op {
            CastOp::Zext => self.mask_reg(dst, dst_bits)?,
            CastOp::Sext => {
                self.sign_extend_reg(dst, src_bits)?;
                self.mask_reg(dst, dst_bits)?;
            }
            CastOp::Trunc => {
                // A source whose upper half is known to be zero is already masked to 32 bits.
                if !(dst_bits == 32 && self.upper32_zero(value)) {
                    self.mask_reg(dst, dst_bits)?;
                }
            }
        }
        self.store_value(result, dst)?;
        Ok(())
    }

    fn emit_load(
        &mut self,
        result: ValueId,
        addr: ValueId,
        mem: &rox_ir::MemAttrs,
    ) -> Result<(), BackendError> {
        check_mem(mem)?;
        if self.memory_guard.is_some() {
            return self.emit_guarded_load(result, addr, mem);
        }
        let result_bits = self.bits_of_value(result)?;
        if result_bits == 128 {
            // 16 bytes, little-endian: the low word at [address] and the high word at
            // [address + 8], straight into the value's slot pair.
            self.emit_address(Reg::RCX, addr)?;
            self.add_guest_base(Reg::RCX)?;
            self.asm.vmovdqu_load(Xmm::X0, &Mem::base(Reg::RCX))?;
            return self.store_wide(result, Xmm::X0);
        }
        let dst = self.dst_reg(result);
        if self
            .hints
            .addr_mode
            .get(addr.index())
            .copied()
            .flatten()
            .is_some()
        {
            self.emit_address(Reg::RCX, addr)?;
            self.asm.mov_rr(dst, Reg::RCX)?;
        } else {
            self.load_value(dst, addr)?;
        }
        self.add_guest_base(dst)?;
        let address = Mem::base(dst);
        match (mem.size, mem.signed) {
            (1, false) => self.asm.movzx_rm(dst, &address, Size::B8)?,
            (2, false) => self.asm.movzx_rm(dst, &address, Size::W16)?,
            (4, false) => self.asm.mov_rm(dst.with_size(Size::D32), &address)?,
            (8, _) => self.asm.mov_rm(dst, &address)?,
            (1, true) => self.asm.movsx_rm(dst, &address, Size::B8)?,
            (2, true) => self.asm.movsx_rm(dst, &address, Size::W16)?,
            (4, true) => self.asm.movsxd_rm(dst, &address)?,
            (size, _) => {
                return Err(BackendError::Unsupported(format!("load of {size} bytes")));
            }
        }
        self.mask_reg(dst, result_bits)?;
        self.store_value(result, dst)?;
        Ok(())
    }

    fn emit_store(
        &mut self,
        addr: ValueId,
        value: ValueId,
        mem: &rox_ir::MemAttrs,
    ) -> Result<(), BackendError> {
        check_mem(mem)?;
        if self.memory_guard.is_some() {
            return self.emit_guarded_store(addr, value, mem);
        }
        if mem.size == 16 {
            // 16 bytes, little-endian, from the value's slot pair. RCX holds the address, RAX the
            // two words; no allocated home is touched.
            self.emit_address(Reg::RCX, addr)?;
            self.add_guest_base(Reg::RCX)?;
            self.load_wide(Xmm::X0, value)?;
            self.asm.vmovdqu_store(&Mem::base(Reg::RCX), Xmm::X0)?;
            return Ok(());
        }
        let size = match mem.size {
            1 => Size::B8,
            2 => Size::W16,
            4 => Size::D32,
            8 => Size::Q64,
            other => {
                return Err(BackendError::Unsupported(format!("store of {other} bytes")));
            }
        };
        self.emit_address(Reg::RCX, addr)?;
        self.add_guest_base(Reg::RCX)?;
        // A register-resident value is stored directly; a stacked one is loaded into RAX first.
        match self.reg_home(value) {
            Some(reg) => self.asm.mov_mr(&Mem::base(Reg::RCX), reg.with_size(size))?,
            None => {
                self.load_value(Reg::RAX, value)?;
                self.asm
                    .mov_mr(&Mem::base(Reg::RCX), Reg::RAX.with_size(size))?;
            }
        }
        Ok(())
    }

    /// Guarded form of [Emitter::emit_load]: probe the range, then read the same address.
    fn emit_guarded_load(
        &mut self,
        result: ValueId,
        addr: ValueId,
        mem: &rox_ir::MemAttrs,
    ) -> Result<(), BackendError> {
        // Probe the guest address, before the host base is added: the guard describes the
        // guest map, not the host mapping.
        self.emit_address(Reg::RCX, addr)?;
        self.emit_guard_probe(self.current_block, mem.recovery, mem.size, false)?;
        // The probe preserves RCX (the guest address); it may clobber every other caller-saved
        // register. Allocated homes are callee-saved and survive it.
        self.add_guest_base(Reg::RCX)?;
        let address = Mem::base(Reg::RCX);
        let result_bits = self.bits_of_value(result)?;
        if result_bits == 128 {
            self.asm.vmovdqu_load(Xmm::X0, &address)?;
            return self.store_wide(result, Xmm::X0);
        }
        let dst = self.dst_reg(result);
        // A zero-extending load already leaves the value masked to any width at least as wide
        // as the access; a sign-extending load into a 32-bit value extends to 32 bits only
        // (the 32-bit destination form clears the upper half).
        let masked = match (mem.size, mem.signed) {
            (1, false) => {
                self.asm.movzx_rm(dst, &address, Size::B8)?;
                result_bits >= 8
            }
            (2, false) => {
                self.asm.movzx_rm(dst, &address, Size::W16)?;
                result_bits >= 16
            }
            (4, false) => {
                self.asm.mov_rm(dst.with_size(Size::D32), &address)?;
                result_bits >= 32
            }
            (8, _) => {
                self.asm.mov_rm(dst, &address)?;
                true
            }
            (1, true) if result_bits == 32 => {
                self.asm
                    .movsx_rm(dst.with_size(Size::D32), &address, Size::B8)?;
                true
            }
            (2, true) if result_bits == 32 => {
                self.asm
                    .movsx_rm(dst.with_size(Size::D32), &address, Size::W16)?;
                true
            }
            (4, true) if result_bits == 32 => {
                self.asm.mov_rm(dst.with_size(Size::D32), &address)?;
                true
            }
            (1, true) => {
                self.asm.movsx_rm(dst, &address, Size::B8)?;
                result_bits == 64
            }
            (2, true) => {
                self.asm.movsx_rm(dst, &address, Size::W16)?;
                result_bits == 64
            }
            (4, true) => {
                self.asm.movsxd_rm(dst, &address)?;
                result_bits == 64
            }
            (size, _) => {
                return Err(BackendError::Unsupported(format!("load of {size} bytes")));
            }
        };
        if !masked {
            self.mask_reg(dst, result_bits)?;
        }
        self.store_value(result, dst)
    }

    /// Guarded form of [Emitter::emit_store]: probe the range, then write the same address.
    fn emit_guarded_store(
        &mut self,
        addr: ValueId,
        value: ValueId,
        mem: &rox_ir::MemAttrs,
    ) -> Result<(), BackendError> {
        self.emit_address(Reg::RCX, addr)?;
        self.emit_guard_probe(self.current_block, mem.recovery, mem.size, true)?;
        self.add_guest_base(Reg::RCX)?;
        if mem.size == 16 {
            self.load_wide(Xmm::X0, value)?;
            self.asm.vmovdqu_store(&Mem::base(Reg::RCX), Xmm::X0)?;
            return Ok(());
        }
        let size = match mem.size {
            1 => Size::B8,
            2 => Size::W16,
            4 => Size::D32,
            8 => Size::Q64,
            other => {
                return Err(BackendError::Unsupported(format!("store of {other} bytes")));
            }
        };
        match self.reg_home(value) {
            Some(reg) => self.asm.mov_mr(&Mem::base(Reg::RCX), reg.with_size(size))?,
            None => {
                self.load_value(Reg::RAX, value)?;
                self.asm
                    .mov_mr(&Mem::base(Reg::RCX), Reg::RAX.with_size(size))?;
            }
        }
        Ok(())
    }

    /// Emits the page probe for one guarded access whose guest address is in RCX.
    ///
    /// The hot path is inline: it checks the guard's map generation and then the guard's cached
    /// ranges for this access kind, and falls through on a hit having clobbered only RAX, RDX and
    /// the flags. A miss jumps to an out-of-line stub ([Emitter::emit_probe_slow_path]) that calls
    /// the thunk; on success the stub resumes after the check, on failure it branches to a cold
    /// recovery stub recorded in [Emitter::pending_recoveries]. Either way RDI, RSI and RCX are
    /// preserved; callers must still treat every other caller-saved register as clobbered.
    fn emit_guard_probe(
        &mut self,
        block: BlockId,
        recovery: RecoveryMapId,
        len: u8,
        write: bool,
    ) -> Result<(), BackendError> {
        if self.guard_slot.is_none() {
            return Err(BackendError::MalformedIr(
                "guarded access in an unguarded region".into(),
            ));
        }
        let guard_mem = self.guard_mem();
        let fail = self.asm.label();
        let slow = self.asm.label();
        let resume = self.asm.label();
        let ranges = if write {
            GUARD_WRITE_OFF
        } else {
            GUARD_READ_OFF
        };
        // RAX = guard. The map generation was checked at region entry (see
        // [Emitter::emit_prologue]): the guest map cannot change while generated code runs.
        // The most recent way is checked inline (`addr - lo < limit`, see
        // [crate::guard::CachedRange]); the others, and the thunk, are in the slow stub.
        self.asm.mov_rm(Reg::RAX, &guard_mem)?;
        if u64::from(len) <= GUARD_MAX_ACCESS {
            self.asm.mov_rr(Reg::RDX, Reg::RCX)?;
            self.asm
                .alu_rm(AluOp::Sub, Reg::RDX, &Mem::base(Reg::RAX).disp(ranges))?;
            self.asm.alu_rm(
                AluOp::Cmp,
                Reg::RDX,
                &Mem::base(Reg::RAX).disp(ranges + RANGE_LIMIT_OFF),
            )?;
            self.asm.jcc(Cond::Ae, slow)?;
        } else {
            self.asm.jmp(slow)?;
        }
        self.asm.bind(resume)?;
        self.pending_probes.push(PendingProbe {
            slow,
            resume,
            fail,
            len,
            write,
        });
        self.pending_recoveries.push(PendingRecovery {
            label: fail,
            recovery,
            block,
        });
        Ok(())
    }

    /// The label of this region's older-ways routine for one access kind, created on first use
    /// and emitted after the probe stubs ([Emitter::emit_ways_routine]).
    fn ways_routine(&mut self, write: bool) -> Label {
        let index = usize::from(write);
        if let Some(label) = self.ways_routines[index] {
            return label;
        }
        let label = self.asm.label();
        self.ways_routines[index] = Some(label);
        label
    }

    /// The older-ways routine: with the guard in RAX and the guest address in RCX, checks ways
    /// 2.. and on a hit moves that way to the front and returns with ZF set; otherwise returns
    /// with ZF clear. Clobbers RDX, R8 and the flags.
    fn emit_ways_routine(&mut self, label: Label, write: bool) -> Result<(), BackendError> {
        let ranges = if write {
            GUARD_WRITE_OFF
        } else {
            GUARD_READ_OFF
        };
        self.asm.bind(label)?;
        let mut promotions = Vec::new();
        for way in 2..GUARD_CACHE_WAYS {
            let lo = ranges + way as i32 * RANGE_SIZE;
            self.asm.mov_rr(Reg::RDX, Reg::RCX)?;
            self.asm
                .alu_rm(AluOp::Sub, Reg::RDX, &Mem::base(Reg::RAX).disp(lo))?;
            self.asm.alu_rm(
                AluOp::Cmp,
                Reg::RDX,
                &Mem::base(Reg::RAX).disp(lo + RANGE_LIMIT_OFF),
            )?;
            let promote = self.asm.label();
            self.asm.jcc(Cond::B, promote)?;
            promotions.push((promote, lo));
        }
        self.asm.mov_ri(Reg::EDX, 1)?;
        self.asm.test_rr(Reg::EDX, Reg::EDX)?;
        self.asm.ret()?;
        for (way, (promote, _)) in (2..GUARD_CACHE_WAYS).zip(promotions) {
            // Move the hit to the front and shift the more recent ways down by one, like the
            // thunk does (a swap would push way 0 to the back and make it miss twice).
            self.asm.bind(promote)?;
            for offset in [0, RANGE_LIMIT_OFF] {
                let at = |index: usize| {
                    Mem::base(Reg::RAX).disp(ranges + index as i32 * RANGE_SIZE + offset)
                };
                self.asm.mov_rm(Reg::R8, &at(way))?;
                for index in (1..=way).rev() {
                    self.asm.mov_rm(Reg::RDX, &at(index - 1))?;
                    self.asm.mov_mr(&at(index), Reg::RDX)?;
                }
                self.asm.mov_mr(&at(0), Reg::R8)?;
            }
            self.asm.xor_rr(Reg::EDX, Reg::EDX)?;
            self.asm.ret()?;
        }
        Ok(())
    }

    /// Emits the out-of-line thunk call of one guarded probe.
    ///
    /// The probe preserves RDI, RSI and RCX and restores RSP. On a fault it branches to the
    /// access's recovery stub; on success it jumps back after the inline check.
    fn emit_probe_slow_path(&mut self, probe: &PendingProbe) -> Result<(), BackendError> {
        let guard_mem = self.guard_mem();
        self.asm.bind(probe.slow)?;
        // The guard address comes from its frame slot before RSP moves.
        self.asm.mov_rm(Reg::RAX, &guard_mem)?;
        // The older ways first: a hit resumes without calling out.
        if u64::from(probe.len) <= GUARD_MAX_ACCESS {
            let ranges = if probe.write {
                GUARD_WRITE_OFF
            } else {
                GUARD_READ_OFF
            };
            // Way 1 is checked here. The older ways are checked by a routine shared by the
            // region's accesses of this kind, which moves a hit to way 0 so the working set in
            // use moves to the inline check (ZF set on a hit). Only a miss in every way calls
            // the thunk.
            let lo = ranges + RANGE_SIZE;
            self.asm.mov_rr(Reg::RDX, Reg::RCX)?;
            self.asm
                .alu_rm(AluOp::Sub, Reg::RDX, &Mem::base(Reg::RAX).disp(lo))?;
            self.asm.alu_rm(
                AluOp::Cmp,
                Reg::RDX,
                &Mem::base(Reg::RAX).disp(lo + RANGE_LIMIT_OFF),
            )?;
            self.asm.jcc(Cond::B, probe.resume)?;
            if GUARD_CACHE_WAYS > 2 {
                let routine = self.ways_routine(probe.write);
                self.asm.call(routine)?;
                self.asm.jcc(Cond::E, probe.resume)?;
            }
        }
        // Save the host stack pointer and the ABI inputs, then align RSP for the Rust callee.
        // Four pushes keep the 16-byte alignment the call needs.
        self.asm.mov_rr(Reg::R11, Reg::RSP)?;
        self.asm.alu_ri(AluOp::And, Reg::RSP, -16)?;
        self.asm.push_r(Reg::R11)?;
        self.asm.push_r(Reg::RDI)?;
        self.asm.push_r(Reg::RSI)?;
        self.asm.push_r(Reg::RCX)?;
        // XMM10-15 may hold f64 values (see fp_xmm_homes); the Rust callee may clobber them.
        let saves_xmm = self.fp_home.iter().any(Option::is_some);
        if saves_xmm {
            self.asm.sub_ri(Reg::RSP, 16 * FP_HOME_XMMS.len() as i64)?;
            for (slot, xmm) in FP_HOME_XMMS.iter().enumerate() {
                self.vex(
                    VEX_MOVDQU_STORE,
                    *xmm,
                    0,
                    VexRm::Mem(Mem::base_disp(Reg::RSP, 16 * slot as i32)),
                )?;
            }
        }
        // probe(guard, addr, len, write); RDI is the first argument.
        self.asm.mov_rr(Reg::RSI, Reg::RCX)?;
        self.asm.mov_ri(Reg::RDX, i64::from(probe.len))?;
        self.asm.mov_ri(Reg::RCX, i64::from(probe.write))?;
        self.asm.mov_rr(Reg::RDI, Reg::RAX)?;
        self.asm
            .mov_rm(Reg::RAX, &Mem::base(Reg::RDI).disp(GUARD_PROBE_OFF))?;
        self.asm.call_r(Reg::RAX)?;
        if saves_xmm {
            for (slot, xmm) in FP_HOME_XMMS.iter().enumerate() {
                self.vex(
                    VEX_MOVDQU_LOAD,
                    *xmm,
                    0,
                    VexRm::Mem(Mem::base_disp(Reg::RSP, 16 * slot as i32)),
                )?;
            }
            self.asm.add_ri(Reg::RSP, 16 * FP_HOME_XMMS.len() as i64)?;
        }
        self.asm.pop_r(Reg::RCX)?;
        self.asm.pop_r(Reg::RSI)?;
        self.asm.pop_r(Reg::RDI)?;
        self.asm.pop_r(Reg::R11)?;
        self.asm.mov_rr(Reg::RSP, Reg::R11)?;
        self.asm.test_rr(Reg::RAX, Reg::RAX)?;
        self.asm.jcc(Cond::Ne, probe.fail)?;
        self.asm.jmp(probe.resume)?;
        Ok(())
    }

    /// The page probe of an atomic or exclusive access whose guest address is in RCX, in a
    /// guarded compilation (a no-op otherwise). See [Emitter::emit_guard_probe].
    fn emit_atomic_probe(
        &mut self,
        recovery: RecoveryMapId,
        len: u8,
        write: bool,
    ) -> Result<(), BackendError> {
        if self.memory_guard.is_none() {
            return Ok(());
        }
        self.emit_guard_probe(self.current_block, recovery, len, write)
    }

    /// Emits a cold data-abort stub: materialise the recovery map, write the faulting PC, return.
    fn emit_recovery_exit(
        &mut self,
        block: BlockId,
        recovery: RecoveryMapId,
    ) -> Result<(), BackendError> {
        let map = self
            .function
            .recovery_map(recovery)
            .ok_or_else(|| BackendError::MalformedIr(format!("missing recovery map {recovery}")))?
            .clone();
        for entry in map.entries() {
            if let StateLocation::Value(value) = entry.location {
                self.emit_write_state(entry.key, value)?;
            }
        }
        self.asm.movabs(Reg::RAX, map.guest_pc)?;
        self.asm.mov_mr(&Self::state_pc_mem(), Reg::RAX)?;
        let offset = self.asm.len();
        let site = self.exits.len() as u32;
        let encoded = ((self.region_id as u64) << EXIT_REGION_SHIFT)
            | (((site as u64) & EXIT_SITE_MASK) << EXIT_SITE_SHIFT)
            | u64::from(DATA_ABORT_REASON);
        self.asm.movabs(Reg::RAX, encoded)?;
        self.emit_epilogue()?;
        self.exits.push(CompiledExit {
            block,
            state_map: None,
            reason: ExitReason::Dispatch,
            pc: Some(map.guest_pc),
            target_reg: None,
            code_offset: offset,
            recovery: Some(recovery),
        });
        Ok(())
    }

    /// Loads `size` bytes from a guest address into `dst`, zero-extended to 64 bits.
    fn emit_atomic_load(&mut self, dst: Reg, addr: &Mem, size: u8) -> Result<(), BackendError> {
        match size {
            1 => self.asm.movzx_rm(dst, addr, Size::B8)?,
            2 => self.asm.movzx_rm(dst, addr, Size::W16)?,
            4 => self.asm.mov_rm(dst.with_size(Size::D32), addr)?,
            8 => self.asm.mov_rm(dst, addr)?,
            other => {
                return Err(BackendError::Unsupported(format!(
                    "atomic access of {other} bytes"
                )));
            }
        }
        Ok(())
    }

    /// Stores the low `size` bytes of `src` to a guest address.
    fn emit_atomic_store(&mut self, addr: &Mem, src: Reg, size: u8) -> Result<(), BackendError> {
        let size = match size {
            1 => Size::B8,
            2 => Size::W16,
            4 => Size::D32,
            8 => Size::Q64,
            other => {
                return Err(BackendError::Unsupported(format!(
                    "atomic access of {other} bytes"
                )));
            }
        };
        self.asm.mov_mr(addr, src.with_size(size))?;
        Ok(())
    }

    /// Lowers one atomic read-modify-write.
    ///
    /// The guest is single-threaded, so a plain load/compute/store sequence is semantically
    /// exact against T0; the sequence is still a linear read-modify-write and every operation
    /// (including a failed CAS) performs the same store T0 performs. The old value is left in
    /// RAX and is the instruction result; CASP packs the two old elements into an `i128` slot
    /// pair.
    fn emit_atomic_rmw(
        &mut self,
        op: AtomicRmwOp,
        addr: ValueId,
        operand: ValueId,
        operand2: Option<ValueId>,
        mem: &rox_ir::MemAttrs,
        result: ValueId,
    ) -> Result<(), BackendError> {
        check_atomic_mem(mem)?;
        if op.is_pair() {
            let operand2 = operand2
                .ok_or_else(|| BackendError::MalformedIr("CASP needs a replacement pair".into()))?;
            return self.emit_casp(addr, operand, operand2, mem, result);
        }
        let bits = u16::from(mem.size) * 8;
        self.load_value(Reg::RCX, addr)?;
        // A read-modify-write is checked as a write, before any of it happens.
        self.emit_atomic_probe(mem.recovery, mem.size, true)?;
        self.add_guest_base(Reg::RCX)?;
        let address = Mem::base(Reg::RCX);
        self.emit_atomic_load(Reg::RAX, &address, mem.size)?;
        self.load_value(Reg::RDX, operand)?;
        self.mask_reg(Reg::RDX, bits)?;
        match op {
            AtomicRmwOp::Add => {
                self.asm.mov_rr(Reg::R8, Reg::RAX)?;
                self.asm.add_rr(Reg::R8, Reg::RDX)?;
                self.mask_reg(Reg::R8, bits)?;
                self.emit_atomic_store(&address, Reg::R8, mem.size)?;
            }
            AtomicRmwOp::Clr => {
                self.asm.mov_rr(Reg::R8, Reg::RDX)?;
                self.asm.not_r(Reg::R8)?;
                self.asm.and_rr(Reg::R8, Reg::RAX)?;
                self.mask_reg(Reg::R8, bits)?;
                self.emit_atomic_store(&address, Reg::R8, mem.size)?;
            }
            AtomicRmwOp::Set => {
                self.asm.mov_rr(Reg::R8, Reg::RAX)?;
                self.asm.or_rr(Reg::R8, Reg::RDX)?;
                self.mask_reg(Reg::R8, bits)?;
                self.emit_atomic_store(&address, Reg::R8, mem.size)?;
            }
            AtomicRmwOp::Eor => {
                self.asm.mov_rr(Reg::R8, Reg::RAX)?;
                self.asm.xor_rr(Reg::R8, Reg::RDX)?;
                self.mask_reg(Reg::R8, bits)?;
                self.emit_atomic_store(&address, Reg::R8, mem.size)?;
            }
            AtomicRmwOp::Swap => {
                self.emit_atomic_store(&address, Reg::RDX, mem.size)?;
            }
            AtomicRmwOp::SMax | AtomicRmwOp::SMin => {
                // Signed compare at the element width. The old value stays in RAX for the
                // result; R8/R9 are signed views and the chosen value.
                self.asm.mov_rr(Reg::R8, Reg::RAX)?;
                self.sign_extend_reg(Reg::R8, bits)?;
                self.sign_extend_reg(Reg::RDX, bits)?;
                self.asm.mov_rr(Reg::R9, Reg::RDX)?;
                self.asm.cmp_rr(Reg::R8, Reg::RDX)?;
                let cond = if op == AtomicRmwOp::SMax {
                    Cond::G
                } else {
                    Cond::L
                };
                self.asm.cmovcc(cond, Reg::R9, Reg::R8)?;
                self.emit_atomic_store(&address, Reg::R9, mem.size)?;
            }
            AtomicRmwOp::UMax | AtomicRmwOp::UMin => {
                // Both values are zero-extended, so an unsigned 64-bit compare is the
                // element-width unsigned compare.
                self.asm.mov_rr(Reg::R8, Reg::RDX)?;
                self.asm.cmp_rr(Reg::RAX, Reg::RDX)?;
                let cond = if op == AtomicRmwOp::UMax {
                    Cond::A
                } else {
                    Cond::B
                };
                self.asm.cmovcc(cond, Reg::R8, Reg::RAX)?;
                self.emit_atomic_store(&address, Reg::R8, mem.size)?;
            }
            AtomicRmwOp::Cas => {
                let new = operand2.ok_or_else(|| {
                    BackendError::MalformedIr("CAS needs a replacement value".into())
                })?;
                // The interpreter writes the old value back when the compare fails, so this is
                // one unconditional store of "(old == expected) ? new : old".
                self.load_value(Reg::R8, new)?;
                self.mask_reg(Reg::R8, bits)?;
                self.asm.cmp_rr(Reg::RAX, Reg::RDX)?;
                // Keep the replacement on a match; write the old value back on a mismatch,
                // exactly like the interpreter's unconditional store.
                self.asm.cmovcc(Cond::Ne, Reg::R8, Reg::RAX)?;
                self.emit_atomic_store(&address, Reg::R8, mem.size)?;
            }
            AtomicRmwOp::Casp => unreachable!(),
        }
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    /// Lowers CASP: two consecutive elements compared and replaced as one operation.
    ///
    /// The `i128` operands and result are packed low element first. For `size = 8` the two
    /// 8-byte words are exactly the two elements; for `size = 4` the low 64-bit word holds
    /// `element0 | element1 << 32`. The guest model is single-threaded, so two consecutive
    /// loads/stores are exact; a mismatch writes the old pair back, matching T0.
    fn emit_casp(
        &mut self,
        addr: ValueId,
        expected: ValueId,
        replacement: ValueId,
        mem: &rox_ir::MemAttrs,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let size = mem.size;
        self.load_value(Reg::RCX, addr)?;
        self.emit_atomic_probe(mem.recovery, size.saturating_mul(2), true)?;
        self.add_guest_base(Reg::RCX)?;
        let address = Mem::base(Reg::RCX);
        if size == 8 {
            self.asm.mov_rm(Reg::RAX, &address)?;
            self.asm.mov_rm(Reg::R8, &Mem::base_disp(Reg::RCX, 8))?;
            self.asm.mov_rm(Reg::RDX, &self.value_mem(expected))?;
            self.asm.mov_rm(Reg::R9, &self.value_mem_hi(expected))?;
            self.asm.mov_rm(Reg::R10, &self.value_mem(replacement))?;
            self.asm.mov_rm(Reg::R11, &self.value_mem_hi(replacement))?;
            // The result is the old pair whatever the comparison does.
            self.asm.mov_mr(&self.value_mem(result), Reg::RAX)?;
            self.asm.mov_mr(&self.value_mem_hi(result), Reg::R8)?;
            let old = self.asm.label();
            let done = self.asm.label();
            self.asm.cmp_rr(Reg::RAX, Reg::RDX)?;
            self.asm.jcc(Cond::Ne, old)?;
            self.asm.cmp_rr(Reg::R8, Reg::R9)?;
            self.asm.jcc(Cond::Ne, old)?;
            self.asm.mov_mr(&address, Reg::R10)?;
            self.asm.mov_mr(&Mem::base_disp(Reg::RCX, 8), Reg::R11)?;
            self.asm.jmp(done)?;
            self.asm.bind(old)?;
            self.asm.mov_mr(&address, Reg::RAX)?;
            self.asm.mov_mr(&Mem::base_disp(Reg::RCX, 8), Reg::R8)?;
            self.asm.bind(done)?;
        } else {
            // size == 4, checked by the verifier and check_inst.
            self.asm.mov_rm(Reg::RAX, &address)?;
            self.asm.mov_rm(Reg::RDX, &self.value_mem(expected))?;
            self.asm.mov_rm(Reg::R8, &self.value_mem(replacement))?;
            self.asm.mov_mr(&self.value_mem(result), Reg::RAX)?;
            self.asm.xor_rr(Reg::R9, Reg::R9)?;
            self.asm.mov_mr(&self.value_mem_hi(result), Reg::R9)?;
            let old = self.asm.label();
            let done = self.asm.label();
            self.asm.cmp_rr(Reg::RAX, Reg::RDX)?;
            self.asm.jcc(Cond::Ne, old)?;
            // One 64-bit store writes both 32-bit elements.
            self.asm.mov_mr(&address, Reg::R8)?;
            self.asm.jmp(done)?;
            self.asm.bind(old)?;
            self.asm.mov_mr(&address, Reg::RAX)?;
            self.asm.bind(done)?;
        }
        Ok(())
    }

    /// Lowers LDXR/LDAXR: load, then arm the exclusive monitor in `CpuState`.
    fn emit_exclusive_load(
        &mut self,
        addr: ValueId,
        mem: &rox_ir::MemAttrs,
        result: ValueId,
    ) -> Result<(), BackendError> {
        check_atomic_mem(mem)?;
        self.load_value(Reg::RCX, addr)?;
        self.emit_atomic_probe(mem.recovery, mem.size, false)?;
        self.asm.mov_rr(Reg::RDX, Reg::RCX)?;
        self.add_guest_base(Reg::RCX)?;
        let address = Mem::base(Reg::RCX);
        self.emit_atomic_load(Reg::RAX, &address, mem.size)?;
        self.asm
            .mov_mr(&Self::state_exclusive_addr_mem(), Reg::RDX)?;
        self.asm
            .mov_mr(&Self::state_exclusive_value_mem(), Reg::RAX)?;
        self.asm.mov_mi(
            &Self::state_exclusive_size_mem(),
            i64::from(mem.size),
            Size::B8,
        )?;
        self.asm
            .mov_mi(&Self::state_exclusive_valid_mem(), 1, Size::B8)?;
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    /// Lowers STXR/STLXR: the monitor match is evaluated exactly as rox-interp does it, the
    /// monitor is cleared in every case, and the 0/1 status becomes the i32 result.
    fn emit_exclusive_store(
        &mut self,
        addr: ValueId,
        value: ValueId,
        mem: &rox_ir::MemAttrs,
        result: ValueId,
    ) -> Result<(), BackendError> {
        check_atomic_mem(mem)?;
        self.load_value(Reg::RCX, addr)?;
        // T0 reads the current memory value (and can fault) before consulting the monitor, and
        // writes only when the monitor matches: a read probe here, a write probe on that path.
        self.emit_atomic_probe(mem.recovery, mem.size, false)?;
        self.asm.mov_rr(Reg::RDX, Reg::RCX)?;
        self.add_guest_base(Reg::RCX)?;
        let address = Mem::base(Reg::RCX);
        self.emit_atomic_load(Reg::RAX, &address, mem.size)?;
        self.asm.mov_ri(Reg::R8, 1)?;
        let fail = self.asm.label();
        self.asm
            .cmp_mi(&Self::state_exclusive_valid_mem(), 0, Size::B8)?;
        self.asm.jcc(Cond::E, fail)?;
        self.asm
            .mov_rm(Reg::R9, &Self::state_exclusive_addr_mem())?;
        self.asm.cmp_rr(Reg::R9, Reg::RDX)?;
        self.asm.jcc(Cond::Ne, fail)?;
        self.asm.cmp_mi(
            &Self::state_exclusive_size_mem(),
            i64::from(mem.size),
            Size::B8,
        )?;
        self.asm.jcc(Cond::Ne, fail)?;
        self.asm
            .mov_rm(Reg::R9, &Self::state_exclusive_value_mem())?;
        self.asm.cmp_rr(Reg::R9, Reg::RAX)?;
        self.asm.jcc(Cond::Ne, fail)?;
        if self.memory_guard.is_some() {
            // The write probe needs the guest address in RCX and clobbers RAX/RDX.
            self.asm.mov_rr(Reg::RCX, Reg::RDX)?;
            self.emit_atomic_probe(mem.recovery, mem.size, true)?;
            self.add_guest_base(Reg::RCX)?;
        }
        self.load_value(Reg::R10, value)?;
        self.emit_atomic_store(&address, Reg::R10, mem.size)?;
        self.asm.xor_rr(Reg::R8, Reg::R8)?;
        self.asm.bind(fail)?;
        self.asm
            .mov_mi(&Self::state_exclusive_valid_mem(), 0, Size::B8)?;
        self.store_value(result, Reg::R8)?;
        Ok(())
    }

    fn emit_get_state(&mut self, key: StateKey, result: ValueId) -> Result<(), BackendError> {
        let dst = self.dst_reg(result);
        match key {
            StateKey::Reg(reg) if reg < 31 => {
                let mem = Self::state_x_mem(reg);
                self.asm.mov_rm(dst, &mem)?;
            }
            StateKey::Sp => {
                let mem = Self::state_sp_mem();
                self.asm.mov_rm(dst, &mem)?;
            }
            StateKey::Nzcv => {
                let mem = Self::state_nzcv_mem();
                let narrow = dst.with_size(Size::D32);
                self.asm.mov_rm(narrow, &mem)?;
                self.shr_imm(narrow, 28)?;
            }
            StateKey::Fpcr => {
                let mem = Self::state_fpcr_mem();
                let narrow = dst.with_size(Size::D32);
                self.asm.mov_rm(narrow, &mem)?;
            }
            StateKey::Fpsr => {
                let mem = Self::state_fpsr_mem();
                let narrow = dst.with_size(Size::D32);
                self.asm.mov_rm(narrow, &mem)?;
            }
            StateKey::TpidrEl0 => {
                let mem = Self::state_tpidr_mem();
                self.asm.mov_rm(dst, &mem)?;
            }
            StateKey::V(reg) if reg < 32 => {
                if !self.value_is_wide(result) {
                    return Err(BackendError::MalformedIr(format!(
                        "GetState v{reg} into the 64-bit value {result}"
                    )));
                }
                let mem = Self::state_v_mem(reg);
                self.asm.vmovdqu_load(Xmm::X0, &mem)?;
                return self.store_wide(result, Xmm::X0);
            }
            other => {
                return Err(BackendError::Unsupported(format!(
                    "GetState {}",
                    other.name()
                )));
            }
        }
        self.store_value(result, dst)?;
        Ok(())
    }

    fn emit_nzcv_from_bin(
        &mut self,
        op: FlagBinOp,
        lhs: ValueId,
        rhs: ValueId,
        carry_in: Option<ValueId>,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let bits = self.bits_of_value(lhs)?;
        let carry_const = carry_in
            .and_then(|value| self.function.constant_value(value))
            .and_then(|constant| constant.as_int());
        // Native x86 flags are exact for these forms. Sub with carry-in one is also exact
        // (CF is the borrow, and AArch64's C is its complement); everything else (a carry-in
        // that is not known to be zero/one, or an unusual width) uses the generic formula.
        let native = match (op, carry_in, carry_const) {
            (FlagBinOp::Add, None, _) => Some(false),
            (FlagBinOp::Add, Some(_), Some(0)) => Some(false),
            (FlagBinOp::Sub, Some(_), Some(1)) => Some(true),
            _ => None,
        };
        if let Some(sub) = native.filter(|_| matches!(bits, 8 | 16 | 32 | 64)) {
            self.emit_nzcv_from_bin_native(sub, lhs, rhs, bits, result)
        } else {
            self.emit_nzcv_from_bin_generic(op, lhs, rhs, carry_in, bits, result)
        }
    }

    fn emit_nzcv_from_bin_native(
        &mut self,
        sub: bool,
        lhs: ValueId,
        rhs: ValueId,
        bits: u16,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let size = Size::from_bits(bits)
            .ok_or_else(|| BackendError::MalformedIr(format!("no native width for {bits}")))?;
        // Only the flags matter, so a subtraction is a `cmp` on the operands where they live;
        // an addition works on a scratch copy of the left operand.
        let lhs_reg = match self.reg_home(lhs) {
            Some(home) if sub => home,
            _ => {
                self.load_value(Reg::RAX, lhs)?;
                Reg::RAX
            }
        };
        let rhs_reg = match self.reg_home(rhs) {
            Some(home) => home,
            None => {
                self.load_value(Reg::RCX, rhs)?;
                Reg::RCX
            }
        };
        let a = lhs_reg.with_size(size);
        let b = rhs_reg.with_size(size);
        if sub {
            self.asm.cmp_rr(a, b)?;
        } else {
            self.asm.add_rr(a, b)?;
        }
        // Only the flags are wanted (the arithmetic result is not part of the value). LAHF puts
        // SF:ZF:0:AF:0:PF:1:CF in AH and SETO captures OF; neither writes the flags. A 256-entry
        // table turns AH into the N, Z and C bits of the nibble (C is the complement of the
        // borrow after a subtraction), and OF is the V bit.
        let table = if sub {
            NZC_FROM_AH_SUB.as_ptr()
        } else {
            NZC_FROM_AH_ADD.as_ptr()
        };
        self.asm.raw(&[0x9f])?; // lahf
        self.asm.raw(&[0x0f, 0x90, 0xc1])?; // seto cl
        self.asm.raw(&[0x0f, 0xb6, 0xc4])?; // movzx eax, ah
        self.asm.movabs(Reg::RDX, table as u64)?;
        self.asm
            .mov_rm(Reg::EAX, &Mem::base(Reg::RDX).index(Reg::RAX, 4)?)?;
        self.asm.movzx_rr(Reg::ECX, Reg::CL)?;
        self.asm.or_rr(Reg::EAX, Reg::ECX)?;
        if self
            .hints
            .nzcv_direct
            .get(result.index())
            .copied()
            .unwrap_or(false)
        {
            // The value's only use is the `set-state nzcv` that follows (skipped): write
            // CpuState here and leave the home alone.
            return self.store_nzcv_from_rax();
        }
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    fn emit_nzcv_from_bin_generic(
        &mut self,
        op: FlagBinOp,
        lhs: ValueId,
        rhs: ValueId,
        carry_in: Option<ValueId>,
        bits: u16,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let sub = op == FlagBinOp::Sub;
        self.load_value(Reg::RAX, lhs)?;
        self.load_value(Reg::RCX, rhs)?;
        // R9 = second addend: b for add, ~b (masked) for sub.
        self.asm.mov_rr(Reg::R9, Reg::RCX)?;
        if sub {
            self.asm.not_r(Reg::R9)?;
            self.mask_reg(Reg::R9, bits)?;
        }
        if let Some(carry) = carry_in {
            self.load_value(Reg::RDX, carry)?;
            self.asm.and_ri(Reg::RDX, 1)?;
        } else {
            self.asm.xor_rr(Reg::RDX, Reg::RDX)?;
        }
        // R8 = a, RAX = (a + y + carry) masked, RCX = original b.
        self.asm.mov_rr(Reg::R8, Reg::RAX)?;
        self.asm.add_rr(Reg::RAX, Reg::R9)?;
        self.asm.add_rr(Reg::RAX, Reg::RDX)?;
        self.mask_reg(Reg::RAX, bits)?;
        // V = ((a ^ result) & (b ^ result)) >> (bits-1)          for add
        // V = ((a ^ b) & (a ^ result)) >> (bits-1)               for sub
        self.asm.mov_rr(Reg::R10, Reg::R8)?;
        self.asm.xor_rr(Reg::R10, Reg::RAX)?;
        self.asm.mov_rr(Reg::R11, Reg::RCX)?;
        if sub {
            self.asm.xor_rr(Reg::R11, Reg::R8)?;
        } else {
            self.asm.xor_rr(Reg::R11, Reg::RAX)?;
        }
        self.asm.and_rr(Reg::R10, Reg::R11)?;
        self.shr_imm(Reg::R10, (bits - 1) as u8)?;
        self.asm.and_ri(Reg::R10, 1)?;
        self.asm.mov_rr(Reg::RDX, Reg::R10)?;
        // N.
        self.asm.mov_rr(Reg::R10, Reg::RAX)?;
        self.shr_imm(Reg::R10, (bits - 1) as u8)?;
        self.asm.and_ri(Reg::R10, 1)?;
        self.shl_imm(Reg::R10, 3)?;
        self.asm.or_rr(Reg::RDX, Reg::R10)?;
        // Z.
        self.asm.xor_rr(Reg::R11, Reg::R11)?;
        self.asm.test_rr(Reg::RAX, Reg::RAX)?;
        self.asm.setcc(Cond::E, Reg::R11.with_size(Size::B8))?;
        self.shl_imm(Reg::R11, 2)?;
        self.asm.or_rr(Reg::RDX, Reg::R11)?;
        // C = ((a & y) | ((a | y) & ~result)) >> (bits-1).
        self.asm.mov_rr(Reg::R10, Reg::R8)?;
        self.asm.and_rr(Reg::R10, Reg::R9)?;
        self.asm.mov_rr(Reg::R11, Reg::R8)?;
        self.asm.or_rr(Reg::R11, Reg::R9)?;
        self.asm.mov_rr(Reg::RCX, Reg::RAX)?;
        self.asm.not_r(Reg::RCX)?;
        self.asm.and_rr(Reg::R11, Reg::RCX)?;
        self.asm.or_rr(Reg::R10, Reg::R11)?;
        self.shr_imm(Reg::R10, (bits - 1) as u8)?;
        self.asm.and_ri(Reg::R10, 1)?;
        self.shl_imm(Reg::R10, 1)?;
        self.asm.or_rr(Reg::RDX, Reg::R10)?;
        self.store_value(result, Reg::RDX)?;
        Ok(())
    }

    fn emit_nzcv_from_logic(
        &mut self,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let bits = self.bits_of_value(value)?;
        self.load_value(Reg::RAX, value)?;
        if bits == 64 {
            self.asm.test_rr(Reg::RAX, Reg::RAX)?;
            self.asm.raw(&[0x9c])?; // pushfq
            self.asm.pop_r(Reg::RDX)?;
            self.shr_imm(Reg::RDX, 4)?;
            self.asm.and_ri(Reg::RDX, 0xc)?;
        } else {
            self.asm.xor_rr(Reg::RDX, Reg::RDX)?;
            self.asm.xor_rr(Reg::R11, Reg::R11)?;
            self.asm.test_rr(Reg::RAX, Reg::RAX)?;
            self.asm.setcc(Cond::E, Reg::R11.with_size(Size::B8))?;
            self.shl_imm(Reg::R11, 2)?;
            self.asm.or_rr(Reg::RDX, Reg::R11)?;
            self.asm.mov_rr(Reg::R10, Reg::RAX)?;
            self.shr_imm(Reg::R10, (bits - 1) as u8)?;
            self.asm.and_ri(Reg::R10, 1)?;
            self.shl_imm(Reg::R10, 3)?;
            self.asm.or_rr(Reg::RDX, Reg::R10)?;
        }
        self.store_value(result, Reg::RDX)?;
        Ok(())
    }

    fn emit_nzcv_test(
        &mut self,
        nzcv: ValueId,
        field: FlagField,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_value(Reg::RAX, nzcv)?;
        self.asm.and_ri(Reg::RAX, 0xf)?;
        let shift = match field {
            FlagField::N => 3,
            FlagField::Z => 2,
            FlagField::C => 1,
            FlagField::V => 0,
        };
        if shift != 0 {
            self.shr_imm(Reg::RAX, shift)?;
        }
        self.asm.and_ri(Reg::RAX, 1)?;
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    fn emit_cond(
        &mut self,
        nzcv: ValueId,
        cond: CondCode,
        result: ValueId,
    ) -> Result<(), BackendError> {
        // A condition is a function of the four flag bits, so it is one bit of a 16-entry truth
        // table indexed by the NZCV nibble (N=8, Z=4, C=2, V=1): shift the table right by the
        // nibble and keep bit 0.
        let table = cond_truth_table(cond);
        self.load_value(Reg::RCX, nzcv)?;
        self.asm.and_ri(Reg::ECX, 0xf)?;
        self.asm.mov_ri(Reg::EAX, i64::from(table))?;
        self.asm
            .shift_r(AsmShiftOp::Shr, Reg::EAX, ShiftCount::Cl)?;
        self.asm.and_ri(Reg::EAX, 1)?;
        self.store_value(result, Reg::RAX)?;
        Ok(())
    }

    // ----- terminators -----

    // ----- 128-bit integer vector lowerings -----

    /// Emits one VEX.128 instruction `op dst, src1, rm`.
    ///
    /// `dst` is the ModRM `reg` field and `src1` the VEX `vvvv` field (the
    /// non-destructive first source). The two-operand forms (`vmovd`, `vmovq`,
    /// `vpbroadcast*`) pass `src1 = 0`: the field is encoded inverted, so `xmm0` there
    /// is exactly the `1111b` "no source" pattern the SDM specifies.
    fn vex(&mut self, form: Vex128, dst: u8, src1: u8, rm: VexRm) -> Result<(), BackendError> {
        self.vex_imm(form, dst, src1, rm, None)
    }

    /// Emits a VEX.128 instruction with an optional trailing `imm8`.
    ///
    /// The immediate forms are the shuffle/palign/pextr/pinsr/shift-by-immediate instructions:
    /// their `imm8` follows the ModRM byte and any displacement.
    fn vex_imm(
        &mut self,
        form: Vex128,
        dst: u8,
        src1: u8,
        rm: VexRm,
        imm: Option<u8>,
    ) -> Result<(), BackendError> {
        if dst >= 16 || src1 >= 16 {
            return Err(BackendError::MalformedIr(format!(
                "VEX register operand {dst}/{src1} is out of range"
            )));
        }
        let mut tail = [0u8; 6];
        let tail_len;
        let rex_b;
        match rm {
            VexRm::Reg(num) => {
                if num >= 16 {
                    return Err(BackendError::MalformedIr(format!(
                        "VEX register operand {num} is out of range"
                    )));
                }
                rex_b = num >= 8;
                tail[0] = (0b11 << 6) | ((dst & 7) << 3) | (num & 7);
                tail_len = 1;
            }
            VexRm::Mem(mem) => {
                rex_b = mem.base.is_some_and(|base| base.num() >= 8);
                tail_len = vex_mem_tail(dst, &mem, &mut tail)?;
            }
        }
        let r = dst >= 8;
        let vvvv = (!src1) & 0x0f;
        // `R`, `X` and `B` are the complements of the corresponding REX bits. This emitter
        // never needs a SIB byte (no index register), so `X` is always 0.
        if form.map == VEX_MAP_0F && !form.w && !rex_b {
            // Two-byte VEX: map `0F`, W = 0, X = 0, B = 0.
            let payload = (u8::from(!r) << 7) | (vvvv << 3) | form.pp;
            self.asm.raw(&[0xC5, payload])?;
        } else {
            let payload = (u8::from(!r) << 7) | (1 << 6) | (u8::from(!rex_b) << 5) | form.map;
            let last = (u8::from(form.w) << 7) | (vvvv << 3) | form.pp;
            self.asm.raw(&[0xC4, payload, last])?;
        }
        self.asm.raw(&[form.opcode])?;
        self.asm.raw(&tail[..tail_len])?;
        if let Some(imm) = imm {
            self.asm.raw(&[imm])?;
        }
        Ok(())
    }

    /// Loads an i128 value's 16-byte slot pair into an XMM register.
    ///
    /// The pair is stored little-endian (see [Emitter::value_mem]): the low word is at the lower
    /// address, so the 16 bytes starting there are exactly the architectural value. Frame slots
    /// are only 8-byte aligned, so the unaligned form is required.
    fn load_wide(&mut self, dst: Xmm, value: ValueId) -> Result<(), BackendError> {
        let mem = self.value_mem(value);
        self.asm.vmovdqu_load(dst, &mem)?;
        Ok(())
    }

    /// Stores an i128 value's 16-byte slot pair from an XMM register.
    fn store_wide(&mut self, value: ValueId, src: Xmm) -> Result<(), BackendError> {
        let mem = self.value_mem(value);
        self.asm.vmovdqu_store(&mem, src)?;
        Ok(())
    }

    /// Store `Xmm::X0` as a write of guest V`reg`, maintaining the Z alias.
    ///
    /// Vn is the low 128 bits of Zn, so the same 16 bytes also become Zn's low half, and the
    /// rest of the Z storage is zeroed lazily (the architectural effect of an Advanced SIMD
    /// write once SVE exists): the register is marked in `CpuState::z_stale`.
    fn store_v_alias(&mut self, reg: u8) -> Result<(), BackendError> {
        let v = Self::state_v_mem(reg);
        self.asm.vmovdqu_store(&v, Xmm::X0)?;
        let z = Self::state_z_mem(reg);
        self.asm.vmovdqu_store(&z, Xmm::X0)?;
        if !self.zero_z_upper {
            return Ok(());
        }
        // The lazy V/Z alias: one byte marks the register in `CpuState::z_stale` instead of
        // fifteen 16-byte stores zeroing the rest of the Z storage. Every consumer of Z (a
        // helper call, the region's caller, a T1 SVE template) runs `CpuState::sync_z` first.
        let mark = core::mem::offset_of!(CpuState, z_stale) + reg as usize;
        self.asm
            .mov_mi(&Mem::base_disp(Reg::RDI, mark as i32), 1, Size::B8)?;
        Ok(())
    }

    /// Emits the `Q = 0` write rule: keep bits 63:0 and zero bits 127:64.
    fn zero_high_half(&mut self, reg: u8) -> Result<(), BackendError> {
        self.vex(VEX_MOVQ_ZERO_HIGH, reg, 0, VexRm::Reg(reg))
    }

    /// XMM`reg` = all zeros.
    fn vex_zero(&mut self, reg: u8) -> Result<(), BackendError> {
        self.vex(VEX_PXOR, reg, reg, VexRm::Reg(reg))
    }

    /// Inverts all 128 bits of XMM`reg`, using XMM1 as the all-ones source.
    fn invert_lanes(&mut self, reg: u8) -> Result<(), BackendError> {
        self.vex(VEX_PCMPEQD, 1, 1, VexRm::Reg(1))?;
        self.vex(VEX_PXOR, reg, reg, VexRm::Reg(1))
    }

    /// Lowers a lane-wise (or bitwise) vector binary operation through XMM0.
    ///
    /// The left operand is loaded into XMM0, the right operand is the memory form of the same
    /// instruction and the result is stored back to the result's slot pair. Every lane size and
    /// both `Q` settings have an exact host form, so no rounding of the operation set is
    /// involved: wrapping lanes are what `vpadd*`/`vpsub*`/`vpmull*` compute. The one emulated
    /// form is the 8-bit multiply, which needs two 16-bit products (see
    /// [Emitter::emit_vector_mul_bytes]).
    fn emit_vector_bin(
        &mut self,
        op: VectorBinOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        match op {
            // The byte-lane multiply needs two 16-bit products.
            VectorBinOp::Mul if lane == VectorLane::B => {
                return self.emit_vector_mul_bytes(q, lhs, rhs, result);
            }
            // Minimum/maximum is one host instruction at every A64 lane width.
            VectorBinOp::Smax | VectorBinOp::Umax | VectorBinOp::Smin | VectorBinOp::Umin => {
                return self.emit_vector_extreme(op, lane, q, lhs, rhs, result);
            }
            // The absolute difference is max - min, which is exact: the difference of two
            // same-width values always fits the lane.
            VectorBinOp::Sabd | VectorBinOp::Uabd => {
                return self.emit_vector_abd(op, lane, q, lhs, rhs, result);
            }
            VectorBinOp::Sqadd | VectorBinOp::Uqadd | VectorBinOp::Sqsub | VectorBinOp::Uqsub => {
                return self.emit_vector_saturating(op, lane, q, lhs, rhs, result);
            }
            VectorBinOp::Shadd
            | VectorBinOp::Uhadd
            | VectorBinOp::Shsub
            | VectorBinOp::Uhsub
            | VectorBinOp::Srhadd
            | VectorBinOp::Urhadd => {
                return self.emit_vector_halving(op, lane, q, lhs, rhs, result);
            }
            _ => {}
        }
        self.load_wide(Xmm::X0, lhs)?;
        let rhs_mem = self.value_mem(rhs);
        self.vex(vex_vector_bin(op, lane), 0, 0, VexRm::Mem(rhs_mem))?;
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers SMAX/UMAX/SMIN/UMIN: one vpmax*/vpmin* at the operation's lane.
    ///
    /// Every lane size A64 encodes has a host form (SSE4.1 adds the signed byte and the signed
    /// and unsigned word and dword forms; SSE2 already has the byte forms), so the operation is
    /// exactly one instruction. The comparison and the selected value are the host's own, which
    /// is why signed and unsigned maximum/minimum agree on ties.
    fn emit_vector_extreme(
        &mut self,
        op: VectorBinOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, lhs)?;
        let rhs_mem = self.value_mem(rhs);
        self.vex(vex_lane_extreme(op, lane), 0, 0, VexRm::Mem(rhs_mem))?;
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers SABD/UABD as max(a, b) - min(a, b).
    ///
    /// The absolute difference of two same-width integers always fits one lane (it is at most
    /// the lane's full unsigned range), so the identity is exact in the lane's own width and
    /// the wrapping subtraction gives the right answer. A64 encodes no 64-bit lane form, which
    /// the verifier rejects first.
    fn emit_vector_abd(
        &mut self,
        op: VectorBinOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let (maximum, minimum) = match op {
            VectorBinOp::Sabd => (VectorBinOp::Smax, VectorBinOp::Smin),
            _ => (VectorBinOp::Umax, VectorBinOp::Umin),
        };
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        self.vex(
            vex_lane_extreme(maximum, lane),
            Xmm::X2.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        self.vex(
            vex_lane_extreme(minimum, lane),
            Xmm::X3.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        self.vex(
            vex_vector_bin(VectorBinOp::Sub, lane),
            Xmm::X0.num(),
            Xmm::X2.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers the saturating add/subtract forms (A64 SQADD/UQADD/SQSUB/UQSUB).
    ///
    /// The 8- and 16-bit lanes are single SSE2 saturating instructions (vpaddsb, vpaddusw,
    /// ...). AVX2 has no saturating 32- or 64-bit add/subtract, so those widths are composed
    /// from a wrapping operation plus the architectural saturation rule:
    ///
    /// * a signed add overflows exactly when the operand signs and the wrapped sum's sign
    ///   disagree, i.e. when the sign of (a ^ sum) & (b ^ sum) is set; the signed subtract
    ///   replaces b with the result's other term, (a ^ b) & (a ^ sum);
    /// * the saturated value is MAX when the wrapped result is negative (positive overflow)
    ///   and MIN otherwise, which is the sign mask of the wrapped result XORed with the sign
    ///   bit;
    /// * an unsigned add saturates when the wrapped sum is below the left operand, and an
    ///   unsigned subtract saturates to zero when the right operand is above the left one.
    ///   Both comparisons are the signed compare of sign-flipped operands, because AVX2 has no
    ///   unsigned dword/qword compare.
    fn emit_vector_saturating(
        &mut self,
        op: VectorBinOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, lhs)?;
        match vex_lane_saturating(op, lane) {
            Some(form) => {
                let rhs_mem = self.value_mem(rhs);
                self.vex(form, 0, 0, VexRm::Mem(rhs_mem))?;
            }
            None => {
                self.load_wide(Xmm::X1, rhs)?;
                match op {
                    VectorBinOp::Sqadd => self.emit_signed_saturating_sum(lane, true)?,
                    VectorBinOp::Sqsub => self.emit_signed_saturating_sum(lane, false)?,
                    VectorBinOp::Uqadd => self.emit_unsigned_saturating_sum(lane)?,
                    VectorBinOp::Uqsub => self.emit_unsigned_saturating_difference(lane)?,
                    _ => unreachable!("only the saturating operations reach here"),
                }
            }
        }
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// The 32-/64-bit signed saturating add or subtract, from X0 = lhs and X1 = rhs.
    fn emit_signed_saturating_sum(
        &mut self,
        lane: VectorLane,
        add: bool,
    ) -> Result<(), BackendError> {
        let op = if add {
            VectorBinOp::Add
        } else {
            VectorBinOp::Sub
        };
        // X2 = the wrapped result.
        self.vex(
            vex_vector_bin(op, lane),
            Xmm::X2.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        // X3 = the overflow witness: the sign of (a ^ sum) & (b ^ sum) for an add and of
        // (a ^ b) & (a ^ sum) for a subtract.
        if add {
            self.vex(
                VEX_PXOR,
                Xmm::X3.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
            self.vex(
                VEX_PXOR,
                Xmm::X4.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
        } else {
            self.vex(
                VEX_PXOR,
                Xmm::X3.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.vex(
                VEX_PXOR,
                Xmm::X4.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
        }
        self.vex(
            VEX_PAND,
            Xmm::X3.num(),
            Xmm::X3.num(),
            VexRm::Reg(Xmm::X4.num()),
        )?;
        // X5 = all-ones where the operation overflowed (X3's sign bit is set).
        self.vex_zero(Xmm::X5.num())?;
        self.vex(
            vex_pcmpgt(lane),
            Xmm::X5.num(),
            Xmm::X5.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        // X6 = the saturated value: MAX where the wrapped result is negative, else MIN.
        self.vex_zero(Xmm::X6.num())?;
        self.vex(
            vex_pcmpgt(lane),
            Xmm::X6.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.lane_sign_bit(lane, Xmm::X3.num())?;
        self.vex(
            VEX_PXOR,
            Xmm::X6.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        // result = overflow ? saturated : wrapped.
        self.vex(
            VEX_PAND,
            Xmm::X6.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(
            VEX_PANDN,
            Xmm::X5.num(),
            Xmm::X5.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.vex(
            VEX_POR,
            Xmm::X0.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        Ok(())
    }

    /// The 32-/64-bit unsigned saturating add, from X0 = lhs and X1 = rhs.
    fn emit_unsigned_saturating_sum(&mut self, lane: VectorLane) -> Result<(), BackendError> {
        self.vex(
            vex_vector_bin(VectorBinOp::Add, lane),
            Xmm::X2.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        // X3 = the sign bit in every lane, X4 = a biased, X5 = sum biased.
        self.lane_sign_bit(lane, Xmm::X3.num())?;
        self.vex(
            VEX_PXOR,
            Xmm::X4.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.vex(
            VEX_PXOR,
            Xmm::X5.num(),
            Xmm::X2.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        // a > sum in the biased (signed) order is a > sum unsigned: the sum overflowed.
        self.vex(
            vex_pcmpgt(lane),
            Xmm::X4.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(
            VEX_POR,
            Xmm::X0.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        Ok(())
    }

    /// The 32-/64-bit unsigned saturating subtract, from X0 = lhs and X1 = rhs.
    fn emit_unsigned_saturating_difference(
        &mut self,
        lane: VectorLane,
    ) -> Result<(), BackendError> {
        self.vex(
            vex_vector_bin(VectorBinOp::Sub, lane),
            Xmm::X2.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        self.lane_sign_bit(lane, Xmm::X3.num())?;
        self.vex(
            VEX_PXOR,
            Xmm::X4.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.vex(
            VEX_PXOR,
            Xmm::X5.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        // b > a in the biased order is the borrow: the difference saturates to zero.
        self.vex(
            vex_pcmpgt(lane),
            Xmm::X4.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(
            VEX_PANDN,
            Xmm::X0.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        Ok(())
    }

    /// Materialises the per-lane sign-bit pattern (0x80, 0x8000, ...) in xmm.
    fn lane_sign_bit(&mut self, lane: VectorLane, xmm: u8) -> Result<(), BackendError> {
        match lane {
            VectorLane::B => self.load_constant(xmm, u128::from_le_bytes([0x80; 16])),
            lane => {
                self.vex(VEX_PCMPEQD, xmm, xmm, VexRm::Reg(xmm))?;
                let amount = (lane.bits() - 1) as u8;
                self.shift_lane_immediate(lane, 6, xmm, amount)
            }
        }
    }

    /// Lowers the halving add/subtract forms (A64 SHADD/UHADD/SHSUB/UHSUB/SRHADD/URHADD).
    ///
    /// With the sum computed in one extra bit of precision,
    /// (a + b) >> 1 == (a >> 1) + (b >> 1) + ((a & b) & 1) and
    /// (a - b) >> 1 == (a >> 1) - (b >> 1) - ((~a & b) & 1), for signed (arithmetic shift) and
    /// unsigned (logical shift) lanes alike. The rounding forms add 1 before the shift, which
    /// changes the correction to ((a | b) & 1) because a & b and a ^ b cannot both have bit 0
    /// set. `URHADD` at 8-bit lanes is exactly `vpavgb`, whose (a + b + 1) >> 1 is the unsigned
    /// rounding form; the wider lanes have no host average and take the general path. The 8-bit
    /// shifts become masked word shifts with the sign bits reinserted.
    fn emit_vector_halving(
        &mut self,
        op: VectorBinOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        // vpavgb is the byte-lane rounding average only; the word and dword forms have no
        // host instruction and take the general path below.
        if op == VectorBinOp::Urhadd && lane == VectorLane::B {
            self.vex(VEX_PAVGB, 0, 0, VexRm::Reg(1))?;
        } else {
            let subtract = matches!(op, VectorBinOp::Shsub | VectorBinOp::Uhsub);
            // X2 = the correction term (a & b) & 1, ((a | b) & 1) or ((~a & b) & 1).
            match op {
                VectorBinOp::Shadd | VectorBinOp::Uhadd => {
                    self.vex(
                        VEX_PAND,
                        Xmm::X2.num(),
                        Xmm::X0.num(),
                        VexRm::Reg(Xmm::X1.num()),
                    )?;
                }
                VectorBinOp::Srhadd | VectorBinOp::Urhadd => {
                    self.vex(
                        VEX_POR,
                        Xmm::X2.num(),
                        Xmm::X0.num(),
                        VexRm::Reg(Xmm::X1.num()),
                    )?;
                }
                _ => {
                    self.vex(
                        VEX_PANDN,
                        Xmm::X2.num(),
                        Xmm::X0.num(),
                        VexRm::Reg(Xmm::X1.num()),
                    )?;
                }
            }
            self.load_constant(Xmm::X3.num(), halving_ones(lane))?;
            self.vex(
                VEX_PAND,
                Xmm::X2.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X3.num()),
            )?;
            let arithmetic = op.is_signed();
            self.shift_half_lane(lane, arithmetic, Xmm::X0, Xmm::X4, Xmm::X5)?;
            self.shift_half_lane(lane, arithmetic, Xmm::X1, Xmm::X6, Xmm::X5)?;
            let combine = if subtract {
                VectorBinOp::Sub
            } else {
                VectorBinOp::Add
            };
            self.vex(
                vex_vector_bin(combine, lane),
                Xmm::X0.num(),
                Xmm::X4.num(),
                VexRm::Reg(Xmm::X6.num()),
            )?;
            self.vex(
                vex_vector_bin(combine, lane),
                0,
                0,
                VexRm::Reg(Xmm::X2.num()),
            )?;
        }
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers an across-lane reduction (A64 ADDV/SMAXV/UMAXV/SMINV/UMINV).
    ///
    /// The result is one lane, so the lowering leaves the reduced value in lane 0 and extracts
    /// it into a GPR with vpextr*; the architectural V-register write is the lifter's separate
    /// zero-extending cast.
    ///
    /// The extreme forms are a chain of lane-wise vpmin*/vpmax* against a copy of the container
    /// rotated by half the remaining span (vpshufb with a rotation mask), so a Q = 1 reduction
    /// takes log2(lanes) steps and a Q = 0 reduction stays inside the low 64 bits. The sums have
    /// their own forms: vpsadbw against zero gives the byte sums of both qwords, which
    /// vpmaddwd with all ones turns into the word pair-sums, and the dword sums fold with
    /// vpshufd/vpaddd.
    fn emit_vector_reduce(
        &mut self,
        op: VectorReduceOp,
        lane: VectorLane,
        q: bool,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, value)?;
        match op {
            VectorReduceOp::Addv => self.emit_vector_reduce_add(lane, q)?,
            extreme => self.emit_vector_reduce_extreme(extreme, lane, q)?,
        }
        let form = match lane {
            VectorLane::B => VEX_PEXTRB,
            VectorLane::H => VEX_PEXTRW,
            VectorLane::S => VEX_PEXTRD,
            VectorLane::D => VEX_PEXTRQ,
        };
        self.vex_imm(form, Reg::RAX.num(), 0, VexRm::Reg(Xmm::X0.num()), Some(0))?;
        self.mask_reg(Reg::RAX, lane.bits())?;
        self.store_value(result, Reg::RAX)
    }

    /// The wrapping across-lane sum, leaving the per-lane result in X0's lane 0.
    fn emit_vector_reduce_add(&mut self, lane: VectorLane, q: bool) -> Result<(), BackendError> {
        match lane {
            VectorLane::B => {
                // vpsadbw against zero sums the eight bytes of each qword; Q = 0 only needs
                // the low qword.
                self.vex_zero(Xmm::X1.num())?;
                self.vex(VEX_PSADBW, 0, 0, VexRm::Reg(1))?;
                if q {
                    self.vex_imm(
                        VEX_PSRLDQ,
                        3,
                        Xmm::X1.num(),
                        VexRm::Reg(Xmm::X0.num()),
                        Some(8),
                    )?;
                    self.vex(VEX_PADDQ, 0, 0, VexRm::Reg(1))?;
                }
                Ok(())
            }
            VectorLane::H => {
                // vpmaddwd with all ones adds adjacent words into dwords without overflowing
                // the lane (two 16-bit values fit 17 bits), and only the low 16 bits of the
                // final sum are observable anyway.
                self.load_constant(Xmm::X1.num(), splat_half(1))?;
                self.vex(VEX_PMADDWD, 0, 0, VexRm::Reg(1))?;
                self.fold_low_dwords(q)
            }
            VectorLane::S => self.fold_low_dwords(q),
            VectorLane::D => Err(BackendError::Unsupported(
                "across-lane reduction at 64-bit lanes".into(),
            )),
        }
    }

    /// Sums the live dwords of X0 into its low dword.
    fn fold_low_dwords(&mut self, q: bool) -> Result<(), BackendError> {
        if q {
            self.vex_imm(
                VEX_PSHUFD,
                Xmm::X1.num(),
                0,
                VexRm::Reg(Xmm::X0.num()),
                Some(0x4e),
            )?;
            self.vex(VEX_PADDD, 0, 0, VexRm::Reg(1))?;
            self.vex_imm(
                VEX_PSHUFD,
                Xmm::X1.num(),
                0,
                VexRm::Reg(Xmm::X0.num()),
                Some(0xb1),
            )?;
            self.vex(VEX_PADDD, 0, 0, VexRm::Reg(1))?;
        } else {
            self.vex_imm(
                VEX_PSRLDQ,
                3,
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X0.num()),
                Some(4),
            )?;
            self.vex(VEX_PADDD, 0, 0, VexRm::Reg(1))?;
        }
        Ok(())
    }

    /// The across-lane minimum/maximum, leaving the result in X0's lane 0.
    fn emit_vector_reduce_extreme(
        &mut self,
        op: VectorReduceOp,
        lane: VectorLane,
        q: bool,
    ) -> Result<(), BackendError> {
        let extreme = match op {
            VectorReduceOp::Smaxv => VectorBinOp::Smax,
            VectorReduceOp::Umaxv => VectorBinOp::Umax,
            VectorReduceOp::Sminv => VectorBinOp::Smin,
            VectorReduceOp::Uminv => VectorBinOp::Umin,
            VectorReduceOp::Addv => unreachable!("the sums take the add path"),
        };
        let form = vex_lane_extreme(extreme, lane);
        let lane_bytes = usize::from(lane.bits() / 8);
        let live_bytes = if q { 16 } else { 8 };
        let mut shift = live_bytes / 2;
        while shift >= lane_bytes {
            let mask = reduce_rotate_mask(live_bytes, shift);
            self.load_constant(Xmm::X1.num(), u128::from_le_bytes(mask))?;
            self.vex(
                VEX_PSHUFB,
                Xmm::X2.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.vex(form, 0, 0, VexRm::Reg(Xmm::X2.num()))?;
            shift /= 2;
        }
        Ok(())
    }

    /// dst = src >> 1 within every lane, arithmetic when arithmetic is set; tmp is scratch.
    ///
    /// The 8-bit lanes have no byte-granular shift, so the whole word is shifted after masking
    /// the cross-byte carry out of the low byte, and the arithmetic form reinserts the sign bits.
    fn shift_half_lane(
        &mut self,
        lane: VectorLane,
        arithmetic: bool,
        src: Xmm,
        dst: Xmm,
        tmp: Xmm,
    ) -> Result<(), BackendError> {
        let group = if arithmetic { 4 } else { 2 };
        match lane {
            VectorLane::H | VectorLane::S => {
                if src != dst {
                    self.vex(VEX_MOVDQA, dst.num(), 0, VexRm::Reg(src.num()))?;
                }
                self.shift_lane_immediate(lane, group, dst.num(), 1)
            }
            VectorLane::B => {
                self.load_constant(tmp.num(), u128::from_le_bytes([0xfe; 16]))?;
                self.vex(VEX_PAND, dst.num(), src.num(), VexRm::Reg(tmp.num()))?;
                self.shift_lane_immediate(VectorLane::H, 2, dst.num(), 1)?;
                if arithmetic {
                    self.load_constant(tmp.num(), u128::from_le_bytes([0x80; 16]))?;
                    self.vex(VEX_PAND, tmp.num(), src.num(), VexRm::Reg(tmp.num()))?;
                    self.vex(VEX_POR, dst.num(), dst.num(), VexRm::Reg(tmp.num()))?;
                }
                Ok(())
            }
            VectorLane::D => Err(BackendError::Unsupported(
                "halving add/subtract at 64-bit lanes".into(),
            )),
        }
    }

    /// Lowers `MUL .8b`: the low byte of each of eight independent 8x8-bit products.
    ///
    /// AVX2 has no 8-bit multiply, but the low byte of a `vpmullw` word product is exactly the
    /// product of the two bytes in that half of the word (every cross term is a multiple of
    /// 256). The even-parity bytes are therefore correct in the low byte of the direct product,
    /// and the odd-parity bytes need the same product of both sources shifted right by 8. Two
    /// masks to `0x00ff`, one shift back into place and one OR reassemble the eight products.
    fn emit_vector_mul_bytes(
        &mut self,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        // XMM2/XMM3 hold the two sources shifted so their odd-parity bytes sit in a word's low
        // byte; XMM0/XMM1 keep the unshifted bytes for the even parity.
        self.vex(VEX_MOVDQA, Xmm::X2.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        self.vex(VEX_MOVDQA, Xmm::X3.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        self.shift_lane_immediate(VectorLane::H, 2, Xmm::X2.num(), 8)?;
        self.shift_lane_immediate(VectorLane::H, 2, Xmm::X3.num(), 8)?;
        self.vex(
            VEX_PMULLW,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        self.vex(
            VEX_PMULLW,
            Xmm::X2.num(),
            Xmm::X2.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.load_constant(Xmm::X1.num(), splat_half(0x00ff))?;
        for reg in [Xmm::X0.num(), Xmm::X2.num()] {
            self.vex(VEX_PAND, reg, reg, VexRm::Reg(Xmm::X1.num()))?;
        }
        self.shift_lane_immediate(VectorLane::H, 6, Xmm::X2.num(), 8)?;
        self.vex(
            VEX_POR,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        if !q {
            self.zero_high_half(Xmm::X0.num())?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers a pairwise (horizontal) lane operation (A64 `ADDP`/`SMAXP`/`UMAXP`/`SMINP`/
    /// `UMINP`).
    ///
    /// One byte mask and one `vpshufd` turn each source into `[even lanes | odd lanes]`; a
    /// second `vpshufd` by `0x4e` swaps the two 64-bit halves, so the lane-wise operation on
    /// the two registers pairs every even lane with the odd lane above it. The operation is
    /// commutative, so the swapped half (which computes the same value again with its operands
    /// reversed) is harmless. The two sources are then joined at [`VectorLane`]-specific
    /// granularity: a `Q = 1` result takes the low qword of each, a `Q = 0` result the low
    /// dword of each (and zeroes the high half).
    ///
    /// `.2d` has no byte-mask form because A64 encodes only `ADDP Vd.2D` among the pairwise
    /// operations, and it lowers with two `vpshufd` swaps and `vpaddq`. AVX2 has no 64-bit lane
    /// minimum/maximum, which is also why A64 has no `.2d` `SMAXP`/`UMINP`.
    #[allow(clippy::too_many_arguments)]
    fn emit_vector_pairwise(
        &mut self,
        op: VectorPairwiseOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if lane == VectorLane::D {
            if op != VectorPairwiseOp::Add {
                return Err(BackendError::Unsupported(
                    "pairwise maximum/minimum at 64-bit lanes".into(),
                ));
            }
            // ADDP Vd.2D: swap the two qwords, add, and take the low qword of each source.
            self.load_wide(Xmm::X0, lhs)?;
            self.load_wide(Xmm::X1, rhs)?;
            self.vex_imm(
                VEX_PSHUFD,
                Xmm::X2.num(),
                0,
                VexRm::Reg(Xmm::X0.num()),
                Some(0x4e),
            )?;
            self.vex_imm(
                VEX_PSHUFD,
                Xmm::X3.num(),
                0,
                VexRm::Reg(Xmm::X1.num()),
                Some(0x4e),
            )?;
            let add = vex_vector_bin(VectorBinOp::Add, VectorLane::D);
            self.vex(add, Xmm::X0.num(), Xmm::X0.num(), VexRm::Reg(Xmm::X2.num()))?;
            self.vex(add, Xmm::X1.num(), Xmm::X1.num(), VexRm::Reg(Xmm::X3.num()))?;
            self.vex(
                vex_unpack(false, VectorLane::D),
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            return self.store_wide(result, Xmm::X0);
        }
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        self.load_constant(
            Xmm::X2.num(),
            u128::from_le_bytes(pairwise_shuffle_mask(lane)),
        )?;
        let form = match op {
            VectorPairwiseOp::Add => vex_vector_bin(VectorBinOp::Add, lane),
            extreme => vex_pairwise_extreme(extreme, lane),
        };
        for source in [Xmm::X0, Xmm::X1] {
            self.vex(
                VEX_PSHUFB,
                source.num(),
                source.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
            self.vex_imm(
                VEX_PSHUFD,
                Xmm::X3.num(),
                0,
                VexRm::Reg(source.num()),
                Some(0x4e),
            )?;
            self.vex(form, source.num(), source.num(), VexRm::Reg(Xmm::X3.num()))?;
        }
        if q {
            self.vex(
                vex_unpack(false, VectorLane::D),
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
        } else {
            self.vex(
                vex_unpack(false, VectorLane::S),
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.zero_high_half(Xmm::X0.num())?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers `DUP (general)`: broadcast the low lane of a scalar into every lane.
    ///
    /// The scalar is a narrow IR value (its type is the lane type), so it is read through the
    /// ordinary value-home machinery; `vmovd`/`vmovq` then move it into XMM0 and the
    /// broadcast replicates its low element.
    fn emit_vector_dup(
        &mut self,
        lane: VectorLane,
        q: bool,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_value(Reg::RAX, value)?;
        let move_form = match lane {
            VectorLane::D => VEX_MOVQ_FROM_GPR,
            VectorLane::B | VectorLane::H | VectorLane::S => VEX_MOVD_FROM_GPR,
        };
        self.vex(move_form, 0, 0, VexRm::Reg(Reg::RAX.num()))?;
        self.vex(vex_broadcast(lane), 0, 0, VexRm::Reg(0))?;
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers a lane-wise compare against the constant zero.
    ///
    /// Only three primitives exist (`vpcmpeq*`, `vpcmpgt*` and an all-ones xor), and every
    /// predicate is an exact combination of them: the comparison is against zero, so
    /// `Ugt` is "not equal" and `Uge`/`Ult` are the constants all-ones/all-zeros.
    fn emit_vector_cmp_zero(
        &mut self,
        pred: CmpPred,
        lane: VectorLane,
        q: bool,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, value)?;
        match pred {
            CmpPred::Eq | CmpPred::Ule => {
                self.vex_zero(1)?;
                self.vex(vex_pcmpeq(lane), 0, 0, VexRm::Reg(1))?;
            }
            CmpPred::Ne | CmpPred::Ugt => {
                self.vex_zero(1)?;
                self.vex(vex_pcmpeq(lane), 0, 0, VexRm::Reg(1))?;
                self.invert_lanes(0)?;
            }
            CmpPred::Sgt => {
                self.vex_zero(1)?;
                self.vex(vex_pcmpgt(lane), 0, 0, VexRm::Reg(1))?;
            }
            CmpPred::Sle => {
                self.vex_zero(1)?;
                self.vex(vex_pcmpgt(lane), 0, 0, VexRm::Reg(1))?;
                self.invert_lanes(0)?;
            }
            CmpPred::Slt => {
                self.vex_zero(1)?;
                self.vex(vex_pcmpgt(lane), 0, 1, VexRm::Reg(0))?;
            }
            CmpPred::Sge => {
                self.vex_zero(1)?;
                self.vex(vex_pcmpgt(lane), 0, 1, VexRm::Reg(0))?;
                self.invert_lanes(0)?;
            }
            CmpPred::Uge => self.vex(VEX_PCMPEQD, 0, 0, VexRm::Reg(0))?,
            CmpPred::Ult => self.vex_zero(0)?,
        }
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers a lane-wise register compare (A64 `CMEQ`/`CMGT`/`CMGE`/`CMHI`/`CMHS`).
    ///
    /// `vpcmpeq*` and `vpcmpgt*` are the only lane compares AVX2 has; every predicate is an
    /// operand swap or an all-ones inversion of one of them. An unsigned predicate biases both
    /// operands with the lane's sign bit and then compares signed, which maps the unsigned total
    /// order onto the signed one exactly at every lane width.
    fn emit_vector_cmp(
        &mut self,
        pred: CmpPred,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        let (pred, biased) = match pred {
            CmpPred::Ult => (CmpPred::Slt, true),
            CmpPred::Ule => (CmpPred::Sle, true),
            CmpPred::Ugt => (CmpPred::Sgt, true),
            CmpPred::Uge => (CmpPred::Sge, true),
            other => (other, false),
        };
        if biased {
            let mask = lane_sign_mask(lane);
            self.load_constant(Xmm::X2.num(), mask)?;
            self.vex(
                VEX_PXOR,
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
            self.vex(
                VEX_PXOR,
                Xmm::X1.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
        }
        match pred {
            CmpPred::Eq => {
                self.vex(vex_pcmpeq(lane), 0, 0, VexRm::Reg(1))?;
            }
            CmpPred::Ne => {
                self.vex(vex_pcmpeq(lane), 0, 0, VexRm::Reg(1))?;
                self.invert_lanes(0)?;
            }
            CmpPred::Sgt => self.vex(vex_pcmpgt(lane), 0, 0, VexRm::Reg(1))?,
            CmpPred::Sge => {
                self.vex(vex_pcmpgt(lane), 0, 1, VexRm::Reg(0))?;
                self.invert_lanes(0)?;
            }
            CmpPred::Slt => self.vex(vex_pcmpgt(lane), 0, 1, VexRm::Reg(0))?,
            CmpPred::Sle => {
                self.vex(vex_pcmpgt(lane), 0, 0, VexRm::Reg(1))?;
                self.invert_lanes(0)?;
            }
            CmpPred::Ult | CmpPred::Ule | CmpPred::Ugt | CmpPred::Uge => {
                unreachable!("unsigned predicates are biased above")
            }
        }
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers `SMULL`/`SMULL2`/`UMULL`/`UMULL2`.
    ///
    /// Each source-lane width has one exact widening form: bytes and halfwords are extended to
    /// the next width (sign or zero) and multiplied with `vpmullw`/`vpmulld`, whose products
    /// cannot overflow the widened lane; 32-bit lanes use `vpmuldq`/`vpmuludq`, whose even
    /// dword positions are filled by a `vpshufd` that moves the selected half of the container
    /// into place. `high` selects the high 64 bits of both sources for every width.
    fn emit_vector_mul_long(
        &mut self,
        lane: VectorLane,
        high: bool,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if lane == VectorLane::D {
            return Err(BackendError::Unsupported(
                "widening multiply from 64-bit lanes".into(),
            ));
        }
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        match lane {
            VectorLane::B => {
                // Extend the 8 source bytes to 8 halfwords, low or high half.
                self.vex_zero(Xmm::X2.num())?;
                self.vex_zero(Xmm::X3.num())?;
                if signed {
                    self.vex(
                        vex_pcmpgt(VectorLane::B),
                        Xmm::X2.num(),
                        Xmm::X2.num(),
                        VexRm::Reg(Xmm::X0.num()),
                    )?;
                    self.vex(
                        vex_pcmpgt(VectorLane::B),
                        Xmm::X3.num(),
                        Xmm::X3.num(),
                        VexRm::Reg(Xmm::X1.num()),
                    )?;
                }
                let unpack = vex_unpack(high, VectorLane::B);
                self.vex(unpack, 0, 0, VexRm::Reg(2))?;
                self.vex(unpack, 1, 1, VexRm::Reg(3))?;
                self.vex(VEX_PMULLW, 0, 0, VexRm::Reg(1))?;
            }
            VectorLane::H => {
                // Extend the 4 source halfwords to 4 dwords, low or high half.
                self.vex_zero(Xmm::X2.num())?;
                self.vex_zero(Xmm::X3.num())?;
                if signed {
                    self.vex(
                        vex_pcmpgt(VectorLane::H),
                        Xmm::X2.num(),
                        Xmm::X2.num(),
                        VexRm::Reg(Xmm::X0.num()),
                    )?;
                    self.vex(
                        vex_pcmpgt(VectorLane::H),
                        Xmm::X3.num(),
                        Xmm::X3.num(),
                        VexRm::Reg(Xmm::X1.num()),
                    )?;
                }
                let unpack = vex_unpack(high, VectorLane::H);
                self.vex(unpack, 0, 0, VexRm::Reg(2))?;
                self.vex(unpack, 1, 1, VexRm::Reg(3))?;
                self.vex(VEX_PMULLD, 0, 0, VexRm::Reg(1))?;
            }
            VectorLane::S => {
                // Move the selected pair of dwords into the even positions `vpmuldq` reads:
                // `vpshufd` takes the destination dword 0 from imm[1:0] and dword 2 from
                // imm[5:4], so the low pair needs 00/01 and the high pair 10/11.
                let control = if high { 0b0011_0010 } else { 0b0001_0000 };
                self.vex_imm(VEX_PSHUFD, 0, 0, VexRm::Reg(0), Some(control))?;
                self.vex_imm(VEX_PSHUFD, 1, 0, VexRm::Reg(1), Some(control))?;
                let multiply = if signed { VEX_PMULDQ } else { VEX_PMULUDQ };
                self.vex(multiply, 0, 0, VexRm::Reg(1))?;
            }
            VectorLane::D => unreachable!("rejected above"),
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Materialises a 128-bit constant in `xmm`.
    ///
    /// `movabs` puts the two 64-bit halves in RAX/RDX (both scratch), `vmovq` brings the low
    /// half in and zeroes the rest, and `vpinsrq` adds the high half. A zero high half needs no
    /// insert because the VEX.128 `vmovq` already zeroes bits 127:64.
    fn load_constant(&mut self, xmm: u8, value: u128) -> Result<(), BackendError> {
        self.asm.movabs(Reg::RAX, value as u64)?;
        self.vex(VEX_MOVQ_FROM_GPR, xmm, 0, VexRm::Reg(Reg::RAX.num()))?;
        let high = (value >> 64) as u64;
        if high != 0 {
            self.asm.movabs(Reg::RDX, high)?;
            self.vex_imm(VEX_PINSRQ, xmm, xmm, VexRm::Reg(Reg::RDX.num()), Some(1))?;
        }
        Ok(())
    }

    /// `xmm` = `xmm` shifted by `amount` within each lane at `lane`'s width.
    ///
    /// `group` is the x86 group opcode: 6 = left, 2 = logical right, 4 = arithmetic right. Byte
    /// lanes have no host group form and are handled by their own unpack/shift/pack sequences.
    fn shift_lane_immediate(
        &mut self,
        lane: VectorLane,
        group: u8,
        xmm: u8,
        amount: u8,
    ) -> Result<(), BackendError> {
        let form = match lane {
            VectorLane::H => VEX_SHIFT_WORD,
            VectorLane::S => VEX_SHIFT_DWORD,
            VectorLane::D => VEX_SHIFT_QWORD,
            VectorLane::B => {
                return Err(BackendError::MalformedIr(
                    "byte lanes use the unpack/shift/pack sequence".into(),
                ));
            }
        };
        self.vex_imm(form, group, xmm, VexRm::Reg(xmm), Some(amount))
    }

    /// Clears every bit of a 16-bit word except its low byte, i.e. keeps the byte a byte-wise
    /// shift left or arithmetic shift right produced in the low half of each word.
    fn mask_word_low_byte(&mut self, xmm: u8) -> Result<(), BackendError> {
        self.shift_lane_immediate(VectorLane::H, 6, xmm, 8)?;
        self.shift_lane_immediate(VectorLane::H, 2, xmm, 8)
    }

    /// Lowers a `TBL`/`TBX` byte-table lookup over one to four registers.
    ///
    /// The table is the concatenation of the register bytes in architectural order, so byte
    /// `j` of the table is byte `j & 15` of register `j >> 4`. For each table register the
    /// lowering builds the mask of indices that fall in its 16-byte window
    /// (`psubusb` twice and `pcmpeqb` against zero), shuffles the register with `vpshufb` and
    /// ORs the masked selection into the result. Indices outside every window therefore leave
    /// zero (or, for `TBX`, are filled from `merge` with a `vpandn`), which is exactly the
    /// architectural rule; `vpshufb`'s own high-bit zeroing only applies to indices at or above
    /// 128, which the masks already exclude.
    fn emit_vector_table(
        &mut self,
        q: bool,
        count: u8,
        table: &[Option<ValueId>; 4],
        index: ValueId,
        merge: Option<ValueId>,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, index)?;
        self.vex_zero(Xmm::X4.num())?;
        self.vex_zero(Xmm::X5.num())?;
        self.vex_zero(Xmm::X6.num())?;
        const FIFTEEN: u128 = u128::from_le_bytes([0x0f; 16]);
        self.load_constant(Xmm::X7.num(), FIFTEEN)?;
        for (slot, entry) in table.iter().take(usize::from(count)).enumerate() {
            let value = entry.ok_or_else(|| {
                BackendError::MalformedIr(format!("table register {slot} is missing"))
            })?;
            // The window's lower bound as a byte in every lane, and the table register itself.
            let base = (slot as u8) * 16;
            self.load_constant(Xmm::X1.num(), u128::from_le_bytes([base; 16]))?;
            self.load_wide(Xmm::X8, value)?;
            // `ge`: base -| index == 0, i.e. index >= base.
            self.vex(
                VEX_PSUBUSB,
                Xmm::X2.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X0.num()),
            )?;
            self.vex(
                vex_pcmpeq(VectorLane::B),
                Xmm::X2.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X6.num()),
            )?;
            // `le`: index -| (base + 15) == 0, i.e. index <= base + 15.
            self.vex(
                VEX_POR,
                Xmm::X3.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X7.num()),
            )?;
            self.vex(
                VEX_PSUBUSB,
                Xmm::X3.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X3.num()),
            )?;
            self.vex(
                vex_pcmpeq(VectorLane::B),
                Xmm::X3.num(),
                Xmm::X3.num(),
                VexRm::Reg(Xmm::X6.num()),
            )?;
            self.vex(
                VEX_PAND,
                Xmm::X2.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X3.num()),
            )?;
            self.vex(
                VEX_POR,
                Xmm::X5.num(),
                Xmm::X5.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
            self.vex(
                VEX_PSHUFB,
                Xmm::X8.num(),
                Xmm::X8.num(),
                VexRm::Reg(Xmm::X0.num()),
            )?;
            self.vex(
                VEX_PAND,
                Xmm::X8.num(),
                Xmm::X8.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
            self.vex(
                VEX_POR,
                Xmm::X4.num(),
                Xmm::X4.num(),
                VexRm::Reg(Xmm::X8.num()),
            )?;
        }
        if let Some(merge) = merge {
            // `merge & ~in_table`: vpandn computes ~src1 & src2.
            self.load_wide(Xmm::X8, merge)?;
            self.vex(
                VEX_PANDN,
                Xmm::X8.num(),
                Xmm::X5.num(),
                VexRm::Reg(Xmm::X8.num()),
            )?;
            self.vex(
                VEX_POR,
                Xmm::X4.num(),
                Xmm::X4.num(),
                VexRm::Reg(Xmm::X8.num()),
            )?;
        }
        if !q {
            self.zero_high_half(Xmm::X4.num())?;
        }
        self.store_wide(result, Xmm::X4)
    }

    /// Lowers one lane extract to a GPR through `vpextr*`.
    ///
    /// The destination GPR is the ModRM `reg` field and the source XMM is the `r/m` field; the
    /// `b`/`w`/`d` forms zero-extend into the 64-bit register, so the result is exactly the
    /// lane's bits and the narrow IR type is preserved.
    fn emit_vector_lane_extract(
        &mut self,
        lane: VectorLane,
        index: u8,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, value)?;
        let form = match lane {
            VectorLane::B => VEX_PEXTRB,
            VectorLane::H => VEX_PEXTRW,
            VectorLane::S => VEX_PEXTRD,
            VectorLane::D => VEX_PEXTRQ,
        };
        self.vex_imm(
            form,
            Reg::RAX.num(),
            0,
            VexRm::Reg(Xmm::X0.num()),
            Some(index),
        )?;
        self.mask_reg(Reg::RAX, lane.bits())?;
        self.store_value(result, Reg::RAX)
    }

    /// Lowers one lane insert through `vpinsr*`.
    ///
    /// `vpinsr*` is destructive on the XMM destination, so the container is loaded into XMM0
    /// and passed as both the destination and the first source; the scalar comes from RAX. A
    /// `Q = 0` instruction then zeroes bits 127:64.
    fn emit_vector_lane_insert(
        &mut self,
        lane: VectorLane,
        index: u8,
        q: bool,
        vector: ValueId,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, vector)?;
        self.load_value(Reg::RAX, value)?;
        let form = match lane {
            VectorLane::B => VEX_PINSRB,
            VectorLane::H => VEX_PINSRW,
            VectorLane::S => VEX_PINSRD,
            VectorLane::D => VEX_PINSRQ,
        };
        self.vex_imm(
            form,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Reg::RAX.num()),
            Some(index),
        )?;
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers `EXT` to at most three VEX instructions.
    ///
    /// `vpalignr dst, src1, src2, imm` concatenates the 16 bytes of `src2` (low) and `src1`
    /// (high), shifts the 32-byte value right by `imm` bytes and keeps 16 bytes, so with
    /// `src2 = Vn` and `src1 = Vm` it is exactly `(Vm:Vn) >> imm` for a 128-bit EXT.
    ///
    /// A 64-bit EXT concatenates only the low 64 bits of each source. `vpunpcklqdq` first builds
    /// the 16-byte value `[Vn.low64, Vm.low64]`, which is the whole architectural concatenation;
    /// the following `vpalignr` then takes its bytes `imm..imm+8` into the low half, and the
    /// `Q = 0` write rule zeroes the high half anyway, so the high source cannot contribute.
    fn emit_vector_ext(
        &mut self,
        q: bool,
        imm: u8,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        if q {
            self.vex_imm(
                VEX_PALIGNR,
                Xmm::X0.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X0.num()),
                Some(imm),
            )?;
        } else {
            self.vex(
                vex_unpack(false, VectorLane::D),
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.vex_imm(
                VEX_PALIGNR,
                Xmm::X0.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X0.num()),
                Some(imm),
            )?;
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers a whole-container permutation with two `vpshufb` selections and one OR.
    ///
    /// Every output byte comes from exactly one of the two sources (or is zero for the unused
    /// half of a `Q = 0` result), so the two compile-time masks are an exact description of the
    /// A64 permutation at every lane width. Zeros are selected through the `vpshufb` high-bit
    /// rule, so no separate mask/and is needed.
    fn emit_vector_permute(
        &mut self,
        op: VectorPermuteOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        let (mask_a, mask_b) = vector_permute_masks(op, lane, q);
        self.load_constant(Xmm::X2.num(), u128::from_le_bytes(mask_a))?;
        self.load_constant(Xmm::X3.num(), u128::from_le_bytes(mask_b))?;
        self.vex(
            VEX_PSHUFB,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.vex(
            VEX_PSHUFB,
            Xmm::X1.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.vex(
            VEX_POR,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers `SHL`/`USHR`/`SSHR`/`SRI` by an immediate at every lane width.
    ///
    /// The 16/32/64-bit lanes map one-to-one onto `vpsll*`/`vpsrl*`/`vpsra*`; the 64-bit
    /// arithmetic right shift is emulated exactly with a logical shift, a sign compare and a
    /// shifted-in all-ones mask because AVX2 has no `vpsraq`. Byte lanes have no host shift, so
    /// they are widened to 16-bit lanes with `vpunpck`, shifted, masked back to one byte and
    /// repacked with `vpackuswb` (whose saturation cannot trigger on values that are already
    /// bytes). Every step is exact; nothing is approximated.
    #[allow(clippy::too_many_arguments)]
    fn emit_vector_shift_imm(
        &mut self,
        op: VectorShiftOp,
        lane: VectorLane,
        q: bool,
        value: ValueId,
        insert: Option<ValueId>,
        amount: u8,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, value)?;
        if op == VectorShiftOp::Sri
            && let Some(insert) = insert
        {
            self.load_wide(Xmm::X4, insert)?;
        }
        match (op, lane) {
            (VectorShiftOp::Shl, VectorLane::B) => {
                self.vex_zero(Xmm::X1.num())?;
                self.vex(
                    vex_unpack(false, VectorLane::B),
                    Xmm::X2.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.vex(
                    vex_unpack(true, VectorLane::B),
                    Xmm::X3.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.shift_lane_immediate(VectorLane::H, 6, Xmm::X2.num(), amount)?;
                self.shift_lane_immediate(VectorLane::H, 6, Xmm::X3.num(), amount)?;
                self.mask_word_low_byte(Xmm::X2.num())?;
                self.mask_word_low_byte(Xmm::X3.num())?;
                self.vex(
                    VEX_PACKUSWB,
                    Xmm::X0.num(),
                    Xmm::X2.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
            }
            (VectorShiftOp::Ushr, VectorLane::B) => {
                self.vex_zero(Xmm::X1.num())?;
                self.vex(
                    vex_unpack(false, VectorLane::B),
                    Xmm::X2.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.vex(
                    vex_unpack(true, VectorLane::B),
                    Xmm::X3.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.shift_lane_immediate(VectorLane::H, 2, Xmm::X2.num(), amount)?;
                self.shift_lane_immediate(VectorLane::H, 2, Xmm::X3.num(), amount)?;
                self.vex(
                    VEX_PACKUSWB,
                    Xmm::X0.num(),
                    Xmm::X2.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
            }
            (VectorShiftOp::Sshr, VectorLane::B) => {
                self.vex_zero(Xmm::X1.num())?;
                // 0 > byte gives 0xff for negative lanes: the byte's sign extension.
                self.vex(
                    vex_pcmpgt(VectorLane::B),
                    Xmm::X1.num(),
                    Xmm::X1.num(),
                    VexRm::Reg(Xmm::X0.num()),
                )?;
                self.vex(
                    vex_unpack(false, VectorLane::B),
                    Xmm::X2.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.vex(
                    vex_unpack(true, VectorLane::B),
                    Xmm::X3.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.shift_lane_immediate(VectorLane::H, 4, Xmm::X2.num(), amount)?;
                self.shift_lane_immediate(VectorLane::H, 4, Xmm::X3.num(), amount)?;
                self.mask_word_low_byte(Xmm::X2.num())?;
                self.mask_word_low_byte(Xmm::X3.num())?;
                self.vex(
                    VEX_PACKUSWB,
                    Xmm::X0.num(),
                    Xmm::X2.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
            }
            (VectorShiftOp::Sri, VectorLane::B) => {
                self.vex_zero(Xmm::X1.num())?;
                let keep = 8 - amount;
                self.vex(
                    vex_unpack(false, VectorLane::B),
                    Xmm::X2.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.vex(
                    vex_unpack(true, VectorLane::B),
                    Xmm::X3.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.vex(
                    vex_unpack(false, VectorLane::B),
                    Xmm::X5.num(),
                    Xmm::X4.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.shift_lane_immediate(VectorLane::H, 2, Xmm::X2.num(), amount)?;
                self.shift_lane_immediate(VectorLane::H, 2, Xmm::X3.num(), amount)?;
                // Keep only the retained high bits of Vd: (d >> keep) << keep.
                self.shift_lane_immediate(VectorLane::H, 2, Xmm::X5.num(), keep)?;
                self.shift_lane_immediate(VectorLane::H, 6, Xmm::X5.num(), keep)?;
                self.vex(
                    VEX_POR,
                    Xmm::X2.num(),
                    Xmm::X2.num(),
                    VexRm::Reg(Xmm::X5.num()),
                )?;
                self.vex(
                    vex_unpack(true, VectorLane::B),
                    Xmm::X5.num(),
                    Xmm::X4.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.shift_lane_immediate(VectorLane::H, 2, Xmm::X5.num(), keep)?;
                self.shift_lane_immediate(VectorLane::H, 6, Xmm::X5.num(), keep)?;
                self.vex(
                    VEX_POR,
                    Xmm::X3.num(),
                    Xmm::X3.num(),
                    VexRm::Reg(Xmm::X5.num()),
                )?;
                self.vex(
                    VEX_PACKUSWB,
                    Xmm::X0.num(),
                    Xmm::X2.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
            }
            (VectorShiftOp::Sri, _) => {
                let keep = lane.bits() as u8 - amount;
                let group = match lane {
                    VectorLane::H => 2,
                    VectorLane::S => 2,
                    VectorLane::D => 2,
                    VectorLane::B => unreachable!(),
                };
                let insert = Xmm::X4.num();
                self.shift_lane_immediate(lane, group, Xmm::X0.num(), amount)?;
                self.shift_lane_immediate(lane, group, insert, keep)?;
                self.shift_lane_immediate(lane, 6, insert, keep)?;
                self.vex(VEX_POR, Xmm::X0.num(), Xmm::X0.num(), VexRm::Reg(insert))?;
            }
            (VectorShiftOp::Shl, lane) => {
                self.shift_lane_immediate(lane, 6, Xmm::X0.num(), amount)?;
            }
            (VectorShiftOp::Ushr, lane) => {
                self.shift_lane_immediate(lane, 2, Xmm::X0.num(), amount)?;
            }
            (VectorShiftOp::Sshr, VectorLane::D) => {
                // (v >> amount) | ((v < 0) << (64 - amount)) computed per 64-bit lane. The
                // compare produces all-ones in negative lanes; shifting it left by 64 - amount
                // fills exactly the bits the logical shift cleared. Both edge amounts work:
                // amount 0 makes the fill shift 64 (zero) and amount 64 makes the logical shift
                // produce zero from the all-ones fill.
                self.vex_zero(Xmm::X1.num())?;
                self.vex(
                    VEX_PCMPGTQ,
                    Xmm::X1.num(),
                    Xmm::X1.num(),
                    VexRm::Reg(Xmm::X0.num()),
                )?;
                self.shift_lane_immediate(lane, 2, Xmm::X0.num(), amount)?;
                self.shift_lane_immediate(lane, 6, Xmm::X1.num(), 64 - amount)?;
                self.vex(
                    VEX_POR,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
            }
            (VectorShiftOp::Sshr, lane) => {
                self.shift_lane_immediate(lane, 4, Xmm::X0.num(), amount)?;
            }
        }
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers the byte-lane `MLA`/`MLS`.
    ///
    /// Byte factors are zero-extended to halfwords (a byte product cannot overflow a halfword),
    /// multiplied and accumulated as halfwords, then each halfword's low byte is kept and the two
    /// halves are packed with `vpackuswb`. Every step is exact for a wrapping byte operation.
    #[allow(clippy::too_many_arguments)]
    fn emit_vector_mul_add_bytes(
        &mut self,
        q: bool,
        subtract: bool,
        addend: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_wide(Xmm::X0, lhs)?;
        self.load_wide(Xmm::X1, rhs)?;
        self.load_wide(Xmm::X4, addend)?;
        self.vex_zero(Xmm::X5.num())?;
        let accumulate = if subtract {
            vex_vector_bin(VectorBinOp::Sub, VectorLane::H)
        } else {
            vex_vector_bin(VectorBinOp::Add, VectorLane::H)
        };
        self.vex(
            vex_unpack(false, VectorLane::B),
            Xmm::X2.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(
            vex_unpack(false, VectorLane::B),
            Xmm::X3.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(VEX_PMULLW, 2, 2, VexRm::Reg(3))?;
        self.vex(
            vex_unpack(false, VectorLane::B),
            Xmm::X3.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        // MLS subtracts the product from the accumulator, so the accumulator is the first
        // source of the subtract (the add is commutative and uses the same shape).
        self.vex(accumulate, 2, 3, VexRm::Reg(2))?;
        self.mask_word_low_byte(Xmm::X2.num())?;
        self.vex(
            vex_unpack(true, VectorLane::B),
            Xmm::X3.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(
            vex_unpack(true, VectorLane::B),
            Xmm::X6.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(VEX_PMULLW, 3, 3, VexRm::Reg(6))?;
        self.vex(
            vex_unpack(true, VectorLane::B),
            Xmm::X6.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(accumulate, 3, 6, VexRm::Reg(3))?;
        self.mask_word_low_byte(Xmm::X3.num())?;
        self.vex(VEX_PACKUSWB, 0, 2, VexRm::Reg(3))?;
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers `MLA`/`MLS` at every lane width A64 has.
    ///
    /// `vpmullw`/`vpmulld` are exact wrapping lane products, and `vpadd*`/`vpsub*` are the
    /// exact wrapping accumulate the architecture specifies; no saturation is involved. Byte
    /// lanes have no host multiply, so both factors are zero-extended to halfwords (a byte
    /// product cannot overflow a halfword), multiplied and accumulated there, masked back to
    /// one byte per lane and packed with `vpackuswb`, whose saturation cannot trigger on
    /// values that are already bytes.
    #[allow(clippy::too_many_arguments)]
    fn emit_vector_mul_add(
        &mut self,
        lane: VectorLane,
        q: bool,
        subtract: bool,
        addend: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if lane == VectorLane::B {
            return self.emit_vector_mul_add_bytes(q, subtract, addend, lhs, rhs, result);
        }
        let multiply = match lane {
            VectorLane::H => VEX_PMULLW,
            VectorLane::S => VEX_PMULLD,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "lane-wise multiply at .{}",
                    lane.name()
                )));
            }
        };
        self.load_wide(Xmm::X0, lhs)?;
        let multiplicand = self.value_mem(rhs);
        self.vex(
            multiply,
            Xmm::X1.num(),
            Xmm::X0.num(),
            VexRm::Mem(multiplicand),
        )?;
        self.load_wide(Xmm::X0, addend)?;
        let accumulate = if subtract {
            vex_vector_bin(VectorBinOp::Sub, lane)
        } else {
            vex_vector_bin(VectorBinOp::Add, lane)
        };
        self.vex(
            accumulate,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        if !q {
            self.zero_high_half(0)?;
        }
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers a widening shift left (A64 `SHLL`/`SSHLL`/`USHLL` and the `2` forms).
    ///
    /// The source half is extended to the next lane width with the same `vpunpck` pair the
    /// widening multiply uses (a zero register for unsigned, a lane sign mask for signed), and
    /// `vpsllw`/`vpslld`/`vpsllq` shifts every result lane. The result always fills all 128
    /// bits, so no `Q = 0` high-half zeroing applies: the A64 `Q` bit selects the source half.
    fn emit_vector_shift_long(
        &mut self,
        lane: VectorLane,
        high: bool,
        signed: bool,
        amount: u8,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let dest = match lane {
            VectorLane::B => VectorLane::H,
            VectorLane::H => VectorLane::S,
            VectorLane::S => VectorLane::D,
            VectorLane::D => {
                return Err(BackendError::Unsupported(
                    "widening shift from 64-bit lanes".into(),
                ));
            }
        };
        self.load_wide(Xmm::X0, value)?;
        self.vex_zero(Xmm::X1.num())?;
        if signed {
            self.vex(
                vex_pcmpgt(lane),
                Xmm::X1.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X0.num()),
            )?;
        }
        self.vex(
            vex_unpack(high, lane),
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        self.shift_lane_immediate(dest, 6, Xmm::X0.num(), amount)?;
        self.store_wide(result, Xmm::X0)
    }

    /// Lowers `SSHL`/`USHL` at 32- and 64-bit lanes.
    ///
    /// Each amount lane is the signed low byte of the second source, so it is sign-extended into
    /// the lane first. A left shift by the (sign-extended) amount and a right shift by its
    /// negation are computed at once: `vpsllvd/q` returns zero for a negative or too-large
    /// count and `vpsrlvd/q`/`vpsravd` return zero or the sign fill for a count at or above the
    /// lane width, which is exactly A64's saturation rule. The lane's count sign then selects the
    /// side with a mask. AVX2 has no 64-bit arithmetic right shift, so `SSHL .2d` builds the fill
    /// from the lane sign mask, the complement of the right-shift count, and a `>= 64` test.
    fn emit_vector_shift_reg(
        &mut self,
        lane: VectorLane,
        q: bool,
        signed: bool,
        value: ValueId,
        amount: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if matches!(lane, VectorLane::B | VectorLane::H) {
            return Err(BackendError::Unsupported(
                "per-lane register shift at 8- or 16-bit lanes".into(),
            ));
        }
        self.load_wide(Xmm::X0, value)?;
        self.load_wide(Xmm::X1, amount)?;
        self.vex_zero(Xmm::X2.num())?;
        if lane == VectorLane::S {
            // Sign-extend the low byte of every dword: byte -> bits 31:24 -> arithmetic >> 24.
            self.shift_lane_immediate(VectorLane::S, 6, Xmm::X1.num(), 24)?;
            self.shift_lane_immediate(VectorLane::S, 4, Xmm::X1.num(), 24)?;
            self.vex(
                VEX_PSUBD,
                Xmm::X3.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.vex(
                VEX_PSLLVD,
                Xmm::X4.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            if signed {
                self.vex(
                    VEX_PSRAVD,
                    Xmm::X5.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
            } else {
                self.vex(
                    VEX_PSRLVD,
                    Xmm::X5.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
            }
            self.vex(
                VEX_PCMPGTD,
                Xmm::X2.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
        } else {
            // Sign-extend the low byte of every qword: byte -> bits 63:56, then arithmetic >> 56
            // built from a logical shift and the sign mask (AVX2 has no vpsraq).
            self.shift_lane_immediate(VectorLane::D, 6, Xmm::X1.num(), 56)?;
            self.vex(
                VEX_PCMPGTQ,
                Xmm::X6.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.shift_lane_immediate(VectorLane::D, 2, Xmm::X1.num(), 56)?;
            self.shift_lane_immediate(VectorLane::D, 6, Xmm::X6.num(), 8)?;
            self.vex(
                VEX_POR,
                Xmm::X1.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X6.num()),
            )?;
            self.vex(
                VEX_PSUBQ,
                Xmm::X3.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.vex(
                VEX_PSLLVQ,
                Xmm::X4.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            if signed {
                // Logical right shift, then OR in the sign fill of the bits it cleared.
                self.vex(
                    VEX_PSRLVQ,
                    Xmm::X5.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
                self.vex(
                    VEX_PCMPGTQ,
                    Xmm::X6.num(),
                    Xmm::X2.num(),
                    VexRm::Reg(Xmm::X0.num()),
                )?;
                self.load_constant(Xmm::X7.num(), u128::from(64u64) * 0x1_0000_0000_0000_0001)?;
                self.load_constant(Xmm::X8.num(), u128::from(63u64) * 0x1_0000_0000_0000_0001)?;
                self.vex(
                    VEX_PSUBQ,
                    Xmm::X9.num(),
                    Xmm::X7.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
                self.vex(
                    VEX_PSLLVQ,
                    Xmm::X9.num(),
                    Xmm::X6.num(),
                    VexRm::Reg(Xmm::X9.num()),
                )?;
                self.vex(
                    VEX_PCMPGTQ,
                    Xmm::X10.num(),
                    Xmm::X3.num(),
                    VexRm::Reg(Xmm::X8.num()),
                )?;
                self.vex(
                    VEX_PANDN,
                    Xmm::X9.num(),
                    Xmm::X10.num(),
                    VexRm::Reg(Xmm::X9.num()),
                )?;
                self.vex(
                    VEX_PAND,
                    Xmm::X6.num(),
                    Xmm::X10.num(),
                    VexRm::Reg(Xmm::X6.num()),
                )?;
                self.vex(
                    VEX_POR,
                    Xmm::X9.num(),
                    Xmm::X9.num(),
                    VexRm::Reg(Xmm::X6.num()),
                )?;
                self.vex(
                    VEX_POR,
                    Xmm::X5.num(),
                    Xmm::X5.num(),
                    VexRm::Reg(Xmm::X9.num()),
                )?;
            } else {
                self.vex(
                    VEX_PSRLVQ,
                    Xmm::X5.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X3.num()),
                )?;
            }
            self.vex(
                VEX_PCMPGTQ,
                Xmm::X2.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
        }
        // result = (left & ~mask) | (right & mask), with mask = all ones where count < 0.
        self.vex(
            VEX_PANDN,
            Xmm::X4.num(),
            Xmm::X2.num(),
            VexRm::Reg(Xmm::X4.num()),
        )?;
        self.vex(
            VEX_PAND,
            Xmm::X5.num(),
            Xmm::X2.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(
            VEX_POR,
            Xmm::X0.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        if !q {
            self.zero_high_half(Xmm::X0.num())?;
        }
        self.store_wide(result, Xmm::X0)
    }

    fn emit_term(&mut self, block: BlockId, term: &Terminator) -> Result<(), BackendError> {
        match term {
            Terminator::Br { target, args, .. } => {
                self.emit_edge(args, *target)?;
                self.jump_to(*target)?;
            }
            Terminator::CondBr {
                cond,
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                // `taken` is the host condition under which the `then` edge runs.
                let (taken, not_taken) =
                    if let Some(fused) = self.hints.fused.get(block.index()).copied().flatten() {
                        self.emit_fused_test(&fused)?;
                        (host_cond(fused.cond), host_cond_inverted(fused.cond))
                    } else {
                        self.load_value(Reg::RAX, *cond)?;
                        self.asm.test_rr(Reg::RAX, Reg::RAX)?;
                        (Cond::Ne, Cond::E)
                    };
                // An edge without copies branches straight to its block.
                if self.edge_is_empty(then_args, *then_block)? {
                    let then_label = self.block_label(*then_block)?;
                    self.asm.jcc(taken, then_label)?;
                    self.emit_edge(else_args, *else_block)?;
                    self.jump_to(*else_block)?;
                } else if self.edge_is_empty(else_args, *else_block)? {
                    let else_label = self.block_label(*else_block)?;
                    self.asm.jcc(not_taken, else_label)?;
                    self.emit_edge(then_args, *then_block)?;
                    self.jump_to(*then_block)?;
                } else {
                    let else_label = self.asm.label();
                    self.asm.jcc(not_taken, else_label)?;
                    self.emit_edge(then_args, *then_block)?;
                    // Not the last jump of the terminator: it can never fall through.
                    let then_label = self.block_label(*then_block)?;
                    self.asm.jmp(then_label)?;
                    self.asm.bind(else_label)?;
                    self.emit_edge(else_args, *else_block)?;
                    self.jump_to(*else_block)?;
                }
            }
            Terminator::Unreachable { state } => {
                self.emit_exit(block, *state)?;
            }
            Terminator::Ret { values, state } => {
                if !values.is_empty() {
                    return Err(BackendError::Unsupported(format!("{block} returns values")));
                }
                self.emit_exit(block, *state)?;
            }
            Terminator::Call {
                target,
                args,
                next,
                next_args,
                state,
            } => {
                self.emit_helper_call(block, target, args, *next, next_args, *state)?;
            }
        }
        Ok(())
    }

    /// Sets the host flags for a fused branch: `cmp lhs, rhs` (or `add` for an addition) at the
    /// operand width. Clobbers RAX and RCX.
    fn emit_fused_test(&mut self, fused: &crate::fuse::FusedBranch) -> Result<(), BackendError> {
        let size = if fused.bits == 32 {
            Size::D32
        } else {
            Size::Q64
        };
        // A `cmp` reads its left operand in place; an `add` needs a scratch copy.
        let lhs_reg = match self.reg_home(fused.lhs) {
            Some(home) if fused.sub => home,
            _ => {
                self.load_value(Reg::RAX, fused.lhs)?;
                Reg::RAX
            }
        };
        let imm = self.constant(fused.rhs).and_then(|constant| {
            let extended = if fused.bits == 32 {
                constant as u32 as i32 as i64
            } else {
                constant as i64
            };
            (extended == extended as i32 as i64).then_some(extended)
        });
        let a = lhs_reg.with_size(size);
        match imm {
            Some(imm) if fused.sub => self.asm.alu_ri(AluOp::Cmp, a, imm)?,
            Some(imm) => self.asm.alu_ri(AluOp::Add, a, imm)?,
            None => {
                let rhs_reg = match self.reg_home(fused.rhs) {
                    Some(home) => home,
                    None => {
                        self.load_value(Reg::RCX, fused.rhs)?;
                        Reg::RCX
                    }
                };
                let b = rhs_reg.with_size(size);
                if fused.sub {
                    self.asm.cmp_rr(a, b)?;
                } else {
                    self.asm.add_rr(a, b)?;
                }
            }
        }
        Ok(())
    }

    /// Lower a `Terminator::Call` to the single-instruction step helper or the native SVE step.
    ///
    /// Helper id 0 is the interpreter trampoline and takes `(pc, word)`; id 1 is
    /// [`crate::sve::native_step`] and takes `(descriptor, word)`. Both return 0 for "executed"
    /// and 1 for "finish this instruction in T0", so the sequence below is shared.
    ///
    /// The region already committed every state write with `SetState`, so the call's state map
    /// is the all-home map: materialising it writes nothing and the helper reads `CpuState`
    /// directly. The sequence mirrors the block ABI's list of clobbers:
    ///
    /// * preserve `RDI` (state), `RSI` (guest base) and `R11` across the Rust call, and align
    ///   `RSP` to 16 bytes with the `mov r11, rsp; and rsp, -16` dance, because the body
    ///   otherwise never calls out and makes no alignment promise;
    /// * pass the first argument (pc for id 0, the descriptor for id 1) in `RDX` and the raw
    ///   word in `RCX`;
    /// * on success jump to the continuation block, which re-reads whatever state it needs with
    ///   `GetState` (the lifter clears its environment at the call);
    /// * on failure take the block's unbound dispatch exit, so the dispatcher re-executes that
    ///   one instruction in T0 and reports the architectural trap (or the exact FPCR result the
    ///   native fast path declined).
    ///
    /// Allocated SSA values live in callee-saved registers (the allocator hands out only
    /// RBX/R12-R15) or in frame slots addressed through RBP, and the helper preserves both, so
    /// nothing live has to be spilled by hand for the call.
    fn emit_helper_call(
        &mut self,
        block: BlockId,
        target: &CallTarget,
        args: &[ValueId],
        next: BlockId,
        next_args: &[ValueId],
        state: StateMapId,
    ) -> Result<(), BackendError> {
        let helper_id = match target {
            CallTarget::Helper { id } => *id,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "{block} calls guest code; only the single-instruction helper is supported"
                )));
            }
        };
        if !next_args.is_empty() {
            return Err(BackendError::MalformedIr(format!(
                "{block} passes {next_args:?} to the parameterless helper continuation {next}"
            )));
        }
        let first = self.constant_arg(block, args.first().copied())?;
        let word = self.constant_arg(block, args.get(1).copied())?;
        self.materialise_state_map(state)?;
        let next_label = self
            .block_labels
            .get(next.index())
            .copied()
            .ok_or_else(|| BackendError::MalformedIr(format!("no label for {next}")))?;
        let target = if helper_id == crate::sve::NATIVE_HELPER_ID {
            crate::sve::native_step as usize as u64
        } else {
            crate::helper::step_trampoline as usize as u64
        };
        self.asm.movabs(Reg::RAX, target)?;
        self.asm.mov_ri(Reg::RDX, first as i64)?;
        self.asm.mov_ri(Reg::RCX, word as i64)?;
        // Fifth argument: the page guard for a memory-touching helper, or null for the direct
        // identity copy. R8 is caller-saved and free in this sequence.
        match self.memory_guard {
            Some(guard) => self.asm.movabs(Reg::R8, guard)?,
            None => self.asm.xor_rr(Reg::R8, Reg::R8)?,
        }
        self.asm.mov_rr(Reg::R11, Reg::RSP)?;
        self.asm.alu_ri(AluOp::And, Reg::RSP, -16)?;
        self.asm.push_r(Reg::R11)?;
        self.asm.push_r(Reg::RDI)?;
        self.asm.push_r(Reg::RSI)?;
        self.asm.push_r(Reg::R11)?;
        if self.identity_base {
            // RSI may hold an allocated value; the helper's guest-base argument is zero.
            self.asm.xor_rr(Reg::ESI, Reg::ESI)?;
        }
        self.asm.call_r(Reg::RAX)?;
        self.asm.alu_ri(AluOp::Add, Reg::RSP, 8)?;
        self.asm.pop_r(Reg::RSI)?;
        self.asm.pop_r(Reg::RDI)?;
        self.asm.pop_r(Reg::R11)?;
        self.asm.mov_rr(Reg::RSP, Reg::R11)?;
        self.asm.test_rr(Reg::RAX, Reg::RAX)?;
        let trapped = self.asm.label();
        self.asm.jcc(Cond::Ne, trapped)?;
        self.asm.jmp(next_label)?;
        self.asm.bind(trapped)?;
        // Unbound dispatch exit: the dispatcher's no-PC fallback names this block's last guest
        // instruction, which is the one the helper just failed on.
        self.emit_exit(block, state)?;
        Ok(())
    }

    /// The `u64` value of a constant call argument.
    fn constant_arg(&self, _block: BlockId, value: Option<ValueId>) -> Result<u64, BackendError> {
        let value =
            value.ok_or_else(|| BackendError::MalformedIr("missing helper argument".into()))?;
        let inst = self
            .function
            .def_inst(value)
            .and_then(|inst| self.function.inst(inst))
            .ok_or_else(|| BackendError::MalformedIr("helper argument is not a value".into()))?;
        match inst.kind() {
            InstKind::Constant(Constant::Int(bits)) => Ok(bits as u64),
            other => Err(BackendError::MalformedIr(format!(
                "helper argument is {other:?}, not an integer constant"
            ))),
        }
    }

    fn jump_to(&mut self, target: BlockId) -> Result<(), BackendError> {
        if self.next_block == Some(target) {
            // The target is emitted right after this block: fall through.
            return Ok(());
        }
        let label = self.block_label(target)?;
        self.asm.jmp(label)?;
        Ok(())
    }

    fn block_label(&self, target: BlockId) -> Result<Label, BackendError> {
        self.block_labels
            .get(target.index())
            .copied()
            .ok_or_else(|| BackendError::MalformedIr(format!("no label for {target}")))
    }

    /// Emits the parallel copy that assigns an edge's arguments to the target block's
    /// parameters.
    ///
    /// Every value has exactly one home, so the copy is a list of "write destination home from
    /// source home" moves over a mix of registers and frame slots. Frame slots are per value and
    /// therefore never alias, so only register destinations need ordering: a move is ready when
    /// its destination is not still the source of another pending move, and when no move is ready
    /// the remaining moves form cycles, which are broken by parking one destination in
    /// [CYCLE_TEMP]. A source that is read by more than one move and lives in a register is first
    /// copied into a staging slot, so every register source has exactly one reader and the cycle
    /// break can use a single temporary.
    fn edge_moves(&self, args: &[ValueId], target: BlockId) -> Result<EdgeMoves, BackendError> {
        let params: Vec<ValueId> = self
            .function
            .block_params(target)
            .ok_or_else(|| BackendError::MalformedIr(format!("missing block {target}")))?
            .to_vec();
        if params.len() != args.len() {
            return Err(BackendError::MalformedIr(format!(
                "edge passes {} argument(s) to {target}, which expects {}",
                args.len(),
                params.len()
            )));
        }
        let mut moves: Vec<(Loc, Loc)> = Vec::new();
        let mut constant_moves: Vec<(Loc, u64)> = Vec::new();
        let mut state_moves: Vec<(Loc, StateKey)> = Vec::new();
        let mut wide_moves: Vec<(ValueId, ValueId)> = Vec::new();
        for (param, arg) in params.iter().zip(args.iter()) {
            if self.value_is_wide(*param) {
                // An i128 parameter is a pair of independent 8-byte units (low, then high), so
                // the parallel-copy machinery below sees two ordinary slot moves. Slots never
                // alias another value, so the pair stays contiguous and aligned.
                if self.value_slot(*param) != self.value_slot(*arg) {
                    wide_moves.push((*param, *arg));
                }
                continue;
            }
            let dst = self.loc(*param);
            if let Some(key) = self.hints.state_load.get(arg.index()).copied().flatten() {
                // A sunk get-state: read CpuState after the parallel copy (memory sources are
                // not touched by it).
                state_moves.push((dst, key));
                continue;
            }
            if let Some(constant) = self.constant(*arg) {
                // A constant has no live home to copy from; it is written after the parallel
                // copy, when every register source has been read.
                constant_moves.push((dst, constant));
                continue;
            }
            let src = self.loc(*arg);
            // The value is already in place: identical homes hold identical bits.
            if dst != src {
                moves.push((dst, src));
            }
        }
        Ok(EdgeMoves {
            moves,
            constant_moves,
            state_moves,
            wide_moves,
        })
    }

    /// Whether the edge passing `args` to `target` needs no code at all.
    fn edge_is_empty(&self, args: &[ValueId], target: BlockId) -> Result<bool, BackendError> {
        let edge = self.edge_moves(args, target)?;
        Ok(edge.moves.is_empty()
            && edge.constant_moves.is_empty()
            && edge.state_moves.is_empty()
            && edge.wide_moves.is_empty())
    }

    /// Emits the parallel copy that assigns an edge's arguments to the target block's
    /// parameters (see [Emitter::edge_moves] and [Emitter::emit_parallel_moves]).
    fn emit_edge(&mut self, args: &[ValueId], target: BlockId) -> Result<(), BackendError> {
        let EdgeMoves {
            moves,
            constant_moves,
            state_moves,
            wide_moves,
        } = self.edge_moves(args, target)?;
        // An i128 parameter is a 16-byte slot pair of its own (slots never alias another
        // value), so it is copied whole through XMM registers, independently of the other
        // moves. Every source is read before any destination is written: an argument may be
        // another parameter of the same block (a loop that swaps two V registers).
        let mut moves = moves;
        if wide_moves.len() <= WIDE_EDGE_XMMS.len() {
            for (index, (_, arg)) in wide_moves.iter().enumerate() {
                self.load_wide(WIDE_EDGE_XMMS[index], *arg)?;
            }
            for (index, (param, _)) in wide_moves.iter().enumerate() {
                self.store_wide(*param, WIDE_EDGE_XMMS[index])?;
            }
        } else {
            // Too many for the registers: the 8-byte unit copies of the parallel-move resolver.
            for (param, arg) in wide_moves {
                let dst = self.value_slot(param);
                let src = self.value_slot(arg);
                moves.push((Loc::Slot(dst), Loc::Slot(src)));
                moves.push((Loc::Slot(dst + 1), Loc::Slot(src + 1)));
            }
        }
        self.emit_parallel_moves(target, moves)?;
        for (dst, key) in state_moves {
            let src = match key {
                StateKey::Reg(reg) => Self::state_x_mem(reg),
                _ => Self::state_sp_mem(),
            };
            match dst {
                Loc::Register(reg) => self.asm.mov_rm(reg, &src)?,
                Loc::Slot(slot) => {
                    let mem = self.slot_mem(slot);
                    self.asm.mov_rm(SLOT_TEMP, &src)?;
                    self.asm.mov_mr(&mem, SLOT_TEMP)?;
                }
            }
        }
        for (dst, constant) in constant_moves {
            match dst {
                Loc::Register(reg) => self.asm.mov_ri(reg, constant as i64)?,
                Loc::Slot(slot) => {
                    let mem = self.slot_mem(slot);
                    self.asm.mov_ri(SLOT_TEMP, constant as i64)?;
                    self.asm.mov_mr(&mem, SLOT_TEMP)?;
                }
            }
        }
        Ok(())
    }

    /// Resolves one edge's parallel copy.
    fn emit_parallel_moves(
        &mut self,
        target: BlockId,
        mut moves: Vec<(Loc, Loc)>,
    ) -> Result<(), BackendError> {
        if moves.is_empty() {
            return Ok(());
        }

        // Count readers per source location.
        let mut counts: Vec<(Loc, usize)> = Vec::new();
        for (_, src) in &moves {
            match counts.iter_mut().find(|(loc, _)| loc == src) {
                Some((_, count)) => *count += 1,
                None => counts.push((*src, 1)),
            }
        }
        // Break multi-read register sources out through the staging area.
        let mut staged: Vec<(Loc, u32)> = Vec::new();
        let mut staged_count = 0usize;
        for pending in moves.iter_mut() {
            let src = pending.1;
            let Loc::Register(reg) = src else {
                continue;
            };
            if !counts.iter().any(|(loc, count)| *loc == src && *count > 1) {
                continue;
            }
            let slot = match staged.iter().find(|(loc, _)| *loc == src) {
                Some((_, slot)) => *slot,
                None => {
                    if staged_count >= self.stage_count {
                        return Err(BackendError::MalformedIr(format!(
                            "edge to {target} needs more staging slots than block parameters"
                        )));
                    }
                    let slot = self.stage_base + staged_count as u32;
                    staged_count += 1;
                    let mem = self.slot_mem(slot);
                    self.asm.mov_mr(&mem, reg)?;
                    staged.push((src, slot));
                    slot
                }
            };
            pending.1 = Loc::Slot(slot);
        }

        // Resolve the rest, never clobbering a source that a pending move still reads.
        let mut budget = moves.len() * 4 + 8;
        while !moves.is_empty() {
            if budget == 0 {
                return Err(BackendError::MalformedIr(format!(
                    "parallel copy for the edge to {target} did not converge"
                )));
            }
            budget -= 1;
            let ready = moves
                .iter()
                .position(|(dst, _)| !moves.iter().any(|(_, src)| src == dst));
            match ready {
                Some(index) => {
                    let (dst, src) = moves.remove(index);
                    self.emit_move(dst, src)?;
                }
                None => {
                    // A cycle: park the first destination's current value and redirect the copy
                    // that reads it. The parked move is then ready, and the chain it belongs to
                    // is emitted before another cycle can be broken.
                    let (dst, _) = moves[0];
                    match dst {
                        Loc::Register(reg) => self.asm.mov_rr(CYCLE_TEMP, reg)?,
                        Loc::Slot(slot) => {
                            let mem = self.slot_mem(slot);
                            self.asm.mov_rm(CYCLE_TEMP, &mem)?;
                        }
                    }
                    if let Some(index) = moves.iter().position(|(_, src)| *src == dst) {
                        moves[index].1 = Loc::Register(CYCLE_TEMP);
                    }
                }
            }
        }
        Ok(())
    }

    /// One edge move between two physical locations.
    fn emit_move(&mut self, dst: Loc, src: Loc) -> Result<(), BackendError> {
        match (dst, src) {
            (Loc::Register(dst), Loc::Register(src)) => {
                if dst != src {
                    self.asm.mov_rr(dst, src)?;
                }
            }
            (Loc::Register(dst), Loc::Slot(src)) => {
                let mem = self.slot_mem(src);
                self.asm.mov_rm(dst, &mem)?;
            }
            (Loc::Slot(dst), Loc::Register(src)) => {
                let mem = self.slot_mem(dst);
                self.asm.mov_mr(&mem, src)?;
            }
            (Loc::Slot(dst), Loc::Slot(src)) => {
                let from = self.slot_mem(src);
                self.asm.mov_rm(SLOT_TEMP, &from)?;
                let to = self.slot_mem(dst);
                self.asm.mov_mr(&to, SLOT_TEMP)?;
            }
        }
        Ok(())
    }

    fn emit_exit(&mut self, block: BlockId, state: StateMapId) -> Result<(), BackendError> {
        let offset = self.asm.len();
        let binding = self.bindings.get(block.index()).copied().flatten();
        let reason = binding
            .map(|binding| binding.reason)
            .unwrap_or(ExitReason::Dispatch);
        let target = binding.and_then(|binding| binding.target);
        self.materialise_state_map(state)?;
        let site = self.exits.len() as u32;
        let encoded = ((self.region_id as u64) << EXIT_REGION_SHIFT)
            | (((site as u64) & EXIT_SITE_MASK) << EXIT_SITE_SHIFT)
            | reason.as_u64();
        // Write the next guest PC, when this exit knows it. A register target is the
        // architectural value of a GPR at the exit: every guest state write is committed with
        // SetState, so CpuState already holds it. On a chained configuration the same value is
        // also the dispatch-table key, so it is parked in RDX across the probe.
        match target {
            None => {
                self.asm.movabs(Reg::RAX, encoded)?;
                self.emit_epilogue()?;
            }
            Some(ExitTarget::Pc(pc)) => {
                self.asm.movabs(Reg::RDX, pc)?;
                self.asm.mov_mr(&Self::state_pc_mem(), Reg::RDX)?;
                if let (Some(base), true, ExitReason::Dispatch) =
                    (self.chain_table, self.chain_direct, reason)
                {
                    self.emit_direct_chain_probe(base, pc)?;
                }
                self.asm.movabs(Reg::RAX, encoded)?;
                self.emit_epilogue()?;
            }
            Some(ExitTarget::Register(reg)) => {
                match self.hints.exit_target.get(block.index()).copied().flatten() {
                    // The block wrote the target itself: use the value, not a reload of the
                    // store that just committed it.
                    Some(value) => self.load_value(Reg::RDX, value)?,
                    None => self.asm.mov_rm(Reg::RDX, &Self::state_x_mem(reg))?,
                }
                self.asm.mov_mr(&Self::state_pc_mem(), Reg::RDX)?;
                if let Some(base) = self.chain_table {
                    self.emit_chain_probe(base, encoded)?;
                } else {
                    self.asm.movabs(Reg::RAX, encoded)?;
                    self.emit_epilogue()?;
                }
            }
        }
        self.exits.push(CompiledExit {
            block,
            state_map: Some(state),
            reason,
            pc: target.and_then(ExitTarget::pc),
            target_reg: target.and_then(ExitTarget::register),
            code_offset: offset,
            recovery: None,
        });
        Ok(())
    }

    /// Emits the dispatch-table probe at a direct exit whose constant target `pc` is in RDX.
    ///
    /// The slot is known at compile time, so the probe is a tag compare and an entry load. On a
    /// hit it restores the caller's stack and callee-saved registers and jumps into the target
    /// body; on a miss it falls through (with RDX still the target) so the caller emits the
    /// ordinary exit. The hit/miss counters are left alone: they describe indirect exits.
    fn emit_direct_chain_probe(&mut self, base: u64, pc: u64) -> Result<(), BackendError> {
        let miss = self.asm.label();
        let index = chain_index(pc) as i32;
        self.asm.movabs(Reg::R11, base)?;
        self.asm.alu_rm(
            AluOp::Cmp,
            Reg::RDX,
            &Mem::base_disp(Reg::R11, CHAIN_TAGS_OFF + 8 * index),
        )?;
        self.asm.jcc(Cond::Ne, miss)?;
        self.asm.mov_rm(
            Reg::RAX,
            &Mem::base_disp(Reg::R11, CHAIN_ENTRIES_OFF + 8 * index),
        )?;
        self.asm.test_rr(Reg::RAX, Reg::RAX)?;
        self.asm.jcc(Cond::E, miss)?;
        self.emit_frame_release()?;
        self.asm.jmp_r(Reg::RAX)?;
        self.asm.bind(miss)?;
        Ok(())
    }

    /// Emits the dispatch-table probe at an indirect exit whose computed target is in RDX.
    ///
    /// On a hit (full-PC tag match and a nonzero entry) it increments the hit counter, releases
    /// this region's frame, and jumps straight into the target region's chained entry. The target therefore runs with the same ABI state (RDI = CpuState,
    /// RSI = guest base), its own frame and exit/state-map semantics, and its eventual `ret`
    /// returns to the original caller of the first region. On a miss it increments the miss
    /// counter, sets RAX to the exit encoding, and falls through to the ordinary epilogue.
    fn emit_chain_probe(&mut self, base: u64, encoded: u64) -> Result<(), BackendError> {
        let miss = self.asm.label();
        self.asm.movabs(Reg::R11, base)?;
        self.asm.mov_rr(Reg::R10, Reg::RDX)?;
        self.asm
            .shift_r(AsmShiftOp::Shr, Reg::R10, ShiftCount::Imm(2))?;
        self.asm.imul_rri(Reg::R10, Reg::R10, CHAIN_MULTIPLIER)?;
        self.asm
            .alu_ri(AluOp::And, Reg::R10, CHAIN_TABLE_MASK as i64)?;
        let tags = Mem::base_disp(Reg::R11, CHAIN_TAGS_OFF).index(Reg::R10, 8)?;
        let entries = Mem::base_disp(Reg::R11, CHAIN_ENTRIES_OFF).index(Reg::R10, 8)?;
        // Exact 64-bit tag check: a hash collision can only miss, never mis-dispatch.
        self.asm.alu_rm(AluOp::Cmp, Reg::RDX, &tags)?;
        self.asm.jcc(Cond::Ne, miss)?;
        self.asm.mov_rm(Reg::RAX, &entries)?;
        self.asm.test_rr(Reg::RAX, Reg::RAX)?;
        self.asm.jcc(Cond::E, miss)?;
        self.asm.alu_mi(
            AluOp::Add,
            &Mem::base_disp(Reg::R11, CHAIN_HITS_OFF),
            1,
            Size::Q64,
        )?;
        self.emit_frame_release()?;
        self.asm.jmp_r(Reg::RAX)?;
        self.asm.bind(miss)?;
        self.asm.alu_mi(
            AluOp::Add,
            &Mem::base_disp(Reg::R11, CHAIN_MISSES_OFF),
            1,
            Size::Q64,
        )?;
        self.asm.movabs(Reg::RAX, encoded)?;
        self.emit_epilogue()?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Scalar floating point
// ---------------------------------------------------------------------------

/// VEX mandatory-prefix encoding for the `F2` prefix (the binary64 scalar forms).
const VEX_PP_F2: u8 = 3;
/// VEX mandatory-prefix encoding for "no prefix" (the scalar compares and bitwise forms).
const VEX_PP_NONE: u8 = 0;

/// `vmovd r/m32, xmm` (VEX.128.66.0F.W0 7E /r): the 4-byte store form.
const VEX_MOVD_TO_GPR: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x7E);
/// `vmovq r/m64, xmm` (VEX.128.66.0F.W1 7E /r): the 8-byte store form.
const VEX_MOVQ_TO_GPR: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, true, 0x7E);
/// `vucomiss` (VEX.128.0F.WIG 2E): quiet single compare.
const VEX_UCOMISS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_NONE, false, 0x2E);
/// `vcomiss` (VEX.128.0F.WIG 2F): signalling single compare.
const VEX_COMISS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_NONE, false, 0x2F);
/// `vucomisd` (VEX.128.66.0F.WIG 2E): quiet double compare.
const VEX_UCOMISD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x2E);
/// `vcomisd` (VEX.128.66.0F.WIG 2F): signalling double compare.
const VEX_COMISD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x2F);
/// `vandps` (VEX.128.0F 54): bitwise and, used to clear a sign bit.
const VEX_ANDPS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_NONE, false, 0x54);
/// `vorps` (VEX.128.0F 56): bitwise or.
const VEX_ORPS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_NONE, false, 0x56);
/// `vxorps` (VEX.128.0F 57): bitwise exclusive or, used to flip a sign bit.
const VEX_XORPS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_NONE, false, 0x57);
/// `vmovdqa` (VEX.128.66.0F.WIG 6F): register-to-register move of a whole XMM register.
const VEX_MOVDQA: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x6F);
/// `vcvtss2sd` (VEX.128.F3.0F 5A).
const VEX_CVTSS2SD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_F3, false, 0x5A);
/// `vcvtsd2ss` (VEX.128.F2.0F 5A).
const VEX_CVTSD2SS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_F2, false, 0x5A);
/// `vcvtph2ps` (VEX.128.66.0F38.W0 13): four binary16 lanes to four binary32 lanes.
///
/// F16C is part of the x86-64-v3 baseline (see the module docs), so this needs no run-time
/// feature probe. The conversion is exact for every binary16 value, including subnormals,
/// and a NaN keeps its sign, takes the quiet bit and moves its payload into the high
/// fraction bits, which is exactly the architecture's widening conversion.
const VEX_CVTPH2PS: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x13);
/// `vcvtps2ph` with `imm8 = 0` (VEX.128.66.0F3A.W0 1D /r ib): four binary32 lanes to four
/// binary16 lanes, round to nearest ties to even.
///
/// The immediate selects round-to-nearest explicitly rather than the host MXCSR, and the
/// instruction is correctly rounded over the whole binary16 range: subnormal results are
/// produced as subnormals and an overflowing value becomes an infinity. A NaN keeps its
/// sign, takes the quiet bit and the high payload bits, which is the A64 `FCVT Hd, Sn`
/// and `BFCVT` rule.
const VEX_CVTPS2PH: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, false, 0x1D);

/// The scalar arithmetic form of a binary operation, or `None` for the min/max forms, which
/// have their own lowering because AArch64's NaN and zero-sign rules differ from the host's.
const fn fp_arith_form(op: FpBinaryOp, double: bool) -> Option<Vex128> {
    let pp = if double { VEX_PP_F2 } else { VEX_PP_F3 };
    let opcode = match op {
        FpBinaryOp::Add => 0x58,
        FpBinaryOp::Sub => 0x5C,
        FpBinaryOp::Mul | FpBinaryOp::MulX => 0x59,
        FpBinaryOp::Div => 0x5E,
        FpBinaryOp::Min | FpBinaryOp::MinNum => 0x5D,
        FpBinaryOp::Max | FpBinaryOp::MaxNum => 0x5F,
    };
    Some(Vex128::new(VEX_MAP_0F, pp, false, opcode))
}

/// `vsqrtsd`/`vsqrtss` (opcode 51).
const fn fp_sqrt_form(double: bool) -> Vex128 {
    let pp = if double { VEX_PP_F2 } else { VEX_PP_F3 };
    Vex128::new(VEX_MAP_0F, pp, false, 0x51)
}

/// `vcvtsi2sd`/`vcvtsi2ss` (opcode 2A): `W` is the source integer width.
const fn fp_from_int_form(double: bool, wide: bool) -> Vex128 {
    let pp = if double { VEX_PP_F2 } else { VEX_PP_F3 };
    Vex128::new(VEX_MAP_0F, pp, wide, 0x2A)
}

/// `vcvttsd2si`/`vcvttss2si` (opcode 2C, truncating): `W` is the destination width.
const fn fp_to_int_form(double: bool, wide: bool) -> Vex128 {
    let pp = if double { VEX_PP_F2 } else { VEX_PP_F3 };
    Vex128::new(VEX_MAP_0F, pp, wide, 0x2C)
}

/// `vfmadd231sd`/`vfmadd231ss` (VEX.128.66.0F38.W1/W0 B8).
const fn fp_fma_form(double: bool) -> Vex128 {
    Vex128::new(VEX_MAP_0F38, VEX_PP_66, double, 0xB8)
}

/// The sign bit of one lane of a floating-point format.
const fn fp_sign_bit(ty: Type) -> u64 {
    match ty.float_bits() {
        Some(16) => 0x8000,
        Some(32) => 0x8000_0000,
        _ => 0x8000_0000_0000_0000,
    }
}

/// The AArch64 default NaN of one lane of a floating-point format (positive and quiet).
const fn default_nan_bits(ty: Type) -> u64 {
    match ty.float_bits() {
        Some(16) => 0x7e00,
        Some(32) => 0x7fc0_0000,
        _ => 0x7ff8_0000_0000_0000,
    }
}

/// The quiet bit of one lane of a floating-point format.
const fn fp_quiet_bit(ty: Type) -> u64 {
    match ty.float_bits() {
        Some(16) => 0x0200,
        Some(32) => 0x0040_0000,
        _ => 0x0008_0000_0000_0000,
    }
}

impl Emitter<'_> {
    /// The floating-point type of a value.
    fn fp_type(&self, value: ValueId) -> Result<Type, BackendError> {
        let ty = self
            .function
            .value_type(value)
            .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
        if ty.is_float() {
            Ok(ty)
        } else {
            Err(BackendError::MalformedIr(format!(
                "{value} is {ty}, not a floating-point value"
            )))
        }
    }

    /// Loads a floating-point value's slot into `xmm`.
    ///
    /// The slot holds the raw bit pattern: 4 bytes for `f32` (the upper half is never read) and
    /// 8 bytes for `f64`. Both forms zero bits 127:32 of the destination, so the upper lanes of
    /// the XMM register are always clean.
    fn fp_load(&mut self, xmm: u8, value: ValueId) -> Result<(), BackendError> {
        if let Some(home) = self.fp_xmm(value) {
            // `vmovq` keeps the low 64 bits and zeroes the rest, like the slot load.
            return self.vex(VEX_MOVQ_ZERO_HIGH, xmm, 0, VexRm::Reg(home));
        }
        let ty = self.fp_type(value)?;
        // Binary16 shares the 4-byte `movd` form with binary32: only bits 15:0 are meaningful,
        // and every reader of a half value reads no further (the slot itself is 8 bytes).
        let form = if matches!(ty.float_bits(), Some(16 | 32)) {
            VEX_MOVD_FROM_GPR
        } else {
            VEX_MOVQ_FROM_GPR
        };
        let mem = self.value_mem(value);
        self.vex(form, xmm, 0, VexRm::Mem(mem))
    }

    /// Stores `xmm`'s low lane into a floating-point value's slot.
    fn fp_store(&mut self, value: ValueId, xmm: u8) -> Result<(), BackendError> {
        if let Some(home) = self.fp_xmm(value) {
            return self.vex(VEX_MOVQ_ZERO_HIGH, home, 0, VexRm::Reg(xmm));
        }
        let ty = self.fp_type(value)?;
        let form = if matches!(ty.float_bits(), Some(16 | 32)) {
            VEX_MOVD_TO_GPR
        } else {
            VEX_MOVQ_TO_GPR
        };
        let mem = self.value_mem(value);
        self.vex(form, xmm, 0, VexRm::Mem(mem))
    }

    /// Materialises the raw bit pattern `bits` of format `ty` in `xmm`'s low lane.
    fn fp_imm(&mut self, xmm: u8, ty: Type, bits: u64) -> Result<(), BackendError> {
        self.asm.movabs(Reg::RAX, bits)?;
        let form = if matches!(ty.float_bits(), Some(16 | 32)) {
            VEX_MOVD_FROM_GPR
        } else {
            VEX_MOVQ_FROM_GPR
        };
        self.vex(form, xmm, 0, VexRm::Reg(Reg::RAX.num()))
    }

    /// Flips the sign bit of `xmm`'s low lane (the A64 `FNEG` of an operand, which is also
    /// what a negated FMA operand is).
    fn fp_negate(&mut self, xmm: u8, ty: Type) -> Result<(), BackendError> {
        self.fp_imm(Xmm::X4.num(), ty, fp_sign_bit(ty))?;
        self.vex(VEX_XORPS, xmm, xmm, VexRm::Reg(Xmm::X4.num()))
    }

    fn emit_fp_unary(
        &mut self,
        op: FpUnaryOp,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let ty = self.fp_type(value)?;
        if ty.float_bits() == Some(16) {
            return self.emit_fp_unary_half(op, value, result);
        }
        self.fp_load(Xmm::X0.num(), value)?;
        match op {
            FpUnaryOp::Abs => {
                let mask = !fp_sign_bit(ty);
                self.fp_imm(Xmm::X1.num(), ty, mask)?;
                self.vex(
                    VEX_ANDPS,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
            }
            FpUnaryOp::Neg => {
                self.fp_imm(Xmm::X1.num(), ty, fp_sign_bit(ty))?;
                self.vex(
                    VEX_XORPS,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
            }
            FpUnaryOp::Sqrt => {
                self.fp_load(Xmm::X1.num(), value)?;
                // `vsqrtsd` is a two-operand form: `vvvv` carries the bits the scalar result
                // does not overwrite, so it is encoded as `1111b` (our `src1 = 0`).
                let form = fp_sqrt_form(ty.float_bits() == Some(64));
                self.vex(form, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
                self.fp_nan_fix(ty, &[Xmm::X1.num()])?;
            }
            FpUnaryOp::RoundN
            | FpUnaryOp::RoundP
            | FpUnaryOp::RoundM
            | FpUnaryOp::RoundZ
            | FpUnaryOp::RoundA
            | FpUnaryOp::RoundX
            | FpUnaryOp::RoundI => {
                // The scalar form is the same lane computation as the packed one; the upper
                // lanes of a scalar load are already zero and the store keeps only the low
                // lane, so one implementation serves both.
                let lane_bits = ty.float_bits().unwrap_or(32);
                self.emit_fp_round(op, lane_bits, 1, self.rounding_raises_inexact(result))?;
            }
            FpUnaryOp::Recpx => {
                let lane_bits = ty.float_bits().unwrap_or(32);
                self.emit_fp_recpx(lane_bits, 1)?;
            }
            FpUnaryOp::Recpe | FpUnaryOp::Rsqrte => {
                let lane_bits = ty.float_bits().unwrap_or(32);
                self.emit_fp_estimate(op, lane_bits, 1)?;
            }
        }
        self.fp_store(result, Xmm::X0.num())
    }

    /// How the rounding defining `value` is used (see [Emitter::emit_fp_round]).
    fn rounding_raises_inexact(&self, value: ValueId) -> RoundUse {
        self.conversion_rounds
            .get(value.index())
            .copied()
            .unwrap_or(RoundUse::Result)
    }

    /// Rounds the lanes already in xmm0 to integral values (`FRINT*`).
    ///
    /// The guest FPCR guard fixes the architecture's rounding mode to round-to-nearest
    /// ties-to-even, so `FRINTX` and `FRINTI` have the same numeric result as `FRINTN`. Only
    /// `FRINTX` raises Inexact, so every other form suppresses the host precision exception -
    /// unless `usage` says the rounding is the first half of an `FCVTN*`/`FCVTP*`/`FCVTM*`/
    /// `FCVTA*` conversion, whose Inexact is the rounding's for every lane the conversion
    /// does not saturate. For a signed conversion every saturating lane is already integral,
    /// so the rounding raises Inexact directly; for an unsigned one a negative lane that
    /// rounds to -1 or below saturates with Invalid Operation alone, so the Inexact comes from
    /// a second, truncating rounding of only the lanes that round above -1. `FRINTA` has no
    /// host rounding mode (nearest ties away), so it is built from truncation, the exact
    /// fractional part and a signed 1.0-or-0.0 adjustment.
    fn emit_fp_round(
        &mut self,
        op: FpUnaryOp,
        lane_bits: u16,
        lanes: u8,
        usage: RoundUse,
    ) -> Result<(), BackendError> {
        let double = lane_bits == 64;
        // ROUNDPS/ROUNDPD imm8 bit 3 suppresses the precision exception.
        let quiet = if usage == RoundUse::Signed || op == FpUnaryOp::RoundX {
            0x00
        } else {
            0x08
        };
        self.vex(VEX_MOVDQA, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        match op {
            FpUnaryOp::RoundN | FpUnaryOp::RoundX | FpUnaryOp::RoundI => {
                let imm = quiet; // rounding control 0b00: nearest, ties to even
                self.fp_round_lanes(double, Xmm::X0.num(), Xmm::X0.num(), imm)?;
            }
            FpUnaryOp::RoundP => {
                self.fp_round_lanes(double, Xmm::X0.num(), Xmm::X0.num(), 0x02 | quiet)?;
            }
            FpUnaryOp::RoundM => {
                self.fp_round_lanes(double, Xmm::X0.num(), Xmm::X0.num(), 0x01 | quiet)?;
            }
            FpUnaryOp::RoundZ => {
                self.fp_round_lanes(double, Xmm::X0.num(), Xmm::X0.num(), 0x03 | quiet)?;
            }
            FpUnaryOp::RoundA => {
                // X2 = trunc(x), X3 = |x| - trunc(|x|) = |frac|, X4 = |frac| >= 0.5. The
                // fraction is taken of |x| with the infinite and NaN lanes zeroed (a quiet
                // compare picks the finite ones), so infinity - infinity cannot raise Invalid
                // Operation.
                self.fp_round_lanes(double, Xmm::X2.num(), Xmm::X0.num(), 0x03 | quiet)?;
                self.load_constant(Xmm::X6.num(), fp_vector_abs_mask(double))?;
                self.vex(
                    VEX_PAND,
                    Xmm::X5.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X6.num()),
                )?;
                self.load_constant(
                    Xmm::X7.num(),
                    splat_lane(
                        if double {
                            0x7ff0_0000_0000_0000
                        } else {
                            0x7f80_0000
                        },
                        double,
                    ),
                )?;
                self.vex_imm(
                    fp_vec_form(double, 0xC2),
                    Xmm::X7.num(),
                    Xmm::X5.num(),
                    VexRm::Reg(Xmm::X7.num()),
                    Some(CMP_LT_OQ),
                )?;
                self.vex(
                    VEX_PAND,
                    Xmm::X5.num(),
                    Xmm::X5.num(),
                    VexRm::Reg(Xmm::X7.num()),
                )?;
                self.fp_round_lanes(double, Xmm::X3.num(), Xmm::X5.num(), 0x0b)?;
                self.fp_arith_lanes(double, 0x5C, Xmm::X3.num(), Xmm::X5.num(), Xmm::X3.num())?;
                self.load_constant(
                    Xmm::X6.num(),
                    splat_lane(
                        if double {
                            0x3fe0_0000_0000_0000
                        } else {
                            0x3f00_0000
                        },
                        double,
                    ),
                )?;
                // A quiet compare: a NaN lane must not raise Invalid Operation here.
                self.vex_imm(
                    fp_vec_form(double, 0xC2),
                    Xmm::X4.num(),
                    Xmm::X3.num(),
                    VexRm::Reg(Xmm::X6.num()),
                    Some(CMP_GE_OQ),
                )?;
                // X6 = sign(x) | (1.0 where |frac| >= 0.5, else 0.0); the result is
                // trunc(x) + X6. Adding a signed zero keeps trunc(x) (and its zero sign)
                // exactly, and a lane with |frac| >= 0.5 is below 2^52 (2^23), where adding
                // one is exact, so the sum raises nothing but the conversion's own Inexact.
                self.load_constant(
                    Xmm::X7.num(),
                    splat_lane(
                        if double {
                            1.0f64.to_bits()
                        } else {
                            u64::from(1.0f32.to_bits())
                        },
                        double,
                    ),
                )?;
                self.vex(
                    VEX_PAND,
                    Xmm::X4.num(),
                    Xmm::X4.num(),
                    VexRm::Reg(Xmm::X7.num()),
                )?;
                self.load_constant(Xmm::X6.num(), fp_vector_sign_mask(double))?;
                self.vex(
                    VEX_PAND,
                    Xmm::X6.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X6.num()),
                )?;
                self.vex(
                    VEX_POR,
                    Xmm::X6.num(),
                    Xmm::X6.num(),
                    VexRm::Reg(Xmm::X4.num()),
                )?;
                self.fp_arith_lanes(double, 0x58, Xmm::X0.num(), Xmm::X2.num(), Xmm::X6.num())?;
            }
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "floating-point rounding {}",
                    op.name()
                )));
            }
        }
        if usage == RoundUse::Unsigned {
            // Inexact for the lanes that round above -1 (a quiet compare: NaN lanes drop out).
            let minus_one = if double {
                (-1.0f64).to_bits()
            } else {
                u64::from((-1.0f32).to_bits())
            };
            self.load_constant(Xmm::X2.num(), splat_lane(minus_one, double))?;
            self.vex_imm(
                fp_vec_form(double, 0xC2),
                Xmm::X3.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X2.num()),
                Some(CMP_GT_OQ),
            )?;
            self.vex(
                VEX_PAND,
                Xmm::X3.num(),
                Xmm::X3.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.fp_round_lanes(double, Xmm::X3.num(), Xmm::X3.num(), 0x03)?;
        }
        self.fp_vector_nan_fix(double, Xmm::X0.num(), &[Xmm::X1.num()])?;
        self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X0.num())
    }

    /// `FRECPX`: sign-preserving inversion of the exponent field, with a zero/denormal
    /// operand mapping to the largest normal exponent and an infinity to a zero. The fractional part is
    /// always zero; a NaN is quietened by the caller's NaN fixup.
    fn emit_fp_recpx(&mut self, lane_bits: u16, lanes: u8) -> Result<(), BackendError> {
        let double = lane_bits == 64;
        let mant_bits: u64 = if double { 52 } else { 23 };
        let exp_bits: u64 = if double { 11 } else { 8 };
        // The exponent field as a value (0xff / 0x7ff) and in place (0x7f800000 / 0x7ff0...).
        let exp_value_mask: u128 = splat_lane((1u64 << exp_bits) - 1, double);
        // A zero or denormal operand produces the largest normal exponent, not infinity.
        let max_exp: u128 = if double {
            splat_lane(0x7fe0_0000_0000_0000, true)
        } else {
            splat_lane(0x7f00_0000, false)
        };
        let all_ones: u128 = if double {
            u128::from(u64::MAX) | (u128::from(u64::MAX) << 64)
        } else {
            splat_lane(u64::from(u32::MAX), false)
        };
        self.vex(VEX_MOVDQA, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        // X2 = sign; X4 = exponent value.
        self.load_constant(Xmm::X2.num(), fp_vector_sign_mask(double))?;
        self.vex(
            VEX_PAND,
            Xmm::X2.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.load_constant(Xmm::X3.num(), splat_lane(mant_bits, double))?;
        self.vex(
            if double { VEX_PSRLVQ } else { VEX_PSRLVD },
            Xmm::X4.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.load_constant(Xmm::X3.num(), exp_value_mask)?;
        self.vex(
            VEX_PAND,
            Xmm::X4.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        // X5 = (exponent == 0).
        self.vex_zero(Xmm::X3.num())?;
        self.vex(
            if double { VEX_PCMPEQQ } else { VEX_PCMPEQD },
            Xmm::X5.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        // X6 = sign | ((~exponent & value_mask) << mant).
        self.load_constant(Xmm::X3.num(), all_ones)?;
        self.vex(
            VEX_PXOR,
            Xmm::X6.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.load_constant(Xmm::X3.num(), exp_value_mask)?;
        self.vex(
            VEX_PAND,
            Xmm::X6.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.load_constant(Xmm::X3.num(), splat_lane(mant_bits, double))?;
        self.vex(
            if double { VEX_PSLLVQ } else { VEX_PSLLVD },
            Xmm::X6.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.vex(
            VEX_POR,
            Xmm::X6.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        // X7 = sign | largest normal exponent for the zero/denormal case.
        self.load_constant(Xmm::X7.num(), max_exp)?;
        self.vex(
            VEX_POR,
            Xmm::X7.num(),
            Xmm::X7.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.vex(
            VEX_PAND,
            Xmm::X7.num(),
            Xmm::X7.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(
            VEX_PANDN,
            Xmm::X5.num(),
            Xmm::X5.num(),
            VexRm::Reg(Xmm::X6.num()),
        )?;
        self.vex(
            VEX_POR,
            Xmm::X0.num(),
            Xmm::X7.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        // The exponent inversion maps a NaN to a number, so the source NaN lanes must be
        // selected back before the NaN fixup can quieten them.
        self.fp_vector_nan_mask(double, Xmm::X8.num(), Xmm::X1.num())?;
        self.fp_vector_blend(Xmm::X0.num(), Xmm::X0.num(), Xmm::X1.num(), Xmm::X8.num())?;
        self.fp_vector_nan_fix(double, Xmm::X0.num(), &[Xmm::X1.num()])?;
        self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X0.num())
    }

    /// `FRECPE`/`FRSQRTE`: the per-lane architected estimate.
    ///
    /// The estimate is a table function of the normalised mantissa and the exponent, not a
    /// correctly rounded reciprocal, so the host `rcpps`/`rsqrtps` approximations cannot be
    /// used. Each active lane is extracted into a GPR and evaluated with the exact
    /// `RecipEstimate`/`RecipSqrtEstimate` integer arithmetic from the architecture; the
    /// estimate forms are rare enough that the lane-serial GPR path is the right trade.
    fn emit_fp_estimate(
        &mut self,
        op: FpUnaryOp,
        lane_bits: u16,
        lanes: u8,
    ) -> Result<(), BackendError> {
        let double = lane_bits == 64;
        for lane in 0..lanes {
            if double {
                self.vex_imm(
                    VEX_PEXTRQ,
                    Reg::RAX.num(),
                    0,
                    VexRm::Reg(Xmm::X0.num()),
                    Some(lane),
                )?;
            } else {
                self.vex_imm(
                    VEX_PEXTRD,
                    Reg::EAX.num(),
                    0,
                    VexRm::Reg(Xmm::X0.num()),
                    Some(lane),
                )?;
            }
            match op {
                FpUnaryOp::Recpe => self.emit_recpe_lane(double)?,
                FpUnaryOp::Rsqrte => self.emit_rsqrte_lane(double)?,
                _ => {
                    return Err(BackendError::Unsupported(format!(
                        "floating-point estimate {}",
                        op.name()
                    )));
                }
            }
            if double {
                self.vex_imm(
                    VEX_PINSRQ,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Reg::RAX.num()),
                    Some(lane),
                )?;
            } else {
                self.vex_imm(
                    VEX_PINSRD,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Reg::EAX.num()),
                    Some(lane),
                )?;
            }
        }
        self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X0.num())
    }

    /// One lane of FRECPE: input in RAX, result in RAX.
    fn emit_recpe_lane(&mut self, double: bool) -> Result<(), BackendError> {
        let frac_bits: u8 = if double { 52 } else { 23 };
        let exp_bits: u8 = if double { 11 } else { 8 };
        let exp_max: u64 = (1u64 << exp_bits) - 1;
        let frac_mask: u64 = (1u64 << frac_bits) - 1;
        let quiet: u64 = 1u64 << (frac_bits - 1);
        let sign_mask: u64 = 1u64 << (frac_bits + exp_bits);
        let inf: u64 = exp_max << frac_bits;
        let base: u64 = if double { 2045 } else { 253 };
        let scale_bits: u8 = 52 - frac_bits;
        let mask52: u64 = (1u64 << 52) - 1;
        let not_special = self.asm.label();
        let nan = self.asm.label();
        let normal = self.asm.label();
        let sub_high = self.asm.label();
        let scaled = self.asm.label();
        let check_neg = self.asm.label();
        let pack = self.asm.label();
        let done = self.asm.label();

        // R8 = sign, R9 = exponent field, R10 = fraction.
        self.asm.mov_rr(Reg::R8, Reg::RAX)?;
        self.asm.movabs(Reg::R11, sign_mask)?;
        self.asm.and_rr(Reg::R8, Reg::R11)?;
        self.asm.mov_rr(Reg::R9, Reg::RAX)?;
        self.asm.shr_r(Reg::R9, ShiftCount::Imm(frac_bits))?;
        self.asm.movabs(Reg::R11, exp_max)?;
        self.asm.and_rr(Reg::R9, Reg::R11)?;
        self.asm.mov_rr(Reg::R10, Reg::RAX)?;
        self.asm.movabs(Reg::R11, frac_mask)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;

        self.asm.cmp_ri(Reg::R9, exp_max as i64)?;
        self.asm.jcc(Cond::Ne, not_special)?;
        self.asm.test_rr(Reg::R10, Reg::R10)?;
        self.asm.jcc(Cond::Ne, nan)?;
        // Infinity inverts to a signed zero.
        self.asm.mov_rr(Reg::RAX, Reg::R8)?;
        self.asm.jmp(done)?;
        self.asm.bind(nan)?;
        // A signalling NaN raises Invalid Operation.
        let quiet_nan = self.asm.label();
        self.asm.movabs(Reg::R11, quiet)?;
        self.asm.test_rr(Reg::R10, Reg::R11)?;
        self.asm.jcc(Cond::Ne, quiet_nan)?;
        self.raise_fpsr(FPSR_IOC)?;
        self.asm.bind(quiet_nan)?;
        self.asm.or_rr(Reg::RAX, Reg::R11)?;
        self.asm.jmp(done)?;

        self.asm.bind(not_special)?;
        self.asm.test_rr(Reg::R9, Reg::R9)?;
        self.asm.jcc(Cond::Ne, normal)?;
        self.asm.test_rr(Reg::R10, Reg::R10)?;
        let zero_or_tiny = self.asm.label();
        self.asm.jcc(Cond::E, zero_or_tiny)?;
        // A subnormal below 2^-(bias+2) overflows the estimate to an infinity.
        self.asm.movabs(Reg::R11, 1u64 << (frac_bits - 2))?;
        self.asm.cmp_rr(Reg::R10, Reg::R11)?;
        self.asm.jcc(Cond::B, zero_or_tiny)?;
        // Normalise the subnormal's fraction into the 52-bit window.
        if scale_bits > 0 {
            self.asm.shl_r(Reg::R10, ShiftCount::Imm(scale_bits))?;
        }
        self.asm.movabs(Reg::R11, 1u64 << 51)?;
        self.asm.test_rr(Reg::R10, Reg::R11)?;
        self.asm.jcc(Cond::Ne, sub_high)?;
        self.asm.mov_ri(Reg::R9, -1)?;
        self.asm.shl_r(Reg::R10, ShiftCount::Imm(2))?;
        self.asm.movabs(Reg::R11, mask52)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;
        self.asm.jmp(scaled)?;
        self.asm.bind(sub_high)?;
        self.asm.mov_ri(Reg::R9, 0)?;
        self.asm.shl_r(Reg::R10, ShiftCount::Imm(1))?;
        self.asm.movabs(Reg::R11, mask52)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;
        self.asm.jmp(scaled)?;

        // A zero raises Divide by Zero; a nonzero subnormal whose reciprocal overflows
        // raises Overflow and Inexact.
        self.asm.bind(zero_or_tiny)?;
        let flagged = self.asm.label();
        let tiny = self.asm.label();
        self.asm.test_rr(Reg::R10, Reg::R10)?;
        self.asm.jcc(Cond::Ne, tiny)?;
        self.raise_fpsr(FPSR_DZC)?;
        self.asm.jmp(flagged)?;
        self.asm.bind(tiny)?;
        self.raise_fpsr(FPSR_OFC | FPSR_IXC)?;
        self.asm.bind(flagged)?;
        self.asm.mov_rr(Reg::RAX, Reg::R8)?;
        self.asm.movabs(Reg::R11, inf)?;
        self.asm.or_rr(Reg::RAX, Reg::R11)?;
        self.asm.jmp(done)?;

        self.asm.bind(normal)?;
        self.asm.mov_rr(Reg::R10, Reg::RAX)?;
        self.asm.movabs(Reg::R11, frac_mask)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;
        if scale_bits > 0 {
            self.asm.shl_r(Reg::R10, ShiftCount::Imm(scale_bits))?;
        }

        self.asm.bind(scaled)?;
        // scaled = 256 + (fraction >> 44).
        self.asm.shr_r(Reg::R10, ShiftCount::Imm(44))?;
        self.asm.add_ri(Reg::R10, 256)?;
        // estimate = ((2^19 / (2 * scaled + 1)) + 1) / 2.
        self.asm.mov_rr(Reg::RCX, Reg::R10)?;
        self.asm.shl_r(Reg::RCX, ShiftCount::Imm(1))?;
        self.asm.add_ri(Reg::RCX, 1)?;
        self.asm.mov_ri(Reg::RAX, 1 << 19)?;
        self.asm.xor_rr(Reg::RDX, Reg::RDX)?;
        self.asm.div_r(Reg::RCX)?;
        self.asm.add_ri(Reg::RAX, 1)?;
        self.asm.shr_r(Reg::RAX, ShiftCount::Imm(1))?;
        // RCX = result exponent.
        self.asm.mov_ri(Reg::RCX, base as i64)?;
        self.asm.sub_rr(Reg::RCX, Reg::R9)?;
        self.asm.movabs(Reg::R11, 0xff)?;
        self.asm.and_rr(Reg::RAX, Reg::R11)?;
        self.asm.shl_r(Reg::RAX, ShiftCount::Imm(44))?;
        self.asm.test_rr(Reg::RCX, Reg::RCX)?;
        self.asm.jcc(Cond::Ne, check_neg)?;
        self.asm.shr_r(Reg::RAX, ShiftCount::Imm(1))?;
        self.asm.movabs(Reg::R11, 1u64 << 51)?;
        self.asm.or_rr(Reg::RAX, Reg::R11)?;
        self.asm.jmp(pack)?;
        self.asm.bind(check_neg)?;
        self.asm.cmp_ri(Reg::RCX, -1)?;
        self.asm.jcc(Cond::Ne, pack)?;
        self.asm.shr_r(Reg::RAX, ShiftCount::Imm(2))?;
        self.asm.movabs(Reg::R11, 1u64 << 50)?;
        self.asm.or_rr(Reg::RAX, Reg::R11)?;
        self.asm.mov_ri(Reg::RCX, 0)?;

        self.asm.bind(pack)?;
        self.asm.shr_r(Reg::RAX, ShiftCount::Imm(52 - frac_bits))?;
        self.asm.mov_rr(Reg::R11, Reg::RCX)?;
        self.asm.movabs(Reg::RDX, exp_max)?;
        self.asm.and_rr(Reg::R11, Reg::RDX)?;
        self.asm.shl_r(Reg::R11, ShiftCount::Imm(frac_bits))?;
        self.asm.or_rr(Reg::RAX, Reg::R11)?;
        self.asm.or_rr(Reg::RAX, Reg::R8)?;
        self.asm.bind(done)?;
        Ok(())
    }

    /// One lane of FRSQRTE: input in RAX, result in RAX.
    fn emit_rsqrte_lane(&mut self, double: bool) -> Result<(), BackendError> {
        let frac_bits: u8 = if double { 52 } else { 23 };
        let exp_bits: u8 = if double { 11 } else { 8 };
        let exp_max: u64 = (1u64 << exp_bits) - 1;
        let frac_mask: u64 = (1u64 << frac_bits) - 1;
        let sign_mask: u64 = 1u64 << (frac_bits + exp_bits);
        let inf: u64 = exp_max << frac_bits;
        let default_nan: u64 = if double {
            0x7ff8_0000_0000_0000
        } else {
            0x7fc0_0000
        };
        let base: u64 = if double { 3068 } else { 380 };
        let scale_bits: u8 = 52 - frac_bits;
        let mask52: u64 = (1u64 << 52) - 1;
        let not_special = self.asm.label();
        let not_zero = self.asm.label();
        let subnormal = self.asm.label();
        let sub_loop = self.asm.label();
        let sub_done = self.asm.label();
        let odd = self.asm.label();
        let have_scaled = self.asm.label();
        let a_ready = self.asm.label();
        let est_loop = self.asm.label();
        let est_done = self.asm.label();
        let default_nan_label = self.asm.label();
        let inf_case = self.asm.label();
        let pack = self.asm.label();
        let done = self.asm.label();

        self.asm.mov_rr(Reg::R8, Reg::RAX)?;
        self.asm.movabs(Reg::R11, sign_mask)?;
        self.asm.and_rr(Reg::R8, Reg::R11)?;
        self.asm.mov_rr(Reg::R9, Reg::RAX)?;
        self.asm.shr_r(Reg::R9, ShiftCount::Imm(frac_bits))?;
        self.asm.movabs(Reg::R11, exp_max)?;
        self.asm.and_rr(Reg::R9, Reg::R11)?;
        self.asm.mov_rr(Reg::R10, Reg::RAX)?;
        self.asm.movabs(Reg::R11, frac_mask)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;

        let nan_input = self.asm.label();
        let invalid = self.asm.label();
        self.asm.cmp_ri(Reg::R9, exp_max as i64)?;
        self.asm.jcc(Cond::Ne, not_special)?;
        self.asm.test_rr(Reg::R10, Reg::R10)?;
        self.asm.jcc(Cond::Ne, nan_input)?;
        // Negative infinity is an invalid operand, like any other negative number.
        self.asm.test_rr(Reg::R8, Reg::R8)?;
        self.asm.jcc(Cond::Ne, invalid)?;
        // Infinity has a positive zero reciprocal square root.
        self.asm.xor_rr(Reg::RAX, Reg::RAX)?;
        self.asm.jmp(done)?;

        self.asm.bind(not_special)?;
        self.asm.test_rr(Reg::R9, Reg::R9)?;
        self.asm.jcc(Cond::Ne, not_zero)?;
        self.asm.test_rr(Reg::R10, Reg::R10)?;
        self.asm.jcc(Cond::Ne, subnormal)?;
        self.asm.jmp(inf_case)?;

        self.asm.bind(not_zero)?;
        self.asm.test_rr(Reg::R8, Reg::R8)?;
        self.asm.jcc(Cond::Ne, invalid)?;
        self.asm.mov_rr(Reg::R10, Reg::RAX)?;
        self.asm.movabs(Reg::R11, frac_mask)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;
        if scale_bits > 0 {
            self.asm.shl_r(Reg::R10, ShiftCount::Imm(scale_bits))?;
        }
        self.asm.jmp(have_scaled)?;

        self.asm.bind(subnormal)?;
        self.asm.test_rr(Reg::R8, Reg::R8)?;
        self.asm.jcc(Cond::Ne, invalid)?;
        // R10 = fraction, R9 = e, R11 = step count.
        self.asm.mov_rr(Reg::R10, Reg::RAX)?;
        self.asm.movabs(Reg::R11, frac_mask)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;
        if scale_bits > 0 {
            self.asm.shl_r(Reg::R10, ShiftCount::Imm(scale_bits))?;
        }
        self.asm.mov_ri(Reg::R9, 0)?;
        self.asm.mov_ri(Reg::R11, 0)?;
        self.asm.bind(sub_loop)?;
        self.asm.movabs(Reg::RDX, 1u64 << 51)?;
        self.asm.test_rr(Reg::R10, Reg::RDX)?;
        self.asm.jcc(Cond::Ne, sub_done)?;
        self.asm.cmp_ri(Reg::R11, 51)?;
        self.asm.jcc(Cond::Ae, sub_done)?;
        self.asm.shl_r(Reg::R10, ShiftCount::Imm(1))?;
        self.asm.movabs(Reg::RDX, mask52)?;
        self.asm.and_rr(Reg::R10, Reg::RDX)?;
        self.asm.sub_ri(Reg::R9, 1)?;
        self.asm.add_ri(Reg::R11, 1)?;
        self.asm.jmp(sub_loop)?;
        self.asm.bind(sub_done)?;
        self.asm.shl_r(Reg::R10, ShiftCount::Imm(1))?;
        self.asm.movabs(Reg::R11, mask52)?;
        self.asm.and_rr(Reg::R10, Reg::R11)?;

        self.asm.bind(have_scaled)?;
        // An even exponent selects 256 + frac>>44, an odd one 128 + frac>>45.
        self.asm.test_ri(Reg::R9, 1)?;
        self.asm.jcc(Cond::Ne, odd)?;
        self.asm.mov_rr(Reg::RCX, Reg::R10)?;
        self.asm.shr_r(Reg::RCX, ShiftCount::Imm(44))?;
        self.asm.add_ri(Reg::RCX, 256)?;
        self.asm.jmp(a_ready)?;
        self.asm.bind(odd)?;
        self.asm.mov_rr(Reg::RCX, Reg::R10)?;
        self.asm.shr_r(Reg::RCX, ShiftCount::Imm(45))?;
        self.asm.add_ri(Reg::RCX, 128)?;
        self.asm.bind(a_ready)?;
        // The RecipSqrtEstimate table argument.
        self.asm.cmp_ri(Reg::RCX, 256)?;
        let big = self.asm.label();
        self.asm.jcc(Cond::Ae, big)?;
        self.asm.shl_r(Reg::RCX, ShiftCount::Imm(1))?;
        self.asm.add_ri(Reg::RCX, 1)?;
        let a_done = self.asm.label();
        self.asm.jmp(a_done)?;
        self.asm.bind(big)?;
        self.asm.shr_r(Reg::RCX, ShiftCount::Imm(1))?;
        self.asm.shl_r(Reg::RCX, ShiftCount::Imm(1))?;
        self.asm.add_ri(Reg::RCX, 1)?;
        self.asm.shl_r(Reg::RCX, ShiftCount::Imm(1))?;
        self.asm.bind(a_done)?;
        // b starts at 512 and increases while a*(b+1)^2 < 2^28.
        self.asm.mov_ri(Reg::R10, 512)?;
        self.asm.bind(est_loop)?;
        self.asm.mov_rr(Reg::RAX, Reg::R10)?;
        self.asm.add_ri(Reg::RAX, 1)?;
        self.asm.imul_rr(Reg::RAX, Reg::RAX)?;
        self.asm.imul_rr(Reg::RAX, Reg::RCX)?;
        self.asm.movabs(Reg::R11, 1u64 << 28)?;
        self.asm.cmp_rr(Reg::RAX, Reg::R11)?;
        self.asm.jcc(Cond::Ae, est_done)?;
        self.asm.add_ri(Reg::R10, 1)?;
        self.asm.jmp(est_loop)?;
        self.asm.bind(est_done)?;
        self.asm.mov_rr(Reg::RAX, Reg::R10)?;
        self.asm.add_ri(Reg::RAX, 1)?;
        self.asm.shr_r(Reg::RAX, ShiftCount::Imm(1))?;
        self.asm.movabs(Reg::R11, 0xff)?;
        self.asm.and_rr(Reg::RAX, Reg::R11)?;
        self.asm.shl_r(Reg::RAX, ShiftCount::Imm(44))?;
        // result exponent = (base - e) / 2, with a floor division.
        self.asm.mov_ri(Reg::RCX, base as i64)?;
        self.asm.sub_rr(Reg::RCX, Reg::R9)?;
        self.asm.sar_r(Reg::RCX, ShiftCount::Imm(1))?;
        self.asm.jmp(pack)?;

        // A NaN operand propagates quietened (raising Invalid Operation when it was
        // signalling); a negative operand raises Invalid Operation and produces the default
        // NaN; a zero raises Divide by Zero.
        self.asm.bind(nan_input)?;
        let quiet_nan = self.asm.label();
        self.asm.movabs(Reg::R11, 1u64 << (frac_bits - 1))?;
        self.asm.test_rr(Reg::R10, Reg::R11)?;
        self.asm.jcc(Cond::Ne, quiet_nan)?;
        self.raise_fpsr(FPSR_IOC)?;
        self.asm.bind(quiet_nan)?;
        self.asm.or_rr(Reg::RAX, Reg::R11)?;
        self.asm.jmp(done)?;
        self.asm.bind(invalid)?;
        self.raise_fpsr(FPSR_IOC)?;
        self.asm.bind(default_nan_label)?;
        self.asm.movabs(Reg::RAX, default_nan)?;
        self.asm.jmp(done)?;

        self.asm.bind(inf_case)?;
        self.raise_fpsr(FPSR_DZC)?;
        self.asm.mov_rr(Reg::RAX, Reg::R8)?;
        self.asm.movabs(Reg::R11, inf)?;
        self.asm.or_rr(Reg::RAX, Reg::R11)?;
        self.asm.jmp(done)?;

        self.asm.bind(pack)?;
        self.asm.shr_r(Reg::RAX, ShiftCount::Imm(52 - frac_bits))?;
        self.asm.mov_rr(Reg::R11, Reg::RCX)?;
        self.asm.movabs(Reg::RDX, exp_max)?;
        self.asm.and_rr(Reg::R11, Reg::RDX)?;
        self.asm.shl_r(Reg::R11, ShiftCount::Imm(frac_bits))?;
        self.asm.or_rr(Reg::RAX, Reg::R11)?;
        self.asm.bind(done)?;
        Ok(())
    }

    /// Emits `vroundps/vroundpd dst, src, imm`.
    fn fp_round_lanes(
        &mut self,
        double: bool,
        dst: u8,
        src: u8,
        imm: u8,
    ) -> Result<(), BackendError> {
        let form = Vex128::new(
            VEX_MAP_0F3A,
            VEX_PP_66,
            double,
            if double { 0x09 } else { 0x08 },
        );
        // VROUNDPS/VROUNDPD take no second source: VEX.vvvv must be 1111b (encoded as 0).
        self.vex_imm(form, dst, 0, VexRm::Reg(src), Some(imm))
    }

    /// Emits one packed two-operand arithmetic form `dst = lhs op rhs`.
    fn fp_arith_lanes(
        &mut self,
        double: bool,
        opcode: u8,
        dst: u8,
        lhs: u8,
        rhs: u8,
    ) -> Result<(), BackendError> {
        self.vex(fp_vec_form(double, opcode), dst, lhs, VexRm::Reg(rhs))
    }

    fn emit_fp_binary(
        &mut self,
        op: FpBinaryOp,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let ty = self.fp_type(lhs)?;
        if ty.float_bits() == Some(16) {
            return self.emit_fp_binary_half(op, lhs, rhs, result);
        }
        if op.is_minmax() {
            return self.emit_fp_minmax(op, ty, lhs, rhs, result);
        }
        let form = fp_arith_form(op, ty.float_bits() == Some(64))
            .ok_or_else(|| BackendError::Unsupported(format!("binary operation {}", op.name())))?;
        self.fp_load(Xmm::X0.num(), lhs)?;
        self.fp_load(Xmm::X1.num(), rhs)?;
        // The two-operand host form writes its first source, so keep the left operand in XMM2
        // for the NaN fixup's priority order.
        self.vex(VEX_MOVDQA, Xmm::X2.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        if op == FpBinaryOp::MulX {
            // Multiply with an infinity-times-zero operand pair zeroed (no Invalid
            // Operation); the fix below writes its 2.0.
            let double = ty.float_bits() == Some(64);
            self.fp_inf_times_zero_mask(double, true, Xmm::X6.num(), Xmm::X0.num(), Xmm::X1.num())?;
            self.vex(
                VEX_PANDN,
                Xmm::X0.num(),
                Xmm::X6.num(),
                VexRm::Reg(Xmm::X0.num()),
            )?;
            self.vex(
                VEX_PANDN,
                Xmm::X3.num(),
                Xmm::X6.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.vex(
                form,
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X3.num()),
            )?;
        } else {
            self.vex(
                form,
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
        }
        if op == FpBinaryOp::MulX {
            self.emit_fp_mulx_fix(ty, Xmm::X2.num(), Xmm::X1.num())?;
        }
        self.fp_nan_fix(ty, &[Xmm::X2.num(), Xmm::X1.num()])?;
        self.fp_store(result, Xmm::X0.num())
    }

    /// `dst = vcvtph2ps src`: the low four binary16 lanes of `src` as binary32 lanes.
    fn fp16_promote(&mut self, dst: u8, src: u8) -> Result<(), BackendError> {
        self.vex(VEX_CVTPH2PS, dst, 0, VexRm::Reg(src))
    }

    /// `dst = vcvtps2ph src, #0`: the low four binary32 lanes as binary16 lanes, round to
    /// nearest ties to even. Bits 127:64 of `dst` are zero on the register form.
    fn fp16_narrow(&mut self, dst: u8, src: u8) -> Result<(), BackendError> {
        self.vex_imm(VEX_CVTPS2PH, dst, 0, VexRm::Reg(src), Some(0))
    }

    /// Rounds the four binary32 lanes of `xmm` to BFloat16 (A64 `BFCVT`), leaving one
    /// BFloat16 in the low half of each 32-bit lane and zero in its high half.
    ///
    /// BFloat16 is the top half of binary32 with the same exponent range, so the conversion is
    /// the integer rule `(x + 0x7fff + ((x >> 16) & 1)) >> 16`: the `0x7fff` half-ulp bias
    /// plus the retained bit implements round-to-nearest ties-to-even on the discarded low 16
    /// bits, and the exponent overflow that a finite value can produce is exactly BFloat16's
    /// overflow to infinity. NaNs are repaired separately for the same reason `BFCVT`
    /// quietens them: the integer rule would carry a payload into the exponent. There is no
    /// F16C or AVX-512 BF16 dependency; both F16C (used for binary16) and this rule are pure
    /// integer work.
    fn emit_bf16_narrow(&mut self, xmm: u8) -> Result<(), BackendError> {
        let inf = splat_dword(0x7f80_0000);
        let abs_mask = splat_dword(0x7fff_ffff);
        // xmm2 = |x|
        self.load_constant(Xmm::X1.num(), abs_mask)?;
        self.vex(VEX_PAND, Xmm::X2.num(), xmm, VexRm::Reg(Xmm::X1.num()))?;
        // xmm3 = NaN mask (|x| > infinity; |x| < 2^31, so the signed compare is unsigned)
        self.load_constant(Xmm::X1.num(), inf)?;
        self.vex(
            VEX_PCMPGTD,
            Xmm::X3.num(),
            Xmm::X2.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        // xmm4 = x >> 16, the truncated BFloat16, and also the NaN payload source.
        self.vex(VEX_MOVDQA, Xmm::X4.num(), 0, VexRm::Reg(xmm))?;
        self.shift_lane_immediate(VectorLane::S, 2, Xmm::X4.num(), 16)?;
        // xmm5 = (x >> 16) & 1, the retained bit for ties-to-even.
        self.load_constant(Xmm::X1.num(), splat_dword(1))?;
        self.vex(
            VEX_PAND,
            Xmm::X5.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        // xmm6 = (x + 0x7fff + retained) >> 16.
        self.load_constant(Xmm::X1.num(), splat_dword(0x7fff))?;
        self.vex(VEX_PADDD, Xmm::X6.num(), xmm, VexRm::Reg(Xmm::X1.num()))?;
        self.vex(
            VEX_PADDD,
            Xmm::X6.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.shift_lane_immediate(VectorLane::S, 2, Xmm::X6.num(), 16)?;
        // xmm4 = truncated | quiet bit (the NaN image).
        self.load_constant(Xmm::X1.num(), splat_dword(0x0040))?;
        self.vex(
            VEX_POR,
            Xmm::X4.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        // xmm5 = ~nan & rounded, xmm4 = nan & nan_image, result = the OR.
        self.vex(
            VEX_PANDN,
            Xmm::X5.num(),
            Xmm::X3.num(),
            VexRm::Reg(Xmm::X6.num()),
        )?;
        self.vex(
            VEX_PAND,
            Xmm::X4.num(),
            Xmm::X3.num(),
            VexRm::Reg(Xmm::X4.num()),
        )?;
        self.vex(VEX_POR, xmm, Xmm::X5.num(), VexRm::Reg(Xmm::X4.num()))
    }

    /// Widens the BFloat16 in the low half of every 32-bit lane of `xmm` to binary32.
    ///
    /// Every BFloat16 is exactly the top half of its binary32 value, so this is one shift and
    /// never rounds. A BFloat16 NaN keeps its signalling bit; the only consumer of the
    /// widening in this backend is the dot-product sequence, which processes NaNs under the
    /// instruction's own default-NaN rule.
    fn emit_bf16_widen(&mut self, xmm: u8) -> Result<(), BackendError> {
        self.shift_lane_immediate(VectorLane::S, 6, xmm, 16)
    }

    /// Emits a scalar binary16 unary operation.
    ///
    /// `Abs` and `Neg` are the architectural sign-bit operations and must not quieten a NaN,
    /// so they run on the 16-bit encoding directly. `Sqrt` is correctly rounded when
    /// evaluated in binary32 and rounded again to binary16, for the same `24 >= 2 * 11 + 2`
    /// reason the binary forms use; the NaN fixup then maps the host invalid-operation result
    /// to the positive default NaN before the narrowing.
    fn emit_fp_unary_half(
        &mut self,
        op: FpUnaryOp,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if !op.supports_half_scalar() {
            return Err(BackendError::Unsupported(format!(
                "binary16 unary operation {}",
                op.name()
            )));
        }
        self.fp_load(Xmm::X0.num(), value)?;
        match op {
            FpUnaryOp::Abs | FpUnaryOp::Neg => {
                // A 128-bit mask whose low halfword is the sign mask; the upper bits of the
                // low dword are don't-care because only bits 15:0 are ever read back.
                let mask = if op == FpUnaryOp::Abs {
                    0x7fffu128
                } else {
                    0x8000u128
                };
                self.load_constant(Xmm::X1.num(), mask)?;
                let form = if op == FpUnaryOp::Abs {
                    VEX_ANDPS
                } else {
                    VEX_XORPS
                };
                self.vex(
                    form,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
            }
            FpUnaryOp::Sqrt => {
                self.fp_load(Xmm::X0.num(), value)?;
                self.fp16_promote(Xmm::X1.num(), Xmm::X0.num())?;
                self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
                self.vex(
                    fp_sqrt_form(false),
                    Xmm::X0.num(),
                    0,
                    VexRm::Reg(Xmm::X0.num()),
                )?;
                self.fp_nan_fix(Type::F32, &[Xmm::X1.num()])?;
                self.fp16_narrow(Xmm::X0.num(), Xmm::X0.num())?;
            }
            FpUnaryOp::RoundN
            | FpUnaryOp::RoundP
            | FpUnaryOp::RoundM
            | FpUnaryOp::RoundZ
            | FpUnaryOp::RoundA
            | FpUnaryOp::RoundX
            | FpUnaryOp::RoundI => {
                // Widening to binary32 is exact, the integral result of every finite binary16
                // input is representable in binary16, and the narrowing therefore rounds
                // exactly the value the architecture names. A NaN is quietened on the way
                // through binary32 with its payload intact.
                self.fp_load(Xmm::X0.num(), value)?;
                self.fp16_promote(Xmm::X1.num(), Xmm::X0.num())?;
                self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
                self.emit_fp_round(op, 32, 1, self.rounding_raises_inexact(result))?;
                self.fp16_narrow(Xmm::X0.num(), Xmm::X0.num())?;
            }
            _ => unreachable!("supports_half_scalar admits only these forms above"),
        }
        self.fp_store(result, Xmm::X0.num())
    }

    /// Emits a scalar binary16 binary operation by promoting both operands to binary32.
    ///
    /// The promotion is exact (every binary16 value is a binary32 value) and a binary32
    /// result rounded again to binary16 is the correctly rounded binary16 result for
    /// add/sub/mul/div, because binary32 carries 24 significand bits, at least the
    /// `2 * 11 + 2` a single binary16 rounding needs.
    ///
    /// One NaN rule needs an explicit repair. `vcvtph2ps` quietens a signalling NaN, so the
    /// promoted operands no longer show that a signalling NaN has priority; the host form
    /// returns `lhs`'s NaN when `lhs` is one and `rhs`'s otherwise. AArch64 selects the
    /// first signalling NaN, then the first quiet NaN, in operand order, so the only
    /// disagreement is `lhs` quiet with `rhs` signalling. The repair replaces exactly that
    /// result with the quietened `rhs` payload.
    fn emit_fp_binary_half(
        &mut self,
        op: FpBinaryOp,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if !op.supports_half_scalar() {
            return Err(BackendError::Unsupported(format!(
                "binary16 binary operation {}",
                op.name()
            )));
        }
        if op.is_minmax() {
            return self.emit_fp_minmax_half(op, lhs, rhs, result);
        }
        let form = fp_arith_form(op, false)
            .ok_or_else(|| BackendError::Unsupported(format!("operation {}", op.name())))?;
        self.fp_load(Xmm::X1.num(), lhs)?;
        // Keep the raw 16-bit encodings: the NaN priority repair reads them.
        self.vex(VEX_MOVD_TO_GPR, Xmm::X1.num(), 0, VexRm::Reg(Reg::R8.num()))?;
        self.asm.and_ri(Reg::R8D, 0xffff)?;
        self.fp16_promote(Xmm::X0.num(), Xmm::X1.num())?;
        self.fp_load(Xmm::X1.num(), rhs)?;
        self.vex(VEX_MOVD_TO_GPR, Xmm::X1.num(), 0, VexRm::Reg(Reg::R9.num()))?;
        self.asm.and_ri(Reg::R9D, 0xffff)?;
        self.fp16_promote(Xmm::X2.num(), Xmm::X1.num())?;
        // The two-operand host form writes its first source; keep the left operand for the
        // NaN fixup's priority order.
        self.vex(VEX_MOVDQA, Xmm::X3.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        self.vex(
            form,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.fp_nan_fix(Type::F32, &[Xmm::X3.num(), Xmm::X2.num()])?;
        self.fp16_narrow(Xmm::X0.num(), Xmm::X0.num())?;
        // AArch64: quiet(rhs) wins when rhs is signalling and lhs is not. (`vcvtph2ps`
        // quietened rhs on the way into binary32, which is why the host selection lost it.)
        let keep = self.asm.label();
        let override_result = self.asm.label();
        self.asm.mov_rr(Reg::EAX, Reg::R9D)?;
        self.asm.and_ri(Reg::EAX, 0x7fff)?;
        self.asm.cmp_ri(Reg::EAX, 0x7c00)?;
        self.asm.jcc(Cond::Be, keep)?;
        self.asm.test_ri(Reg::R9D, 0x0200)?;
        self.asm.jcc(Cond::Ne, keep)?;
        self.asm.mov_rr(Reg::EAX, Reg::R8D)?;
        self.asm.and_ri(Reg::EAX, 0x7fff)?;
        self.asm.cmp_ri(Reg::EAX, 0x7c00)?;
        self.asm.jcc(Cond::Be, override_result)?;
        self.asm.test_ri(Reg::R8D, 0x0200)?;
        self.asm.jcc(Cond::E, keep)?;
        self.asm.bind(override_result)?;
        self.asm.mov_rr(Reg::EAX, Reg::R9D)?;
        self.asm.or_ri(Reg::EAX, 0x0200)?;
        self.vex(
            VEX_MOVD_FROM_GPR,
            Xmm::X0.num(),
            0,
            VexRm::Reg(Reg::RAX.num()),
        )?;
        self.asm.bind(keep)?;
        self.fp_store(result, Xmm::X0.num())
    }

    /// Emits a scalar binary16 FMIN/FMAX/FMINNM/FMAXNM.
    ///
    /// The arithmetic path can promote to binary32 because the promotion is exact and
    /// order-preserving, but the *decision* is defined on the half encodings: a NaN operand is
    /// propagated (first signalling, then first quiet, quietened) and a min/max of equal
    /// magnitudes takes the sign-bit OR (minimum) or AND (maximum), which is the A64 rule for
    /// signed zeros and every equal-magnitude pair. The numeric forms first replace a lone
    /// quiet NaN with the operation's identity (+inf for the minimum, -inf for the maximum);
    /// a signalling NaN is never replaced. The comparison itself runs in binary32, where the
    /// promoted values are exact.
    fn emit_fp_minmax_half(
        &mut self,
        op: FpBinaryOp,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let is_max = matches!(op, FpBinaryOp::Max | FpBinaryOp::MaxNum);
        let numeric = matches!(op, FpBinaryOp::MinNum | FpBinaryOp::MaxNum);
        self.fp_load(Xmm::X0.num(), lhs)?;
        self.fp_load(Xmm::X1.num(), rhs)?;
        self.vex(
            VEX_MOVD_TO_GPR,
            Xmm::X0.num(),
            0,
            VexRm::Reg(Reg::RAX.num()),
        )?;
        self.vex(
            VEX_MOVD_TO_GPR,
            Xmm::X1.num(),
            0,
            VexRm::Reg(Reg::RCX.num()),
        )?;
        self.asm.and_ri(Reg::RAX, 0xffff)?;
        self.asm.and_ri(Reg::RCX, 0xffff)?;
        if numeric {
            // Replace a lone quiet NaN with the identity. A quiet NaN is a NaN whose quiet bit
            // is set; the other operand's *quiet-NaN* bit decides, not its NaN-ness (a
            // signalling NaN keeps its propagation priority).
            self.emit_half_nan_flags(Reg::RAX, Reg::RDX, Reg::R9)?;
            self.emit_half_nan_flags(Reg::RCX, Reg::R8, Reg::R10)?;
            let identity = if is_max { 0xfc00 } else { 0x7c00 };
            let replace_a = self.asm.label();
            let skip_a = self.asm.label();
            let replace_b = self.asm.label();
            let skip_b = self.asm.label();
            // r9/r10 hold the quiet-NaN bits; replace a when q0 && !q1.
            self.asm.test_rr(Reg::R9, Reg::R9)?;
            self.asm.jcc(Cond::E, skip_a)?;
            self.asm.test_rr(Reg::R10, Reg::R10)?;
            self.asm.jcc(Cond::Ne, skip_a)?;
            self.asm.jmp(replace_a)?;
            self.asm.bind(replace_a)?;
            self.asm.mov_ri(Reg::RAX, identity)?;
            self.asm.bind(skip_a)?;
            self.asm.test_rr(Reg::R10, Reg::R10)?;
            self.asm.jcc(Cond::E, skip_b)?;
            self.asm.test_rr(Reg::R9, Reg::R9)?;
            self.asm.jcc(Cond::Ne, skip_b)?;
            self.asm.jmp(replace_b)?;
            self.asm.bind(replace_b)?;
            self.asm.mov_ri(Reg::RCX, identity)?;
            self.asm.bind(skip_b)?;
        }
        // Recompute the NaN flags after the numeric replacement.
        self.emit_half_nan_kind(Reg::RAX, Reg::RDX, Reg::R9)?;
        self.emit_half_nan_kind(Reg::RCX, Reg::R8, Reg::R10)?;
        let numeric_path = self.asm.label();
        let store = self.asm.label();
        let nan_done = self.asm.label();
        let choose_a = self.asm.label();
        let keep_b = self.asm.label();
        let any_nan = self.asm.label();
        self.asm.mov_rr(Reg::R11, Reg::RDX)?;
        self.asm.or_rr(Reg::R11, Reg::R8)?;
        self.asm.test_rr(Reg::R11, Reg::R11)?;
        self.asm.jcc(Cond::Ne, any_nan)?;
        // Numeric path: equal magnitudes take the sign rule before any comparison.
        self.asm.jmp(numeric_path)?;
        self.asm.bind(any_nan)?;
        // sNaN0 = nan0 && !quiet0; sNaN1 = nan1 && !quiet1. Choose a when s0, or when neither
        // is signalling and a is the (first) quiet NaN.
        self.asm.mov_rr(Reg::R11, Reg::R9)?;
        self.asm.xor_ri(Reg::R11, 1)?;
        self.asm.and_rr(Reg::R11, Reg::RDX)?;
        self.asm.mov_rr(Reg::RDX, Reg::R10)?;
        self.asm.xor_ri(Reg::RDX, 1)?;
        self.asm.and_rr(Reg::RDX, Reg::R8)?;
        self.asm.test_rr(Reg::R11, Reg::R11)?;
        self.asm.jcc(Cond::Ne, choose_a)?;
        self.asm.test_rr(Reg::RDX, Reg::RDX)?;
        self.asm.jcc(Cond::Ne, keep_b)?;
        self.asm.test_rr(Reg::R9, Reg::R9)?;
        self.asm.jcc(Cond::E, keep_b)?;
        self.asm.bind(choose_a)?;
        self.asm.mov_rr(Reg::R8, Reg::RAX)?;
        self.asm.jmp(nan_done)?;
        self.asm.bind(keep_b)?;
        self.asm.mov_rr(Reg::R8, Reg::RCX)?;
        self.asm.bind(nan_done)?;
        self.asm.or_ri(Reg::R8, 0x0200)?;
        self.asm.mov_rr(Reg::RAX, Reg::R8)?;
        self.asm.jmp(store)?;
        self.asm.bind(numeric_path)?;
        self.asm.mov_rr(Reg::RDX, Reg::RAX)?;
        self.asm.and_ri(Reg::RDX, 0x7fff)?;
        self.asm.mov_rr(Reg::R8, Reg::RCX)?;
        self.asm.and_ri(Reg::R8, 0x7fff)?;
        let compare = self.asm.label();
        let equal_done = self.asm.label();
        self.asm.cmp_rr(Reg::RDX, Reg::R8)?;
        self.asm.jcc(Cond::Ne, compare)?;
        if is_max {
            self.asm.and_rr(Reg::RAX, Reg::RCX)?;
        } else {
            self.asm.or_rr(Reg::RAX, Reg::RCX)?;
        }
        self.asm.jmp(equal_done)?;
        self.asm.bind(compare)?;
        self.vex(
            VEX_MOVD_FROM_GPR,
            Xmm::X0.num(),
            0,
            VexRm::Reg(Reg::RAX.num()),
        )?;
        self.vex(
            VEX_MOVD_FROM_GPR,
            Xmm::X1.num(),
            0,
            VexRm::Reg(Reg::RCX.num()),
        )?;
        self.fp16_promote(Xmm::X0.num(), Xmm::X0.num())?;
        self.fp16_promote(Xmm::X1.num(), Xmm::X1.num())?;
        self.vex(VEX_UCOMISS, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        self.asm.mov_rr(Reg::R8, Reg::RCX)?;
        self.asm
            .cmovcc(if is_max { Cond::A } else { Cond::B }, Reg::R8, Reg::RAX)?;
        self.asm.mov_rr(Reg::RAX, Reg::R8)?;
        self.asm.bind(equal_done)?;
        self.asm.bind(store)?;
        self.asm.and_ri(Reg::RAX, 0xffff)?;
        self.vex(
            VEX_MOVD_FROM_GPR,
            Xmm::X0.num(),
            0,
            VexRm::Reg(Reg::RAX.num()),
        )?;
        self.fp_store(result, Xmm::X0.num())
    }

    /// Writes the NaN and quiet-NaN flags of a half encoding in `gpr` into `nan` and `quiet`.
    fn emit_half_nan_kind(&mut self, gpr: Reg, nan: Reg, quiet: Reg) -> Result<(), BackendError> {
        // The zeroing must not clobber the compare flags, so the boolean registers are cleared
        // with a mov rather than an xor.
        self.asm.mov_rr(Reg::R11, gpr)?;
        self.asm.and_ri(Reg::R11, 0x7fff)?;
        self.asm.cmp_ri(Reg::R11, 0x7c00)?;
        self.asm.mov_ri(nan, 0)?;
        self.asm.setcc(Cond::A, nan.with_size(Size::B8))?;
        self.asm.mov_rr(quiet, gpr)?;
        self.asm.and_ri(quiet, 0x0200)?;
        self.asm.mov_ri(Reg::R11, 0)?;
        self.asm.setcc(Cond::Ne, Reg::R11B)?;
        self.asm.mov_rr(quiet, Reg::R11)?;
        self.asm.and_rr(quiet, nan)?;
        Ok(())
    }

    /// Writes only the NaN flag of a half encoding (quiet flag in `quiet` is unused).
    fn emit_half_nan_flags(&mut self, gpr: Reg, nan: Reg, quiet: Reg) -> Result<(), BackendError> {
        self.emit_half_nan_kind(gpr, nan, quiet)
    }

    /// Repairs the scalar FMULX zero-times-infinity result to a signed 2.0.
    ///
    /// The tests read the sign-dropped bit patterns, so 0 and inf of either sign are recognised
    /// exactly; the replacement value takes the exclusive-or of the operand signs, which is what
    /// the architecture specifies for the 0 * inf lane.
    fn emit_fp_mulx_fix(&mut self, ty: Type, a: u8, b: u8) -> Result<(), BackendError> {
        let done = self.asm.label();
        let hit = self.asm.label();
        let check_b = self.asm.label();
        self.fp_test_zero(a, ty)?;
        self.asm.jcc(Cond::Ne, check_b)?;
        self.fp_test_inf(b, ty)?;
        self.asm.jcc(Cond::Ne, done)?;
        self.asm.jmp(hit)?;
        self.asm.bind(check_b)?;
        self.fp_test_inf(a, ty)?;
        self.asm.jcc(Cond::Ne, done)?;
        self.fp_test_zero(b, ty)?;
        self.asm.jcc(Cond::Ne, done)?;
        self.asm.bind(hit)?;
        self.fp_imm(Xmm::X5.num(), ty, fp_sign_bit(ty))?;
        self.vex(VEX_XORPS, Xmm::X4.num(), a, VexRm::Reg(b))?;
        self.vex(
            VEX_ANDPS,
            Xmm::X4.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        let two = if ty.float_bits() == Some(64) {
            2.0f64.to_bits()
        } else {
            u64::from(2.0f32.to_bits())
        };
        self.fp_imm(Xmm::X5.num(), ty, two)?;
        self.vex(
            VEX_ORPS,
            Xmm::X4.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X4.num()))?;
        self.asm.bind(done)?;
        Ok(())
    }

    /// Sets ZF when the lane of xmm is zero of either sign (its sign-dropped pattern is zero).
    fn fp_test_zero(&mut self, xmm: u8, ty: Type) -> Result<(), BackendError> {
        let wide = ty.float_bits() == Some(64);
        self.fp_bits_shifted(xmm, ty);
        if wide {
            self.asm.test_rr(Reg::RAX, Reg::RAX)?;
        } else {
            self.asm.test_rr(Reg::EAX, Reg::EAX)?;
        }
        Ok(())
    }

    /// Sets ZF when the lane of xmm is infinity of either sign.
    fn fp_test_inf(&mut self, xmm: u8, ty: Type) -> Result<(), BackendError> {
        let wide = ty.float_bits() == Some(64);
        self.fp_bits_shifted(xmm, ty);
        let infinity: u64 = if wide {
            0xffe0_0000_0000_0000
        } else {
            0xff00_0000
        };
        self.asm.mov_ri(Reg::RDX, infinity as i64)?;
        if wide {
            self.asm.cmp_rr(Reg::RAX, Reg::RDX)?;
        } else {
            self.asm.cmp_rr(Reg::EAX, Reg::EDX)?;
        }
        Ok(())
    }

    /// Loads a floating-point value's raw bits into `rax`, shifted left by one so the sign bit
    /// is gone and a NaN is exactly a value above the shifted infinity.
    fn fp_bits_shifted(&mut self, xmm: u8, ty: Type) {
        let wide = ty.float_bits() == Some(64);
        // The r64/xmm direction puts the XMM register in ModRM.reg and the GPR in r/m.
        let form = if wide {
            VEX_MOVQ_TO_GPR
        } else {
            VEX_MOVD_TO_GPR
        };
        let _ = self.vex(form, xmm, 0, VexRm::Reg(Reg::RAX.num()));
        let _ = self.asm.add_rr(
            if wide { Reg::RAX } else { Reg::EAX },
            if wide { Reg::RAX } else { Reg::EAX },
        );
    }

    /// Sets `ZF` when `xmm` holds a NaN (quiet or signalling).
    fn fp_test_nan(&mut self, xmm: u8, ty: Type) -> Result<(), BackendError> {
        let wide = ty.float_bits() == Some(64);
        self.fp_bits_shifted(xmm, ty);
        let infinity: u64 = if wide {
            0xffe0_0000_0000_0000
        } else {
            0xff00_0000
        };
        self.asm.mov_ri(Reg::RDX, infinity as i64)?;
        self.asm.cmp_rr(
            if wide { Reg::RAX } else { Reg::EAX },
            if wide { Reg::RDX } else { Reg::EDX },
        )?;
        self.asm.setcc(Cond::A, Reg::CL)?;
        self.asm.cmp_ri(Reg::CL, 1)?;
        Ok(())
    }

    /// Sets `ZF` when `xmm` holds a quiet NaN.
    fn fp_test_qnan(&mut self, xmm: u8, ty: Type) -> Result<(), BackendError> {
        let wide = ty.float_bits() == Some(64);
        self.fp_bits_shifted(xmm, ty);
        let infinity: u64 = if wide {
            0xffe0_0000_0000_0000
        } else {
            0xff00_0000
        };
        self.asm.mov_ri(Reg::RDX, infinity as i64)?;
        self.asm.cmp_rr(
            if wide { Reg::RAX } else { Reg::EAX },
            if wide { Reg::RDX } else { Reg::EDX },
        )?;
        self.asm.setcc(Cond::A, Reg::CL)?;
        // The quiet bit is bit 23 of the sign-dropped binary32 pattern and bit 52 of binary64.
        let quiet = if wide {
            fp_quiet_bit(ty) << 1
        } else {
            u64::from(fp_quiet_bit(ty) as u32) << 1
        };
        self.asm.mov_ri(Reg::RDX, quiet as i64)?;
        self.asm.test_rr(
            if wide { Reg::RAX } else { Reg::EAX },
            if wide { Reg::RDX } else { Reg::EDX },
        )?;
        self.asm.setcc(Cond::Ne, Reg::DL)?;
        self.asm.and_rr(Reg::CL, Reg::DL)?;
        self.asm.cmp_ri(Reg::CL, 1)?;
        Ok(())
    }

    /// Sets `ZF` when `xmm` holds a signalling NaN.
    fn fp_test_snan(&mut self, xmm: u8, ty: Type) -> Result<(), BackendError> {
        let wide = ty.float_bits() == Some(64);
        self.fp_bits_shifted(xmm, ty);
        let infinity: u64 = if wide {
            0xffe0_0000_0000_0000
        } else {
            0xff00_0000
        };
        self.asm.mov_ri(Reg::RDX, infinity as i64)?;
        self.asm.cmp_rr(
            if wide { Reg::RAX } else { Reg::EAX },
            if wide { Reg::RDX } else { Reg::EDX },
        )?;
        self.asm.setcc(Cond::A, Reg::CL)?;
        let quiet = if wide {
            fp_quiet_bit(ty) << 1
        } else {
            u64::from(fp_quiet_bit(ty) as u32) << 1
        };
        self.asm.mov_ri(Reg::RDX, quiet as i64)?;
        self.asm.test_rr(
            if wide { Reg::RAX } else { Reg::EAX },
            if wide { Reg::RDX } else { Reg::EDX },
        )?;
        self.asm.setcc(Cond::E, Reg::DL)?;
        self.asm.and_rr(Reg::CL, Reg::DL)?;
        self.asm.cmp_ri(Reg::CL, 1)?;
        Ok(())
    }

    /// Replaces a NaN result with the NaN AArch64 requires.
    ///
    /// The host produces the right *value* for every arithmetic form, but not the right NaN in
    /// two cases: an invalid operation with no NaN operand yields the host's "QNaN indefinite"
    /// (negative) where AArch64 yields the positive default NaN, and a NaN operand set that mixes
    /// a quiet and a signalling NaN is resolved positionally by the host where AArch64 prefers the
    /// signalling NaN. `result` is in XMM0 and `operands` names the pre-operation operand
    /// registers in AArch64's NaN-priority order; when the result is not a NaN the whole fixup is
    /// one compare and one not-taken branch.
    fn fp_nan_fix(&mut self, ty: Type, operands: &[u8]) -> Result<(), BackendError> {
        let done = self.asm.label();
        let quiet = self.asm.label();
        let compare = if ty.float_bits() == Some(32) {
            VEX_UCOMISS
        } else {
            VEX_UCOMISD
        };
        self.vex(compare, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        self.asm.jcc(Cond::Np, done)?;
        for signalling in [true, false] {
            for operand in operands {
                let next = self.asm.label();
                if signalling {
                    self.fp_test_snan(*operand, ty)?;
                } else {
                    self.fp_test_nan(*operand, ty)?;
                }
                self.asm.jcc(Cond::Ne, next)?;
                // The property holds: select this operand's NaN.
                self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(*operand))?;
                self.asm.jmp(quiet)?;
                self.asm.bind(next)?;
            }
        }
        // No NaN operand, so this was an invalid operation: AArch64's result is the default NaN.
        self.fp_imm(Xmm::X0.num(), ty, default_nan_bits(ty))?;
        self.asm.bind(quiet)?;
        self.fp_imm(Xmm::X6.num(), ty, fp_quiet_bit(ty))?;
        self.vex(
            VEX_ORPS,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X6.num()),
        )?;
        self.asm.bind(done)?;
        Ok(())
    }

    /// Lowers the four A64 min/max forms with their exact NaN and zero-sign rules.
    ///
    /// The host opcode alone is wrong in two ways: the SSE `min`/`max` return the second
    /// source operand when either input is a NaN (AArch64 propagates the NaN) and they return the
    /// second operand on a tie, which loses the `+0.0`/`-0.0` sign rule. The lowering
    /// therefore has an ordered fast path (compare, and on a tie take the bitwise and for the
    /// maximum and the bitwise or for the minimum, which produces the architecturally required
    /// zero sign and is the identity on equal non-zero values) and a cold path for NaN inputs
    /// that either substitutes the identity value for the numeric forms or performs the
    /// architectural `FPProcessNaNs` selection (first signalling NaN, then first quiet NaN) and
    /// forces the quiet bit.
    fn emit_fp_minmax(
        &mut self,
        op: FpBinaryOp,
        ty: Type,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let double = ty.float_bits() == Some(64);
        let is_max = matches!(op, FpBinaryOp::Max | FpBinaryOp::MaxNum);
        let numeric = matches!(op, FpBinaryOp::MinNum | FpBinaryOp::MaxNum);
        let compare = if double { VEX_UCOMISD } else { VEX_UCOMISS };
        let cold = self.asm.label();
        let fast = self.asm.label();
        let done = self.asm.label();
        let tie = self.asm.label();

        self.fp_load(Xmm::X1.num(), lhs)?;
        self.fp_load(Xmm::X2.num(), rhs)?;
        // Enter the cold path when either operand is a NaN (`PF` from a compare with itself).
        self.vex(compare, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        self.asm.jcc(Cond::P, cold)?;
        self.vex(compare, Xmm::X2.num(), 0, VexRm::Reg(Xmm::X2.num()))?;
        self.asm.jcc(Cond::P, cold)?;

        self.asm.bind(fast)?;
        let form = fp_arith_form(op, double)
            .ok_or_else(|| BackendError::Unsupported(format!("binary operation {}", op.name())))?;
        self.vex(
            form,
            Xmm::X0.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.vex(compare, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X2.num()))?;
        self.asm.jcc(Cond::E, tie)?;
        self.asm.jmp(done)?;

        self.asm.bind(tie)?;
        let bitwise = if is_max { VEX_ANDPS } else { VEX_ORPS };
        self.vex(
            bitwise,
            Xmm::X0.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.asm.jmp(done)?;

        // Cold path: at least one operand is a NaN. The entry test may have skipped the
        // second operand, so one quiet compare of the pair raises Invalid Operation for
        // exactly the signalling NaNs among them.
        self.asm.bind(cold)?;
        self.vex(compare, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X2.num()))?;
        let propagate = self.asm.label();
        if numeric {
            // FPMaxNum/FPMinNum: a lone quiet NaN is replaced by the identity value and the
            // comparison restarts. When both operands are quiet NaNs (or one is a signalling
            // NaN) no substitution happens and the architectural NaN selection below runs.
            let second = self.asm.label();
            let recompute = self.asm.label();
            let identity = if is_max {
                if double {
                    0xfff0_0000_0000_0000
                } else {
                    0xff80_0000
                }
            } else if double {
                0x7ff0_0000_0000_0000
            } else {
                0x7f80_0000
            };
            self.fp_test_qnan(Xmm::X1.num(), ty)?;
            self.asm.jcc(Cond::Ne, second)?;
            // The first operand is a quiet NaN: if the second one is too, both survive.
            self.fp_test_qnan(Xmm::X2.num(), ty)?;
            self.asm.jcc(Cond::E, propagate)?;
            self.fp_imm(Xmm::X1.num(), ty, identity)?;
            self.asm.jmp(recompute)?;
            self.asm.bind(second)?;
            self.fp_test_qnan(Xmm::X2.num(), ty)?;
            self.asm.jcc(Cond::Ne, propagate)?;
            self.fp_imm(Xmm::X2.num(), ty, identity)?;
            self.asm.jmp(recompute)?;

            // Recompute the ordered form with the substituted operands. A surviving
            // signalling NaN still has to go through the selection below: the host min/max
            // returns its second source for a NaN operand, which is neither the A64 value nor
            // quietened.
            self.asm.bind(recompute)?;
            self.vex(
                form,
                Xmm::X0.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
            self.vex(compare, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X2.num()))?;
            let no_tie = self.asm.label();
            self.asm.jcc(Cond::Ne, no_tie)?;
            self.vex(
                bitwise,
                Xmm::X0.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X2.num()),
            )?;
            self.asm.bind(no_tie)?;
            // fp_test_nan sets ZF when the lane *is* a NaN, so an equal jump takes the
            // selection.
            self.fp_test_nan(Xmm::X1.num(), ty)?;
            self.asm.jcc(Cond::E, propagate)?;
            self.fp_test_nan(Xmm::X2.num(), ty)?;
            self.asm.jcc(Cond::E, propagate)?;
            self.asm.jmp(done)?;
        }
        self.asm.bind(propagate)?;
        // FPProcessNaNs2: the first signalling NaN wins, then the first quiet NaN, and the
        // result is quietened. The second operand is the default choice.
        let quiet = self.asm.label();
        let select_first = self.asm.label();
        self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X2.num()))?;
        // When the first operand is not a NaN the second one is the only NaN, so it wins.
        self.fp_test_nan(Xmm::X1.num(), ty)?;
        self.asm.jcc(Cond::Ne, quiet)?;
        // A signalling NaN in the first operand beats everything; otherwise a signalling NaN in
        // the second beats the first quiet NaN.
        self.fp_test_snan(Xmm::X1.num(), ty)?;
        self.asm.jcc(Cond::E, select_first)?;
        self.fp_test_snan(Xmm::X2.num(), ty)?;
        self.asm.jcc(Cond::E, quiet)?;
        self.asm.bind(select_first)?;
        self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        self.asm.bind(quiet)?;
        self.fp_imm(Xmm::X3.num(), ty, fp_quiet_bit(ty))?;
        self.vex(
            VEX_ORPS,
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;

        self.asm.bind(done)?;
        self.fp_store(result, Xmm::X0.num())
    }
    /// Lowers a fused multiply-add to one `vfmadd231` and two sign flips.
    ///
    /// `vfmadd231sd xmm0, xmm1, xmm2` computes `xmm1 * xmm2 + xmm0` with a single rounding
    /// and with the host's NaN priority ordering the first source (`vvvv`), then the r/m
    /// source, then the destructive destination. Loading the multiplicand into `vvvv`, the
    /// multiplier into r/m and the addend into the destination therefore makes the host's NaN
    /// priority exactly AArch64's `a, b, c` order. The four variants differ only in which
    /// operands are negated first, which is also how AArch64 parameterises `FPMulAdd`.
    fn emit_fp_fma(
        &mut self,
        op: FpFmaOp,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let ty = self.fp_type(a)?;
        let double = ty.float_bits() == Some(64);
        // X0 = addend (the destructive destination), X1 = multiplicand, X2 = multiplier.
        self.fp_load(Xmm::X0.num(), c)?;
        self.fp_load(Xmm::X1.num(), a)?;
        if op.negates_product() {
            self.fp_negate(Xmm::X1.num(), ty)?;
        }
        if op.negates_addend() {
            self.fp_negate(Xmm::X0.num(), ty)?;
        }
        self.fp_load(Xmm::X2.num(), b)?;
        // The fixup needs the addend after the fused operation has overwritten XMM0 with the
        // result, so keep a copy in XMM3.
        self.vex(VEX_MOVDQA, Xmm::X3.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        self.vex(
            fp_fma_form(double),
            Xmm::X0.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.fp_nan_fix(ty, &[Xmm::X1.num(), Xmm::X2.num(), Xmm::X3.num()])?;
        self.fp_store(result, Xmm::X0.num())
    }

    /// Lowers a floating-point compare to one host compare plus integer flag extraction.
    ///
    /// The host compare sets `CF` for "below or unordered", `ZF` for "equal or unordered"
    /// and `PF` for "unordered", which is exactly enough to build every ordered predicate and
    /// both unordered ones. The signalling form (`comiss`/`comisd`) raises the host invalid
    /// flag for any NaN operand and the quiet form (`ucomiss`/`ucomisd`) only for a
    /// signalling NaN, matching `FCMPE` and `FCMP`; the predicate result is the same.
    fn emit_fp_cmp(
        &mut self,
        pred: FpCmpPred,
        signal: bool,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let ty = self.fp_type(lhs)?;
        let half = ty.float_bits() == Some(16);
        let double = ty.float_bits() == Some(64);
        let form = match (double, signal) {
            (false, false) => VEX_UCOMISS,
            (false, true) => VEX_COMISS,
            (true, false) => VEX_UCOMISD,
            (true, true) => VEX_COMISD,
        };
        self.fp_load(Xmm::X0.num(), lhs)?;
        self.fp_load(Xmm::X1.num(), rhs)?;
        if half {
            // The half promotion is exact and order-preserving and preserves the unordered
            // relation, so the binary32 comparison is the binary16 comparison. The promotion
            // quietens a signalling NaN but raises Invalid Operation for it, so the quiet
            // compare still reports exactly the Arm exceptions.
            self.fp16_promote(Xmm::X0.num(), Xmm::X0.num())?;
            self.fp16_promote(Xmm::X1.num(), Xmm::X1.num())?;
            let form = if signal { VEX_COMISS } else { VEX_UCOMISS };
            self.vex(form, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        } else {
            self.vex(form, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        }
        match pred {
            FpCmpPred::Eq => {
                self.asm.setcc(Cond::E, Reg::AL)?;
                self.asm.setcc(Cond::Np, Reg::DL)?;
                self.asm.and_rr(Reg::AL, Reg::DL)?;
            }
            FpCmpPred::Ne => {
                // !(ZF && !PF): true when not equal, and true when unordered.
                self.asm.setcc(Cond::Ne, Reg::AL)?;
                self.asm.setcc(Cond::P, Reg::DL)?;
                self.asm.or_rr(Reg::AL, Reg::DL)?;
            }
            FpCmpPred::Lt => {
                self.asm.setcc(Cond::B, Reg::AL)?;
                self.asm.setcc(Cond::Np, Reg::DL)?;
                self.asm.and_rr(Reg::AL, Reg::DL)?;
            }
            FpCmpPred::Le => {
                self.asm.setcc(Cond::Be, Reg::AL)?;
                self.asm.setcc(Cond::Np, Reg::DL)?;
                self.asm.and_rr(Reg::AL, Reg::DL)?;
            }
            FpCmpPred::Gt => {
                self.asm.setcc(Cond::A, Reg::AL)?;
                self.asm.setcc(Cond::Np, Reg::DL)?;
                self.asm.and_rr(Reg::AL, Reg::DL)?;
            }
            FpCmpPred::Ge => {
                self.asm.setcc(Cond::Ae, Reg::AL)?;
                self.asm.setcc(Cond::Np, Reg::DL)?;
                self.asm.and_rr(Reg::AL, Reg::DL)?;
            }
            FpCmpPred::Ord => self.asm.setcc(Cond::Np, Reg::AL)?,
            FpCmpPred::Unord => self.asm.setcc(Cond::P, Reg::AL)?,
        }
        self.mask_reg(Reg::RAX, 1)?;
        self.store_value(result, Reg::RAX)
    }

    /// Materialises an `nzcv` value from four `i1` flags: `(N << 3) | (Z << 2) | (C << 1) | V`.
    fn emit_nzcv_from_bits(
        &mut self,
        n: ValueId,
        z: ValueId,
        c: ValueId,
        v: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        self.load_value(Reg::RAX, n)?;
        self.asm.and_ri(Reg::RAX, 1)?;
        self.shl_imm(Reg::RAX, 3)?;
        for (value, shift) in [(z, 2u8), (c, 1), (v, 0)] {
            self.load_value(Reg::RCX, value)?;
            self.asm.and_ri(Reg::RCX, 1)?;
            if shift != 0 {
                self.shl_imm(Reg::RCX, shift)?;
            }
            self.asm.or_rr(Reg::RAX, Reg::RCX)?;
        }
        self.store_value(result, Reg::RAX)
    }

    fn emit_fp_convert(
        &mut self,
        op: FpConvertOp,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let src_ty = self
            .function
            .value_type(value)
            .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
        let dst_ty = self.fp_type(result).or_else(|_| {
            self.function
                .value_type(result)
                .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))
        })?;
        match op {
            FpConvertOp::Widen => {
                self.fp_load(Xmm::X1.num(), value)?;
                self.vex(VEX_CVTSS2SD, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
                self.fp_store(result, Xmm::X0.num())
            }
            FpConvertOp::Narrow => {
                self.fp_load(Xmm::X1.num(), value)?;
                self.vex(VEX_CVTSD2SS, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
                self.fp_store(result, Xmm::X0.num())
            }
            FpConvertOp::WidenHalf => {
                self.fp_load(Xmm::X1.num(), value)?;
                self.fp16_promote(Xmm::X0.num(), Xmm::X1.num())?;
                self.fp_store(result, Xmm::X0.num())
            }
            FpConvertOp::NarrowHalf => {
                self.fp_load(Xmm::X0.num(), value)?;
                self.fp16_narrow(Xmm::X0.num(), Xmm::X0.num())?;
                self.fp_store(result, Xmm::X0.num())
            }
            FpConvertOp::NarrowBf16 => {
                self.fp_load(Xmm::X0.num(), value)?;
                self.emit_bf16_narrow(Xmm::X0.num())?;
                self.fp_store(result, Xmm::X0.num())
            }
            FpConvertOp::WidenBf16 => {
                self.fp_load(Xmm::X0.num(), value)?;
                self.emit_bf16_widen(Xmm::X0.num())?;
                self.fp_store(result, Xmm::X0.num())
            }
            FpConvertOp::SCvtf | FpConvertOp::UCvtf => {
                self.emit_int_to_fp(op, src_ty, dst_ty, value, result)
            }
            FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => {
                self.emit_fp_to_int(op, src_ty, dst_ty, value, result)
            }
            FpConvertOp::NarrowOdd => {
                // The scalar FCVTXN is the low lane of the packed round-to-odd narrowing; the
                // lane-serial body is shared, and the second lane it also evaluates is the
                // garbage in the upper half of the container, which `fp_store` discards.
                self.fp_load(Xmm::X0.num(), value)?;
                self.emit_packed_narrow_odd()?;
                self.fp_store(result, Xmm::X0.num())
            }
        }
    }

    /// Integer to floating point, exactly rounded.
    ///
    /// A signed 32- or 64-bit source is one `vcvtsi2ss`/`vcvtsi2sd` with the matching `W`
    /// bit. An unsigned 32-bit source is the same instruction with `W = 1` on the
    /// zero-extended register, and an unsigned 64-bit source uses the classic split: values at
    /// or above `2^63` are halved with the low bit folded in, converted as a 63-bit signed
    /// value and doubled, which is correctly rounded because the folded-in bit is exactly the
    /// information the rounding needs.
    fn emit_int_to_fp(
        &mut self,
        op: FpConvertOp,
        src_ty: Type,
        dst_ty: Type,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let src_bits = src_ty.int_bits().unwrap_or(32);
        let double = dst_ty.float_bits() == Some(64);
        self.load_value(Reg::RAX, value)?;
        self.emit_int_to_fp_core(op, src_bits, double, Reg::RAX, Xmm::X0.num())?;
        self.fp_store(result, Xmm::X0.num())
    }

    /// The integer-to-floating-point core: exactly rounded, from `gpr` into the low lane of
    /// `xmm`.
    ///
    /// `src_bits` is the width of the value in `gpr` and `double` the destination format, so the
    /// packed conversions can drive it one 64-bit lane at a time. It clobbers `rcx` on the
    /// unsigned 64-bit path.
    fn emit_int_to_fp_core(
        &mut self,
        op: FpConvertOp,
        src_bits: u16,
        double: bool,
        gpr: Reg,
        xmm: u8,
    ) -> Result<(), BackendError> {
        self.mask_reg(gpr, src_bits)?;
        if op == FpConvertOp::SCvtf {
            self.vex(
                fp_from_int_form(double, src_bits == 64),
                xmm,
                xmm,
                VexRm::Reg(gpr.num()),
            )?;
        } else if src_bits == 32 {
            self.vex(
                fp_from_int_form(double, true),
                xmm,
                xmm,
                VexRm::Reg(gpr.num()),
            )?;
        } else {
            let big = self.asm.label();
            let done = self.asm.label();
            self.asm.test_rr(gpr, gpr)?;
            self.asm.jcc(Cond::S, big)?;
            self.vex(
                fp_from_int_form(double, true),
                xmm,
                xmm,
                VexRm::Reg(gpr.num()),
            )?;
            self.asm.jmp(done)?;
            self.asm.bind(big)?;
            self.asm.mov_rr(Reg::RCX, gpr)?;
            self.shr_imm(Reg::RCX, 1)?;
            self.asm.and_ri(gpr, 1)?;
            self.asm.or_rr(Reg::RCX, gpr)?;
            self.vex(
                fp_from_int_form(double, true),
                xmm,
                xmm,
                VexRm::Reg(Reg::RCX.num()),
            )?;
            let add = fp_arith_form(FpBinaryOp::Add, double).unwrap();
            self.vex(add, xmm, xmm, VexRm::Reg(xmm))?;
            self.asm.bind(done)?;
        }
        Ok(())
    }

    /// Floating point to integer, round toward zero and saturating, exactly as `FCVTZS` and
    /// `FCVTZU` specify.
    ///
    /// The compares run in binary64 (an `f32` operand widens exactly) against the four exact
    /// power-of-two bounds. Under truncation the negative side needs no special case beyond
    /// `x < -2^(n-1)`: every value in `[-2^(n-1) - 1, -2^(n-1))` truncates to
    /// `-2^(n-1)`, which is representable, so clamping to the minimum there is exact rather
    /// than a saturation. The positive side saturates at `2^n`, a NaN converts to zero, and an
    /// unsigned 64-bit result splits at `2^63` because the host conversion is signed.
    fn emit_fp_to_int(
        &mut self,
        op: FpConvertOp,
        src_ty: Type,
        dst_ty: Type,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let signed = op == FpConvertOp::FCvtzs;
        let dst_bits = dst_ty.int_bits().unwrap_or(32);
        if src_ty.float_bits() == Some(32) {
            self.fp_load(Xmm::X1.num(), value)?;
            self.vex(VEX_CVTSS2SD, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        } else {
            self.fp_load(Xmm::X0.num(), value)?;
        }
        self.emit_fp_to_int_core(signed, dst_bits, Xmm::X0.num(), Reg::RAX)?;
        self.mask_reg(Reg::RAX, dst_bits)?;
        self.store_value(result, Reg::RAX)
    }

    /// The floating-point-to-integer core: the saturating, round-toward-zero conversion of the
    /// binary64 value in `xmm` into `out`.
    ///
    /// The packed 2D conversions drive it one lane at a time; the scalar wrapper widens an `f32`
    /// operand first. It clobbers `rax`, `rcx` and the low lane of `xmm6`.
    fn emit_fp_to_int_core(
        &mut self,
        signed: bool,
        dst_bits: u16,
        xmm: u8,
        out: Reg,
    ) -> Result<(), BackendError> {
        // `lower` is the largest value whose truncation is already out of range (taken with
        // `<=`), or for the 64-bit signed form the bound itself (taken with `<`): there is no
        // binary64 value strictly between -2^63-2048 and -2^63.
        let (upper, lower, lower_inclusive, sat_max, sat_min): (f64, f64, bool, u64, u64) =
            match (signed, dst_bits) {
                (true, 64) => (
                    9_223_372_036_854_775_808.0,
                    -9_223_372_036_854_775_808.0,
                    false,
                    0x7fff_ffff_ffff_ffff,
                    0x8000_0000_0000_0000,
                ),
                (true, _) => (
                    2_147_483_648.0,
                    -2_147_483_649.0,
                    true,
                    0x7fff_ffff,
                    0x8000_0000,
                ),
                (false, 64) => (
                    18_446_744_073_709_551_616.0,
                    -1.0,
                    true,
                    0xffff_ffff_ffff_ffff,
                    0,
                ),
                (false, _) => (4_294_967_296.0, -1.0, true, 0xffff_ffff, 0),
            };
        let nan_zero = self.asm.label();
        let to_max = self.asm.label();
        let to_min = self.asm.label();
        let done = self.asm.label();
        // The comparison bounds live in XMM6 so the value register stays untouched.
        let bounds = Xmm::X6.num();
        self.vex(VEX_UCOMISD, xmm, 0, VexRm::Reg(xmm))?;
        self.asm.jcc(Cond::P, nan_zero)?;
        self.fp_imm(bounds, Type::F64, upper.to_bits())?;
        self.vex(VEX_UCOMISD, xmm, 0, VexRm::Reg(bounds))?;
        self.asm.jcc(Cond::Ae, to_max)?;
        self.fp_imm(bounds, Type::F64, lower.to_bits())?;
        self.vex(VEX_UCOMISD, xmm, 0, VexRm::Reg(bounds))?;
        self.asm
            .jcc(if lower_inclusive { Cond::Be } else { Cond::B }, to_min)?;
        let negative_fraction = self.asm.label();
        if !signed {
            // (-1, 0) truncates to an in-range zero: inexact, not invalid.
            self.vex_zero(bounds)?;
            self.vex(VEX_UCOMISD, xmm, 0, VexRm::Reg(bounds))?;
            self.asm.jcc(Cond::B, negative_fraction)?;
        }
        if !signed && dst_bits == 64 {
            let simple = self.asm.label();
            self.fp_imm(bounds, Type::F64, 9_223_372_036_854_775_808.0f64.to_bits())?;
            self.vex(VEX_UCOMISD, xmm, 0, VexRm::Reg(bounds))?;
            self.asm.jcc(Cond::B, simple)?;
            let sub = fp_arith_form(FpBinaryOp::Sub, true).unwrap();
            self.vex(sub, xmm, xmm, VexRm::Reg(bounds))?;
            self.vex(fp_to_int_form(true, true), out.num(), 0, VexRm::Reg(xmm))?;
            self.asm.movabs(Reg::RCX, 1u64 << 63)?;
            self.asm.or_rr(out, Reg::RCX)?;
            self.asm.jmp(done)?;
            self.asm.bind(simple)?;
            self.vex(fp_to_int_form(true, true), out.num(), 0, VexRm::Reg(xmm))?;
            self.asm.jmp(done)?;
        } else {
            // A signed 32-bit result converts straight into the 32-bit register; every other
            // shape converts through 64 bits (an unsigned 32-bit value is below 2^32, so the
            // 64-bit result is exact).
            let wide = dst_bits == 64 || !signed;
            self.vex(fp_to_int_form(true, wide), out.num(), 0, VexRm::Reg(xmm))?;
            self.asm.jmp(done)?;
        }
        // A NaN or an out-of-range value saturates and raises Invalid Operation (and not
        // Inexact); the in-range conversions above raise Inexact from the host instruction.
        self.asm.bind(to_max)?;
        self.raise_fpsr(FPSR_IOC)?;
        self.asm.movabs(out, sat_max)?;
        self.asm.jmp(done)?;
        self.asm.bind(to_min)?;
        self.raise_fpsr(FPSR_IOC)?;
        self.asm.movabs(out, sat_min)?;
        self.asm.jmp(done)?;
        if !signed {
            self.asm.bind(negative_fraction)?;
            self.raise_fpsr(FPSR_IXC)?;
            self.asm.mov_ri(out, 0)?;
            self.asm.jmp(done)?;
        }
        self.asm.bind(nan_zero)?;
        self.raise_fpsr(FPSR_IOC)?;
        self.asm.mov_ri(out, 0)?;
        self.asm.bind(done)?;
        Ok(())
    }

    /// ORs cumulative exception bits straight into the guest `FPSR`, for the lowerings whose
    /// host instructions do not raise the Arm exception themselves (see [host_fp_flags_merge]).
    /// It clobbers the host flags only.
    fn raise_fpsr(&mut self, bits: u32) -> Result<(), BackendError> {
        self.asm.alu_mi(
            AluOp::Or,
            &Self::state_fpsr_mem(),
            i64::from(bits),
            Size::D32,
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Packed floating point
// ---------------------------------------------------------------------------
//
// Every packed operation works on whole 128-bit containers: the value lives in an XMM register,
// exactly like the integer vector lowerings, and is loaded and stored with the unaligned
// 16-byte moves from its frame slot pair. The register convention within this section is:
//
// * XMM0 holds the result (and the first source before the operation),
// * XMM1..XMM3 hold the remaining sources,
// * XMM4..XMM7 are body temporaries,
// * XMM8..XMM15 are NaN/conversion scratch and are never sources.
//
// The AArch64 default FP environment is the only one this backend implements (the lifter FPCR
// guard keeps any other guest environment in T0), so the host default MXCSR rounding and the
// host NaN/denormal behaviour are the ones the IR specifies - with two documented differences,
// which every packed arithmetic form repairs explicitly:
//
// * an invalid operation on the host yields the negative QNaN indefinite where AArch64 yields
//   the positive default NaN, and
// * the host resolves a quiet/signalling NaN pair positionally where AArch64 always prefers a
//   signalling NaN.
//
// The repair is [Emitter::fp_vector_nan_fix]: one compare, one move-mask and one not-taken
// branch in the common case (no NaN lane at all), and the full per-lane FPProcessNaNs selection
// otherwise.

/// A VEX.128 packed floating-point form.
///
/// The 66 mandatory prefix and W = 1 select the binary64 forms; every opcode below is the same
/// for both formats and every one of them declares WIG, so the W bit is cosmetic but matches the
/// SDM encoding tables.
const fn fp_vec_form(double: bool, opcode: u8) -> Vex128 {
    Vex128::new(
        VEX_MAP_0F,
        if double { VEX_PP_66 } else { VEX_PP_NONE },
        double,
        opcode,
    )
}

/// vmovdqu xmm, m128 (VEX.128.F3.0F.WIG 6F).
const VEX_MOVDQU_LOAD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_F3, false, 0x6F);
/// vmovdqu m128, xmm (VEX.128.F3.0F.WIG 7F).
const VEX_MOVDQU_STORE: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_F3, false, 0x7F);
/// vmovmskps (VEX.128.0F.WIG 50): the sign bits of the four binary32 lanes into a GPR.
const VEX_MOVMSKPS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_NONE, false, 0x50);
/// vmovmskpd (VEX.128.66.0F.WIG 50): the sign bits of the two binary64 lanes.
const VEX_MOVMSKPD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x50);
/// vcvtdq2ps (VEX.128.0F.WIG 5B): four signed dwords to four binary32 lanes.
const VEX_CVTDQ2PS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_NONE, false, 0x5B);
/// vcvttps2dq (VEX.128.F3.0F.WIG 5B): truncating, indefinite for NaN and out-of-range lanes.
const VEX_CVTTPS2DQ: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_F3, false, 0x5B);
/// vcvtps2pd (VEX.128.0F.WIG 5A): the low two binary32 lanes to two binary64 lanes.
const VEX_CVTPS2PD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_NONE, false, 0x5A);
/// vcvtpd2ps (VEX.128.66.0F.WIG 5A): two binary64 lanes to binary32, upper half zeroed.
const VEX_CVTPD2PS: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x5A);
/// vpcmpeqq (VEX.128.66.0F38.W1 29, AVX2): 64-bit lane equality.
const VEX_PCMPEQQ: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, true, 0x29);
/// vpaddd (VEX.128.66.0F FE).
const VEX_PADDD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xFE);
/// vpcmpeqw (VEX.128.66.0F 75).
const VEX_PCMPEQW: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x75);
/// vpcmpgtw (VEX.128.66.0F 65).
const VEX_PCMPGTW: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x65);
/// vpunpcklqdq (VEX.128.66.0F 6C): interleave the low quadwords of both sources.
const VEX_PUNPCKLQDQ: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x6C);
/// vpsrldq (VEX.128.66.0F 73 /3 ib): shift the whole container right by bytes.
const VEX_PSRLDQ: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x73);
/// vpsadbw (VEX.128.66.0F F6): the sum of absolute byte differences of each qword, which is
/// the byte sum of one qword when the second source is zero.
const VEX_PSADBW: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xF6);
/// vpaddq (VEX.128.66.0F D4).
const VEX_PADDQ: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xD4);
/// vpmaddwd (VEX.128.66.0F F5): the pairwise sum of the signed 16x16 products, which is the
/// pairwise sum of the words when the second source is all ones.
const VEX_PMADDWD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xF5);
/// vpavgb (VEX.128.66.0F E0): the rounding average of the unsigned bytes, i.e. URHADD .16b.
const VEX_PAVGB: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xE0);

/// A 16-bit pattern repeated into every halfword lane of a 128-bit container.
const fn splat_half(value: u16) -> u128 {
    let lane = value as u128;
    lane | (lane << 16)
        | (lane << 32)
        | (lane << 48)
        | (lane << 64)
        | (lane << 80)
        | (lane << 96)
        | (lane << 112)
}

/// One 32-bit lane pattern repeated into every lane of a 128-bit container.
const fn splat_dword(value: u32) -> u128 {
    let lane = value as u128;
    lane | (lane << 32) | (lane << 64) | (lane << 96)
}

/// The `vpshufb` control that packs four rounded BFloat16 images (low half of each 32-bit
/// lane) into the low 64 bits and zeroes the upper 64.
const fn bf16_narrow_shuffle() -> [u8; 16] {
    [
        0, 1, 4, 5, 8, 9, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]
}

/// The `vpshufb` control that spreads four BFloat16 values in the low 64 bits into the low
/// half of four 32-bit lanes, zeroing the high half before the left shift widens them.
const fn bf16_widen_shuffle() -> [u8; 16] {
    [
        0, 1, 0x80, 0x80, 2, 3, 0x80, 0x80, 4, 5, 0x80, 0x80, 6, 7, 0x80, 0x80,
    ]
}

/// One binary32 or binary64 lane pattern repeated into every lane of a 128-bit container.
const fn splat_lane(bits: u64, double: bool) -> u128 {
    if double {
        (bits as u128) | ((bits as u128) << 64)
    } else {
        let lane = bits as u32 as u128;
        lane | (lane << 32) | (lane << 64) | (lane << 96)
    }
}

/// The AArch64 default NaN in every lane.
const fn fp_vector_default_nan(double: bool) -> u128 {
    splat_lane(
        if double {
            0x7ff8_0000_0000_0000
        } else {
            0x7fc0_0000
        },
        double,
    )
}

/// The quiet bit in every lane.
const fn fp_vector_quiet_bit(double: bool) -> u128 {
    splat_lane(
        if double {
            0x0008_0000_0000_0000
        } else {
            0x0040_0000
        },
        double,
    )
}

/// The sign bit in every lane.
const fn fp_vector_sign_mask(double: bool) -> u128 {
    splat_lane(
        if double {
            0x8000_0000_0000_0000
        } else {
            0x8000_0000
        },
        double,
    )
}

/// Every lane bit except the sign, i.e. the magnitude of a float.
const fn fp_vector_abs_mask(double: bool) -> u128 {
    splat_lane(
        if double {
            0x7fff_ffff_ffff_ffff
        } else {
            0x7fff_ffff
        },
        double,
    )
}

/// Positive infinity in every lane.
/// 1.0 in the upper 64 bits only (the inactive lanes of a 64-bit format).
const fn fp_vector_one_upper(double: bool) -> u128 {
    if double {
        (0x3ff0_0000_0000_0000u128) << 64
    } else {
        let one = 0x3f80_0000u128;
        (one << 64) | (one << 96)
    }
}

const fn fp_vector_infinity(double: bool) -> u128 {
    splat_lane(
        if double {
            0x7ff0_0000_0000_0000
        } else {
            0x7f80_0000
        },
        double,
    )
}

/// 2.0 in every lane.
const fn fp_vector_two(double: bool) -> u128 {
    splat_lane(
        if double {
            0x4000_0000_0000_0000
        } else {
            0x4000_0000
        },
        double,
    )
}

/// The x86 packed-compare predicate for an IR floating-point predicate.
///
/// The ordered x86 predicates are exactly the A64 ones: EQ_OQ is false for a NaN operand,
/// LT_OS/LE_OS/GT_OS/GE_OS are the ordered relations, ORD_Q/UNORD_Q are the orderedness tests,
/// and NEQ_UQ is "not equal, or unordered".
/// The quiet (non-signalling) ordered `>=` predicate of CMPPS/CMPPD, for internal lane
/// selections that must not raise Invalid Operation on a quiet NaN.
const CMP_GE_OQ: u8 = 0x1d;
/// The quiet ordered `<` predicate.
const CMP_LT_OQ: u8 = 0x11;
/// The quiet ordered `<=` predicate.
const CMP_LE_OQ: u8 = 0x12;
/// The quiet ordered `>` predicate.
const CMP_GT_OQ: u8 = 0x1e;

const fn fp_cmp_imm(pred: FpCmpPred) -> u8 {
    match pred {
        FpCmpPred::Eq => 0x0,
        FpCmpPred::Lt => 0x1,
        FpCmpPred::Le => 0x2,
        FpCmpPred::Unord => 0x3,
        FpCmpPred::Ne => 0x4,
        FpCmpPred::Ord => 0x7,
        FpCmpPred::Ge => 0xd,
        FpCmpPred::Gt => 0xe,
    }
}

impl Emitter<'_> {
    /// The lane width of a packed operand: 32 or 64.
    fn packed_lane_bits(&self, value: ValueId, what: &str) -> Result<u16, BackendError> {
        let ty = self
            .function
            .value_type(value)
            .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
        ty.fp_lane_bits().ok_or_else(|| {
            BackendError::MalformedIr(format!(
                "{what} operand is {ty}, not a floating-point vector"
            ))
        })
    }

    /// Loads a packed value 16-byte slot pair into xmm.
    fn fp_vector_load(&mut self, xmm: u8, value: ValueId) -> Result<(), BackendError> {
        let mem = self.value_mem(value);
        self.vex(VEX_MOVDQU_LOAD, xmm, 0, VexRm::Mem(mem))
    }

    /// Loads a packed value whose active lanes are `lanes` x `lane_bits`: a 64-bit format
    /// loads only its low half and zeroes the rest, so the host's full-width operation never
    /// computes (and raises exceptions for) the inactive upper lanes.
    fn fp_vector_load_active(
        &mut self,
        xmm: u8,
        value: ValueId,
        lanes: u8,
        lane_bits: u16,
    ) -> Result<(), BackendError> {
        if u16::from(lanes) * lane_bits <= 64 {
            let mem = self.value_mem(value);
            self.vex(VEX_MOVQ_ZERO_HIGH, xmm, 0, VexRm::Mem(mem))
        } else {
            self.fp_vector_load(xmm, value)
        }
    }

    /// Stores xmm into a packed value 16-byte slot pair.
    fn fp_vector_store(&mut self, value: ValueId, xmm: u8) -> Result<(), BackendError> {
        let mem = self.value_mem(value);
        self.vex(VEX_MOVDQU_STORE, xmm, 0, VexRm::Mem(mem))
    }

    /// Applies the A64 Q = 0 write rule: when the active lanes of a lane_bits-wide format do
    /// not fill the container, bits 127:64 become zero.
    fn fp_vector_zero_upper(
        &mut self,
        lanes: u8,
        lane_bits: u16,
        reg: u8,
    ) -> Result<(), BackendError> {
        if u32::from(lanes) * u32::from(lane_bits) < 128 {
            self.zero_high_half(reg)?;
        }
        Ok(())
    }

    /// Emits dst = all-ones lanes where the lane of src is a NaN.
    fn fp_vector_nan_mask(&mut self, double: bool, dst: u8, src: u8) -> Result<(), BackendError> {
        self.vex_imm(
            fp_vec_form(double, 0xC2),
            dst,
            src,
            VexRm::Reg(src),
            Some(fp_cmp_imm(FpCmpPred::Unord)),
        )
    }

    /// Sets ZF when no lane of mask is set. Clobbers eax.
    fn fp_vector_mask_test(&mut self, double: bool, mask: u8) -> Result<(), BackendError> {
        let form = if double { VEX_MOVMSKPD } else { VEX_MOVMSKPS };
        self.vex(form, Reg::EAX.num(), 0, VexRm::Reg(mask))?;
        self.asm.test_rr(Reg::EAX, Reg::EAX)?;
        Ok(())
    }

    /// dst = (base AND NOT mask) OR (src AND mask), using xmm15 as the temporary.
    ///
    /// No operand may be xmm15. The mask lanes are all-ones or all-zeros, which is what every
    /// compare and NaN mask in this section produces.
    fn fp_vector_blend(
        &mut self,
        dst: u8,
        base: u8,
        src: u8,
        mask: u8,
    ) -> Result<(), BackendError> {
        let temp = Xmm::X15.num();
        self.vex(VEX_PANDN, temp, mask, VexRm::Reg(base))?;
        self.vex(VEX_PAND, dst, src, VexRm::Reg(mask))?;
        self.vex(VEX_POR, dst, dst, VexRm::Reg(temp))?;
        Ok(())
    }

    /// Leaves xmm13 = quiet-NaN lanes and xmm14 = signalling-NaN lanes of src.
    ///
    /// xmm11 must hold the quiet bit of every lane and xmm9/xmm10 are scratch. A lane mask is
    /// all-ones when the property holds and all-zeros otherwise.
    fn fp_vector_nan_masks(&mut self, double: bool, src: u8) -> Result<(), BackendError> {
        let nan = Xmm::X9.num();
        let quiet = Xmm::X10.num();
        self.fp_vector_nan_mask(double, nan, src)?;
        // The lanes whose quiet bit is set: (src AND Q) == Q.
        self.vex(VEX_PAND, quiet, src, VexRm::Reg(Xmm::X11.num()))?;
        self.vex(
            if double { VEX_PCMPEQQ } else { VEX_PCMPEQD },
            quiet,
            quiet,
            VexRm::Reg(Xmm::X11.num()),
        )?;
        self.vex(VEX_PAND, Xmm::X13.num(), nan, VexRm::Reg(quiet))?;
        self.vex(VEX_PANDN, Xmm::X14.num(), quiet, VexRm::Reg(nan))?;
        Ok(())
    }

    /// The AArch64 FPProcessNaNs selection for every lane, in xmm8.
    ///
    /// operands are the pre-operation operands in A64 NaN-priority order. A result lane is the
    /// first signalling NaN among them, else the first quiet NaN, else the default NaN, and every
    /// lane is quietened. Only called from cold paths.
    fn fp_vector_process_nans(
        &mut self,
        double: bool,
        operands: &[u8],
    ) -> Result<(), BackendError> {
        let candidate = Xmm::X8.num();
        self.load_constant(candidate, fp_vector_default_nan(double))?;
        self.load_constant(Xmm::X11.num(), fp_vector_quiet_bit(double))?;
        // The highest-priority operand is applied last, so walk the list backwards; the
        // signalling pass runs after the quiet one, which is what makes any signalling NaN win
        // over every quiet NaN.
        for signalling in [false, true] {
            for operand in operands.iter().rev() {
                self.fp_vector_nan_masks(double, *operand)?;
                let mask = if signalling {
                    Xmm::X14.num()
                } else {
                    Xmm::X13.num()
                };
                self.fp_vector_blend(candidate, candidate, *operand, mask)?;
            }
        }
        self.vex(VEX_POR, candidate, candidate, VexRm::Reg(Xmm::X11.num()))?;
        Ok(())
    }

    /// Replaces the NaN lanes of the packed result in result with the AArch64 NaN selection.
    ///
    /// The common case (no NaN lane at all) costs one compare, one move-mask and one not-taken
    /// branch. Clobbers eax, xmm7..xmm15.
    fn fp_vector_nan_fix(
        &mut self,
        double: bool,
        result: u8,
        operands: &[u8],
    ) -> Result<(), BackendError> {
        let done = self.asm.label();
        let mask = Xmm::X7.num();
        self.fp_vector_nan_mask(double, mask, result)?;
        self.fp_vector_mask_test(double, mask)?;
        self.asm.jcc(Cond::E, done)?;
        self.fp_vector_process_nans(double, operands)?;
        self.fp_vector_blend(result, result, Xmm::X8.num(), mask)?;
        self.asm.bind(done)?;
        Ok(())
    }

    /// Emits one packed arithmetic or bitwise form dst = lhs op rhs.
    fn fp_vector_arith(
        &mut self,
        double: bool,
        opcode: u8,
        dst: u8,
        lhs: u8,
        rhs: u8,
    ) -> Result<(), BackendError> {
        self.vex(fp_vec_form(double, opcode), dst, lhs, VexRm::Reg(rhs))
    }

    fn emit_fp_vector_unary(
        &mut self,
        op: FpUnaryOp,
        lanes: u8,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let lane_bits = self.packed_lane_bits(value, "packed unary")?;
        if lane_bits == 16 {
            return self.emit_fp_vector_unary_half(op, lanes, value, result);
        }
        let double = lane_bits == 64;
        self.fp_vector_load_active(Xmm::X0.num(), value, lanes, lane_bits)?;
        match op {
            FpUnaryOp::Abs => {
                self.load_constant(Xmm::X1.num(), fp_vector_abs_mask(double))?;
                self.vex(
                    fp_vec_form(double, 0x54),
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
            }
            FpUnaryOp::Neg => {
                self.load_constant(Xmm::X1.num(), fp_vector_sign_mask(double))?;
                self.vex(
                    fp_vec_form(double, 0x57),
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
            }
            FpUnaryOp::Sqrt => {
                // Keep the operand for the NaN selection, then take the square root in place.
                self.vex(VEX_MOVDQA, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
                self.vex(
                    fp_vec_form(double, 0x51),
                    Xmm::X0.num(),
                    0,
                    VexRm::Reg(Xmm::X0.num()),
                )?;
                self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X0.num())?;
                self.fp_vector_nan_fix(double, Xmm::X0.num(), &[Xmm::X1.num()])?;
            }
            FpUnaryOp::RoundN
            | FpUnaryOp::RoundP
            | FpUnaryOp::RoundM
            | FpUnaryOp::RoundZ
            | FpUnaryOp::RoundA
            | FpUnaryOp::RoundX
            | FpUnaryOp::RoundI => {
                self.emit_fp_round(op, lane_bits, lanes, self.rounding_raises_inexact(result))?;
            }
            FpUnaryOp::Recpx => {
                self.emit_fp_recpx(lane_bits, lanes)?;
            }
            FpUnaryOp::Recpe | FpUnaryOp::Rsqrte => {
                self.emit_fp_estimate(op, lane_bits, lanes)?;
            }
        }
        self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X0.num())?;
        self.fp_vector_store(result, Xmm::X0.num())
    }

    fn emit_fp_vector_binary(
        &mut self,
        op: FpBinaryOp,
        lanes: u8,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let lane_bits = self.packed_lane_bits(lhs, "packed binary")?;
        if lane_bits == 16 {
            return self.emit_fp_vector_binary_half(op, lanes, lhs, rhs, result);
        }
        let double = lane_bits == 64;
        if op.is_minmax() {
            return self.emit_fp_vector_minmax(op, double, lanes, lane_bits, lhs, rhs, result);
        }
        let opcode = match op {
            FpBinaryOp::Add => 0x58,
            FpBinaryOp::Sub => 0x5C,
            FpBinaryOp::Mul | FpBinaryOp::MulX => 0x59,
            FpBinaryOp::Div => 0x5E,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "packed binary operation {}",
                    op.name()
                )));
            }
        };
        self.fp_vector_load_active(Xmm::X0.num(), lhs, lanes, lane_bits)?;
        self.fp_vector_load_active(Xmm::X1.num(), rhs, lanes, lane_bits)?;
        if op == FpBinaryOp::Div && u16::from(lanes) * lane_bits <= 64 {
            // The inactive upper lanes divide 1.0 by 1.0, which raises nothing.
            self.load_constant(Xmm::X3.num(), fp_vector_one_upper(double))?;
            self.vex(
                VEX_POR,
                Xmm::X1.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X3.num()),
            )?;
        }
        if op == FpBinaryOp::MulX {
            // Multiply with the infinity-times-zero lanes zeroed (no Invalid Operation); the
            // fix below writes their 2.0.
            self.fp_inf_times_zero_mask(
                double,
                false,
                Xmm::X8.num(),
                Xmm::X0.num(),
                Xmm::X1.num(),
            )?;
            self.vex(
                VEX_PANDN,
                Xmm::X7.num(),
                Xmm::X8.num(),
                VexRm::Reg(Xmm::X0.num()),
            )?;
            self.vex(
                VEX_PANDN,
                Xmm::X8.num(),
                Xmm::X8.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.fp_vector_arith(double, opcode, Xmm::X2.num(), Xmm::X7.num(), Xmm::X8.num())?;
        } else {
            // The result goes to XMM2 so the NaN selection still sees both sources.
            self.fp_vector_arith(double, opcode, Xmm::X2.num(), Xmm::X0.num(), Xmm::X1.num())?;
        }
        if op == FpBinaryOp::MulX {
            self.fp_vector_mulx_fix(double, Xmm::X2.num(), Xmm::X0.num(), Xmm::X1.num())?;
        }
        self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X2.num())?;
        self.fp_vector_nan_fix(double, Xmm::X2.num(), &[Xmm::X0.num(), Xmm::X1.num()])?;
        self.fp_vector_store(result, Xmm::X2.num())
    }

    /// Moves the high four halfword lanes of a binary16 container into lanes 0..3.
    fn fp16_high_half(&mut self, dst: u8, src: u8) -> Result<(), BackendError> {
        // The shift-by-immediate forms put the destination in VEX.vvvv and the source in
        // ModRM.r/m, with ModRM.reg holding the /3 opcode extension.
        self.vex_imm(VEX_PSRLDQ, 3, dst, VexRm::Reg(src), Some(8))
    }

    /// Leaves all-ones halfword lanes in xmm`dst` where xmm`src` holds a signalling
    /// binary16 NaN.
    ///
    /// A binary16 NaN has an all-ones exponent field (0x7c00) and a nonzero fraction; it is
    /// signalling exactly when the quiet bit (0x0200) is clear. The two calls in the binary
    /// operation share the Xmm2..Xmm4 scratch registers.
    fn fp16_snan_mask(&mut self, dst: u8, src: u8) -> Result<(), BackendError> {
        self.load_constant(Xmm::X2.num(), splat_half(0x7c00))?;
        self.vex(VEX_PAND, Xmm::X3.num(), src, VexRm::Reg(Xmm::X2.num()))?;
        self.vex(
            VEX_PCMPEQW,
            Xmm::X3.num(),
            Xmm::X3.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.load_constant(Xmm::X2.num(), splat_half(0x03ff))?;
        self.vex(VEX_PAND, Xmm::X4.num(), src, VexRm::Reg(Xmm::X2.num()))?;
        self.vex_zero(Xmm::X2.num())?;
        self.vex(
            VEX_PCMPGTW,
            Xmm::X4.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.vex(
            VEX_PAND,
            Xmm::X3.num(),
            Xmm::X3.num(),
            VexRm::Reg(Xmm::X4.num()),
        )?;
        self.load_constant(Xmm::X2.num(), splat_half(0x0200))?;
        self.vex(VEX_PAND, Xmm::X4.num(), src, VexRm::Reg(Xmm::X2.num()))?;
        self.vex_zero(Xmm::X2.num())?;
        self.vex(
            VEX_PCMPEQW,
            Xmm::X4.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.vex(VEX_PAND, dst, Xmm::X3.num(), VexRm::Reg(Xmm::X4.num()))
    }

    /// Emits a packed binary16 unary operation.
    ///
    /// `Abs`/`Neg` are sign-bit operations on the 16-bit encoding and must not quieten a NaN,
    /// so they never leave the half format. `Sqrt` promotes each four-lane half of the
    /// container to binary32, evaluates the packed square root there and narrows back; the
    /// double rounding is innocuous for the same `24 >= 2 * 11 + 2` reason as the binary
    /// forms. `Q = 0` (`.4h`) only touches the low four lanes and zeroes the rest.
    fn emit_fp_vector_unary_half(
        &mut self,
        op: FpUnaryOp,
        lanes: u8,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if !op.supports_half() {
            return Err(BackendError::Unsupported(format!(
                "packed binary16 unary operation {}",
                op.name()
            )));
        }
        self.fp_vector_load(Xmm::X0.num(), value)?;
        match op {
            FpUnaryOp::Abs | FpUnaryOp::Neg => {
                let mask = if op == FpUnaryOp::Abs {
                    splat_half(0x7fff)
                } else {
                    splat_half(0x8000)
                };
                self.load_constant(Xmm::X1.num(), mask)?;
                let form = if op == FpUnaryOp::Abs {
                    VEX_ANDPS
                } else {
                    VEX_XORPS
                };
                self.vex(
                    form,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
            }
            FpUnaryOp::Sqrt => {
                self.fp16_promote(Xmm::X1.num(), Xmm::X0.num())?;
                self.vex(VEX_MOVDQA, Xmm::X2.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
                self.vex(
                    fp_vec_form(false, 0x51),
                    Xmm::X2.num(),
                    0,
                    VexRm::Reg(Xmm::X2.num()),
                )?;
                self.fp_vector_nan_fix(false, Xmm::X2.num(), &[Xmm::X1.num()])?;
                self.fp16_narrow(Xmm::X2.num(), Xmm::X2.num())?;
                if lanes == 8 {
                    self.fp16_high_half(Xmm::X0.num(), Xmm::X0.num())?;
                    self.fp16_promote(Xmm::X1.num(), Xmm::X0.num())?;
                    self.vex(VEX_MOVDQA, Xmm::X3.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
                    self.vex(
                        fp_vec_form(false, 0x51),
                        Xmm::X3.num(),
                        0,
                        VexRm::Reg(Xmm::X3.num()),
                    )?;
                    self.fp_vector_nan_fix(false, Xmm::X3.num(), &[Xmm::X1.num()])?;
                    self.fp16_narrow(Xmm::X3.num(), Xmm::X3.num())?;
                    self.vex(
                        VEX_PUNPCKLQDQ,
                        Xmm::X2.num(),
                        Xmm::X2.num(),
                        VexRm::Reg(Xmm::X3.num()),
                    )?;
                }
                self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X2.num()))?;
            }
            _ => unreachable!("supports_half admits only the three forms above"),
        }
        self.fp_vector_zero_upper(lanes, 16, Xmm::X0.num())?;
        self.fp_vector_store(result, Xmm::X0.num())
    }

    /// Emits a packed binary16 binary operation through binary32, four lanes at a time.
    ///
    /// The promotion and narrowing are exact/correctly rounded per lane as in the scalar
    /// form, and the same `24 >= 2 * 11 + 2` argument covers the double rounding. The NaN
    /// repair is the packed form of the scalar one: `vcvtph2ps` quietens a signalling NaN, so
    /// after the host `FPProcessNaNs` a lane whose `rhs` was signalling and whose `lhs` was
    /// not would keep `lhs`'s quiet payload; the mask below selects `quiet(rhs)` there.
    fn emit_fp_vector_binary_half(
        &mut self,
        op: FpBinaryOp,
        lanes: u8,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        if !op.supports_half() {
            return Err(BackendError::Unsupported(format!(
                "packed binary16 binary operation {}",
                op.name()
            )));
        }
        // The *packed* arithmetic form: the scalar `fp_arith_form` carries the F3/F2 prefix
        // and would only touch lane 0, so the opcode is mapped to `fp_vec_form` here.
        let opcode = match op {
            FpBinaryOp::Add => 0x58,
            FpBinaryOp::Sub => 0x5C,
            FpBinaryOp::Mul => 0x59,
            FpBinaryOp::Div => 0x5E,
            _ => {
                return Err(BackendError::Unsupported(format!(
                    "packed binary16 operation {}",
                    op.name()
                )));
            }
        };
        let form = fp_vec_form(false, opcode);
        self.fp_vector_load(Xmm::X0.num(), lhs)?;
        self.fp_vector_load(Xmm::X1.num(), rhs)?;
        // XMM5 = snan(rhs) AND NOT snan(lhs); XMM6 = rhs | quiet bit.
        self.fp16_snan_mask(Xmm::X5.num(), Xmm::X1.num())?;
        self.fp16_snan_mask(Xmm::X6.num(), Xmm::X0.num())?;
        self.vex(
            VEX_PANDN,
            Xmm::X5.num(),
            Xmm::X6.num(),
            VexRm::Reg(Xmm::X5.num()),
        )?;
        self.load_constant(Xmm::X2.num(), splat_half(0x0200))?;
        self.vex(
            VEX_POR,
            Xmm::X6.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        // Low four lanes.
        self.fp16_promote(Xmm::X2.num(), Xmm::X0.num())?;
        self.fp16_promote(Xmm::X3.num(), Xmm::X1.num())?;
        self.vex(
            form,
            Xmm::X4.num(),
            Xmm::X2.num(),
            VexRm::Reg(Xmm::X3.num()),
        )?;
        self.fp_vector_nan_fix(false, Xmm::X4.num(), &[Xmm::X2.num(), Xmm::X3.num()])?;
        self.fp16_narrow(Xmm::X4.num(), Xmm::X4.num())?;
        self.fp_vector_blend(Xmm::X4.num(), Xmm::X4.num(), Xmm::X6.num(), Xmm::X5.num())?;
        if lanes == 8 {
            self.fp16_high_half(Xmm::X0.num(), Xmm::X0.num())?;
            self.fp16_high_half(Xmm::X1.num(), Xmm::X1.num())?;
            self.fp16_promote(Xmm::X2.num(), Xmm::X0.num())?;
            self.fp16_promote(Xmm::X3.num(), Xmm::X1.num())?;
            self.vex(
                form,
                Xmm::X0.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X3.num()),
            )?;
            self.fp_vector_nan_fix(false, Xmm::X0.num(), &[Xmm::X2.num(), Xmm::X3.num()])?;
            self.fp16_narrow(Xmm::X0.num(), Xmm::X0.num())?;
            self.fp16_high_half(Xmm::X1.num(), Xmm::X6.num())?;
            self.fp16_high_half(Xmm::X3.num(), Xmm::X5.num())?;
            self.fp_vector_blend(Xmm::X0.num(), Xmm::X0.num(), Xmm::X1.num(), Xmm::X3.num())?;
            self.vex(
                VEX_PUNPCKLQDQ,
                Xmm::X4.num(),
                Xmm::X4.num(),
                VexRm::Reg(Xmm::X0.num()),
            )?;
        } else {
            self.zero_high_half(Xmm::X4.num())?;
        }
        self.fp_vector_store(result, Xmm::X4.num())
    }

    /// Repairs the FMULX zero-times-infinity lanes of the product in dst.
    ///
    /// FMUL alone turns 0 * inf into a NaN; FMULX wants a signed 2.0 instead. Nothing else about
    /// FMULX differs from FMUL, so every other lane (including an operand NaN) keeps the product
    /// and is repaired by the NaN selection afterwards.
    /// Leaves all-ones in xmm`mask` for the lanes where `a * b` is infinity times zero (in
    /// either order), using only XMM3..XMM7 (besides `mask`). `scalar` restricts the
    /// compares to lane 0, so an unrelated upper lane cannot raise an exception.
    ///
    /// FMULX and the reciprocal steps define that product as exactly 2.0 (with the operands'
    /// sign); the host multiplication would raise Invalid Operation for it, so the callers
    /// zero those lanes of the operands before multiplying.
    fn fp_inf_times_zero_mask(
        &mut self,
        double: bool,
        scalar: bool,
        mask: u8,
        a: u8,
        b: u8,
    ) -> Result<(), BackendError> {
        let cmp = if scalar {
            Vex128::new(
                VEX_MAP_0F,
                if double { VEX_PP_F2 } else { VEX_PP_F3 },
                false,
                0xC2,
            )
        } else {
            fp_vec_form(double, 0xC2)
        };
        let eq = Some(fp_cmp_imm(FpCmpPred::Eq));
        let (abs_a, abs_b, constant, inf_b) =
            (Xmm::X3.num(), Xmm::X5.num(), Xmm::X4.num(), Xmm::X7.num());
        self.load_constant(constant, fp_vector_abs_mask(double))?;
        self.vex(VEX_PAND, abs_a, a, VexRm::Reg(constant))?;
        self.vex(VEX_PAND, abs_b, b, VexRm::Reg(constant))?;
        self.load_constant(constant, fp_vector_infinity(double))?;
        self.vex_imm(cmp, Xmm::X6.num(), abs_a, VexRm::Reg(constant), eq)?;
        self.vex_imm(cmp, inf_b, abs_b, VexRm::Reg(constant), eq)?;
        self.vex_zero(constant)?;
        self.vex_imm(cmp, abs_a, abs_a, VexRm::Reg(constant), eq)?;
        self.vex_imm(cmp, abs_b, abs_b, VexRm::Reg(constant), eq)?;
        // (inf(a) AND zero(b)) OR (zero(a) AND inf(b)).
        self.vex(VEX_PAND, Xmm::X6.num(), Xmm::X6.num(), VexRm::Reg(abs_b))?;
        self.vex(VEX_PAND, inf_b, inf_b, VexRm::Reg(abs_a))?;
        self.vex(VEX_POR, mask, Xmm::X6.num(), VexRm::Reg(inf_b))?;
        Ok(())
    }

    fn fp_vector_mulx_fix(
        &mut self,
        double: bool,
        dst: u8,
        a: u8,
        b: u8,
    ) -> Result<(), BackendError> {
        let abs = Xmm::X4.num();
        let zero = Xmm::X5.num();
        let infinity = Xmm::X6.num();
        self.load_constant(abs, fp_vector_abs_mask(double))?;
        self.load_constant(zero, 0)?;
        self.load_constant(infinity, fp_vector_infinity(double))?;
        // XMM9 = |a|, XMM10 = |b|.
        self.vex(VEX_PAND, Xmm::X9.num(), a, VexRm::Reg(abs))?;
        self.vex(VEX_PAND, Xmm::X10.num(), b, VexRm::Reg(abs))?;
        // XMM11 = zero(a), XMM12 = zero(b), XMM13 = inf(a), XMM14 = inf(b).
        self.vex(
            if double { VEX_PCMPEQQ } else { VEX_PCMPEQD },
            Xmm::X11.num(),
            Xmm::X9.num(),
            VexRm::Reg(zero),
        )?;
        self.vex(
            if double { VEX_PCMPEQQ } else { VEX_PCMPEQD },
            Xmm::X12.num(),
            Xmm::X10.num(),
            VexRm::Reg(zero),
        )?;
        self.vex(
            if double { VEX_PCMPEQQ } else { VEX_PCMPEQD },
            Xmm::X13.num(),
            Xmm::X9.num(),
            VexRm::Reg(infinity),
        )?;
        self.vex(
            if double { VEX_PCMPEQQ } else { VEX_PCMPEQD },
            Xmm::X14.num(),
            Xmm::X10.num(),
            VexRm::Reg(infinity),
        )?;
        // hit = (inf(a) AND zero(b)) OR (zero(a) AND inf(b)).
        self.vex(
            VEX_PAND,
            Xmm::X9.num(),
            Xmm::X13.num(),
            VexRm::Reg(Xmm::X12.num()),
        )?;
        self.vex(
            VEX_PAND,
            Xmm::X10.num(),
            Xmm::X11.num(),
            VexRm::Reg(Xmm::X14.num()),
        )?;
        self.vex(
            VEX_POR,
            Xmm::X9.num(),
            Xmm::X9.num(),
            VexRm::Reg(Xmm::X10.num()),
        )?;
        self.fp_vector_mask_test(double, Xmm::X9.num())?;
        let done = self.asm.label();
        self.asm.jcc(Cond::E, done)?;
        // +-2.0 with the exclusive-or sign of the two operands.
        self.load_constant(Xmm::X10.num(), fp_vector_sign_mask(double))?;
        self.vex(VEX_PXOR, Xmm::X11.num(), a, VexRm::Reg(b))?;
        self.vex(
            VEX_PAND,
            Xmm::X11.num(),
            Xmm::X11.num(),
            VexRm::Reg(Xmm::X10.num()),
        )?;
        self.load_constant(Xmm::X10.num(), fp_vector_two(double))?;
        self.vex(
            VEX_POR,
            Xmm::X11.num(),
            Xmm::X11.num(),
            VexRm::Reg(Xmm::X10.num()),
        )?;
        self.fp_vector_blend(dst, dst, Xmm::X11.num(), Xmm::X9.num())?;
        self.asm.bind(done)?;
        Ok(())
    }

    /// Emits dst = min/max(a, b) with the A64 zero-sign tie rule.
    ///
    /// The host minps/maxps breaks a tie by returning the second source, which loses the
    /// +0.0/-0.0 sign. On an ordered tie the bitwise and (maximum) or or (minimum) of the two
    /// operands is exactly the architecturally required result, and it is the identity on equal
    /// non-zero values.
    fn fp_vector_minmax_body(&mut self, double: bool, is_max: bool) -> Result<(), BackendError> {
        let opcode = if is_max { 0x5F } else { 0x5D };
        self.fp_vector_arith(double, opcode, Xmm::X3.num(), Xmm::X0.num(), Xmm::X1.num())?;
        self.vex_imm(
            fp_vec_form(double, 0xC2),
            Xmm::X2.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
            Some(fp_cmp_imm(FpCmpPred::Eq)),
        )?;
        // XMM6 is the bitwise temporary: XMM4/XMM5 hold the original operands for the NaN
        // selection that the caller runs after this body.
        let bitwise = if is_max { 0x54 } else { 0x56 };
        self.fp_vector_arith(double, bitwise, Xmm::X6.num(), Xmm::X0.num(), Xmm::X1.num())?;
        self.fp_vector_blend(Xmm::X3.num(), Xmm::X3.num(), Xmm::X6.num(), Xmm::X2.num())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fp_vector_minmax(
        &mut self,
        op: FpBinaryOp,
        double: bool,
        lanes: u8,
        lane_bits: u16,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let is_max = matches!(op, FpBinaryOp::Max | FpBinaryOp::MaxNum);
        let numeric = matches!(op, FpBinaryOp::MinNum | FpBinaryOp::MaxNum);
        let cold = self.asm.label();
        let fast = self.asm.label();
        let done = self.asm.label();
        self.fp_vector_load_active(Xmm::X0.num(), lhs, lanes, lane_bits)?;
        self.fp_vector_load_active(Xmm::X1.num(), rhs, lanes, lane_bits)?;
        // The ordered fast path needs both operands NaN-free in every lane.
        self.fp_vector_nan_mask(double, Xmm::X2.num(), Xmm::X0.num())?;
        self.fp_vector_mask_test(double, Xmm::X2.num())?;
        self.asm.jcc(Cond::Ne, cold)?;
        self.fp_vector_nan_mask(double, Xmm::X2.num(), Xmm::X1.num())?;
        self.fp_vector_mask_test(double, Xmm::X2.num())?;
        self.asm.jcc(Cond::Ne, cold)?;

        self.asm.bind(fast)?;
        self.fp_vector_minmax_body(double, is_max)?;
        self.asm.jmp(done)?;

        self.asm.bind(cold)?;
        // Keep the original operands for the NaN selection, then substitute a lone quiet NaN
        // with the other operand: if exactly one side is a quiet NaN the other side is the
        // result, and if a signalling NaN is involved the selection below overrides it anyway.
        self.vex(VEX_MOVDQA, Xmm::X4.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        self.vex(VEX_MOVDQA, Xmm::X5.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        if numeric {
            self.load_constant(Xmm::X11.num(), fp_vector_quiet_bit(double))?;
            // XMM9 = isnan(a), XMM6 = isnan(b).
            self.fp_vector_nan_mask(double, Xmm::X9.num(), Xmm::X4.num())?;
            self.fp_vector_nan_mask(double, Xmm::X6.num(), Xmm::X5.num())?;
            // XMM10 = qNaN(a), XMM7 = qNaN(b).
            self.vex(
                VEX_PAND,
                Xmm::X10.num(),
                Xmm::X4.num(),
                VexRm::Reg(Xmm::X11.num()),
            )?;
            self.vex(
                if double { VEX_PCMPEQQ } else { VEX_PCMPEQD },
                Xmm::X10.num(),
                Xmm::X10.num(),
                VexRm::Reg(Xmm::X11.num()),
            )?;
            self.vex(
                VEX_PAND,
                Xmm::X10.num(),
                Xmm::X10.num(),
                VexRm::Reg(Xmm::X9.num()),
            )?;
            self.vex(
                VEX_PAND,
                Xmm::X7.num(),
                Xmm::X5.num(),
                VexRm::Reg(Xmm::X11.num()),
            )?;
            self.vex(
                if double { VEX_PCMPEQQ } else { VEX_PCMPEQD },
                Xmm::X7.num(),
                Xmm::X7.num(),
                VexRm::Reg(Xmm::X11.num()),
            )?;
            self.vex(
                VEX_PAND,
                Xmm::X7.num(),
                Xmm::X7.num(),
                VexRm::Reg(Xmm::X6.num()),
            )?;
            // a' = (qNaN(a) AND NOT isnan(b)) ? b : a, and symmetrically for b'.
            self.vex(
                VEX_PANDN,
                Xmm::X10.num(),
                Xmm::X6.num(),
                VexRm::Reg(Xmm::X10.num()),
            )?;
            self.fp_vector_blend(Xmm::X0.num(), Xmm::X0.num(), Xmm::X1.num(), Xmm::X10.num())?;
            self.vex(
                VEX_PANDN,
                Xmm::X7.num(),
                Xmm::X9.num(),
                VexRm::Reg(Xmm::X7.num()),
            )?;
            self.fp_vector_blend(Xmm::X1.num(), Xmm::X1.num(), Xmm::X0.num(), Xmm::X7.num())?;
        }
        // XMM7 = the lanes whose true result is a propagated NaN: the effective operands that
        // are still NaN. They all select from the original operands below, so the host
        // min/max runs with those lanes zeroed: MAXPS/MINPS raise Invalid Operation for a
        // quiet NaN, which FMAX/FMIN do not. A quiet compare of the original operands raises
        // it for exactly the signalling NaNs instead.
        self.fp_vector_nan_mask(double, Xmm::X7.num(), Xmm::X0.num())?;
        self.fp_vector_nan_mask(double, Xmm::X6.num(), Xmm::X1.num())?;
        self.vex(
            VEX_POR,
            Xmm::X7.num(),
            Xmm::X7.num(),
            VexRm::Reg(Xmm::X6.num()),
        )?;
        self.vex(
            VEX_PANDN,
            Xmm::X0.num(),
            Xmm::X7.num(),
            VexRm::Reg(Xmm::X0.num()),
        )?;
        self.vex(
            VEX_PANDN,
            Xmm::X1.num(),
            Xmm::X7.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        self.vex_imm(
            fp_vec_form(double, 0xC2),
            Xmm::X6.num(),
            Xmm::X4.num(),
            VexRm::Reg(Xmm::X5.num()),
            Some(fp_cmp_imm(FpCmpPred::Eq)),
        )?;
        self.fp_vector_minmax_body(double, is_max)?;
        self.vex(VEX_MOVDQA, Xmm::X6.num(), 0, VexRm::Reg(Xmm::X7.num()))?;
        self.fp_vector_mask_test(double, Xmm::X6.num())?;
        let replace = self.asm.label();
        self.asm.jcc(Cond::Ne, replace)?;
        self.asm.jmp(done)?;
        self.asm.bind(replace)?;
        self.fp_vector_process_nans(double, &[Xmm::X4.num(), Xmm::X5.num()])?;
        self.fp_vector_blend(Xmm::X3.num(), Xmm::X3.num(), Xmm::X8.num(), Xmm::X6.num())?;
        self.asm.bind(done)?;
        self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X3.num())?;
        self.fp_vector_store(result, Xmm::X3.num())
    }

    fn emit_fp_vector_fma(
        &mut self,
        op: FpFmaOp,
        lanes: u8,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let lane_bits = self.packed_lane_bits(a, "packed multiply-add")?;
        let double = lane_bits == 64;
        // vfmadd231: destination = src1 * src2 + destination. A64 operand roles map onto the
        // host NaN priority order (src1, then src2, then the destination), so the multiplicand
        // goes in vvvv, the multiplier in r/m and the addend in the destination.
        self.fp_vector_load_active(Xmm::X0.num(), c, lanes, lane_bits)?;
        self.fp_vector_load_active(Xmm::X1.num(), a, lanes, lane_bits)?;
        self.fp_vector_load_active(Xmm::X2.num(), b, lanes, lane_bits)?;
        if op.negates_product() {
            self.load_constant(Xmm::X6.num(), fp_vector_sign_mask(double))?;
            self.vex(
                fp_vec_form(double, 0x57),
                Xmm::X1.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X6.num()),
            )?;
        }
        if op.negates_addend() {
            self.load_constant(Xmm::X6.num(), fp_vector_sign_mask(double))?;
            self.vex(
                fp_vec_form(double, 0x57),
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X6.num()),
            )?;
        }
        self.vex(VEX_MOVDQA, Xmm::X3.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        let form = Vex128::new(VEX_MAP_0F38, VEX_PP_66, double, 0xB8);
        self.vex(
            form,
            Xmm::X0.num(),
            Xmm::X1.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X0.num())?;
        self.fp_vector_nan_fix(
            double,
            Xmm::X0.num(),
            &[Xmm::X1.num(), Xmm::X2.num(), Xmm::X3.num()],
        )?;
        self.fp_vector_store(result, Xmm::X0.num())
    }

    fn emit_fp_vector_cmp(
        &mut self,
        pred: FpCmpPred,
        absolute: bool,
        lanes: u8,
        lhs: ValueId,
        rhs: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let lane_bits = self.packed_lane_bits(lhs, "packed compare")?;
        let double = lane_bits == 64;
        self.fp_vector_load_active(Xmm::X0.num(), lhs, lanes, lane_bits)?;
        self.fp_vector_load_active(Xmm::X1.num(), rhs, lanes, lane_bits)?;
        if absolute {
            self.load_constant(Xmm::X2.num(), fp_vector_abs_mask(double))?;
            for source in [Xmm::X0.num(), Xmm::X1.num()] {
                self.vex(VEX_PAND, source, source, VexRm::Reg(Xmm::X2.num()))?;
            }
        }
        self.vex_imm(
            fp_vec_form(double, 0xC2),
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
            Some(fp_cmp_imm(pred)),
        )?;
        self.fp_vector_zero_upper(lanes, lane_bits, Xmm::X0.num())?;
        self.fp_vector_store(result, Xmm::X0.num())
    }

    /// Emits the packed conversion named by FpConvertOp.
    fn emit_fp_vector_convert(
        &mut self,
        op: FpConvertOp,
        lanes: u8,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let src_ty = self
            .function
            .value_type(value)
            .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
        let dst_ty = self
            .function
            .value_type(result)
            .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
        let dst_lane_bits = dst_ty
            .fp_lane_bits()
            .or_else(|| dst_ty.lane().map(|lane| lane.bits()))
            .or_else(|| dst_ty.int_bits())
            .or_else(|| src_ty.fp_lane_bits())
            .unwrap_or(32);
        let src_lane_bits = src_ty
            .fp_lane_bits()
            .or_else(|| src_ty.lane().map(|lane| lane.bits()))
            .unwrap_or(32);
        self.fp_vector_load_active(Xmm::X0.num(), value, lanes, src_lane_bits)?;
        self.emit_fp_vector_convert_body(op, src_ty, dst_ty)?;
        self.fp_vector_zero_upper(lanes, dst_lane_bits, Xmm::X0.num())?;
        self.fp_vector_store(result, Xmm::X0.num())
    }

    /// The packed conversion core: xmm0 enters and leaves with the value.
    fn emit_fp_vector_convert_body(
        &mut self,
        op: FpConvertOp,
        src_ty: Type,
        dst_ty: Type,
    ) -> Result<(), BackendError> {
        match op {
            FpConvertOp::Widen => {
                self.vex(VEX_CVTPS2PD, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
            }
            FpConvertOp::Narrow => {
                self.vex(VEX_CVTPD2PS, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
            }
            FpConvertOp::NarrowOdd => self.emit_packed_narrow_odd()?,
            FpConvertOp::WidenHalf => {
                self.vex(VEX_CVTPH2PS, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
            }
            FpConvertOp::NarrowHalf => {
                self.fp16_narrow(Xmm::X0.num(), Xmm::X0.num())?;
            }
            FpConvertOp::NarrowBf16 => {
                self.emit_bf16_narrow(Xmm::X0.num())?;
                self.load_constant(Xmm::X1.num(), u128::from_le_bytes(bf16_narrow_shuffle()))?;
                self.vex(
                    VEX_PSHUFB,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
            }
            FpConvertOp::WidenBf16 => {
                self.load_constant(Xmm::X1.num(), u128::from_le_bytes(bf16_widen_shuffle()))?;
                self.vex(
                    VEX_PSHUFB,
                    Xmm::X0.num(),
                    Xmm::X0.num(),
                    VexRm::Reg(Xmm::X1.num()),
                )?;
                self.emit_bf16_widen(Xmm::X0.num())?;
            }
            FpConvertOp::SCvtf | FpConvertOp::UCvtf => {
                let signed = op == FpConvertOp::SCvtf;
                if src_ty == Type::V128_I64 {
                    self.emit_packed_i64_to_f64(signed)?;
                } else if signed {
                    self.vex(VEX_CVTDQ2PS, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
                } else {
                    self.emit_packed_u32_to_f32()?;
                }
            }
            FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => {
                let signed = op == FpConvertOp::FCvtzs;
                if src_ty == Type::V128_F64 {
                    self.emit_packed_f64_to_i64(signed)?;
                } else {
                    self.emit_packed_f32_to_i32(signed)?;
                }
            }
        }
        let _ = dst_ty;
        Ok(())
    }

    /// Emits the packed fixed-point conversion named by `op` and `fbits`.
    fn emit_fp_vector_fixed_convert(
        &mut self,
        op: FpConvertOp,
        fbits: u8,
        lanes: u8,
        value: ValueId,
        result: ValueId,
    ) -> Result<(), BackendError> {
        let src_ty = self
            .function
            .value_type(value)
            .ok_or_else(|| BackendError::MalformedIr(format!("{value} has no type")))?;
        let dst_ty = self
            .function
            .value_type(result)
            .ok_or_else(|| BackendError::MalformedIr(format!("{result} has no type")))?;
        let float_ty = if matches!(op, FpConvertOp::SCvtf | FpConvertOp::UCvtf) {
            dst_ty
        } else {
            src_ty
        };
        let double = float_ty.fp_lane_bits() == Some(64);
        let exponent = if matches!(op, FpConvertOp::SCvtf | FpConvertOp::UCvtf) {
            -(i32::from(fbits))
        } else {
            i32::from(fbits)
        };
        let src_lane_bits = src_ty
            .fp_lane_bits()
            .or_else(|| src_ty.lane().map(|lane| lane.bits()))
            .unwrap_or(32);
        self.fp_vector_load_active(Xmm::X0.num(), value, lanes, src_lane_bits)?;
        if matches!(op, FpConvertOp::FCvtzs | FpConvertOp::FCvtzu) {
            // Clamp the magnitude to 2^40 (2^70 for binary64) first: still out of range
            // for every integer width after any scale, but the scale can no longer
            // overflow and raise Overflow/Inexact, which the Arm conversion (exact scaling,
            // then Invalid Operation alone) does not. MINPS/MAXPS return their second
            // source for a NaN, so a NaN lane passes through unchanged.
            let limit = if double {
                (1023u64 + 70) << 52
            } else {
                (127u64 + 40) << 23
            };
            let sign = if double { 1u64 << 63 } else { 1u64 << 31 };
            self.load_constant(Xmm::X1.num(), splat_lane(limit, double))?;
            self.vex(
                fp_vec_form(double, 0x5D),
                Xmm::X0.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X0.num()),
            )?;
            self.load_constant(Xmm::X1.num(), splat_lane(limit | sign, double))?;
            self.vex(
                fp_vec_form(double, 0x5F),
                Xmm::X0.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X0.num()),
            )?;
            self.fp_vector_scale(double, exponent)?;
        }
        self.emit_fp_vector_convert_body(op, src_ty, dst_ty)?;
        if matches!(op, FpConvertOp::SCvtf | FpConvertOp::UCvtf) {
            self.fp_vector_scale(double, exponent)?;
        }
        let dst_lane_bits = dst_ty
            .fp_lane_bits()
            .or_else(|| dst_ty.lane().map(|lane| lane.bits()))
            .or_else(|| dst_ty.int_bits())
            .or_else(|| float_ty.fp_lane_bits())
            .unwrap_or(32);
        self.fp_vector_zero_upper(lanes, dst_lane_bits, Xmm::X0.num())?;
        self.fp_vector_store(result, Xmm::X0.num())
    }

    /// Multiplies every lane of xmm0 by `2^exponent` (an exact power-of-two scale).
    fn fp_vector_scale(&mut self, double: bool, exponent: i32) -> Result<(), BackendError> {
        let bits = if double {
            (((exponent + 1023) as u64) << 52) & 0x7ff0_0000_0000_0000
        } else {
            (((exponent + 127) as u64) << 23) & 0x7f80_0000
        };
        self.load_constant(Xmm::X1.num(), splat_lane(bits, double))?;
        self.vex(
            fp_vec_form(double, 0x59),
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )
    }

    /// FCVTXN: narrow binary64 to binary32 with round-to-odd.
    ///
    /// The architecture defines the finite cases as truncation toward zero with the result LSB
    /// forced to one whenever the value was inexact, an overflowing finite value becomes the
    /// signed maximum finite value (not an infinity), and a NaN keeps its sign, takes the quiet
    /// bit and the high 23 payload bits. The lane is evaluated entirely in a GPR, so the result
    /// does not depend on the host conversion's rounding or NaN handling.
    fn emit_packed_narrow_odd(&mut self) -> Result<(), BackendError> {
        let frac_mask: u64 = (1u64 << 52) - 1;
        for lane in 0..2 {
            self.vex_imm(
                VEX_PEXTRQ,
                Reg::RAX.num(),
                0,
                VexRm::Reg(Xmm::X0.num()),
                Some(lane),
            )?;
            let not_special = self.asm.label();
            let nan = self.asm.label();
            let normal = self.asm.label();
            let check_low = self.asm.label();
            let normal32 = self.asm.label();
            let subnormal32 = self.asm.label();
            let exact = self.asm.label();
            let done = self.asm.label();

            // R8 = the binary32 sign bit, R9 = exponent field, R10 = fraction.
            self.asm.mov_rr(Reg::R8, Reg::RAX)?;
            self.asm.shr_r(Reg::R8, ShiftCount::Imm(32))?;
            self.asm.and_ri(Reg::R8D, -2147483648)?;
            self.asm.mov_rr(Reg::R9, Reg::RAX)?;
            self.asm.shr_r(Reg::R9, ShiftCount::Imm(52))?;
            self.asm.and_ri(Reg::R9, 0x7ff)?;
            self.asm.mov_rr(Reg::R10, Reg::RAX)?;
            self.asm.movabs(Reg::R11, frac_mask)?;
            self.asm.and_rr(Reg::R10, Reg::R11)?;

            self.asm.cmp_ri(Reg::R9, 0x7ff)?;
            self.asm.jcc(Cond::Ne, not_special)?;
            self.asm.test_rr(Reg::R10, Reg::R10)?;
            self.asm.jcc(Cond::Ne, nan)?;
            // Infinity keeps its sign.
            self.asm.mov_ri(Reg::EAX, 0x7f80_0000)?;
            self.asm.or_rr(Reg::EAX, Reg::R8D)?;
            self.asm.jmp(done)?;
            self.asm.bind(nan)?;
            // A signalling NaN raises Invalid Operation.
            let quiet_nan = self.asm.label();
            self.asm.movabs(Reg::R11, 1u64 << 51)?;
            self.asm.test_rr(Reg::R10, Reg::R11)?;
            self.asm.jcc(Cond::Ne, quiet_nan)?;
            self.raise_fpsr(FPSR_IOC)?;
            self.asm.bind(quiet_nan)?;
            self.asm.mov_rr(Reg::RAX, Reg::R10)?;
            self.asm.shr_r(Reg::RAX, ShiftCount::Imm(29))?;
            self.asm.mov_ri(Reg::R11, 0x7fc0_0000)?;
            self.asm.or_rr(Reg::RAX, Reg::R11)?;
            self.asm.or_rr(Reg::EAX, Reg::R8D)?;
            self.asm.jmp(done)?;

            self.asm.bind(not_special)?;
            self.asm.test_rr(Reg::R9, Reg::R9)?;
            self.asm.jcc(Cond::Ne, normal)?;
            self.asm.test_rr(Reg::R10, Reg::R10)?;
            let zero = self.asm.label();
            self.asm.jcc(Cond::E, zero)?;
            // Every binary64 subnormal is far below the binary32 minimum subnormal.
            self.raise_fpsr(FPSR_UFC | FPSR_IXC)?;
            self.asm.mov_ri(Reg::EAX, 1)?;
            self.asm.or_rr(Reg::EAX, Reg::R8D)?;
            self.asm.jmp(done)?;
            self.asm.bind(zero)?;
            self.asm.mov_rr(Reg::EAX, Reg::R8D)?;
            self.asm.jmp(done)?;

            self.asm.bind(normal)?;
            // R9 = unbiased exponent.
            self.asm.sub_ri(Reg::R9, 1023)?;
            self.asm.cmp_ri(Reg::R9, 127)?;
            self.asm.jcc(Cond::Le, check_low)?;
            // Overflow clamps to the signed maximum finite value.
            self.raise_fpsr(FPSR_OFC | FPSR_IXC)?;
            self.asm.mov_ri(Reg::EAX, 0x7f7f_ffff)?;
            self.asm.or_rr(Reg::EAX, Reg::R8D)?;
            self.asm.jmp(done)?;

            self.asm.bind(check_low)?;
            self.asm.cmp_ri(Reg::R9, -126)?;
            self.asm.jcc(Cond::Ge, normal32)?;
            self.asm.cmp_ri(Reg::R9, -149)?;
            self.asm.jcc(Cond::Ge, subnormal32)?;
            // Below the binary32 subnormal range: truncate to zero, then set the LSB.
            self.raise_fpsr(FPSR_UFC | FPSR_IXC)?;
            self.asm.mov_ri(Reg::EAX, 1)?;
            self.asm.or_rr(Reg::EAX, Reg::R8D)?;
            self.asm.jmp(done)?;

            self.asm.bind(normal32)?;
            // exponent32 = e + 127, mantissa = the top 23 fraction bits.
            self.asm.add_ri(Reg::R9, 127)?;
            self.asm.shl_r(Reg::R9, ShiftCount::Imm(23))?;
            self.asm.mov_rr(Reg::RAX, Reg::R10)?;
            self.asm.shr_r(Reg::RAX, ShiftCount::Imm(29))?;
            self.asm.or_rr(Reg::RAX, Reg::R9)?;
            self.asm.mov_rr(Reg::RCX, Reg::R10)?;
            self.asm.and_ri(Reg::RCX, (1 << 29) - 1)?;
            self.asm.test_rr(Reg::RCX, Reg::RCX)?;
            self.asm.jcc(Cond::E, exact)?;
            self.raise_fpsr(FPSR_IXC)?;
            self.asm.or_ri(Reg::EAX, 1)?;
            self.asm.jmp(exact)?;

            self.asm.bind(subnormal32)?;
            // shift = -97 - e; q = ((1<<52) | frac) >> shift, sticky into the LSB.
            self.asm.mov_rr(Reg::RCX, Reg::R9)?;
            self.asm.neg_r(Reg::RCX)?;
            self.asm.sub_ri(Reg::RCX, 97)?;
            self.asm.movabs(Reg::R11, 1u64 << 52)?;
            self.asm.or_rr(Reg::R10, Reg::R11)?;
            self.asm.mov_rr(Reg::RAX, Reg::R10)?;
            self.asm.shr_r(Reg::RAX, ShiftCount::Cl)?;
            self.asm.mov_ri(Reg::R11, 1)?;
            self.asm.shl_r(Reg::R11, ShiftCount::Cl)?;
            self.asm.sub_ri(Reg::R11, 1)?;
            self.asm.test_rr(Reg::R10, Reg::R11)?;
            self.asm.jcc(Cond::E, exact)?;
            // An inexact subnormal result underflows.
            self.raise_fpsr(FPSR_UFC | FPSR_IXC)?;
            self.asm.or_ri(Reg::EAX, 1)?;

            self.asm.bind(exact)?;
            self.asm.or_rr(Reg::EAX, Reg::R8D)?;
            self.asm.bind(done)?;
            self.vex_imm(
                VEX_PINSRD,
                Xmm::X0.num(),
                Xmm::X0.num(),
                VexRm::Reg(Reg::EAX.num()),
                Some(lane),
            )?;
        }
        Ok(())
    }

    /// xmm0 = float(xmm0) for four unsigned 32-bit lanes.
    ///
    /// cvtdq2ps is the signed conversion, so each lane is split into its 16-bit halves: both
    /// convert exactly, scaling the high half by 2^16 is exact, and the single rounding of
    /// their sum is the correctly rounded conversion (with exactly its Inexact). Converting
    /// the low 31 bits and adding 2^31 instead rounds twice, which is wrong for, e.g.,
    /// 0xC000017F.
    fn emit_packed_u32_to_f32(&mut self) -> Result<(), BackendError> {
        self.load_constant(Xmm::X2.num(), splat_lane(0xffff, false))?;
        self.vex(
            VEX_PAND,
            Xmm::X1.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.vex(VEX_CVTDQ2PS, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X1.num()))?;
        self.shift_lane_immediate(VectorLane::S, 2, Xmm::X0.num(), 16)?;
        self.vex(VEX_CVTDQ2PS, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
        self.load_constant(Xmm::X2.num(), splat_lane(0x4780_0000, false))?; // 65536.0
        self.vex(
            fp_vec_form(false, 0x59),
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X2.num()),
        )?;
        self.vex(
            fp_vec_form(false, 0x58),
            Xmm::X0.num(),
            Xmm::X0.num(),
            VexRm::Reg(Xmm::X1.num()),
        )?;
        Ok(())
    }

    /// xmm0 = (double)xmm0 for the two binary64 lanes of an i64 container, one lane at a time
    /// because the host has no packed 64-bit integer-to-float conversion.
    fn emit_packed_i64_to_f64(&mut self, signed: bool) -> Result<(), BackendError> {
        let op = if signed {
            FpConvertOp::SCvtf
        } else {
            FpConvertOp::UCvtf
        };
        // Convert the high lane first: the core clobbers rcx, and the low lane's value is
        // reloaded from the container afterwards.
        self.vex_imm(
            VEX_PEXTRQ,
            Reg::RAX.num(),
            0,
            VexRm::Reg(Xmm::X0.num()),
            Some(1),
        )?;
        self.emit_int_to_fp_core(op, 64, true, Reg::RAX, Xmm::X9.num())?;
        self.vex(
            VEX_MOVQ_TO_GPR,
            Reg::RAX.num(),
            0,
            VexRm::Reg(Xmm::X0.num()),
        )?;
        self.emit_int_to_fp_core(op, 64, true, Reg::RAX, Xmm::X8.num())?;
        self.vex(
            vex_unpack(false, VectorLane::D),
            Xmm::X0.num(),
            Xmm::X8.num(),
            VexRm::Reg(Xmm::X9.num()),
        )
    }

    /// xmm0 = (long long)xmm0 for the two binary64 lanes; saturating and truncating.
    fn emit_packed_f64_to_i64(&mut self, signed: bool) -> Result<(), BackendError> {
        // The high lane's binary64 value moves to XMM9 first, then the low lane converts and
        // keeps its integer result in XMM8 so the single scratch GPR is free for the second
        // conversion. vpinsrq takes its inserted value from a GPR, not from an XMM register.
        self.vex_imm(
            VEX_PEXTRQ,
            Reg::RAX.num(),
            0,
            VexRm::Reg(Xmm::X0.num()),
            Some(1),
        )?;
        self.vex(
            VEX_MOVQ_FROM_GPR,
            Xmm::X9.num(),
            0,
            VexRm::Reg(Reg::RAX.num()),
        )?;
        self.vex(
            VEX_MOVQ_ZERO_HIGH,
            Xmm::X8.num(),
            0,
            VexRm::Reg(Xmm::X0.num()),
        )?;
        self.emit_fp_to_int_core(signed, 64, Xmm::X8.num(), Reg::RAX)?;
        self.vex(
            VEX_MOVQ_FROM_GPR,
            Xmm::X8.num(),
            0,
            VexRm::Reg(Reg::RAX.num()),
        )?;
        self.emit_fp_to_int_core(signed, 64, Xmm::X9.num(), Reg::RAX)?;
        self.vex_imm(
            VEX_PINSRQ,
            Xmm::X8.num(),
            Xmm::X8.num(),
            VexRm::Reg(Reg::RAX.num()),
            Some(1),
        )?;
        self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X8.num()))
    }

    /// xmm0 = trunc(xmm0) for four binary32 lanes, saturating exactly as FCVTZS/FCVTZU.
    ///
    /// cvttps2dq truncates but returns the integer indefinite for NaN and for a positive
    /// out-of-range value, so those lanes are repaired: a NaN converts to zero, a value at or
    /// above the destination maximum saturates, and an unsigned conversion additionally maps
    /// every negative value to zero and splits at 2^31 (subtracting 2^31 is exact in binary32
    /// over the whole [2^31, 2^32) range, so the split conversion is correctly rounded).
    fn emit_packed_f32_to_i32(&mut self, signed: bool) -> Result<(), BackendError> {
        if signed {
            self.vex(VEX_CVTTPS2DQ, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X0.num()))?;
            self.fp_vector_nan_mask(false, Xmm::X2.num(), Xmm::X0.num())?;
            self.vex(
                VEX_PANDN,
                Xmm::X1.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            self.load_constant(Xmm::X3.num(), splat_lane(0x4f00_0000, false))?;
            self.vex_imm(
                fp_vec_form(false, 0xC2),
                Xmm::X2.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X3.num()),
                Some(fp_cmp_imm(FpCmpPred::Ge)),
            )?;
            self.load_constant(Xmm::X3.num(), splat_lane(0x7fff_ffff, false))?;
            self.fp_vector_blend(Xmm::X1.num(), Xmm::X1.num(), Xmm::X3.num(), Xmm::X2.num())?;
        } else {
            // XMM2 = the lanes at or above 2^31.
            self.load_constant(Xmm::X3.num(), splat_lane(0x4f00_0000, false))?;
            self.vex_imm(
                fp_vec_form(false, 0xC2),
                Xmm::X2.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X3.num()),
                Some(fp_cmp_imm(FpCmpPred::Ge)),
            )?;
            // xs = x - (2^31 where the lane is high).
            self.vex(
                VEX_PAND,
                Xmm::X4.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X3.num()),
            )?;
            // A lane at or below -1.0, or at or above 2^32, truncates out of range: Invalid
            // Operation and no Inexact. Converting +infinity in its place raises exactly that
            // (and inf - 2^31 is exact); the lane's result is still chosen below from the
            // original value.
            self.load_constant(Xmm::X7.num(), splat_lane(0xbf80_0000, false))?;
            self.vex_imm(
                fp_vec_form(false, 0xC2),
                Xmm::X6.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X7.num()),
                Some(CMP_LE_OQ),
            )?;
            self.load_constant(Xmm::X7.num(), splat_lane(0x4f80_0000, false))?;
            self.vex_imm(
                fp_vec_form(false, 0xC2),
                Xmm::X7.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X7.num()),
                Some(CMP_GE_OQ),
            )?;
            self.vex(
                VEX_POR,
                Xmm::X6.num(),
                Xmm::X6.num(),
                VexRm::Reg(Xmm::X7.num()),
            )?;
            self.load_constant(Xmm::X7.num(), splat_lane(0x7f80_0000, false))?;
            self.fp_vector_blend(Xmm::X7.num(), Xmm::X0.num(), Xmm::X7.num(), Xmm::X6.num())?;
            self.vex(
                fp_vec_form(false, 0x5C),
                Xmm::X5.num(),
                Xmm::X7.num(),
                VexRm::Reg(Xmm::X4.num()),
            )?;
            self.vex(VEX_CVTTPS2DQ, Xmm::X1.num(), 0, VexRm::Reg(Xmm::X5.num()))?;
            // Add the top bit back where the lane was high.
            self.load_constant(Xmm::X3.num(), splat_lane(0x8000_0000, false))?;
            self.vex(
                VEX_PAND,
                Xmm::X4.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X3.num()),
            )?;
            self.vex(
                VEX_PADDD,
                Xmm::X1.num(),
                Xmm::X1.num(),
                VexRm::Reg(Xmm::X4.num()),
            )?;
            // A negative or NaN lane converts to zero.
            self.load_constant(Xmm::X3.num(), 0)?;
            self.vex_imm(
                fp_vec_form(false, 0xC2),
                Xmm::X2.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X3.num()),
                Some(fp_cmp_imm(FpCmpPred::Lt)),
            )?;
            self.fp_vector_nan_mask(false, Xmm::X4.num(), Xmm::X0.num())?;
            self.vex(
                VEX_POR,
                Xmm::X2.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X4.num()),
            )?;
            self.vex(
                VEX_PANDN,
                Xmm::X1.num(),
                Xmm::X2.num(),
                VexRm::Reg(Xmm::X1.num()),
            )?;
            // A lane at or above 2^32 saturates to the unsigned maximum.
            self.load_constant(Xmm::X3.num(), splat_lane(0x4f80_0000, false))?;
            self.vex_imm(
                fp_vec_form(false, 0xC2),
                Xmm::X2.num(),
                Xmm::X0.num(),
                VexRm::Reg(Xmm::X3.num()),
                Some(fp_cmp_imm(FpCmpPred::Ge)),
            )?;
            self.load_constant(Xmm::X3.num(), splat_lane(0xffff_ffff, false))?;
            self.fp_vector_blend(Xmm::X1.num(), Xmm::X1.num(), Xmm::X3.num(), Xmm::X2.num())?;
        }
        self.vex(VEX_MOVDQA, Xmm::X0.num(), 0, VexRm::Reg(Xmm::X1.num()))
    }
}

// ---------------------------------------------------------------------------
// VEX-encoded 128-bit integer vector instructions
// ---------------------------------------------------------------------------

/// Opcode map of a VEX instruction.
const VEX_MAP_0F: u8 = 1;
/// Opcode map `0F 38` of a VEX instruction.
const VEX_MAP_0F38: u8 = 2;
/// Opcode map `0F 3A` of a VEX instruction.
const VEX_MAP_0F3A: u8 = 3;

/// Mandatory-prefix field of a VEX instruction (the low two bits of its last opcode byte).
///
/// `01b` is `66` and `10b` is `F3`; those are the only two prefixes the forms below use.
const VEX_PP_66: u8 = 1;
const VEX_PP_F3: u8 = 2;

/// One VEX-encoded instruction form: map, mandatory prefix, `W` and the opcode byte.
///
/// `rox-asm`'s VEX surface is the T1 template vocabulary (`vmovdqu`/`vmovdqa`, `vpadd*`,
/// `vpxor`, `vpcmpeq*`, `vpshufb`, `vzeroupper`). The 128-bit vector lowerings here need a
/// few more forms (`vpsub*`, `vpand`/`vpor`, `vpcmpgt*`, `vpbroadcast*`, `vmovd`/`vmovq`), so they
/// are encoded here. Every form is `VEX.128` (`L = 0`), which zeroes bits 255:128 of the
/// destination: generated code therefore never dirties the upper YMM halves and needs no
/// `vzeroupper` before it returns to its caller.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Vex128 {
    map: u8,
    pp: u8,
    w: bool,
    opcode: u8,
}

impl Vex128 {
    const fn new(map: u8, pp: u8, w: bool, opcode: u8) -> Self {
        Vex128 { map, pp, w, opcode }
    }
}

/// The third operand of a VEX instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VexRm {
    /// A ModRM `r/m` register: an XMM register for the vector ALU forms and a GPR for
    /// `vmovd`/`vmovq`.
    Reg(u8),
    /// A base-plus-displacement memory operand.
    Mem(Mem),
}

/// `vmovd xmm, r32`: move a GPR's low 32 bits into an XMM register
/// (VEX.128.66.0F.W0 6E).
const VEX_MOVD_FROM_GPR: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x6E);
/// `vmovq xmm, r64`: move a GPR's 64 bits into an XMM register
/// (VEX.128.66.0F.W1 6E).
const VEX_MOVQ_FROM_GPR: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, true, 0x6E);
/// `vmovq xmm, xmm`: move the low quadword and zero bits 127:64 (VEX.128.F3.0F.WIG 7E).
///
/// This is the `Q = 0` write rule: an A64 instruction with `Q = 0` produces a 64-bit result
/// and the upper half of the architectural V register is zero. The `F3` prefix selects the
/// xmm-destination form of MOVQ; `66` with `W = 0` would be `vmovd r32, xmm`.
const VEX_MOVQ_ZERO_HIGH: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_F3, false, 0x7E);
/// `vpxor` (VEX.128.66.0F EF).
const VEX_PXOR: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xEF);
/// `vpcmpeqd` (VEX.128.66.0F 76); with both sources being the same register it
/// materialises all-ones.
const VEX_PCMPEQD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x76);
/// `vpor` (VEX.128.66.0F EB).
const VEX_POR: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xEB);
/// `vpshufb` (VEX.128.66.0F38 00).
const VEX_PSHUFB: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x00);
/// `vpalignr` (VEX.128.66.0F3A 0F).
const VEX_PALIGNR: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, false, 0x0F);
/// `vpackuswb` (VEX.128.66.0F 67).
const VEX_PACKUSWB: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x67);
/// `vpsllw/d/q` immediate form: opcode 71/72/73, ModRM.reg /6, destination in VEX.vvvv.
const VEX_SHIFT_WORD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x71);
/// `vpslld` immediate form (opcode 72, ModRM.reg /6).
const VEX_SHIFT_DWORD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x72);
/// `vpsllq`/`vpsrlq`/`vpsrldq` immediate form (opcode 73).
const VEX_SHIFT_QWORD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x73);
/// `vpinsrb` (VEX.128.66.0F3A 20).
const VEX_PINSRB: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, false, 0x20);
/// `vpinsrw` (VEX.128.66.0F C4).
const VEX_PINSRW: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xC4);
/// `vpinsrd` (VEX.128.66.0F3A 22, W0).
const VEX_PINSRD: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, false, 0x22);
/// `vpinsrq` (VEX.128.66.0F3A 22, W1).
const VEX_PINSRQ: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, true, 0x22);
/// `vpextrb` (VEX.128.66.0F3A 14).
const VEX_PEXTRB: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, false, 0x14);
/// `vpextrw` (VEX.128.66.0F3A 15, the zero-extending register form).
const VEX_PEXTRW: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, false, 0x15);
/// `vpextrd` (VEX.128.66.0F3A 16, W0).
const VEX_PEXTRD: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, false, 0x16);
/// `vpextrq` (VEX.128.66.0F3A 16, W1).
const VEX_PEXTRQ: Vex128 = Vex128::new(VEX_MAP_0F3A, VEX_PP_66, true, 0x16);
/// `vpcmpgtq` (VEX.128.66.0F38 37, W1).
const VEX_PCMPGTQ: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, true, 0x37);
/// `vpsubusb` (VEX.128.66.0F D8).
const VEX_PSUBUSB: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xD8);
/// `vpsubd` (VEX.128.66.0F FA).
const VEX_PSUBD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xFA);
/// `vpsubq` (VEX.128.66.0F FB).
const VEX_PSUBQ: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xFB);
/// `vpsllvd`: per-lane 32-bit left shift by a count vector (VEX.128.66.0F38 47, W0).
const VEX_PSLLVD: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x47);
/// `vpsllvq`: per-lane 64-bit left shift by a count vector (VEX.128.66.0F38 47, W1).
const VEX_PSLLVQ: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, true, 0x47);
/// `vpsrlvd`: per-lane 32-bit logical right shift (VEX.128.66.0F38 45, W0).
const VEX_PSRLVD: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x45);
/// `vpsrlvq`: per-lane 64-bit logical right shift (VEX.128.66.0F38 45, W1).
const VEX_PSRLVQ: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, true, 0x45);
/// `vpsravd`: per-lane 32-bit arithmetic right shift (VEX.128.66.0F38 46, W0).
const VEX_PSRAVD: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x46);
/// `vpcmpgtd` (VEX.128.66.0F 66).
const VEX_PCMPGTD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x66);
/// `vpand` (VEX.128.66.0F DB).
const VEX_PAND: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xDB);
/// `vpandn`: `~src1 & src2` (VEX.128.66.0F DF).
const VEX_PANDN: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xDF);
/// `vpmullw` (VEX.128.66.0F D5).
const VEX_PMULLW: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xD5);
/// `vpmulld` (VEX.128.66.0F38 40).
const VEX_PMULLD: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x40);
/// `vpmuldq`: signed 32x32 -> 64 products of the even dwords (VEX.128.66.0F38.WIG 28).
const VEX_PMULDQ: Vex128 = Vex128::new(VEX_MAP_0F38, VEX_PP_66, true, 0x28);
/// `vpmuludq`: unsigned 32x32 -> 64 products of the even dwords (VEX.128.66.0F F4).
const VEX_PMULUDQ: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xF4);
/// `vpshufd` (VEX.128.66.0F 70).
const VEX_PSHUFD: Vex128 = Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x70);

/// The sign bit of every lane of a 128-bit container.
fn lane_sign_mask(lane: VectorLane) -> u128 {
    let step = u32::from(lane.bits());
    let mut mask = 0u128;
    let mut bit = step - 1;
    while bit < 128 {
        mask |= 1u128 << bit;
        bit += step;
    }
    mask
}

/// `vpunpckl*`/`vpunpckh*` for one lane width.
const fn vex_unpack(high: bool, lane: VectorLane) -> Vex128 {
    let opcode = match (high, lane) {
        (false, VectorLane::B) => 0x60,
        (false, VectorLane::H) => 0x61,
        (false, VectorLane::S) => 0x62,
        (false, VectorLane::D) => 0x6C,
        (true, VectorLane::B) => 0x68,
        (true, VectorLane::H) => 0x69,
        (true, VectorLane::S) => 0x6A,
        (true, VectorLane::D) => 0x6D,
    };
    Vex128::new(VEX_MAP_0F, VEX_PP_66, false, opcode)
}

/// The byte-selection masks of one whole-container permutation.
///
/// `a` and `b` are `vpshufb` controls: byte `j` of the result is byte `a[j]` of the first
/// source when `a[j] < 0x80`, byte `b[j]` of the second when `b[j] < 0x80`, and zero when both
/// are `0x80`. The masks are derived from the A64 definitions with the same element count the
/// interpreter uses, so `q = false` also zeroes the high half (every control byte there is
/// `0x80`).
fn vector_permute_masks(op: VectorPermuteOp, lane: VectorLane, q: bool) -> ([u8; 16], [u8; 16]) {
    let esize = usize::from(lane.bits() / 8);
    let lanes = if q {
        128usize / usize::from(lane.bits())
    } else {
        64usize / usize::from(lane.bits())
    };
    let mut a = [0x80u8; 16];
    let mut b = [0x80u8; 16];
    for index in 0..lanes {
        let (source, element) = match op {
            VectorPermuteOp::Uzp1 => {
                let even = 2 * index;
                if even < lanes {
                    (0, even)
                } else {
                    (1, even - lanes)
                }
            }
            VectorPermuteOp::Uzp2 => {
                let odd = 2 * index + 1;
                if odd < lanes {
                    (0, odd)
                } else {
                    (1, odd - lanes)
                }
            }
            VectorPermuteOp::Zip1 => (index & 1, index / 2),
            VectorPermuteOp::Zip2 => (index & 1, lanes / 2 + index / 2),
            VectorPermuteOp::Trn1 => (index & 1, index & !1),
            VectorPermuteOp::Trn2 => (index & 1, (index & !1) + 1),
        };
        for byte in 0..esize {
            let out = index * esize + byte;
            let from = element * esize + byte;
            if source == 0 {
                a[out] = from as u8;
            } else {
                b[out] = from as u8;
            }
        }
    }
    (a, b)
}

/// The `vpshufb` control that groups a container's even and odd lanes.
///
/// Byte `i * esize + k` of the low 64 bits is source lane `2i`, and byte
/// `(half + i) * esize + k` of the high 64 bits is source lane `2i + 1`, where `half` is the
/// number of lanes in one 64-bit half. Bytes the pairwise operation never reads are `0x80`, the
/// `vpshufb` zero selector.
fn pairwise_shuffle_mask(lane: VectorLane) -> [u8; 16] {
    let esize = usize::from(lane.bits() / 8);
    let half = 128 / usize::from(lane.bits()) / 2;
    let mut mask = [0x80u8; 16];
    for index in 0..half {
        for byte in 0..esize {
            mask[index * esize + byte] = ((2 * index) * esize + byte) as u8;
            mask[(half + index) * esize + byte] = ((2 * index + 1) * esize + byte) as u8;
        }
    }
    mask
}

/// The `vpmin*`/`vpmax*` form for a pairwise signed/unsigned extreme at one lane width.
///
/// A64 has no `.2d` pairwise maximum or minimum and AVX2 has no 64-bit lane form either, so
/// `VectorLane::D` is rejected by the caller and this function only covers 8-, 16- and 32-bit
/// lanes.
fn vex_pairwise_extreme(op: VectorPairwiseOp, lane: VectorLane) -> Vex128 {
    match (op, lane) {
        (VectorPairwiseOp::Umax, VectorLane::B) => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xde),
        (VectorPairwiseOp::Umax, VectorLane::H) => {
            Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3e)
        }
        (VectorPairwiseOp::Umax, VectorLane::S) => {
            Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3f)
        }
        (VectorPairwiseOp::Smax, VectorLane::B) => {
            Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3c)
        }
        (VectorPairwiseOp::Smax, VectorLane::H) => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xee),
        (VectorPairwiseOp::Smax, VectorLane::S) => {
            Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3d)
        }
        (VectorPairwiseOp::Umin, VectorLane::B) => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xda),
        (VectorPairwiseOp::Umin, VectorLane::H) => {
            Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3a)
        }
        (VectorPairwiseOp::Umin, VectorLane::S) => {
            Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3b)
        }
        (VectorPairwiseOp::Smin, VectorLane::B) => {
            Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x38)
        }
        (VectorPairwiseOp::Smin, VectorLane::H) => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xea),
        (VectorPairwiseOp::Smin, VectorLane::S) => {
            Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x39)
        }
        (VectorPairwiseOp::Add, _) | (_, VectorLane::D) => {
            // The caller selects the lane-wise add form itself and rejects 64-bit extremes.
            VEX_PXOR
        }
    }
}

/// The value one in every lane of a halving operation's width.
///
/// The halving correction is a single bit per lane, so the mask is not the all-ones-in-every-byte
/// constant: a 16-bit lane needs 0x0001, not 0x0101.
const fn halving_ones(lane: VectorLane) -> u128 {
    match lane {
        VectorLane::B => u128::from_le_bytes([1; 16]),
        VectorLane::H => splat_half(1),
        VectorLane::S => splat_dword(1),
        VectorLane::D => (1u128) | (1u128 << 64),
    }
}

/// The vpmax*/vpmin* form for one signed or unsigned extreme at one lane width.
///
/// SSE2 provides the byte and word forms and SSE4.1 the signed byte, the unsigned word and the
/// signed/unsigned dword forms; AVX2 has no 64-bit lane form, which is why A64 encodes none.
fn vex_lane_extreme(op: VectorBinOp, lane: VectorLane) -> Vex128 {
    match (op, lane) {
        (VectorBinOp::Umax, VectorLane::B) => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xde),
        (VectorBinOp::Umax, VectorLane::H) => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3e),
        (VectorBinOp::Umax, VectorLane::S) => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3f),
        (VectorBinOp::Smax, VectorLane::B) => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3c),
        (VectorBinOp::Smax, VectorLane::H) => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xee),
        (VectorBinOp::Smax, VectorLane::S) => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3d),
        (VectorBinOp::Umin, VectorLane::B) => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xda),
        (VectorBinOp::Umin, VectorLane::H) => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3a),
        (VectorBinOp::Umin, VectorLane::S) => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x3b),
        (VectorBinOp::Smin, VectorLane::B) => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x38),
        (VectorBinOp::Smin, VectorLane::H) => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xea),
        (VectorBinOp::Smin, VectorLane::S) => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x39),
        (_, VectorLane::D) => {
            // A64 encodes no 64-bit lane extreme, so check_inst rejects it first.
            unreachable!("a 64-bit lane minimum/maximum is rejected by the verifier")
        }
        _ => unreachable!("only the extreme operations reach vex_lane_extreme"),
    }
}

/// The host saturating add/subtract form for 8- and 16-bit lanes, if there is one.
///
/// SSE2 has signed and unsigned saturating byte and word add/subtract (vpaddsb, vpaddusw,
/// vpsubusb, ...); there is no 32- or 64-bit form, so those widths are composed by the caller.
fn vex_lane_saturating(op: VectorBinOp, lane: VectorLane) -> Option<Vex128> {
    let opcode = match (op, lane) {
        (VectorBinOp::Sqadd, VectorLane::B) => 0xec,
        (VectorBinOp::Sqadd, VectorLane::H) => 0xed,
        (VectorBinOp::Uqadd, VectorLane::B) => 0xdc,
        (VectorBinOp::Uqadd, VectorLane::H) => 0xdd,
        (VectorBinOp::Sqsub, VectorLane::B) => 0xe8,
        (VectorBinOp::Sqsub, VectorLane::H) => 0xe9,
        (VectorBinOp::Uqsub, VectorLane::B) => 0xd8,
        (VectorBinOp::Uqsub, VectorLane::H) => 0xd9,
        _ => return None,
    };
    Some(Vex128::new(VEX_MAP_0F, VEX_PP_66, false, opcode))
}

/// The vpshufb control that rotates every group of live lanes by shift bytes.
///
/// A reduction over live_bytes bytes is a chain of lane-wise operations against a copy of the
/// container rotated by half of the remaining span; the rotation has to stay inside the live
/// region, which is the whole container for Q = 1 and the low 64 bits for Q = 0.
fn reduce_rotate_mask(live_bytes: usize, shift: usize) -> [u8; 16] {
    let mut mask = [0u8; 16];
    for (index, byte) in mask.iter_mut().enumerate() {
        let group = index / live_bytes * live_bytes;
        *byte = (group + (index % live_bytes + shift) % live_bytes) as u8;
    }
    mask
}

/// `vpcmpeq*` for one lane width (VEX.128.66.0F 74/75/76, 0F38 29).
const fn vex_pcmpeq(lane: VectorLane) -> Vex128 {
    match lane {
        VectorLane::B => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x74),
        VectorLane::H => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x75),
        VectorLane::S => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x76),
        VectorLane::D => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x29),
    }
}

/// `vpcmpgt*` for one lane width (VEX.128.66.0F 64/65/66, 0F38 37).
const fn vex_pcmpgt(lane: VectorLane) -> Vex128 {
    match lane {
        VectorLane::B => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x64),
        VectorLane::H => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x65),
        VectorLane::S => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0x66),
        VectorLane::D => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x37),
    }
}

/// `vpbroadcast*` for one lane width (VEX.128.66.0F38 78/79/58/59).
const fn vex_broadcast(lane: VectorLane) -> Vex128 {
    match lane {
        VectorLane::B => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x78),
        VectorLane::H => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x79),
        VectorLane::S => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x58),
        VectorLane::D => Vex128::new(VEX_MAP_0F38, VEX_PP_66, false, 0x59),
    }
}

/// The VEX form of one lane-wise or bitwise vector binary operation.
///
/// `Add`/`Sub` pick the opcode from the lane width (`vpaddb/w/d/q`,
/// `vpsubb/w/d/q`); the bitwise operations are lane-independent (`vpand`, `vpor`,
/// `vpxor`).
fn vex_vector_bin(op: VectorBinOp, lane: VectorLane) -> Vex128 {
    match op {
        VectorBinOp::Add => match lane {
            VectorLane::B => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xFC),
            VectorLane::H => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xFD),
            VectorLane::S => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xFE),
            VectorLane::D => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xD4),
        },
        VectorBinOp::Sub => match lane {
            VectorLane::B => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xF8),
            VectorLane::H => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xF9),
            VectorLane::S => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xFA),
            VectorLane::D => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xFB),
        },
        // vpmullw is the halfword form and vpmulld the dword form. The byte-lane multiply
        // takes its own helper (it needs two word products), and the 64-bit lane form, which
        // A64 cannot encode, is rejected by check_inst.
        VectorBinOp::Mul => match lane {
            VectorLane::B | VectorLane::H => VEX_PMULLW,
            VectorLane::S => VEX_PMULLD,
            VectorLane::D => {
                unreachable!("a 64-bit lane vector multiply is rejected by check_inst")
            }
        },
        VectorBinOp::And => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xDB),
        VectorBinOp::Orr => Vex128::new(VEX_MAP_0F, VEX_PP_66, false, 0xEB),
        VectorBinOp::Eor => VEX_PXOR,
        // The minimum/maximum forms are one instruction each, so this table covers them too.
        VectorBinOp::Smax | VectorBinOp::Umax | VectorBinOp::Smin | VectorBinOp::Umin => {
            vex_lane_extreme(op, lane)
        }
        // The absolute difference, saturating and halving forms are multi-instruction
        // sequences with dedicated emitters ([Emitter::emit_vector_abd],
        // [Emitter::emit_vector_saturating] and [Emitter::emit_vector_halving]).
        VectorBinOp::Sabd
        | VectorBinOp::Uabd
        | VectorBinOp::Sqadd
        | VectorBinOp::Uqadd
        | VectorBinOp::Sqsub
        | VectorBinOp::Uqsub
        | VectorBinOp::Shadd
        | VectorBinOp::Uhadd
        | VectorBinOp::Shsub
        | VectorBinOp::Uhsub
        | VectorBinOp::Srhadd
        | VectorBinOp::Urhadd => unreachable!("{op:?} has a dedicated lowering"),
    }
}

/// Encodes the ModRM byte (plus SIB) and displacement of the VEX operand `[base + disp]`.
///
/// The vector lowerings only ever address frame slots (`[rsp + disp]`), the guest state
/// block (`[rdi + disp]`) and a computed guest address (`[rcx]`), so this covers exactly
/// "base + disp8/disp32, no index, no RIP". A base whose low three bits are `100b` (RSP/R12)
/// takes the no-index SIB byte `0x24`.
fn vex_mem_tail(reg: u8, mem: &Mem, out: &mut [u8; 6]) -> Result<usize, BackendError> {
    let Some(base) = mem.base else {
        return Err(BackendError::MalformedIr(
            "a VEX memory operand must have a base register".into(),
        ));
    };
    let base_num = base.num();
    if mem.index.is_some() || mem.rip || base_num >= 16 {
        return Err(BackendError::MalformedIr(format!(
            "unsupported VEX memory operand {mem:?}"
        )));
    }
    let disp = mem.disp;
    let mod_bits = if disp == 0 && (base_num & 7) != 5 {
        0
    } else if (-128..=127).contains(&disp) {
        1
    } else {
        2
    };
    out[0] = (mod_bits << 6) | ((reg & 7) << 3) | (base_num & 7);
    let mut len = 1;
    if (base_num & 7) == 4 {
        out[1] = 0x24;
        len = 2;
    }
    if mod_bits == 1 {
        out[len] = disp as u8;
        Ok(len + 1)
    } else if mod_bits == 2 {
        out[len..len + 4].copy_from_slice(&disp.to_le_bytes());
        Ok(len + 4)
    } else {
        Ok(len)
    }
}

// ---------------------------------------------------------------------------
// Executable memory and the runner
// ---------------------------------------------------------------------------

/// The ABI of a compiled entry point.
type EntryFn = unsafe extern "sysv64" fn(*mut CpuState, *mut u8) -> u64;

/// A read-execute mapping that owns compiled code.
///
/// On Linux/x86-64 the memory is created read-write with an anonymous private mmap, filled,
/// then made read-execute with mprotect (W^X). The mapping is released on drop. On other targets
/// [ExecutableMemory::new] reports [BackendError::Memory]; compiling still works.
pub struct ExecutableMemory {
    /// Where the code starts (inside the mapping, after the stagger pad).
    ptr: *mut u8,
    /// The mapping's base, for munmap.
    map: *mut u8,
    /// The mapped length.
    len: usize,
}

impl fmt::Debug for ExecutableMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExecutableMemory")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish()
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod exec_mem {
    use super::{BackendError, ExecutableMemory};
    use core::ffi::c_void;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 2;
    const MAP_ANONYMOUS: i32 = 0x20;

    /// The next stagger slot (see [stagger]).
    static NEXT_STAGGER: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

    /// A per-mapping start offset inside the first page.
    ///
    /// Every mapping is page aligned, and a region's hot code sits near its start, so without a
    /// pad every region's hot code would share the same few instruction-cache sets (the L1i set
    /// index is the low 12 bits of the address). Rotating the start through the page by a
    /// cache-line multiple spreads the regions over all sets.
    fn stagger() -> usize {
        let slot = NEXT_STAGGER.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        // 25 cache lines per step: odd, so it walks all 64 line slots of a page.
        (slot * 25 % 64) * 64
    }

    pub(super) fn map(code: &[u8]) -> Result<ExecutableMemory, BackendError> {
        let pad = stagger();
        let len = (pad + code.len()).max(1);
        // SAFETY: an anonymous private mapping has no aliases and no file descriptor; the
        // returned pointer is checked against MAP_FAILED before use.
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw as isize == -1 {
            return Err(BackendError::Memory("mmap failed".into()));
        }
        let map = raw as *mut u8;
        // SAFETY: pad + code.len() <= len, so the code fits inside the mapping.
        let ptr = unsafe { map.add(pad) };
        // SAFETY: ptr is a writable mapping of at least code.len() bytes and code is live for
        // the duration of the copy; the regions cannot overlap because the mapping is fresh.
        unsafe {
            core::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
        }
        // SAFETY: ptr is page aligned (mmap guarantees it) and len is the mapped length.
        if unsafe { mprotect(raw, len, PROT_READ | PROT_EXEC) } != 0 {
            // SAFETY: undoing the mapping just created with the same base and length.
            unsafe {
                munmap(raw, len);
            }
            return Err(BackendError::Memory(
                "mprotect to read-execute failed".into(),
            ));
        }
        Ok(ExecutableMemory { ptr, map, len })
    }

    pub(super) fn unmap(memory: &ExecutableMemory) {
        // SAFETY: the mapping was created by map with this base and length, and ownership is
        // unique to the ExecutableMemory being dropped.
        unsafe {
            munmap(memory.map as *mut c_void, memory.len);
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
mod exec_mem {
    use super::{BackendError, ExecutableMemory};

    pub(super) fn map(_code: &[u8]) -> Result<ExecutableMemory, BackendError> {
        Err(BackendError::Memory(
            "executable memory is only implemented on Linux/x86-64".into(),
        ))
    }

    pub(super) fn unmap(_memory: &ExecutableMemory) {}
}

impl ExecutableMemory {
    /// Copies "code" into a fresh read-execute mapping.
    pub fn new(code: &[u8]) -> Result<Self, BackendError> {
        exec_mem::map(code)
    }

    /// The address of the mapping.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// The length passed to mmap/mprotect.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mapping has zero length (never true for mappings created here).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ExecutableMemory {
    fn drop(&mut self) {
        exec_mem::unmap(self);
    }
}

// SAFETY: the mapping is owned exclusively by this value; moving it between threads does not
// create aliasing under Rust's model (the generated code is only invoked through &self, and
// CompiledRunner::run_raw is unsafe).
unsafe impl Send for ExecutableMemory {}
// SAFETY: as above; the mapping is immutable read-execute memory after construction.
unsafe impl Sync for ExecutableMemory {}

/// One guarded-region run's result.
///
/// [GuardedExit::DataAbort] is the architectural data abort a page probe found: the generated
/// code has already materialised the access's [rox_ir::RecoveryMap] into `CpuState` and written
/// the faulting guest PC to `state.pc`, so a dispatcher can run that one instruction in T0 to
/// report the abort. `exit.site` indexes [CompiledFunction::exits] and names the site whose
/// [CompiledExit::recovery] map applies.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GuardedExit {
    /// An ordinary architectural exit.
    Exit(Exit),
    /// A guarded access found an unmapped (or unwritable) guest page.
    DataAbort(Exit),
}

impl GuardedExit {
    /// Decodes the u64 returned by generated code.
    pub const fn decode(raw: u64) -> Self {
        let exit = Exit::decode(raw);
        if (raw & EXIT_REASON_MASK) as u8 == DATA_ABORT_REASON {
            GuardedExit::DataAbort(exit)
        } else {
            GuardedExit::Exit(exit)
        }
    }

    /// The underlying exit record; for a data abort its reason is the compatibility
    /// [ExitReason::Dispatch].
    pub const fn exit(self) -> Exit {
        match self {
            GuardedExit::Exit(exit) | GuardedExit::DataAbort(exit) => exit,
        }
    }

    /// The exit-site index, valid in both variants.
    pub const fn site(self) -> u32 {
        self.exit().site
    }

    /// The [BackendConfig::region_id] that returned.
    pub const fn region(self) -> u32 {
        self.exit().region
    }

    /// Whether this run took the data-abort path.
    pub const fn is_data_abort(self) -> bool {
        matches!(self, GuardedExit::DataAbort(_))
    }
}

/// Decodes an exit that came from a guarded region through the plain entry point.
///
/// A data abort through [CompiledRunner::run] would otherwise decode as an ordinary dispatch
/// exit, so it panics instead of silently continuing at a faulting PC.
fn decode_plain(raw: u64) -> Exit {
    if (raw & EXIT_REASON_MASK) as u8 == DATA_ABORT_REASON {
        panic!("guarded region returned a data abort; use run_guarded/run_raw_guarded");
    }
    Exit::decode(raw)
}

/// FPSR.IOC: Invalid Operation.
const FPSR_IOC: u32 = 1 << 0;
/// FPSR.DZC: Divide by Zero.
const FPSR_DZC: u32 = 1 << 1;
/// FPSR.OFC: Overflow.
const FPSR_OFC: u32 = 1 << 2;
/// FPSR.UFC: Underflow.
const FPSR_UFC: u32 = 1 << 3;
/// FPSR.IXC: Inexact.
const FPSR_IXC: u32 = 1 << 4;

/// The MXCSR exception-flag bits (IE, DE, ZE, OE, UE, PE).
const MXCSR_FLAGS: u32 = 0x3f;

fn read_mxcsr() -> u32 {
    let mut csr: u32 = 0;
    // SAFETY: STMXCSR only stores the 32-bit control/status word to the given location.
    unsafe {
        core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
    }
    csr
}

fn write_mxcsr(csr: u32) {
    // SAFETY: the value only differs from the current MXCSR in its sticky exception flags, so
    // the rounding mode, masks and DAZ/FTZ the host relies on are unchanged.
    unsafe {
        core::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack, preserves_flags));
    }
}

/// Clears the host's sticky FP exception flags before generated code runs, so that only the
/// guest's own floating point accumulates into them (the host may have computed in between).
///
/// Lifted floating point runs on SSE/AVX under the default Arm environment (the FPCR guard
/// sends anything else to T0), and the generated code is arranged so that every lowering
/// raises exactly the Arm exceptions in MXCSR: the sticky MXCSR flags are the guest's
/// cumulative FPSR flags for the run, and [host_fp_flags_merge] folds them into FPSR when the
/// run returns. A region therefore never needs to touch MXCSR itself.
#[inline]
pub fn host_fp_flags_clear() {
    let csr = read_mxcsr();
    if csr & MXCSR_FLAGS != 0 {
        write_mxcsr(csr & !MXCSR_FLAGS);
    }
}

/// Folds the sticky MXCSR flags raised by generated code into `FPSR` and clears them.
///
/// IE, ZE, OE, UE and PE map to IOC, DZC, OFC, UFC and IXC. DE (a denormal *input*) has no
/// Arm counterpart outside flush-to-zero mode, which the FPCR guard never lifts, so it is
/// dropped.
#[inline]
pub fn host_fp_flags_merge(state: &mut CpuState) {
    let csr = read_mxcsr();
    if csr & MXCSR_FLAGS != 0 {
        state.fpsr |= mxcsr_to_fpsr(csr);
        write_mxcsr(csr & !MXCSR_FLAGS);
    }
}

/// The FPSR cumulative flags (IOC, DZC, OFC, UFC, IXC) for a set of MXCSR exception flags.
pub const fn mxcsr_to_fpsr(csr: u32) -> u32 {
    (csr & 1) | ((csr >> 1) & 0x1e)
}

/// A compiled function placed in executable memory.
#[derive(Debug)]
pub struct CompiledRunner {
    memory: ExecutableMemory,
    entry_offset: usize,
    chain_entry_offset: usize,
    exit_count: u32,
    /// Whether the code was compiled with a memory guard.
    guarded: bool,
}

impl CompiledRunner {
    /// Copies a compiled function into executable memory.
    pub fn new(compiled: &CompiledFunction) -> Result<Self, BackendError> {
        if compiled.entry_offset >= compiled.code.len()
            || compiled.chain_entry_offset >= compiled.code.len()
        {
            return Err(BackendError::Memory(format!(
                "entry offset {} is outside the {} byte code buffer",
                compiled.entry_offset,
                compiled.code.len()
            )));
        }
        let memory = ExecutableMemory::new(&compiled.code)?;
        Ok(CompiledRunner {
            memory,
            entry_offset: compiled.entry_offset,
            chain_entry_offset: compiled.chain_entry_offset,
            exit_count: compiled.exits.len() as u32,
            guarded: compiled.guarded,
        })
    }

    /// The entry address of the compiled function.
    pub fn entry_address(&self) -> *const u8 {
        // SAFETY: CompiledRunner::new checked that entry_offset is inside the mapping.
        unsafe { self.memory.as_ptr().add(self.entry_offset) }
    }

    /// The chained entry ([CompiledFunction::chain_entry_offset]): the address to publish in a
    /// [DispatchTable].
    pub fn chain_entry_address(&self) -> *const u8 {
        // SAFETY: CompiledRunner::new checked that chain_entry_offset is inside the mapping.
        unsafe { self.memory.as_ptr().add(self.chain_entry_offset) }
    }

    /// The number of exit sites the compiled function can return.
    pub fn exit_count(&self) -> u32 {
        self.exit_count
    }

    /// Whether the code was compiled with a memory guard.
    pub const fn is_guarded(&self) -> bool {
        self.guarded
    }

    fn entry(&self) -> EntryFn {
        let address = self.entry_address();
        // SAFETY: the mapped bytes begin with the entry point emitted for this ABI; a function
        // pointer and a code pointer have the same size on x86-64.
        unsafe { core::mem::transmute::<*const u8, EntryFn>(address) }
    }

    /// Runs the function with the base of "guest_mem" as the guest memory base.
    ///
    /// The guest address "a" is translated to "guest_mem.as_ptr().add(a)", so the slice must
    /// cover every address the function accesses (this mirrors the runtime's contract that
    /// unmapped guest pages fault); an out-of-range access faults the host process. The
    /// compiled code satisfies the ABI in the [module docs](self), so this wrapper performs the
    /// indirect call and decodes the exit.
    pub fn run(&self, state: &mut CpuState, guest_mem: &mut [u8]) -> Exit {
        let entry = self.entry();
        host_fp_flags_clear();
        // SAFETY: state is a valid CpuState and guest_mem supplies the base pointer; the
        // compiled function follows the documented ABI and only touches guest memory through
        // that base (the caller contract documented above).
        let raw = unsafe { entry(state as *mut CpuState, guest_mem.as_mut_ptr()) };
        host_fp_flags_merge(state);
        state.sync_z();
        decode_plain(raw)
    }

    /// Runs a guarded function with the base of "guest_mem" as the guest memory base.
    ///
    /// This is the recovery-aware entry point: an unmapped page returns
    /// [GuardedExit::DataAbort] instead of being misdecoded as an ordinary dispatch exit. It also
    /// works for an unguarded compilation, which can only return [GuardedExit::Exit].
    pub fn run_guarded(&self, state: &mut CpuState, guest_mem: &mut [u8]) -> GuardedExit {
        let entry = self.entry();
        host_fp_flags_clear();
        // SAFETY: as in `run`; a guarded function checks every ordinary access before it
        // dereferences it, so an out-of-range page takes the recovery path instead of faulting
        // the host.
        let raw = unsafe { entry(state as *mut CpuState, guest_mem.as_mut_ptr()) };
        host_fp_flags_merge(state);
        state.sync_z();
        GuardedExit::decode(raw)
    }

    /// Runs the function with an explicit guest memory base.
    ///
    /// # Safety
    ///
    /// "state" must point to a valid, writable CpuState. For every guest address the function
    /// can access, "guest_base + address" must point into a readable (and, for stores, writable)
    /// mapping that is valid for the access size; "guest_base" may be null for a true identity
    /// mapping. The function must not be called concurrently on the same state.
    pub unsafe fn run_raw(&self, state: *mut CpuState, guest_base: *mut u8) -> Exit {
        let entry = self.entry();
        host_fp_flags_clear();
        // SAFETY: the caller upholds the pointer and memory contracts documented above.
        let raw = unsafe { entry(state, guest_base) };
        // SAFETY: "state" is valid and writable per the contract above.
        host_fp_flags_merge(unsafe { &mut *state });
        // SAFETY: as above; the lazy V/Z alias marks are resolved before Rust reads Z.
        unsafe { (*state).sync_z() };
        decode_plain(raw)
    }

    /// Runs a guarded function with an explicit guest memory base, preserving data aborts.
    ///
    /// # Safety
    ///
    /// The caller still owns the [MemoryGuard] the function was compiled with: it must be alive
    /// and unborrowed for the run, exactly as for [CompiledRunner::run_guarded]. "state" must
    /// point to a valid, writable CpuState, and the function must not run concurrently on it.
    pub unsafe fn run_raw_guarded(&self, state: *mut CpuState, guest_base: *mut u8) -> GuardedExit {
        let entry = self.entry();
        host_fp_flags_clear();
        // SAFETY: the caller upholds the pointer, guard and memory contracts documented above.
        let raw = unsafe { entry(state, guest_base) };
        // SAFETY: "state" is valid and writable per the contract above.
        host_fp_flags_merge(unsafe { &mut *state });
        // SAFETY: as above; the lazy V/Z alias marks are resolved before Rust reads Z.
        unsafe { (*state).sync_z() };
        GuardedExit::decode(raw)
    }
}
