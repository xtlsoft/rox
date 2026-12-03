//! rox IR: typed SSA for T2/AOT regions.
//!
//! `rox-ir` is the data model shared by the T2 lifter, the optimisation passes in `rox-t2`, the
//! instruction selector/register allocator and the AOT cache. It is `no_std` + `alloc` and it
//! never panics on malformed input: structural errors are reported by the verifier and by the
//! mutation APIs.
//!
//! # IR contract
//!
//! * **SSA with block parameters, no phi nodes.** A block has a parameter list; every incoming
//!   edge passes one argument per parameter. A block parameter is defined at the entry of its
//!   block and dominates that block and everything it dominates.
//! * **Arena indices.** `BlockId`, `InstId`, `ValueId`, `StateMapId` and `RecoveryMapId` are
//!   `u32` wrappers over flat arenas. Ids are stable for the lifetime of a `Function`; removing an
//!   instruction keeps its id but marks the instruction removed and its result `Dead`.
//! * **Explicit guest state.** `GetState`/`SetState` are the only way to observe or change guest
//!   registers, flags, FPCR, TPIDR_EL0 or SVE state. There are no implicit live-in/live-out sets
//!   inside a block. `Function::live_out` declares which guest keys every exit must describe.
//!   `StateKey::TpidrEl0` is the single system register the IR models: TLS code reads and
//!   writes it with `MRS`/`MSR TPIDR_EL0`, so it is an ordinary `i64` state key instead of a
//!   memory access. No other MRS/MSR register is representable.
//! * **Atomics and exclusives are explicit effects.** `AtomicRmw` covers the LSE
//!   read-modify-writes and CAS/CASP, `ExclusiveLoad`/`ExclusiveStore` model the single-register
//!   exclusive monitor in `CpuState`, and all three produce the architecturally observable old
//!   value/status while carrying a recovery map. They promise exactness only for the
//!   single-threaded guest model; `MemAttrs::order` records acquire/release for a later runtime.
//! * **Vector registers are untyped 128-bit state.** `StateKey::V(0..31)` models the architectural
//!   SIMD/FP register file as scalar `i128` values: `GetState(V)` produces `i128` and
//!   `SetState(V)` accepts it, and `Type::I128` can be loaded from/stored to guest memory in
//!   16-byte little-endian units, carried as a block parameter, and spilled. Lane structure is a
//!   property of an operation, so a vector view of the same bits is an equal-width `bitcast`.
//!   State maps, recovery maps and `LiveSet` all name V keys like any other guest key. This is
//!   the IR substrate for SIMD prologues/epilogues; lane structure comes from the packed
//!   integer and floating-point operations below, and the architectural bit pattern is what the
//!   `i128` state carries.
//! * **Integer vector operations name their lane.** `VectorBin` (lane-wise add/subtract,
//!   multiply, the signed/unsigned minimum/maximum and absolute-difference forms, the
//!   saturating add/subtract forms, the halving and rounding-halving add/subtract forms, and
//!   the bitwise and/orr/eor), `VectorDup` (broadcast a scalar), `VectorCmpZero`
//!   (lane-wise compare against zero), `VectorMulAdd` (`MLA`/`MLS`) and `VectorShiftImm`
//!   (`SHL`/`USHR`/`SSHR`/`SRI`) take `i128` containers and return one; each names its
//!   `VectorLane` and the A64 `Q` bit, so a `Q = 0` operation zero-extends its 64-bit result
//!   to 128 bits as the architecture requires. `VectorLaneExtract` and `VectorLaneInsert`
//!   bridge one lane and the scalar integer types, `VectorExt` is byte-granular `EXT` and
//!   `VectorPermute` is `ZIP`/`UZP`/`TRN`, `VectorCmp` is the register form of the
//!   compare (`CMEQ`/`CMGT`/`CMGE`/`CMHI`/`CMHS`) and `VectorMulLong` is the widening
//!   `SMULL`/`SMULL2`/`UMULL`/`UMULL2` multiply, `VectorReduce` is the across-lane
//!   `ADDV`/`SMAXV`/`UMAXV`/`SMINV`/`UMINV` reduction to one lane, `VectorPairwise` is
//!   the horizontal `ADDP`/`SMAXP`/`UMAXP`/`SMINP`/`UMINP` pair reduction,
//!   `VectorTable` is `TBL`/`TBX`, `VectorShiftLong` is `SHLL`/`SSHLL`/`USHLL` and
//!   `VectorShiftReg` is the register shift `SSHL`/`USHL`. There is still no narrowing or
//!   SVE operation in the integer set.
//! * **Packed floating-point operations are lane-counted.** `FpVectorUnary`, `FpVectorBinary`,
//!   `FpVectorFma`, `FpVectorCmp` and `FpVectorConvert` operate on the floating-point vector
//!   types (`v128<4xf32>`, `v128<2xf64>`) and reuse the scalar `FpUnaryOp`/`FpBinaryOp`/
//!   `FpFmaOp`/`FpCmpPred`/`FpConvertOp` enums, so the NaN, min/max, rounding and
//!   saturation rules are stated once. Each operation names how many lanes are active (`2S`,
//!   `4S`, `2D`) and zeroes the rest, which is the A64 `Q = 0` write rule; a packed compare
//!   produces the integer vector of the same lane width, because its result is a mask rather
//!   than a number.
//! * **Guest memory has one alias class.** `MemAttrs` carries the alias class (guest memory,
//!   guest context, host stack), access size, sign, memory order, optional alignment and a
//!   `RecoveryMapId`. Loads are never speculated across stores by the IR itself.
//! * **Every exit carries a state map.** Every terminator (including `Unreachable`) has a
//!   `StateMapId`; the verifier requires the map to name every key in `live_out` exactly once.
//! * **Every faulting memory operation carries a recovery map.** The map records the guest PC and
//!   the location of live values at that site.
//! * **Flags are values.** `nzcv<kind>` records the carry polarity of its producer. Producers are
//!   `NzcvFromBin` (add/sub, optional carry-in) and `NzcvFromLogic`; consumers are `Cond` and
//!   `NzcvTest`. `SetState(Nzcv)` accepts any kind, and `GetState(Nzcv)` produces
//!   `nzcv<unknown>`.
//! * **Integer semantics.** Arithmetic is two's-complement, wrapping. Division and remainder by
//!   zero yield zero. Shift amounts at or above the width saturate (left/logical right to zero,
//!   arithmetic right to the sign fill). Rotate amounts are taken modulo the width. `clz(0)` is
//!   the operand width, `rbit` reverses the bits of the whole type width, and `reverse-bytes`
//!   reverses byte order within 2-, 4- or 8-byte groups. `smulh`/`umulh` return the high half of
//!   the exact `2 * width`-bit product at the operand width. These are total, panic-free
//!   semantics; the A64 lifter must preserve AArch64's own edge cases explicitly.
//! * **Types.** `i1`..`i128`, `v128`/`v256`/`v512` with a lane type, `pred<esize>` and
//!   `nzcv<kind>`. `Type` values are constructed through checked constructors, so an invalid type
//!   cannot be built through the public API.
//!
//! # Next integration step
//!
//! The T2 lifter (not in this slice) will consume `rox-sem` and build one `Function` per hot
//! region: decode a region, create a block per branch target, thread guest state through explicit
//! `GetState`/`SetState` values, turn A64 flag producers into `NzcvFrom*` values and branches into
//! `Cond` consumers, and attach state/recovery maps. After lifting, the function is verified, run
//! through `rox-t2`'s pass manager and handed to the (stubbed) x86 instruction selector. The
//! selector's interface is documented in `rox-t2::isel`; register allocation is documented in
//! `rox-t2::regalloc`.
//!
//! # Modules
//!
//! * `id` — arena index wrappers.
//! * `ty` — types, condition codes and flag kinds.
//! * `constant` — constant payloads and canonicalisation.
//! * `ir` — function, blocks, instructions, terminators, guest state and maps.
//! * `builder` — the construction API.
//! * `verify` — the verifier.
//! * `print` — the textual printer.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod builder;
pub mod constant;
pub mod dom;
pub mod error;
pub mod id;
pub mod ir;
pub mod print;
pub mod ty;
pub mod verify;

pub use builder::Builder;
pub use constant::Constant;
pub use error::{IrError, IrErrorKind, VerifyErrors};
pub use id::{BlockId, InstId, RecoveryMapId, StateMapId, ValueId};
pub use ir::{
    AliasClass, AtomicRmwOp, BinOp, Block, CallTarget, CastOp, CmpPred, FlagBinOp, FlagField,
    FpBinaryOp, FpCmpPred, FpConvertOp, FpFmaOp, FpUnaryOp, Function, Inst, InstKind, LiveSet,
    MemAttrs, MemoryOrder, RecoveryMap, RotateOp, ShiftOp, StateEntry, StateKey, StateLocation,
    StateMap, Terminator, UnaryOp, UseSite, UseTable, Value, ValueDef, VectorBinOp, VectorLane,
    VectorPairwiseOp, VectorPermuteOp, VectorReduceOp, VectorShiftOp,
};
pub use print::Printer;
pub use ty::{CondCode, FlagKind, LaneType, Type};
pub use verify::verify;

#[cfg(test)]
mod tests;
