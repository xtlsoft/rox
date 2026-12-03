//! The single-instruction helper call: SVE and SME instructions stay inside a T2 region.
//!
//! T2 lifts the integer/FP/SIMD subset into IR and refuses the rest, so before this module a
//! region that contained one SVE or SME instruction was dropped and the dispatcher ran the whole
//! region under T0. The helper call keeps it: the lifter ends the guest block at the SVE/SME
//! instruction with a `Terminator::Call { target: Helper { id: 0 } }`, and the backend lowers
//! that terminator to one host call that executes exactly that instruction through the
//! reference interpreter on the live `CpuState`.
//!
//! # ABI
//!
//! ```text
//! extern "sysv64" fn(
//!     state: *mut CpuState,
//!     guest_base: *mut u8,
//!     pc: u64,
//!     word: u32,
//!     guard: *mut MemoryGuard,
//! ) -> u64
//!     RDI = state, RSI = guest base, RDX = guest PC, RCX = raw instruction word
//!     R8 = page guard, or null for the direct identity mapping
//!     RAX = 0 when the instruction executed, 1 when it trapped
//! ```
//!
//! The trampoline decodes `word` and calls [`rox_interp::execute`] with an identity memory over
//! `guest_base`, which is the same address model the generated code uses (guest address A lives
//! at `guest_base + A`; the CLI's `HostSpace` passes a null base because it maps guest pages at
//! their guest addresses). When the region is compiled with a page guard, the trampoline probes
//! every helper access through the guard first: an unmapped page becomes an interpreter
//! [`rox_interp::Trap::MemoryFault`], the trampoline returns 1, and the backend takes its
//! unbound dispatch exit so the dispatcher re-executes the instruction in T0 and reports the
//! architectural abort. Without a guard the identity copy stays unchecked.
//!
//! # Native steps
//!
//! [`crate::sve`] handles the hottest SVE forms with a direct SSE chunk loop instead of the
//! interpreter, and the multi-vector predicate-as-counter loads and stores with a direct
//! guest-base copy behind the same guard. The lifter keeps exactly the same call terminator
//! but uses [`NATIVE_SVE_HELPER_ID`] and a packed descriptor as the first argument; the
//! backend calls that module's trampoline, whose 0/1 contract matches this one. Everything else
//! in the SVE and SME spaces keeps the interpreter helper described here, and
//! [`crate::lifter::RegionConfig::sve_native`] = false restores it for the covered family too.
//!
//! # Failure
//!
//! A trap (memory fault, undefined encoding, WFI) returns 1. The backend then takes the
//! *unbound* dispatch exit of the helper block: it materialises the call's state map, returns
//! [`crate::backend::ExitReason::Dispatch`] without writing `state.pc`, and the dispatcher's
//! `no_pc_source` entry for that block names the SVE instruction, so it re-executes that one
//! instruction in T0 and reports the trap architecturally, exactly as before.

#![allow(unsafe_code)] // the identity memory dereferences the guest base the ABI hands it

use rox_a64::{Op, Persona, SysOp, SysReg};
use rox_mem::{MemError, MemErrorKind, Memory};
use rox_state::CpuState;

use crate::guard::{GuardInner, probe_guard};

/// The helper-table index the lifter emits for "execute this guest instruction".
pub(crate) const STEP_HELPER_ID: u32 = 0;

/// The helper-table index the lifter emits for the native SVE step.
///
/// It shares the `Call { Helper }` terminator shape with [`STEP_HELPER_ID`], so the region
/// structure and both allocators are unchanged; only the backend's call target differs (see
/// [crate::sve]). The argument pair is `(descriptor, word)` instead of `(pc, word)`.
pub(crate) const NATIVE_SVE_HELPER_ID: u32 = 1;

/// Whether the helper template covers `op`.
///
/// Only the SVE and SME spaces are covered: those instructions have no IR lowering, and their
/// architectural state (Z/P/FFR/SVCR, plus SME's ZA/ZT0/SMCR_ELx) lives entirely in
/// `CpuState`, so executing one through the interpreter cannot disagree with the region's SSA
/// values (the lifter re-reads the state it needs with `GetState` after the call). The SME
/// system-register MRS/MSR forms the interpreter implements are covered too
/// ([`sme_system_register`]): they read and write the same `CpuState` fields and never touch
/// NZCV.
pub(crate) fn liftable(op: &Op) -> bool {
    // The SME system registers are a guarded family: only the ones the interpreter implements
    // on `CpuState` are covered, and every other MRS/MSR keeps the whole-region refusal.
    if let Op::System {
        op: SysOp::Mrs { reg, .. } | SysOp::Msr { reg, .. },
    } = op
    {
        return sme_system_register(*reg);
    }
    matches!(
        op,
        Op::SmeSvcr { .. }
            | Op::SmeZero { .. }
            | Op::SmeMova { .. }
            | Op::SmeMovaQ { .. }
            | Op::SmeLdSt1 { .. }
            | Op::SmeLdStQ { .. }
            | Op::SmeZaMem { .. }
            | Op::SmeAddVec { .. }
            | Op::SmeOuterInt { .. }
            | Op::SmeOuterFp { .. }
            | Op::SmeOuterBf { .. }
            | Op::Sme2Sel { .. }
            | Op::Sme2Permute { .. }
            | Op::Sme2Rshr { .. }
            | Op::SmeMovaMulti { .. }
            | Op::Sme2Dot { .. }
            | Op::Sme2DotIndexed { .. }
            | Op::Sme2WidenMac { .. }
            | Op::Sve2AbsAcc { .. }
            | Op::Sve2Adcl { .. }
            | Op::Sve2AddLongPair { .. }
            | Op::Sve2Addhn { .. }
            | Op::Sve2Cadd { .. }
            | Op::Sve2Cdot { .. }
            | Op::Sve2Cmla { .. }
            | Op::Sve2EorBt { .. }
            | Op::Sve2Extend { .. }
            | Op::Sve2IndexedInt { .. }
            | Op::Sve2Mad { .. }
            | Op::Sve2MatMul { .. }
            | Op::Sve2MinMaxImm { .. }
            | Op::Sve2Mla { .. }
            | Op::Sve2MulH { .. }
            | Op::Sve2MulHigh { .. }
            | Op::Sve2MulVec { .. }
            | Op::Sve2Pair { .. }
            | Op::Sve2Pmul { .. }
            | Op::Sve2Pmull { .. }
            | Op::Sve2PredBinary { .. }
            | Op::Sve2PredSat { .. }
            | Op::Sve2PredSatAcc { .. }
            | Op::Sve2PredShift { .. }
            | Op::Sve2PredShiftReg { .. }
            | Op::Sve2PredShiftRev { .. }
            | Op::Sve2PredShiftRound { .. }
            | Op::Sve2PredShiftRoundU { .. }
            | Op::Sve2PredShiftSatImm { .. }
            | Op::Sve2PredShiftSatReg { .. }
            | Op::Sve2PredUnary { .. }
            | Op::Sve2RevSub { .. }
            | Op::Sve2Sbc { .. }
            | Op::Sve2ShiftAcc { .. }
            | Op::Sve2ShiftImm { .. }
            | Op::Sve2ShiftInsert { .. }
            | Op::Sve2ShiftLong { .. }
            | Op::Sve2ShiftNarrow { .. }
            | Op::Sve2ShiftRoundAcc { .. }
            | Op::Sve2Sqrdcmlah { .. }
            | Op::Sve2Sqrdml { .. }
            | Op::Sve2Wide { .. }
            | Op::Sve2WideAcc { .. }
            | Op::Sve2WideIndexed { .. }
            | Op::Sve2WideMla { .. }
            | Op::Sve2WideWord { .. }
            | Op::Sve2Xar { .. }
            | Op::Sve2Xtn { .. }
            | Op::SveAddSubImm { .. }
            | Op::SveArith { .. }
            | Op::Sve2Div { .. }
            | Op::SveLogical { .. }
            | Op::SveLogicalImm { .. }
            | Op::SveBfmmla { .. }
            | Op::SveBitwise { .. }
            | Op::SveBrk { .. }
            | Op::SveBrkProp { .. }
            | Op::SveBrkn { .. }
            | Op::SveCmp { .. }
            | Op::SveCmpImm { .. }
            | Op::SveCnt { .. }
            | Op::SveCntp { .. }
            | Op::SveCompact { .. }
            | Op::SveCountScalar { .. }
            | Op::SveDot { .. }
            | Op::SveDupScalar { .. }
            | Op::SveExtConstruct { .. }
            | Op::SveFmmla { .. }
            | Op::SveFpArith { .. }
            | Op::SveFpBinary { .. }
            | Op::SveFpCadd { .. }
            | Op::SveFpCmla { .. }
            | Op::SveFpCmlaElem { .. }
            | Op::SveFpCompare { .. }
            | Op::SveFpCpyImm { .. }
            | Op::SveFpDot { .. }
            | Op::SveFpDupImm { .. }
            | Op::SveDupImm { .. }
            | Op::SveDupm { .. }
            | Op::SveMulImm { .. }
            | Op::SveAddVl { .. }
            | Op::SveCpyImm { .. }
            | Op::SveDupIndexed { .. }
            | Op::SveFpArithImm { .. }
            | Op::SveFpEstimate { .. }
            | Op::SveFpFadda { .. }
            | Op::SveFpFexpa { .. }
            | Op::SveFpFlogb { .. }
            | Op::SveFpFma { .. }
            | Op::SveFpFtmad { .. }
            | Op::SveFpFtsmul { .. }
            | Op::SveFpFtssel { .. }
            | Op::SveFpMlaLong { .. }
            | Op::SveFpPair { .. }
            | Op::SveFpReduce { .. }
            | Op::SveFpStep { .. }
            | Op::SveFpUnary { .. }
            | Op::SveGather { .. }
            | Op::SveHistcnt { .. }
            | Op::SveHistseg { .. }
            | Op::SveIncDecScalar { .. }
            | Op::SveIncDecVector { .. }
            | Op::SveIncp { .. }
            | Op::SveIndex { .. }
            | Op::SveLd1r { .. }
            | Op::SveLdFf { .. }
            | Op::SveLdSt { .. }
            | Op::SveLdrStr { .. }
            | Op::SveLdStConsecutive { .. }
            | Op::SveLdStMulti { .. }
            | Op::SveLdnt1 { .. }
            | Op::SveLdnt1Base { .. }
            | Op::SveMatch { .. }
            | Op::SveMovPred { .. }
            | Op::SveMovprfx { .. }
            | Op::SveMovprfxMerge { .. }
            | Op::SveMovprfxPred { .. }
            | Op::SvePPermute { .. }
            | Op::SvePermute { .. }
            | Op::SvePfalse { .. }
            | Op::SvePfirst { .. }
            | Op::SvePnext { .. }
            | Op::SvePredLogic { .. }
            | Op::SvePredSel { .. }
            | Op::SvePredicate { .. }
            | Op::SvePrf { .. }
            | Op::SvePtest { .. }
            | Op::SvePtrue { .. }
            | Op::SveRdffr { .. }
            | Op::SveRdffrPred { .. }
            | Op::SveReduce { .. }
            | Op::SveRev { .. }
            | Op::SveRevElem { .. }
            | Op::SveSel { .. }
            | Op::SveSetffr
            | Op::SveSplice { .. }
            | Op::SveTbl { .. }
            | Op::SveTbx { .. }
            | Op::SveWhile { .. }
            | Op::SveWhilePtr { .. }
            | Op::SveWrffr { .. }
            | Op::SveDupQ { .. }
            | Op::SveExtQ { .. }
            | Op::SveQuadPermute { .. }
            | Op::SveQuadReduce { .. }
            | Op::SveFpQuadReduce { .. }
            | Op::SveFpIndexed { .. }
            | Op::SveCmpU { .. }
            | Op::SveCmpUImm { .. }
            | Op::SveCmpWide { .. }
            | Op::SveLast { .. }
            | Op::SveCpyScalar { .. }
            | Op::SveUnpack { .. }
            | Op::SveSatArith { .. }
            | Op::SveSatImm { .. }
            | Op::SvePredRev { .. }
            | Op::SveShiftWide { .. }
            | Op::SvePredLogicExt { .. }
            | Op::SveSatIncDec { .. }
            | Op::SveAdr { .. }
            | Op::SveInsr { .. }
            | Op::SvePredPermute { .. }
            | Op::SveBrkFlags { .. }
            | Op::SveRdffrs { .. }
            | Op::SveExt { .. }
            | Op::SveIncDecP { .. }
            | Op::SveGatherExt { .. }
            // FEAT_MOPS: the interpreter performs the whole copy or set (prologue, main and
            // epilogue each run as one call), and the call clobbers the architectural state
            // as far as the IR knows, so the X registers and NZCV it rewrites are re-read.
            | Op::Mops { .. }
            | Op::SveLd1rExt { .. },
    )
}

/// Whether `reg` is one of the SME system registers the helper covers.
///
/// The set is exactly what `rox-interp`'s MRS/MSR path implements on `CpuState`: `SVCR` (the
/// PSTATE.SM/PSTATE.ZA image `SMSTART`/`SMSTOP` also write), `SMCR_EL1`/`SMCR_EL3` (the
/// streaming vector length, EZT0 and FA64 controls), `ZCR_EL1` (the non-streaming length) and
/// the two read-only ID images. `SMCR_EL2` is deliberately absent: rox models no EL2 and the
/// interpreter does not implement it, so it keeps the whole-region refusal with the other
/// system instructions the IR does not model.
pub(crate) fn sme_system_register(reg: SysReg) -> bool {
    matches!(
        reg,
        SysReg::SVCR
            | SysReg::SMCR_EL1
            | SysReg::SMCR_EL3
            | SysReg::ZCR_EL1
            | SysReg::ID_AA64SMFR0_EL1
            | SysReg::ID_AA64PFR1_EL1
    )
}

/// Guest memory over the identity mapping the T2 ABI uses, optionally page-probed.
struct IdentityMemory {
    base: *mut u8,
    /// The region's guard state, or null for the unchecked identity copy.
    guard: *const GuardInner,
}

impl IdentityMemory {
    /// Rejects the access when the guard says the range is not safely mapped.
    fn check(&self, addr: u64, len: usize, write: bool) -> Result<(), MemError> {
        if self.guard.is_null() {
            return Ok(());
        }
        // SAFETY: the trampoline receives the guard pointer installed by the region that
        // compiled the call; it outlives the call and is not mutably borrowed.
        if unsafe { probe_guard(self.guard, addr, len as u64, write) } {
            Ok(())
        } else {
            Err(MemError::new(addr, MemErrorKind::Unmapped))
        }
    }
}

impl Memory for IdentityMemory {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.check(addr, buf.len(), false)?;
        // SAFETY: the T2 ABI promises that guest address A is host address `base + A` for the
        // whole run, and the probe above proved the range mapped; the generated code
        // dereferences it the same way.
        unsafe {
            let src = self.base.wrapping_add(addr as usize);
            core::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), buf.len());
        }
        Ok(())
    }

    fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.check(addr, buf.len(), true)?;
        // SAFETY: as in `read`.
        unsafe {
            let dst = self.base.wrapping_add(addr as usize);
            core::ptr::copy_nonoverlapping(buf.as_ptr(), dst, buf.len());
        }
        Ok(())
    }
}

/// The trampoline generated code calls: execute one guest instruction at `pc`.
///
/// Returns 0 when the instruction executed and 1 when it trapped; the backend turns 1 into the
/// unbound dispatch exit that re-runs the instruction in T0.
pub(crate) extern "sysv64" fn step_trampoline(
    state: *mut CpuState,
    guest_base: *mut u8,
    pc: u64,
    word: u32,
    guard: *const GuardInner,
) -> u64 {
    if state.is_null() {
        return 1;
    }
    // SAFETY: the generated code passes the `CpuState` pointer of the current run and guest
    // base of the region ABI; both outlive the call.
    let state = unsafe { &mut *state };
    // The lazy V/Z alias: translated V writes only mark `CpuState::z_stale`.
    state.sync_z();
    let mut memory = IdentityMemory {
        base: guest_base,
        guard,
    };
    let inst = rox_a64::decode(word, pc, &Persona::MAX);
    match rox_interp::execute(state, &mut memory, &inst) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use rox_a64::SveSize;

    /// Every SME op the decoder can produce is liftable.
    #[test]
    fn every_sme_op_is_liftable() {
        let ops = [
            Op::SmeSvcr {
                sm: true,
                za: false,
                start: true,
            },
            Op::SmeZero { mask: 0x01 },
            Op::SmeMova {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: false,
            },
            Op::SmeMovaQ {
                tile: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: true,
            },
            Op::SmeLdSt1 {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                rn: 0,
                rm: 0,
                store: false,
            },
            Op::SmeLdStQ {
                tile: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                rn: 0,
                rm: 0,
                store: true,
            },
            Op::SmeZaMem {
                store: false,
                rv: 12,
                rn: 0,
                imm: 0,
            },
            Op::SmeAddVec {
                va: true,
                size: SveSize::D,
                zad: 0,
                zn: 0,
                pn: 0,
                pm: 1,
            },
            Op::SmeOuterInt {
                size: SveSize::H,
                zad: 0,
                zn: 1,
                zm: 2,
                pn: 0,
                pm: 1,
                unsigned_n: true,
                unsigned_m: false,
                sub: false,
            },
            Op::SmeOuterFp {
                size: SveSize::S,
                zad: 0,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                sub: false,
            },
            Op::SmeOuterBf {
                zad: 0,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                sub: false,
            },
        ];
        for op in ops {
            assert!(liftable(&op), "{op:?}");
        }
    }

    /// The SME system registers the interpreter implements are covered; the rest are not.
    #[test]
    fn sme_system_registers_are_liftable() {
        for reg in [
            SysReg::SVCR,
            SysReg::SMCR_EL1,
            SysReg::SMCR_EL3,
            SysReg::ZCR_EL1,
            SysReg::ID_AA64SMFR0_EL1,
            SysReg::ID_AA64PFR1_EL1,
        ] {
            assert!(sme_system_register(reg), "{reg:?}");
            assert!(liftable(&Op::System {
                op: SysOp::Mrs { rt: 0, reg }
            }));
            assert!(liftable(&Op::System {
                op: SysOp::Msr { rt: 0, reg }
            }));
        }
        for reg in [
            SysReg::NZCV,
            SysReg::FPCR,
            SysReg::FPSR,
            SysReg::TPIDR_EL0,
            SysReg::SCTLR_EL1,
            SysReg::SMCR_EL2,
        ] {
            assert!(!sme_system_register(reg), "{reg:?}");
            assert!(!liftable(&Op::System {
                op: SysOp::Msr { rt: 0, reg }
            }));
        }
    }
}
