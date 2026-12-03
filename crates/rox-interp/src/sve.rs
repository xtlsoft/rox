//! T0 execution of the implemented SVE integer subset at the current SVE vector length.
//!
//! The register file is allocated for 2048 bits, but every lane loop here uses the length in
//! effect (`ZCR_EL1.LEN`, exposed as `CpuState::vl_bits`/`vl_bytes`) rather than the storage
//! width: 128, 256, 512, 1024 and 2048 bits all execute the same code. Predicate registers hold
//! one bit per byte lane, so element `e` of size `T` is active iff bit
//! `e * (T / 8)` of Pg is set. That is the architectural `PredicateElement()` rule, and it is why
//! a predicate generated for one element size still addresses the right bytes when consumed at
//! another: `ptrue p0.s, vl4` sets bits 0, 4, 8 and 12, and `st1b {z0.b}, p0` then stores bytes
//! 0, 4, 8 and 12.
//!
//! Semantics implemented here follow the Arm pseudocode directly:
//! - predicated arithmetic/logic merges inactive elements, SEL selects Zn/Zm by predicate bit,
//!   MOVPRFX `/Z` zeroes inactive elements (its architectural base, which makes the paired
//!   destructive form exact);
//! - LD1 `/Z` zeroes inactive destination elements, ST1 writes active elements only;
//! - WHILE builds a prefix predicate and sets NZCV through `PredTest()`;
//! - PTEST sets NZCV through `PredTest()`;
//! - FFR is all ones at reset, RDFFR copies it (with optional zeroing) and WRFFR stores to it.
//!
//! Loads stage all active elements before touching the destination register, so a fault leaves
//! the architectural register file unchanged. Stores probe every active element before writing.

use core::cmp::Ordering;

use rox_a64::{
    Inst, Op, Reg, Sve2AddhnOp, Sve2IndexedIntOp, Sve2IntOp, Sve2MatMulOp, Sve2MinMaxOp,
    Sve2NarrowOp, Sve2RevSubOp, Sve2SatShiftImmOp, Sve2ShiftKind, Sve2ShiftRegOp, Sve2UnaryOp,
    Sve2WideIndexedOp, Sve2WideMlaOp, Sve2WideOp, Sve2XtnOp, SveAddr, SveAesOp, SveBitwiseOp,
    SveCmpKind, SveCvtnOp, SveCvtnShiftOp, SveDotKind, SveFmmlaKind, SveFp8DownKind, SveFp8UpKind,
    SveFpBinaryOp, SveFpCmpKind, SveFpDotKind, SveFpFmaOp, SveFpPairOp, SveFpQuadReduceOp,
    SveFpReduceOp, SveFpUnaryOp, SveIndexOperand, SveLogicalImmOp, SveLogicalOp, SvePairOp,
    SvePattern, SvePermuteKind, SvePredLogicOp, SvePredOp, SveQuadPermuteKind, SveReduceOp,
    SveSize,
};
use rox_mem::Memory;
use rox_softfloat::{F16, F32, F64, FpEnv, FpFlags, IntRound, RoundingMode};
use rox_state::{CpuState, PReg, ZReg};

use crate::{Trap, next_pc, read_value, sem, write_value};

/// Execute one SVE instruction, or return `None` when the operation is not SVE.
pub(crate) fn exec(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
) -> Option<Result<u64, Trap>> {
    let result = match inst.op {
        Op::SvePredicate {
            zdn,
            pg,
            zm,
            size,
            op,
        } => exec_predicated(state, zdn, pg, zm, size, op),
        Op::SveArith {
            zd,
            zn,
            zm,
            size,
            sub,
        } => {
            let a = state.zr(zn);
            let b = state.zr(zm);
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                let value = if sub {
                    a.lane(size, e).wrapping_sub(b.lane(size, e))
                } else {
                    a.lane(size, e).wrapping_add(b.lane(size, e))
                };
                dst.set_lane(size, e, value);
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::Sve2Div {
            zdn,
            pg,
            zm,
            size,
            unsigned,
        } => exec_sve2_div(state, zdn, pg, zm, size, unsigned),
        Op::SveLogical { zd, zn, zm, op } => {
            let a = state.zr(zn);
            let b = state.zr(zm);
            let mut dst = ZReg::ZERO;
            // No element size is encoded: this is a whole-register bitwise operation. The
            // architecture defines it over the 64-bit lanes, and the storage above the live VL
            // is zeroed like every other unpredicated whole-register write.
            for e in 0..elements(state, SveSize::D) {
                let value = match op {
                    SveLogicalOp::And => a.lane(SveSize::D, e) & b.lane(SveSize::D, e),
                    SveLogicalOp::Orr => a.lane(SveSize::D, e) | b.lane(SveSize::D, e),
                    SveLogicalOp::Eor => a.lane(SveSize::D, e) ^ b.lane(SveSize::D, e),
                    SveLogicalOp::Bic => a.lane(SveSize::D, e) & !b.lane(SveSize::D, e),
                };
                dst.set_lane(SveSize::D, e, value);
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::SveLogicalImm { zdn, imm, op, .. } => {
            let a = state.zr(zdn);
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, SveSize::D) {
                let value = match op {
                    SveLogicalImmOp::And => a.lane(SveSize::D, e) & imm,
                    SveLogicalImmOp::Orr => a.lane(SveSize::D, e) | imm,
                    SveLogicalImmOp::Eor => a.lane(SveSize::D, e) ^ imm,
                };
                dst.set_lane(SveSize::D, e, value);
            }
            state.set_zr(zdn, dst);
            Ok(())
        }
        Op::SveSel {
            zdn,
            pg,
            zn,
            zm,
            size,
        } => exec_sel(state, zdn, pg, zn, zm, size),
        Op::SveMovPred { zdn, pg, zm, size } => exec_mov_pred(state, zdn, pg, zm, size),
        Op::SveMovprfx { zdn, zm } => {
            state.set_zr(zdn, state.zr(zm));
            Ok(())
        }
        Op::SveMovprfxPred { zdn, pg, zm, size } => exec_movprfx_pred(state, zdn, pg, zm, size),
        Op::SveMovprfxMerge { zdn, pg, zm, size } => {
            let p = state.pred(pg);
            let src = state.zr(zm);
            let mut dst = state.zr(zdn);
            for e in 0..elements(state, size) {
                if active(p, size, e) {
                    dst.set_lane(size, e, src.lane(size, e));
                }
            }
            state.set_zr(zdn, dst);
            Ok(())
        }
        Op::SveDupScalar { zdn, rn, size } => exec_dup(state, zdn, rn, size),
        Op::SveCnt {
            zdn,
            pg,
            zm,
            size,
            merging,
        } => exec_cnt(state, zdn, pg, zm, size, merging),
        Op::SveCountScalar {
            rd,
            size,
            pattern,
            mul,
        } => {
            let count = u64::from(pattern.count(size, state.vl_bits())) * u64::from(mul);
            state.set_xr(rd, count);
            Ok(())
        }
        Op::SveIncDecScalar {
            rd,
            size,
            dec,
            pattern,
            mul,
        } => {
            let delta = u64::from(pattern.count(size, state.vl_bits())) * u64::from(mul);
            let value = state.xr(rd);
            state.set_xr(
                rd,
                if dec {
                    value.wrapping_sub(delta)
                } else {
                    value.wrapping_add(delta)
                },
            );
            Ok(())
        }
        Op::SveRdVl { rd, imm, streaming } => {
            // RDVL reads the current effective vector length (the Arm ARM's `CurrentVL`):
            // the streaming VL while PSTATE.SM is set and the ZCR_EL1 length otherwise, which
            // is exactly what `vl_bits` follows (and what ADDVL uses). RDSVL always reads the
            // streaming VL. Both scale the signed immediate by the length in bytes.
            let bits = if streaming {
                state.svl_bits()
            } else {
                state.vl_bits()
            };
            let value = i64::from(imm) * i64::from(bits / 8);
            state.set_xr(rd, value as u64);
            Ok(())
        }
        Op::SveIncDecVector {
            zdn,
            size,
            dec,
            pattern,
            mul,
        } => exec_incdec_vector(state, zdn, size, dec, pattern, mul),
        Op::SveIndex {
            zd,
            size,
            first,
            second,
        } => exec_index(state, zd, size, first, second),
        Op::SveAddSubImm {
            zdn,
            imm,
            shift8,
            size,
            sub,
        } => exec_add_sub_imm(state, zdn, imm, shift8, size, sub),
        Op::SveWhile {
            pd,
            rn,
            rm,
            size,
            unsigned,
            or_equal,
            less,
            is_64,
        } => exec_while(state, pd, rn, rm, size, unsigned, or_equal, less, is_64),
        Op::SvePtest { pg, pn, size } => exec_ptest(state, pg, pn, size),
        Op::SveRdffr { pd } => {
            let ffr = state.ffr_pred();
            state.set_pred(pd, ffr);
            Ok(())
        }
        Op::SveRdffrPred { pd, pg } => {
            let value = state.ffr_pred() & state.pred(pg);
            state.set_pred(pd, value);
            Ok(())
        }
        Op::SveWrffr { pn } => {
            let value = state.pred(pn);
            state.set_ffr_pred(value);
            Ok(())
        }
        Op::SveSetffr => {
            state.set_ffr_pred(PReg::ALL);
            Ok(())
        }
        Op::SvePtrue { pd, size, pattern } => {
            let count = pattern.count(size, state.vl_bits());
            let value = prefix_mask(state, size, count);
            state.set_pred(pd, value);
            Ok(())
        }
        Op::SvePfalse { pd } => {
            state.set_pred(pd, PReg::ZERO);
            Ok(())
        }
        Op::SveLdSt {
            zt,
            pg,
            rn,
            msize,
            esize,
            addr,
            store,
            signed,
        } => exec_ldst(state, mem, zt, pg, rn, msize, esize, addr, store, signed),
        Op::SveLdnt1 {
            zt,
            pg,
            rn,
            msize,
            addr,
            store,
        } => exec_ldst(state, mem, zt, pg, rn, msize, msize, addr, store, false),
        Op::SvePrf { .. } => Ok(()),
        Op::Sve2PredBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } => exec_sve2_binary(state, zdn, pg, zm, size, op),
        Op::Sve2PredSat {
            zdn,
            pg,
            zm,
            size,
            unsigned,
            sub,
        } => exec_sve2_sat(state, zdn, pg, zm, size, unsigned, sub),
        Op::Sve2PredUnary {
            zdn,
            pg,
            zn,
            size,
            op,
            merging,
        } => exec_sve2_unary(state, zdn, pg, zn, size, op, merging),
        Op::Sve2PredShift {
            zdn,
            pg,
            size,
            shift,
            kind,
        } => exec_sve2_pred_shift(state, zdn, pg, size, shift, kind),
        Op::Sve2ShiftImm {
            zd,
            zn,
            size,
            shift,
            kind,
        } => exec_sve2_shift_imm(state, zd, zn, size, shift, kind),
        Op::Sve2ShiftInsert {
            zd,
            zn,
            size,
            shift,
            left,
        } => exec_sve2_insert(state, zd, zn, size, shift, left),
        Op::Sve2PredShiftRound {
            zdn,
            pg,
            size,
            shift,
        } => exec_sve2_pred_shift_round(state, zdn, pg, size, shift),
        Op::Sve2ShiftRoundAcc {
            zda,
            zn,
            size,
            shift,
        } => exec_sve2_shift_round_acc(state, zda, zn, size, shift),
        Op::Sve2MulH {
            zd,
            zn,
            zm,
            size,
            rounding,
        } => exec_sve2_mulh(state, zd, zn, zm, size, rounding),
        Op::Sve2PredShiftReg {
            zdn,
            pg,
            zm,
            size,
            kind,
        } => exec_sve2_pred_shift_reg(state, zdn, pg, zm, size, kind),
        Op::SveCmp {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        } => exec_sve_cmp(state, pd, pg, zn, zm, size, kind),
        Op::SveTbl {
            zd,
            zn,
            zm,
            size,
            count,
        } => exec_sve_tbl(state, zd, zn, zm, size, count),
        Op::SveCmpImm {
            pd,
            pg,
            zn,
            imm,
            size,
            kind,
        } => exec_sve_cmp_imm(state, pd, pg, zn, imm, size, kind),
        Op::Sve2MinMaxImm { zdn, imm, size, op } => exec_sve2_minmax_imm(state, zdn, imm, size, op),
        Op::Sve2Mla {
            zdn,
            pg,
            zn,
            zm,
            size,
            sub,
        } => exec_sve2_mla(state, zdn, pg, zn, zm, size, sub),
        Op::Sve2Mad {
            zdn,
            pg,
            zm,
            za,
            size,
        } => exec_sve2_mad(state, zdn, pg, zm, za, size),
        Op::Sve2Wide {
            zd,
            zn,
            zm,
            size,
            top,
            op,
        } => exec_sve2_wide(state, zd, zn, zm, size, top, op),
        Op::Sve2WideAcc {
            zdn,
            zn,
            zm,
            size,
            top,
            sub,
        } => exec_sve2_wide_acc(state, zdn, zn, zm, size, top, sub),
        Op::Sve2WideMla {
            zda,
            zn,
            zm,
            size,
            top,
            op,
        } => exec_sve2_wide_mla(state, zda, zn, zm, size, top, op),
        Op::Sve2WideIndexed {
            zda,
            zn,
            zm,
            size,
            top,
            index,
            op,
        } => exec_sve2_wide_indexed(state, zda, zn, zm, size, top, index, op),
        Op::Sve2WideWord {
            zd,
            zn,
            zm,
            size,
            top,
            sub,
            unsigned,
        } => exec_sve2_wide_word(state, zd, zn, zm, size, top, sub, unsigned),
        Op::Sve2AbsAcc {
            zda,
            zn,
            zm,
            size,
            top,
            long,
            unsigned,
        } => exec_sve2_abs_acc(state, zda, zn, zm, size, top, long, unsigned),
        Op::Sve2Sbc {
            zda,
            zn,
            zm,
            size,
            top,
        } => exec_sve2_sbc(state, zda, zn, zm, size, top),
        Op::Sve2PredShiftRev {
            zdn,
            pg,
            zm,
            size,
            op,
        } => exec_sve2_shift_sat_reg(state, zdn, pg, zm, size, op, true),
        Op::Sve2RevSub {
            zdn,
            pg,
            zm,
            size,
            op,
        } => exec_sve2_rev_sub(state, zdn, pg, zm, size, op),
        Op::Sve2ShiftAcc {
            zda,
            zn,
            size,
            shift,
            rounding,
            unsigned,
        } => exec_sve2_shift_acc(state, zda, zn, size, shift, rounding, unsigned),
        Op::Sve2PredShiftRoundU {
            zdn,
            pg,
            size,
            shift,
        } => exec_sve2_pred_shift_round_u(state, zdn, pg, size, shift),
        Op::Sve2Cadd {
            zdn,
            zm,
            size,
            rot,
            saturating,
        } => exec_sve2_cadd(state, zdn, zm, size, rot, saturating),
        Op::Sve2Cmla {
            zdn,
            zn,
            zm,
            size,
            rot,
            index,
        } => exec_sve2_cmla(state, zdn, zn, zm, size, rot, index),
        Op::Sve2Cdot {
            zda,
            zn,
            zm,
            size,
            rot,
            index,
        } => exec_sve2_cdot(state, zda, zn, zm, size, rot, index),
        Op::SveWhilePtr {
            pd,
            rn,
            rm,
            size,
            rw,
        } => exec_while_ptr(state, pd, rn, rm, size, rw),
        Op::SveLdnt1Base {
            zt,
            pg,
            zn,
            rm,
            msize,
            esize,
            store,
            signed,
        } => exec_ldnt1_base(state, mem, zt, pg, zn, rm, msize, esize, store, signed),
        Op::Sve2Pmul { zd, zn, zm } => exec_sve2_pmul(state, zd, zn, zm),
        Op::Sve2MulHigh {
            zd,
            zn,
            zm,
            size,
            unsigned,
        } => exec_sve2_mul_high(state, zd, zn, zm, size, unsigned),
        Op::Sve2EorBt {
            zd,
            zn,
            zm,
            size,
            top,
        } => exec_sve2_eorbt(state, zd, zn, zm, size, top),
        Op::SveTbx { zd, zn, zm, size } => exec_sve_tbx(state, zd, zn, zm, size),
        Op::SveExtConstruct { zd, zn, imm } => exec_sve_ext_construct(state, zd, zn, imm),
        Op::SveSplice { zdn, pg, zm, size } => exec_sve_splice(state, zdn, pg, zm, size),
        Op::Sve2Addhn {
            zd,
            zn,
            zm,
            size,
            top,
            op,
        } => exec_sve2_addhn(state, zd, zn, zm, size, top, op),
        Op::Sve2Pair {
            zdn,
            pg,
            zm,
            size,
            op,
        } => exec_sve2_pair(state, zdn, pg, zm, size, op),
        Op::SveFpPair {
            zdn,
            pg,
            zm,
            size,
            op,
        } => exec_sve_fp_pair(state, zdn, pg, zm, size, op),
        Op::Sve2MulVec { zd, zn, zm, size } => {
            let first = state.zr(zn);
            let second = state.zr(zm);
            let mask = lane_mask(size);
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                dst.set_lane(
                    size,
                    e,
                    first.lane(size, e).wrapping_mul(second.lane(size, e)) & mask,
                );
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::Sve2PredSatAcc {
            zdn,
            pg,
            zm,
            size,
            unsigned,
        } => exec_sve2_sat_acc(state, zdn, pg, zm, size, unsigned),
        Op::Sve2PredShiftSatImm {
            zdn,
            pg,
            size,
            shift,
            op,
        } => exec_sve2_shift_sat_imm(state, zdn, pg, size, shift, op),
        Op::Sve2PredShiftSatReg {
            zdn,
            pg,
            zm,
            size,
            op,
        } => exec_sve2_shift_sat_reg(state, zdn, pg, zm, size, op, false),
        Op::Sve2Pmull {
            zd,
            zn,
            zm,
            size,
            top,
        } => exec_sve2_pmull(state, zd, zn, zm, size, top),
        Op::Sve2Xar {
            zdn,
            zm,
            size,
            shift,
        } => exec_sve2_xar(state, zdn, zm, size, shift),
        Op::Sve2ShiftLong {
            zd,
            zn,
            size,
            top,
            shift,
            unsigned,
        } => exec_sve2_shift_long(state, zd, zn, size, top, shift, unsigned),
        Op::Sve2ShiftNarrow {
            zd,
            zn,
            size,
            top,
            shift,
            op,
        } => exec_sve2_shift_narrow(state, zd, zn, size, top, shift, op),
        Op::Sve2Xtn {
            zd,
            zn,
            size,
            top,
            op,
        } => exec_sve2_xtn(state, zd, zn, size, top, op),
        Op::SvePermute {
            zd,
            zn,
            zm,
            size,
            kind,
        } => exec_permute(state, zd, zn, zm, size, kind),
        Op::SveDupQ {
            zd,
            zn,
            size,
            index,
        } => exec_dupq(state, zd, zn, size, index),
        Op::SveExtQ { zdn, zm, imm } => exec_extq(state, zdn, zm, imm),
        Op::SveQuadPermute {
            zd,
            zn,
            zm,
            size,
            kind,
        } => exec_quad_permute(state, zd, zn, zm, size, kind),
        Op::SveClamp {
            zdn,
            zn,
            zm,
            size,
            unsigned,
        } => exec_clamp(state, zdn, zn, zm, size, unsigned),
        Op::SveFpClamp { zdn, zn, zm, size } => exec_fp_clamp(state, zdn, zn, zm, size),
        Op::SveRevD {
            zd,
            pg,
            zn,
            merging,
        } => exec_revd(state, zd, pg, zn, merging),
        Op::SveFindP {
            rd,
            pg,
            pn,
            size,
            last,
        } => exec_findp(state, rd, pg, pn, size, last),
        Op::Sve2Cvtn { zd, zn, size, op } => exec_cvtn(state, zd, zn, size, op),
        Op::Sve2CvtnShift { zd, zn, op, shift } => exec_cvtn_shift(state, zd, zn, op, shift),
        Op::SvePMovToVec {
            zd,
            pn,
            size,
            index,
        } => exec_pmov_to_vec(state, zd, pn, size, index),
        Op::SvePMovToPred {
            pd,
            zn,
            size,
            index,
        } => exec_pmov_to_pred(state, pd, zn, size, index),
        Op::SvePext {
            pd,
            pn,
            size,
            imm,
            count,
        } => exec_pext(state, pd, pn, size, imm, count),
        Op::SvePtrueCounter { pd, size } => exec_ptrue_counter(state, pd, size),
        Op::SveCntpCounter {
            rd,
            pn,
            size,
            width_log2,
        } => exec_cntp_counter(state, rd, pn, size, width_log2),
        Op::SveWhilePair {
            pd,
            rn,
            rm,
            size,
            unsigned,
            or_equal,
            less,
        } => exec_while_pair(state, pd, rn, rm, size, unsigned, or_equal, less),
        Op::SveWhileCounter {
            pd,
            rn,
            rm,
            size,
            unsigned,
            or_equal,
            less,
            width_log2,
        } => exec_while_counter(
            state, pd, rn, rm, size, unsigned, or_equal, less, width_log2,
        ),
        Op::SveTblQ {
            zd,
            zn,
            zm,
            size,
            merge,
        } => exec_tblq(state, zd, zn, zm, size, merge),
        Op::SvePsel {
            pd,
            pn,
            pm,
            size,
            rv,
            imm,
        } => exec_psel(state, pd, pn, pm, size, rv, imm),
        Op::SveAesPmull {
            zd,
            zn,
            zm,
            accumulate,
        } => exec_aes_pmull(state, zd, zn, zm, accumulate),
        Op::SveAes { zdn, zm, op } => exec_aes(state, zdn, zm, op, 1, 0),
        Op::SveAes2 {
            zdn,
            zm,
            op,
            index,
            nreg,
        } => exec_aes(state, zdn, zm, op, nreg, index),
        Op::SveBfMla {
            zda,
            zn,
            zm,
            top,
            index,
        } => exec_bf_mla_long(state, zda, zn, zm, top, index, false),
        Op::SveBfMlsl {
            zda,
            zn,
            zm,
            top,
            index,
        } => exec_bfmlsl(state, zda, zn, zm, top, index),
        Op::SvePPermute { pd, pn, pm, kind } => exec_ppermute(state, pd, pn, pm, kind),
        Op::SveBitwise { zdn, zm, zk, op } => exec_bitwise(state, zdn, zm, zk, op),
        Op::SveRev { zd, zn, size } => exec_rev(state, zd, zn, size),
        Op::SveRevElem {
            zdn,
            pg,
            zm,
            size,
            unit,
            merging,
        } => exec_rev_elem(state, zdn, pg, zm, size, unit, merging),
        Op::SveLd1r {
            zt,
            pg,
            rn,
            msize,
            imm,
            quad,
        } => exec_ld1r(state, mem, zt, pg, rn, msize, imm, quad),
        Op::SveLdStMulti {
            zt,
            pg,
            rn,
            msize,
            nregs,
            addr,
            store,
        } => exec_ldst_multi(state, mem, zt, pg, rn, msize, nregs, addr, store),
        Op::SveLdStQuad {
            zt,
            pg,
            rn,
            nregs,
            addr,
            store,
        } => exec_ldst_quad(state, mem, zt, pg, rn, nregs, addr, store),
        Op::SveLdStConsecutive {
            zt,
            pn,
            rn,
            msize,
            nregs,
            stride,
            nontemporal,
            addr,
            store,
        } => {
            if stride != 1 && !state.streaming() {
                return Some(Err(Trap::Undefined {
                    pc: inst.addr,
                    word: inst.word,
                }));
            }
            exec_ldst_consecutive(
                state,
                mem,
                zt,
                pn,
                rn,
                msize,
                nregs,
                stride,
                nontemporal,
                addr,
                store,
            )
        }
        Op::Sve2p1Dot {
            zda,
            zn,
            zm,
            kind,
            index,
        } => exec_sve2p1_dot(state, zda, zn, zm, kind, index),
        Op::SveLdStQuadElement {
            zt,
            pg,
            rn,
            msize,
            addr: addressing,
            store,
        } => exec_ldst_quad_element(state, mem, zt, pg, rn, msize, addressing, store),
        Op::SveLdStGatherQ {
            zt,
            pg,
            zn,
            rm,
            store,
        } => exec_ldst_gather_q(state, mem, zt, pg, zn, rm, store),
        Op::SveGather {
            zt,
            pg,
            rn,
            zm,
            msize,
            esize,
            store,
            signed,
            index_signed,
        } => exec_gather(
            state,
            mem,
            zt,
            pg,
            rn,
            zm,
            msize,
            esize,
            store,
            signed,
            index_signed,
        ),
        Op::SveLdFf {
            zt,
            pg,
            rn,
            rm,
            imm,
            msize,
            esize,
            signed,
            first_fault,
        } => exec_ldff(
            state,
            mem,
            zt,
            pg,
            rn,
            rm,
            imm,
            msize,
            esize,
            signed,
            first_fault,
        ),
        Op::Sve2Extend {
            zdn,
            pg,
            zn,
            size,
            source,
            unsigned,
            merging,
        } => exec_sve2_extend(state, zdn, pg, zn, size, source, unsigned, merging),
        Op::SveDot {
            zda,
            zn,
            zm,
            size,
            kind,
            index,
        } => exec_dot(state, zda, zn, zm, size, kind, index),
        Op::SveMatch {
            pd,
            pg,
            zn,
            zm,
            size,
            negate,
        } => exec_match(state, pd, pg, zn, zm, size, negate),
        Op::SveHistcnt {
            zd,
            pg,
            zn,
            zm,
            size,
        } => exec_histcnt(state, zd, pg, zn, zm, size),
        Op::SveHistseg { zd, zn, zm } => exec_histseg(state, zd, zn, zm),
        Op::SveCompact { zd, pg, zn, size } => exec_compact(state, zd, pg, zn, size),
        Op::SvePredLogic { pd, pg, pn, pm, op } => exec_pred_logic(state, pd, pg, pn, pm, op),
        Op::SvePredSel { pd, pg, pn, pm } => exec_pred_sel(state, pd, pg, pn, pm),
        Op::SveCntp { rd, pg, pn, size } => exec_cntp(state, rd, pg, pn, size),
        Op::SveIncp { rd, pn, size } => exec_incp(state, rd, pn, size),
        Op::SvePfirst { pdn, pg } => exec_pfirst(state, pdn, pg),
        Op::SvePnext { pdn, pv, size } => exec_pnext(state, pdn, pv, size),
        Op::SveBrk {
            pd,
            pg,
            pn,
            merging,
            before,
        } => exec_brk(state, pd, pg, pn, merging, before),
        Op::SveBrkProp {
            pd,
            pg,
            pn,
            pm,
            before,
        } => exec_brk_prop(state, pd, pg, pn, pm, before),
        Op::SveBrkn {
            pdm,
            pg,
            pn,
            setflags,
        } => exec_brkn(state, pdm, pg, pn, setflags),
        Op::SveFpBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } => exec_fp_binary(state, zdn, pg, zm, size, op),
        Op::SveBfBinary { zdn, pg, zm, op } => exec_bf_binary(state, zdn, pg, zm, op),
        Op::SveBfFma {
            zdn,
            pg,
            zm,
            za,
            op,
        } => exec_bf_fma(state, zdn, pg, zm, za, op),
        Op::SveFpScale { zdn, pg, zm, size } => exec_fp_scale(state, zdn, pg, zm, size),
        Op::SveFpUnary {
            zdn,
            pg,
            zn,
            size,
            src_size,
            op,
            merging,
        } => exec_fp_unary(state, zdn, pg, zn, size, src_size, op, merging),
        Op::SveFp8Dot { zda, zn, zm, index } => exec_fp8_dot(state, zda, zn, zm, index),
        Op::SveFp8DotF32 { zda, zn, zm, index } => exec_fp8_dot_f32(state, zda, zn, zm, index),
        Op::SveFp8Mla {
            zda,
            zn,
            zm,
            size,
            offset,
            index,
        } => exec_fp8_mla(state, zda, zn, zm, size, offset, index),
        Op::SveFp8Up { zd, zn, kind } => exec_fp8_up(state, zd, zn, kind),
        Op::SveFp8Down { zd, zn, kind } => exec_fp8_down(state, zd, zn, kind),
        Op::SveExpand { zd, pg, zn, size } => exec_expand(state, zd, pg, zn, size),
        Op::SveLuti6 {
            zd,
            zn,
            zm,
            size,
            index,
        } => exec_luti6(state, inst, zd, zn, zm, size, index),
        Op::SveFpRoundInt {
            zd,
            pg,
            zn,
            size,
            intsize,
            fpcr_rounding,
            merging,
        } => exec_fp_round_int(state, zd, pg, zn, size, intsize, fpcr_rounding, merging),
        Op::SveFpFma {
            zdn,
            pg,
            zm,
            za,
            size,
            op,
        } => exec_fp_fma(state, zdn, pg, zm, za, size, op),
        Op::SveFpArith {
            zd,
            zn,
            zm,
            size,
            op,
        } => exec_fp_arith(state, zd, zn, zm, size, op),
        Op::SveFpCompare {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
            zero,
        } => exec_fp_compare(state, pd, pg, zn, zm, size, kind, zero),
        Op::SveFpCadd {
            zdn,
            pg,
            zm,
            size,
            rot270,
        } => exec_fp_cadd(state, zdn, pg, zm, size, rot270),
        Op::SveFpCmla {
            zdn,
            pg,
            zn,
            zm,
            size,
            rot,
        } => exec_fp_cmla(state, zdn, pg, zn, zm, size, rot),
        Op::SveFpMlaLong {
            zda,
            zn,
            zm,
            top,
            index,
            sub,
        } => exec_fp_mla_long(state, zda, zn, zm, top, index, sub),
        Op::SveFpDot {
            zda,
            zn,
            zm,
            index,
            kind,
        } => exec_fp_dot(state, zda, zn, zm, index, kind),
        Op::SveBfmmla { zda, zn, zm } => exec_bfmmla(state, zda, zn, zm),
        Op::SveFmmla { zda, zn, zm, kind } => {
            if kind == SveFmmlaKind::F64 && state.vl_bits() < 256 {
                return Some(Err(Trap::Undefined {
                    pc: inst.addr,
                    word: inst.word,
                }));
            }
            exec_fmmla(state, zda, zn, zm, kind)
        }
        Op::SveReduce {
            vd,
            pg,
            zn,
            size,
            op,
        } => exec_reduce(state, vd, pg, zn, size, op),
        Op::SveFpReduce {
            vd,
            pg,
            zn,
            size,
            op,
        } => exec_fp_reduce(state, vd, pg, zn, size, op),
        Op::SveQuadReduce {
            vd,
            pg,
            zn,
            size,
            op,
        } => exec_quad_reduce(state, vd, pg, zn, size, op),
        Op::SveFpQuadReduce {
            vd,
            pg,
            zn,
            size,
            op,
        } => exec_fp_quad_reduce(state, vd, pg, zn, size, op),
        Op::Sve2AddLongPair {
            zda,
            pg,
            zn,
            size,
            unsigned,
        } => exec_add_long_pair(state, zda, pg, zn, size, unsigned),
        Op::SveFpEstimate {
            zd,
            zn,
            size,
            rsqrt,
        } => exec_fp_estimate(state, zd, zn, size, rsqrt),
        Op::SveFpStep {
            zd,
            zn,
            zm,
            size,
            rsqrt,
        } => exec_fp_step(state, zd, zn, zm, size, rsqrt),
        Op::SveFpFadda { zdn, pg, zm, size } => exec_fp_fadda(state, zdn, pg, zm, size),
        Op::SveFpFlogb {
            zdn,
            pg,
            zn,
            size,
            merging,
        } => exec_fp_flogb(state, zdn, pg, zn, size, merging),
        Op::SveFpFtmad {
            zdn,
            zm,
            imm3,
            size,
        } => exec_fp_ftmad(state, zdn, zm, imm3, size),
        Op::SveFpFexpa { zd, zn, size } => exec_fp_fexpa(state, zd, zn, size),
        Op::SveFpFtssel { zd, zn, zm, size } => exec_fp_ftssel(state, zd, zn, zm, size),
        Op::SveFpFtsmul { zd, zn, zm, size } => exec_fp_ftsmul(state, zd, zn, zm, size),
        Op::SveFpCmlaElem {
            zdn,
            zn,
            zm,
            index,
            rot,
            size,
        } => exec_fp_cmla_elem(state, zdn, zn, zm, index, rot, size),
        Op::Sve2Sqrdml {
            zdn,
            zn,
            zm,
            size,
            sub,
        } => exec_sve2_sqrdml(state, zdn, zn, zm, size, sub),
        Op::Sve2IndexedInt {
            zdn,
            zn,
            zm,
            size,
            index,
            op,
        } => exec_sve2_indexed_int(state, zdn, zn, zm, size, index, op),
        Op::Sve2Sqrdcmlah {
            zda,
            zn,
            zm,
            size,
            rot,
            index,
        } => exec_sve2_sqrdcmlah(state, zda, zn, zm, size, rot, index),
        Op::Sve2MatMul { zda, zn, zm, op } => exec_sve2_matmul(state, zda, zn, zm, op),
        Op::Sve2Adcl {
            zdn,
            zn,
            zm,
            size,
            top,
        } => exec_sve2_adcl(state, zdn, zn, zm, size, top),
        Op::SveFpDupImm { zd, imm8, size } => exec_fp_dup_imm(state, zd, imm8, size),
        Op::SveMulImm { zdn, imm, size } => {
            let src = state.zr(zdn);
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                let product = src.lane(size, e).wrapping_mul(imm as i64 as u64);
                dst.set_lane(size, e, product & lane_mask(size));
            }
            state.set_zr(zdn, dst);
            Ok(())
        }
        Op::SveAddVl {
            rd,
            rn,
            imm,
            pred,
            streaming,
        } => {
            let bytes = if streaming {
                state.svl_bytes()
            } else {
                state.vl_bytes()
            };
            let unit = if pred { bytes / 8 } else { bytes };
            let value = state
                .xr_sp(rn)
                .wrapping_add_signed(i64::from(imm) * i64::from(unit));
            state.set_xr_sp(rd, value);
            Ok(())
        }
        Op::SveLdrStr {
            rt,
            rn,
            imm,
            pred,
            store,
        } => exec_ldr_str(state, mem, rt, rn, imm, pred, store),
        Op::SveDupImm { zd, imm, size } => {
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                dst.set_lane(size, e, imm as i64 as u64);
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::SveCpyImm {
            zd,
            pg,
            imm,
            size,
            merging,
        } => {
            let p = state.pred(pg);
            let old = state.zr(zd);
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                if active(p, size, e) {
                    dst.set_lane(size, e, imm as i64 as u64);
                } else if merging {
                    dst.set_lane(size, e, old.lane(size, e));
                }
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::SveDupIndexed {
            zd,
            zn,
            esize_log2,
            index,
        } => exec_dup_indexed(state, zd, zn, esize_log2, index),
        Op::SveFpArithImm {
            zdn,
            pg,
            size,
            op,
            reversed,
            one,
        } => exec_fp_arith_imm(state, zdn, pg, size, op, reversed, one),
        Op::SveFpCpyImm {
            zdn,
            pg,
            imm8,
            size,
        } => exec_fp_cpy_imm(state, zdn, pg, imm8, size),
        _ => return None,
    };
    Some(result.map(|()| next_pc(inst)))
}

/// Number of elements of `size` in one vector at the current VL.
#[inline]
pub(crate) fn elements(state: &CpuState, size: SveSize) -> u32 {
    state.vl_bytes() / size.bytes()
}

/// Predicate byte-lane bit that governs element `e` of size `size`.
#[inline]
pub(crate) fn pred_index(size: SveSize, e: u32) -> u32 {
    e * size.bytes()
}

/// True when element `e` of size `size` is active in predicate `p`.
#[inline]
pub(crate) fn active(p: PReg, size: SveSize, e: u32) -> bool {
    p.bit(pred_index(size, e))
}

/// Predicate with the first `count` elements active.
fn prefix_mask(state: &CpuState, size: SveSize, count: u32) -> PReg {
    let mut mask = PReg::ZERO;
    let element_count = elements(state, size);
    for e in 0..count.min(element_count) {
        mask.set_bit(pred_index(size, e), true);
    }
    mask
}

fn exec_predicated(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: SvePredOp,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let a = dst.lane(size, e);
        let b = src.lane(size, e);
        let value = match op {
            SvePredOp::Add => a.wrapping_add(b),
            SvePredOp::Sub => a.wrapping_sub(b),
            SvePredOp::And => a & b,
            SvePredOp::Orr => a | b,
            SvePredOp::Eor => a ^ b,
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `SDIV/UDIV Zdn.T, Pg/M, Zdn.T, Zm.T`: merging element-wise division.
///
/// Division by zero returns zero. The signed `INT_MIN / -1` result cannot be represented and
/// wraps back to `INT_MIN` (Rust's `/` would panic on both cases, so both are handled first).
fn exec_sve2_div(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    unsigned: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut dst = state.zr(zdn);
    let mask = lane_mask(size);
    let signed_min = 1u64 << (size.bits() - 1);
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let a = dst.lane(size, e);
        let b = src.lane(size, e);
        let value = if b == 0 {
            0
        } else if unsigned {
            a / b
        } else {
            let x = signed_lane(a, size);
            let y = signed_lane(b, size);
            if x == -(1i128 << (size.bits() - 1)) && y == -1 {
                signed_min
            } else {
                (x / y) as u64 & mask
            }
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

fn exec_sel(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let zn = state.zr(zn);
    let zm = state.zr(zm);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let value = if active(p, size, e) {
            zn.lane(size, e)
        } else {
            zm.lane(size, e)
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

fn exec_mov_pred(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        if active(p, size, e) {
            dst.set_lane(size, e, src.lane(size, e));
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}

fn exec_movprfx_pred(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        if active(p, size, e) {
            dst.set_lane(size, e, src.lane(size, e));
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}

fn exec_dup(state: &mut CpuState, zdn: Reg, rn: Reg, size: SveSize) -> Result<(), Trap> {
    let scalar = state.xr(rn);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        dst.set_lane(size, e, scalar);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

fn exec_cnt(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    merging: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut dst = if merging { state.zr(zdn) } else { ZReg::ZERO };
    for e in 0..elements(state, size) {
        if active(p, size, e) {
            let value = u64::from(src.lane(size, e).count_ones());
            dst.set_lane(size, e, value);
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// Read a scalar operand as the signed element-width value `INDEX` uses.
fn scalar_signed(state: &CpuState, r: Reg, size: SveSize) -> i128 {
    let raw = state.xr(r);
    match size {
        SveSize::B => i128::from(raw as u8 as i8),
        SveSize::H => i128::from(raw as u16 as i16),
        SveSize::S => i128::from(raw as u32 as i32),
        SveSize::D => i128::from(raw as i64),
    }
}

fn exec_index(
    state: &mut CpuState,
    zd: Reg,
    size: SveSize,
    first: SveIndexOperand,
    second: SveIndexOperand,
) -> Result<(), Trap> {
    let first = match first {
        SveIndexOperand::Imm(value) => i128::from(value),
        SveIndexOperand::Reg(r) => scalar_signed(state, r, size),
    };
    let second = match second {
        SveIndexOperand::Imm(value) => i128::from(value),
        SveIndexOperand::Reg(r) => scalar_signed(state, r, size),
    };
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let index = first + i128::from(e) * second;
        dst.set_lane(size, e, index as u64);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `INC*`/`DEC*` (vector): every element moves by `pattern.count(T) * mul`.
fn exec_incdec_vector(
    state: &mut CpuState,
    zdn: Reg,
    size: SveSize,
    dec: bool,
    pattern: SvePattern,
    mul: u8,
) -> Result<(), Trap> {
    let delta = u64::from(pattern.count(size, state.vl_bits())) * u64::from(mul);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        let value = dst.lane(size, e);
        let value = if dec {
            value.wrapping_sub(delta)
        } else {
            value.wrapping_add(delta)
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

fn exec_add_sub_imm(
    state: &mut CpuState,
    zdn: Reg,
    imm: u8,
    shift8: bool,
    size: SveSize,
    sub: bool,
) -> Result<(), Trap> {
    let imm = u64::from(imm) << if shift8 { 8 } else { 0 };
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        let value = dst.lane(size, e);
        let value = if sub {
            value.wrapping_sub(imm)
        } else {
            value.wrapping_add(imm)
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `WHILE*`: prefix predicate plus the NZCV image `PredTest(Ones, result, esize)` produces.
#[allow(clippy::too_many_arguments)]
fn exec_while(
    state: &mut CpuState,
    pd: Reg,
    rn: Reg,
    rm: Reg,
    size: SveSize,
    unsigned: bool,
    or_equal: bool,
    less: bool,
    is_64: bool,
) -> Result<(), Trap> {
    let elements = elements(state, size);
    let (a, b) = if is_64 {
        (state.xr(rn), state.xr(rm))
    } else {
        (u64::from(state.wr(rn)), u64::from(state.wr(rm)))
    };
    // Follow the pseudocode literally. The less-than forms walk the elements from the lowest
    // upwards, incrementing rn, and produce a sticky *prefix*; the greater-than forms walk from
    // the highest element downwards, decrementing rn, and produce a sticky *suffix*. The
    // wrap-around matters: with WHILELS and rm == UINT_MAX the condition can never fail and the
    // result is all-true even though rm - rn is zero.
    let width_mask = if is_64 { u64::MAX } else { u64::from(u32::MAX) };
    let operand2 = b & width_mask;
    let mut last = true;
    let mask = if less {
        let mut operand1 = a & width_mask;
        let mut count = 0u32;
        for e in 0..elements {
            let cond = compare_while(operand1, operand2, is_64, unsigned, or_equal, less);
            last = last && cond;
            if last {
                count = e + 1;
            }
            operand1 = operand1.wrapping_add(1) & width_mask;
        }
        let _ = last;
        prefix_mask(state, size, count)
    } else {
        let mut operand1 = a & width_mask;
        let mut mask = PReg::ZERO;
        for e in (0..elements).rev() {
            let cond = compare_while(operand1, operand2, is_64, unsigned, or_equal, less);
            last = last && cond;
            if last {
                mask.set_bit(pred_index(size, e), true);
            }
            operand1 = operand1.wrapping_sub(1) & width_mask;
        }
        mask
    };
    state.set_pred(pd, mask);
    // PredTest(Ones(PL), result, esize): N is the first element's bit, Z is "no active element"
    // and C is NOT the last element's bit.
    let first_bit = pred_index(size, 0);
    let last_bit = pred_index(size, elements - 1);
    state.set_flags(
        mask.bit(first_bit),
        mask == PReg::ZERO,
        !mask.bit(last_bit),
        false,
    );
    Ok(())
}

/// The condition WHILE tests, at the instruction's operand width and signedness.
fn compare_while(a: u64, b: u64, is_64: bool, unsigned: bool, or_equal: bool, less: bool) -> bool {
    let (a, b) = match (is_64, unsigned) {
        (true, true) => (i128::from(a), i128::from(b)),
        (true, false) => (i128::from(a as i64), i128::from(b as i64)),
        (false, true) => (i128::from(a as u32), i128::from(b as u32)),
        (false, false) => (i128::from(a as u32 as i32), i128::from(b as u32 as i32)),
    };
    if less {
        if or_equal { a <= b } else { a < b }
    } else if or_equal {
        a >= b
    } else {
        a > b
    }
}

fn exec_ptest(state: &mut CpuState, pg: Reg, pn: Reg, size: SveSize) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let result = state.pred(pn);
    let elements = elements(state, size);
    let element_bit = |p: PReg, e: u32| p.bit(pred_index(size, e));

    // FirstActive: the result bit of the first element the mask activates.
    let mut n = false;
    for e in 0..elements {
        if element_bit(mask, e) {
            n = element_bit(result, e);
            break;
        }
    }
    // NoneActive: no element is active in both.
    let mut z = true;
    for e in 0..elements {
        if element_bit(mask, e) && element_bit(result, e) {
            z = false;
            break;
        }
    }
    // LastActive: the result bit of the last element the mask activates; C is its inverse.
    let mut c = true;
    for e in (0..elements).rev() {
        if element_bit(mask, e) {
            c = !element_bit(result, e);
            break;
        }
    }
    state.set_flags(n, z, c, false);
    Ok(())
}

/// `LD1B/H/W/D` and `ST1B/H/W/D` with the scalar-plus-immediate or scalar-plus-scalar address.
#[allow(clippy::too_many_arguments)]
fn exec_ldst(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    rn: Reg,
    msize: SveSize,
    esize: SveSize,
    addr: SveAddr,
    store: bool,
    signed: bool,
) -> Result<(), Trap> {
    let base = state.xr_sp(rn);
    let ea = match addr {
        // The immediate counts whole transfers: elements * msize bytes, which is less than the
        // VL for the widening (sign/zero-extending) loads and truncating stores.
        SveAddr::MulVl(imm) => base.wrapping_add_signed(
            i64::from(imm) * i64::from(elements(state, esize) * msize.bytes()),
        ),
        SveAddr::Scalar { rm } => base.wrapping_add(state.xr(rm).wrapping_shl(msize.log2_bytes())),
    };
    let elements = elements(state, esize);
    let p = state.pred(pg);
    let mbytes = msize.bytes() as u8;
    let stride = u64::from(msize.bytes());

    if store {
        let src = state.zr(zt);
        // Probe every active element before writing anything, so a fault cannot leave a partial
        // store behind in the architectural state visible to the trap handler.
        let mut probe = [0u8; 8];
        for e in 0..elements {
            if active(p, esize, e) {
                let address = ea.wrapping_add(u64::from(e) * stride);
                mem.read(address, &mut probe[..mbytes as usize])
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
        for e in 0..elements {
            if active(p, esize, e) {
                let address = ea.wrapping_add(u64::from(e) * stride);
                write_value(mem, address, mbytes, src.lane(esize, e))?;
            }
        }
    } else {
        // Stage the whole destination vector: inactive elements are zeroed by Pg/Z and a fault
        // must not leave a partially updated Z register.
        let mut dst = ZReg::ZERO;
        for e in 0..elements {
            if active(p, esize, e) {
                let address = ea.wrapping_add(u64::from(e) * stride);
                let value = read_value(mem, address, mbytes)?;
                let value = if signed {
                    rox_sem::sign_extend(value, msize.bits())
                } else {
                    value
                };
                dst.set_lane(esize, e, value);
            }
        }
        state.set_zr(zt, dst);
    }
    Ok(())
}

/// Mask of the low element bits.
#[inline]
fn lane_mask(size: SveSize) -> u64 {
    rox_sem::lane_mask(size.bits())
}

/// Reinterpret an element as a signed value of its own width.
#[inline]
fn signed_lane(value: u64, size: SveSize) -> i128 {
    match size {
        SveSize::B => i128::from(value as u8 as i8),
        SveSize::H => i128::from(value as u16 as i16),
        SveSize::S => i128::from(value as u32 as i32),
        SveSize::D => i128::from(value as i64),
    }
}

/// Wrapping absolute value, used by the non-saturating `ABS`.
#[inline]
fn value_abs(value: u64, size: SveSize) -> u64 {
    signed_lane(value, size).unsigned_abs() as u64
}

/// Wrapping two's-complement negation, used by the non-saturating `NEG`.
#[inline]
fn value_neg(value: u64, size: SveSize) -> u64 {
    (-signed_lane(value, size)) as u64
}

/// `CLS`: the number of leading bits that match the sign bit, excluding the sign bit.
#[inline]
fn value_cls(value: u64, size: SveSize) -> u64 {
    let width = size.bits();
    let value = value & lane_mask(size);
    let folded = if value >> (width - 1) != 0 {
        !value & lane_mask(size)
    } else {
        value
    };
    // Shifting the element to the top of a 64-bit lane keeps the leading-zero count equal to
    // the count inside the element; an all-zero element needs the width supplied explicitly.
    let leading = if folded == 0 {
        width
    } else {
        (folded << (64 - width)).leading_zeros()
    };
    u64::from(leading - 1)
}

/// `CLZ`: the number of leading zero bits inside the element.
#[inline]
fn value_clz(value: u64, size: SveSize) -> u64 {
    let width = size.bits();
    let value = value & lane_mask(size);
    if value == 0 {
        u64::from(width)
    } else {
        u64::from((value << (64 - width)).leading_zeros())
    }
}

/// `RBIT`: reverse the bit order inside the element.
#[inline]
fn value_rbit(value: u64, size: SveSize) -> u64 {
    (value & lane_mask(size)).reverse_bits() >> (64 - size.bits())
}

/// `SMAX/SMIN/UMAX/UMIN/MUL/SABD/UABD/SRHADD/SHADD/UHADD`, merging inactive elements.
fn exec_sve2_binary(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: Sve2IntOp,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let mut dst = first;
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let a = first.lane(size, e);
        let b = second.lane(size, e);
        let value = match op {
            Sve2IntOp::Smax => {
                if signed_lane(a, size) >= signed_lane(b, size) {
                    a
                } else {
                    b
                }
            }
            Sve2IntOp::Smin => {
                if signed_lane(a, size) <= signed_lane(b, size) {
                    a
                } else {
                    b
                }
            }
            Sve2IntOp::Umax => a.max(b),
            Sve2IntOp::Umin => a.min(b),
            Sve2IntOp::Mul => a.wrapping_mul(b),
            Sve2IntOp::Sabd => rox_sem::sve_abs_diff(a, b, size.bits(), true),
            Sve2IntOp::Uabd => rox_sem::sve_abs_diff(a, b, size.bits(), false),
            Sve2IntOp::Srhadd => rox_sem::sve_rhadd(a, b, size.bits()),
            Sve2IntOp::Shadd => rox_sem::sve_hadd(a, b, size.bits(), true),
            Sve2IntOp::Uhadd => rox_sem::sve_hadd(a, b, size.bits(), false),
            Sve2IntOp::Shsub => rox_sem::sve_hsub(a, b, size.bits(), true),
            Sve2IntOp::Uhsub => rox_sem::sve_hsub(a, b, size.bits(), false),
            Sve2IntOp::Urhadd => rox_sem::sve_urhadd(a, b, size.bits()),
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `SQADD/UQADD/SQSUB/UQSUB`, merging inactive elements. SVE integer saturation does not
/// touch FPSR.
fn exec_sve2_sat(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    unsigned: bool,
    sub: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let mut dst = first;
    let bits = size.bits();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let a = first.lane(size, e);
        let b = second.lane(size, e);
        let value = if sub {
            rox_sem::sve_sat_sub(a, b, bits, !unsigned)
        } else {
            rox_sem::sve_sat_add(a, b, bits, !unsigned)
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `ABS/NEG/CLS/CLZ/CNOT/NOT/RBIT/SQABS/SQNEG/URECPE/URSQRTE`, merging or zeroing
/// inactive elements.
fn exec_sve2_unary(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    op: Sve2UnaryOp,
    merging: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = if merging { state.zr(zdn) } else { ZReg::ZERO };
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let raw = src.lane(size, e);
        let result = match op {
            Sve2UnaryOp::Abs => value_abs(raw, size),
            Sve2UnaryOp::Neg => value_neg(raw, size),
            Sve2UnaryOp::Cls => value_cls(raw, size),
            Sve2UnaryOp::Clz => value_clz(raw, size),
            Sve2UnaryOp::Cnot | Sve2UnaryOp::Not => !raw & lane_mask(size),
            Sve2UnaryOp::Rbit => value_rbit(raw, size),
            Sve2UnaryOp::Sqabs => rox_sem::sve_sat_abs(raw, size.bits()),
            Sve2UnaryOp::Sqneg => rox_sem::sve_sat_neg(raw, size.bits()),
            Sve2UnaryOp::Urecpe => u64::from(urecpe_u32(raw as u32)),
            Sve2UnaryOp::Ursqrte => u64::from(ursqrte_u32(raw as u32)),
        };
        dst.set_lane(size, e, result);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// Architectural `RecipEstimate` on the 9-bit fixed-point input.
fn recip_estimate(input: u32) -> u32 {
    let a = input * 2 + 1;
    let b = (1 << 19) / a;
    (b + 1) >> 1
}

/// `URECPE`: unsigned reciprocal estimate, S only.
fn urecpe_u32(value: u32) -> u32 {
    if value & 0x8000_0000 == 0 {
        return 0xffff_ffff;
    }
    recip_estimate((value >> 23) & 0x1ff) << 23
}

/// Architectural `RecipSqrtEstimate` on the 9-bit fixed-point input.
fn recip_sqrt_estimate(input: u32) -> u32 {
    let mut a = input;
    if a < 256 {
        a = a * 2 + 1;
    } else {
        a = (a >> 1) << 1;
        a = (a + 1) * 2;
    }
    let mut b = 512u32;
    while u64::from(a) * u64::from(b + 1) * u64::from(b + 1) < (1 << 28) {
        b += 1;
    }
    b.div_ceil(2)
}

/// `URSQRTE`: unsigned reciprocal square-root estimate, S only.
fn ursqrte_u32(value: u32) -> u32 {
    if value & 0x8000_0000 == 0 {
        return 0xffff_ffff;
    }
    recip_sqrt_estimate((value >> 23) & 0x1ff) << 23
}

/// Apply one immediate shift to a raw element.
#[inline]
fn shift_element(value: u64, size: SveSize, shift: u8, kind: Sve2ShiftKind) -> u64 {
    let bits = size.bits();
    let shift = u32::from(shift);
    match kind {
        Sve2ShiftKind::Lsl => {
            if shift >= bits {
                0
            } else {
                (value << shift) & lane_mask(size)
            }
        }
        Sve2ShiftKind::Lsr => {
            if shift >= bits {
                0
            } else {
                value >> shift
            }
        }
        Sve2ShiftKind::Asr => (signed_lane(value, size) >> shift) as u64,
    }
}

/// `LSL/LSR/ASR Zdn.T, Pg/M, Zdn.T, #shift`: active elements shift in place.
fn exec_sve2_pred_shift(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    size: SveSize,
    shift: u8,
    kind: Sve2ShiftKind,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        if active(p, size, e) {
            let value = shift_element(dst.lane(size, e), size, shift, kind);
            dst.set_lane(size, e, value);
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `LSL/LSR/ASR Zd.T, Zn.T, #shift`: every element of the source is shifted.
fn exec_sve2_shift_imm(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    size: SveSize,
    shift: u8,
    kind: Sve2ShiftKind,
) -> Result<(), Trap> {
    let src = state.zr(zn);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let value = shift_element(src.lane(size, e), size, shift, kind);
        dst.set_lane(size, e, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// Signed rounding right shift of one element: add half an ulp, arithmetic-shift, then
/// truncate back to the element width. The architecture requires `1 <= shift <= esize`.
#[inline]
fn round_shift_element(value: u64, size: SveSize, shift: u8) -> u64 {
    if shift == 0 {
        return value & lane_mask(size);
    }
    let shift = u32::from(shift);
    let rounded = signed_lane(value, size) + (1i128 << (shift - 1));
    ((rounded >> shift) as u64) & lane_mask(size)
}

/// `SRSHR Zdn.T, Pg/M, Zdn.T, #shift`: active elements are rounding-shifted in place and
/// inactive elements merge from the destination (which is also the source).
fn exec_sve2_pred_shift_round(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    size: SveSize,
    shift: u8,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        if active(p, size, e) {
            let value = round_shift_element(dst.lane(size, e), size, shift);
            dst.set_lane(size, e, value);
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `SRSRA Zda.T, Zn.T, #shift`: `Zda = Zda + round(Zn >> shift)`, wrapping at the element
/// width and independent of predicates.
fn exec_sve2_shift_round_acc(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    size: SveSize,
    shift: u8,
) -> Result<(), Trap> {
    let src = state.zr(zn);
    let mut dst = state.zr(zda);
    let mask = lane_mask(size);
    for e in 0..elements(state, size) {
        let shifted = round_shift_element(src.lane(size, e), size, shift);
        let sum = dst.lane(size, e).wrapping_add(shifted) & mask;
        dst.set_lane(size, e, sum);
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// `SRI/SLI Zd.T, Zn.T, #shift`: insert the shifted source into the destination, preserving the
/// bits the shifted value does not cover.
fn exec_sve2_insert(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    size: SveSize,
    shift: u8,
    left: bool,
) -> Result<(), Trap> {
    let src = state.zr(zn);
    let mut dst = state.zr(zd);
    let mask = lane_mask(size);
    let shift = u32::from(shift);
    for e in 0..elements(state, size) {
        let old = dst.lane(size, e);
        let value = src.lane(size, e);
        let (insert_mask, shifted) = if left {
            let insert_mask = if shift == 0 {
                mask
            } else {
                (mask << shift) & mask
            };
            (insert_mask, (value << shift) & mask)
        } else {
            let insert_mask = if shift >= size.bits() {
                0
            } else {
                mask >> shift
            };
            let shifted = if shift >= size.bits() {
                0
            } else {
                value >> shift
            };
            (insert_mask, shifted)
        };
        dst.set_lane(size, e, (old & !insert_mask) | shifted);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `SQDMULH/SQRDMULH Zd.T, Zn.T, Zm.T`: unpredicated, so every element is written.
fn exec_sve2_mulh(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    rounding: bool,
) -> Result<(), Trap> {
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let value = rox_sem::sve_dmulh(
            first.lane(size, e),
            second.lane(size, e),
            size.bits(),
            rounding,
        );
        dst.set_lane(size, e, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// Shift a raw element by an element-width amount, saturating the *shift* (not the value).
#[inline]
fn shift_element_by(value: u64, amount: u64, size: SveSize, kind: Sve2ShiftKind) -> u64 {
    let bits = u64::from(size.bits());
    match kind {
        Sve2ShiftKind::Lsl => {
            if amount >= bits {
                0
            } else {
                (value << amount) & lane_mask(size)
            }
        }
        Sve2ShiftKind::Lsr => {
            if amount >= bits {
                0
            } else {
                value >> amount
            }
        }
        Sve2ShiftKind::Asr => {
            if amount >= bits {
                if signed_lane(value, size) < 0 {
                    lane_mask(size)
                } else {
                    0
                }
            } else {
                (signed_lane(value, size) >> amount) as u64
            }
        }
    }
}

/// `ASR/LSR/LSL Zdn.T, Pg/M, Zdn.T, Zm.T`: active elements shift in place by the corresponding
/// element of Zm; inactive elements merge.
fn exec_sve2_pred_shift_reg(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    kind: Sve2ShiftKind,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let amounts = state.zr(zm);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        if active(p, size, e) {
            let value = shift_element_by(dst.lane(size, e), amounts.lane(size, e), size, kind);
            dst.set_lane(size, e, value);
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `CMPEQ/CMPGT/CMPGE Pd.T, Pg/Z, Zn.T, Zm.T`: the result is a predicate, and inactive
/// elements of the destination are zeroed rather than merged.
fn exec_sve_cmp(
    state: &mut CpuState,
    pd: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    kind: SveCmpKind,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = PReg::ZERO;
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let a = first.lane(size, e);
        let b = second.lane(size, e);
        let matches = match kind {
            SveCmpKind::Eq => a == b,
            SveCmpKind::Ne => a != b,
            SveCmpKind::Gt => signed_lane(a, size) > signed_lane(b, size),
            SveCmpKind::Ge => signed_lane(a, size) >= signed_lane(b, size),
            SveCmpKind::Lt => signed_lane(a, size) < signed_lane(b, size),
            SveCmpKind::Le => signed_lane(a, size) <= signed_lane(b, size),
        };
        if matches {
            dst.set_bit(pred_index(size, e), true);
        }
    }
    state.set_pred(pd, dst);
    // The architectural compare sets NZCV from `PredTest(Ones, result, esize)`, but only the
    // elements selected by the governing predicate take part: the last *active* result bit
    // supplies C, not the last architectural element.
    pred_test_flags(state, p, dst, size);
    Ok(())
}

/// `CMPEQ/CMPNE/CMPGT/CMPGE/CMPLT/CMPLE Pd.T, Pg/Z, Zn.T, #imm`.
///
/// The immediate is sign-extended to the element width; equality then compares raw bits, and the
/// four ordering relations compare signed element values. Inactive destination elements are
/// zeroed (`Pg/Z`).
fn exec_sve_cmp_imm(
    state: &mut CpuState,
    pd: Reg,
    pg: Reg,
    zn: Reg,
    imm: i8,
    size: SveSize,
    kind: SveCmpKind,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zn);
    let immediate = (imm as i128 as u64) & lane_mask(size);
    let mut dst = PReg::ZERO;
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let value = src.lane(size, e);
        let matches = match kind {
            SveCmpKind::Eq => value == immediate,
            SveCmpKind::Ne => value != immediate,
            SveCmpKind::Gt => signed_lane(value, size) > i128::from(imm),
            SveCmpKind::Ge => signed_lane(value, size) >= i128::from(imm),
            SveCmpKind::Lt => signed_lane(value, size) < i128::from(imm),
            SveCmpKind::Le => signed_lane(value, size) <= i128::from(imm),
        };
        if matches {
            dst.set_bit(pred_index(size, e), true);
        }
    }
    state.set_pred(pd, dst);
    // As with the register form, PredTest only sees the elements the governing predicate
    // selected; the last architectural element must not decide C.
    pred_test_flags(state, p, dst, size);
    Ok(())
}

/// `SMAX/SMIN/UMAX/UMIN Zdn.T, Zdn.T, #imm8`: every element is compared with the immediate and
/// the larger/smaller value is written back.
fn exec_sve2_minmax_imm(
    state: &mut CpuState,
    zdn: Reg,
    imm: u8,
    size: SveSize,
    op: Sve2MinMaxOp,
) -> Result<(), Trap> {
    let mask = lane_mask(size);
    let signed_imm = i128::from(imm as i8);
    let unsigned_imm = u64::from(imm);
    let immediates = (imm as i8) as u64 & mask;
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        let value = dst.lane(size, e);
        let result = match op {
            Sve2MinMaxOp::Smax => {
                if signed_lane(value, size) >= signed_imm {
                    value
                } else {
                    immediates
                }
            }
            Sve2MinMaxOp::Smin => {
                if signed_lane(value, size) <= signed_imm {
                    value
                } else {
                    immediates
                }
            }
            Sve2MinMaxOp::Umax => value.max(unsigned_imm) & mask,
            Sve2MinMaxOp::Umin => value.min(unsigned_imm) & mask,
        };
        dst.set_lane(size, e, result);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `MLA/MLS Zdn.T, Pg/M, Zn.T, Zm.T`: `Zdn = Zdn +/- Zn * Zm`, merging inactive elements.
fn exec_sve2_mla(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    sub: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let product = first.lane(size, e).wrapping_mul(second.lane(size, e));
        let value = dst.lane(size, e);
        let value = if sub {
            value.wrapping_sub(product)
        } else {
            value.wrapping_add(product)
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `MAD Zdn.T, Pg/M, Zm.T, Za.T`: `Zdn = Za + Zdn * Zm`, merging inactive elements.
fn exec_sve2_mad(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    za: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let multiplicand = state.zr(zdn);
    let multiplier = state.zr(zm);
    let addend = state.zr(za);
    let mut dst = multiplicand;
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let product = multiplicand
            .lane(size, e)
            .wrapping_mul(multiplier.lane(size, e));
        dst.set_lane(size, e, addend.lane(size, e).wrapping_add(product));
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// Source element paired with destination element `index` of a widening/narrowing form.
///
/// The `B`/`T` suffix of the SVE2 long forms selects the bottom or top half of each element at
/// the wider width, which is source element `2 * index` or `2 * index + 1`.
#[inline]
fn half_element(index: u32, top: bool) -> u32 {
    index * 2 + u32::from(top)
}

/// Widening binary `SADDLB/T`, `SSUBLB/T`, `SABDLB/T`, `SMULLB/T`, ...: every destination
/// element is written from the selected half of the corresponding wide source element.
fn exec_sve2_wide(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
    op: Sve2WideOp,
) -> Result<(), Trap> {
    let Some(dest) = size.widen() else {
        return Ok(());
    };
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mask = lane_mask(dest);
    // The bottom-plus-top forms take the even (bottom) elements of the first source and the
    // odd (top) elements of the second source, unlike B/T which use the same half of both.
    let mixed = matches!(
        op,
        Sve2WideOp::SaddlBt | Sve2WideOp::SsublBt | Sve2WideOp::SsublTb
    );
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, dest) {
        let (first_index, second_index) = match op {
            Sve2WideOp::SsublTb => (e * 2 + 1, e * 2),
            _ if mixed => (e * 2, e * 2 + 1),
            _ => {
                let index = half_element(e, top);
                (index, index)
            }
        };
        let a = first.lane(size, first_index);
        let b = second.lane(size, second_index);
        let value = match op {
            Sve2WideOp::Saddl | Sve2WideOp::SaddlBt => {
                (signed_lane(a, size) + signed_lane(b, size)) as u64 & mask
            }
            Sve2WideOp::Uaddl => ((a & lane_mask(size)) + (b & lane_mask(size))) & mask,
            Sve2WideOp::Ssubl | Sve2WideOp::SsublBt | Sve2WideOp::SsublTb => {
                (signed_lane(a, size) - signed_lane(b, size)) as u64 & mask
            }
            Sve2WideOp::Usubl => ((a as i128 - b as i128) as u64) & mask,
            Sve2WideOp::Sabdl => rox_sem::sve_abs_diff(a, b, size.bits(), true),
            Sve2WideOp::Uabdl => rox_sem::sve_abs_diff(a, b, size.bits(), false),
            Sve2WideOp::Smull => ((signed_lane(a, size) * signed_lane(b, size)) as u64) & mask,
            Sve2WideOp::Umull => {
                ((u128::from(a & lane_mask(size)) * u128::from(b & lane_mask(size))) as u64) & mask
            }
            Sve2WideOp::Sqdmull => rox_sem::sve_sat_dmul_long(a, b, size.bits()),
        };
        dst.set_lane(dest, e, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `SQDMLALB/T`/`SQDMLSLB/T`: `Zdn = Zdn +/- 2 * a * b` at twice the source width, saturating.
fn exec_sve2_wide_acc(
    state: &mut CpuState,
    zdn: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
    sub: bool,
) -> Result<(), Trap> {
    let Some(dest) = size.widen() else {
        return Ok(());
    };
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, dest) {
        let index = half_element(e, top);
        let acc = dst.lane(dest, e);
        let value = rox_sem::sve_sat_dmul_long_acc(
            acc,
            first.lane(size, index),
            second.lane(size, index),
            size.bits(),
            sub,
        );
        dst.set_lane(dest, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `ADDP`/`SMAXP`/`UMAXP`/`SMINP`/`UMINP`: pairwise operation over adjacent
/// elements. Even destination elements take the pair starting at the same index of `Zdn` and
/// odd ones the pair starting one element earlier in `Zm`, which is the architecture's
/// interleaved layout. Inactive destination elements merge.
fn exec_sve2_pair(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: SvePairOp,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let mut dst = first;
    let count = elements(state, size);
    let mask = lane_mask(size);
    for e in 0..count {
        if !active(p, size, e) {
            continue;
        }
        let (source, index) = if e % 2 == 0 {
            (first, e)
        } else {
            (second, e - 1)
        };
        let a = source.lane(size, index);
        let b = source.lane(size, index + 1);
        let value = match op {
            SvePairOp::Add => a.wrapping_add(b) & mask,
            SvePairOp::Smax => {
                if signed_lane(a, size) >= signed_lane(b, size) {
                    a
                } else {
                    b
                }
            }
            SvePairOp::Umax => a.max(b),
            SvePairOp::Smin => {
                if signed_lane(a, size) <= signed_lane(b, size) {
                    a
                } else {
                    b
                }
            }
            SvePairOp::Umin => a.min(b),
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `FADDP`/`FMAXP`/`FMINP`/`FMAXNMP`/`FMINNMP`: floating-point pairwise, with
/// the same destination layout as the integer forms.
fn exec_sve_fp_pair(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: SveFpPairOp,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let mut dst = first;
    let count = elements(state, size);
    let mut flags = FpFlags::empty();
    for e in 0..count {
        if !active(p, size, e) {
            continue;
        }
        let (source, index) = if e % 2 == 0 {
            (first, e)
        } else {
            (second, e - 1)
        };
        let a = source.lane(size, index);
        let b = source.lane(size, index + 1);
        let kind = match op {
            SveFpPairOp::Add => SveFpBinaryOp::Add,
            SveFpPairOp::Max => SveFpBinaryOp::Max,
            SveFpPairOp::Min => SveFpBinaryOp::Min,
            SveFpPairOp::MaxNum => SveFpBinaryOp::MaxNm,
            SveFpPairOp::MinNum => SveFpBinaryOp::MinNm,
        };
        let (value, raised) = fp_binary_lane(size, a, b, kind, env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// `ADDHNB/T`, `RADDHNB/T`, `SUBHNB/T` and `RSUBHNB/T`: add or subtract the
/// wide source elements and write the high half into the bottom or top half of the destination
/// element. The architecture adds the rounding constant before the shift and keeps the low half
/// bits of the wide result, which is exactly the wrapped 64-bit arithmetic below.
fn exec_sve2_addhn(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
    op: Sve2AddhnOp,
) -> Result<(), Trap> {
    let Some(source) = size.widen() else {
        return Ok(());
    };
    let first = state.zr(zn);
    let second = state.zr(zm);
    let old = state.zr(zd);
    let mut dst = old;
    let narrow_mask = lane_mask(size);
    let half = size.bits();
    let rounding = 1u64 << (half - 1);
    for e in 0..elements(state, source) {
        let a = first.lane(source, e) & lane_mask(source);
        let b = second.lane(source, e) & lane_mask(source);
        let raw = if op.is_sub() {
            a.wrapping_sub(b)
        } else {
            a.wrapping_add(b)
        };
        let rounded = if op.is_rounding() {
            raw.wrapping_add(rounding)
        } else {
            raw
        };
        let value = (rounded >> half) & narrow_mask;
        let element = if top {
            (value << half) | (old.lane(source, e) & narrow_mask)
        } else {
            value
        };
        dst.set_lane(source, e, element);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `SUQADD`/`USQADD`: accumulate the opposite-signedness source into the destination,
/// saturating to the destination's own signedness.
fn exec_sve2_sat_acc(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    unsigned: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let mut dst = first;
    let bits = size.bits();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let acc = first.lane(size, e);
        let source = second.lane(size, e);
        let value = if unsigned {
            // USQADD: unsigned accumulator plus signed addend, saturating unsigned.
            rox_sem::sve_unsigned_sat(
                i128::from(acc & lane_mask(size)) + signed_lane(source, size),
                bits,
            )
        } else {
            // SUQADD: signed accumulator plus unsigned addend, saturating signed.
            rox_sem::sve_signed_sat(
                signed_lane(acc, size) + i128::from(source & lane_mask(size)),
                bits,
            )
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// The architectural `ShiftSat` clamp: the shift amount is limited to +/- (esize + 1).
#[inline]
fn shift_sat(amount: i128, size: SveSize) -> i32 {
    let limit = i128::from(size.bits() + 1);
    amount.clamp(-limit, limit) as i32
}

#[inline]
fn saturate_element(value: i128, size: SveSize, unsigned: bool) -> u64 {
    if unsigned {
        rox_sem::sve_unsigned_sat(value, size.bits())
    } else {
        rox_sem::sve_signed_sat(value, size.bits())
    }
}

/// `SQSHL/UQSHL/SQSHLU` by immediate: only left shifts are encodable.
fn exec_sve2_shift_sat_imm(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    size: SveSize,
    shift: u8,
    op: Sve2SatShiftImmOp,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let mut dst = state.zr(zdn);
    let bits = size.bits();
    let mask = lane_mask(size);
    let amount = u32::from(shift);
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let value = dst.lane(size, e);
        let result = match op {
            Sve2SatShiftImmOp::Sqshl => {
                rox_sem::sve_signed_sat(signed_lane(value, size) << amount, bits)
            }
            Sve2SatShiftImmOp::Uqshl => {
                rox_sem::sve_unsigned_sat(i128::from(value & mask) << amount, bits)
            }
            Sve2SatShiftImmOp::Sqshlu => {
                rox_sem::sve_unsigned_sat(signed_lane(value, size) << amount, bits)
            }
        };
        dst.set_lane(size, e, result);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `SRSHL/URSHL/SQSHL/UQSHL/SQRSHL/UQRSHL`: shift by the signed element of `Zm`.
fn exec_sve2_shift_sat_reg(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: Sve2ShiftRegOp,
    reversed: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let mut dst = first;
    let bits = size.bits();
    let mask = lane_mask(size);
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let (value, amount_raw) = if reversed {
            (second.lane(size, e), first.lane(size, e))
        } else {
            (first.lane(size, e), second.lane(size, e))
        };
        let amount = shift_sat(signed_lane(amount_raw, size), size);
        let result = if amount >= 0 {
            let amount = amount as u32;
            if op.saturating() {
                if amount >= bits {
                    // Every left shift this wide leaves the element range; the result depends
                    // only on the sign (and the zero case, which cannot saturate).
                    let negative = !op.unsigned() && signed_lane(value, size) < 0;
                    let zero = (value & mask) == 0;
                    if zero {
                        0
                    } else if op.unsigned() {
                        if negative { 0 } else { mask }
                    } else if negative {
                        1u64 << (bits - 1)
                    } else {
                        mask >> 1
                    }
                } else {
                    let wide = if op.unsigned() {
                        i128::from(value & mask) << amount
                    } else {
                        signed_lane(value, size) << amount
                    };
                    saturate_element(wide, size, op.unsigned())
                }
            } else if amount >= bits {
                0
            } else {
                ((value & mask) << amount) & mask
            }
        } else {
            let amount = (-amount) as u32;
            let wide = if op.unsigned() {
                i128::from(value & mask)
            } else {
                signed_lane(value, size)
            };
            let shifted = if op.rounding() {
                (wide + (1i128 << (amount - 1))) >> amount
            } else {
                wide >> amount
            };
            if op.saturating() {
                saturate_element(shifted, size, op.unsigned())
            } else {
                (shifted as u64) & mask
            }
        };
        dst.set_lane(size, e, result);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `SMLALB/T`, `SMLSLB/T`, `UMLALB/T`, `UMLSLB/T`, `SQDMLALBT` and `SQDMLSLBT`: widen the
/// selected source elements, multiply them and accumulate into the double-width destination.
///
/// The plain forms pair the same half of both sources; the `BT` forms pair the even element of
/// `Zn` with the odd element of `Zm` and saturate the doubling product and the sum.
fn exec_sve2_wide_mla(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
    op: Sve2WideMlaOp,
) -> Result<(), Trap> {
    let Some(dest) = size.widen() else {
        return Ok(());
    };
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zda);
    let mask = lane_mask(dest);
    let source_mask = lane_mask(size);
    for e in 0..elements(state, dest) {
        let (first_index, second_index) = if op.is_mixed() {
            (e * 2, e * 2 + 1)
        } else {
            let index = half_element(e, top);
            (index, index)
        };
        let a = first.lane(size, first_index);
        let b = second.lane(size, second_index);
        let acc = dst.lane(dest, e);
        let value = match op {
            Sve2WideMlaOp::Smlal => {
                acc.wrapping_add(((signed_lane(a, size) * signed_lane(b, size)) as u64) & mask)
            }
            Sve2WideMlaOp::Smlsl => {
                acc.wrapping_sub(((signed_lane(a, size) * signed_lane(b, size)) as u64) & mask)
            }
            Sve2WideMlaOp::Umlal => {
                let product = u128::from(a & source_mask) * u128::from(b & source_mask);
                acc.wrapping_add(product as u64)
            }
            Sve2WideMlaOp::Umlsl => {
                let product = u128::from(a & source_mask) * u128::from(b & source_mask);
                acc.wrapping_sub(product as u64)
            }
            Sve2WideMlaOp::SqdmlalBt => {
                rox_sem::sve_sat_dmul_long_acc(acc, a, b, size.bits(), false)
            }
            Sve2WideMlaOp::SqdmlslBt => {
                rox_sem::sve_sat_dmul_long_acc(acc, a, b, size.bits(), true)
            }
        } & mask;
        dst.set_lane(dest, e, value);
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// Reversed subtract: `Zdn = op(Zm - Zdn)`, merging inactive elements.
fn exec_sve2_rev_sub(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: Sve2RevSubOp,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let mut dst = first;
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let a = first.lane(size, e);
        let b = second.lane(size, e);
        let bits = size.bits();
        let value = if op.saturating() {
            rox_sem::sve_sat_sub(b, a, bits, !op.unsigned())
        } else {
            rox_sem::sve_hsub(b, a, bits, !op.unsigned())
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// SSRA/USRA/URSRA: shift the source right and accumulate with wrapping.
fn exec_sve2_shift_acc(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    size: SveSize,
    shift: u8,
    rounding: bool,
    unsigned: bool,
) -> Result<(), Trap> {
    let src = state.zr(zn);
    let mut dst = state.zr(zda);
    let mask = lane_mask(size);
    let amount = u32::from(shift);
    for e in 0..elements(state, size) {
        let raw = src.lane(size, e);
        let shifted = if unsigned {
            let wide = u128::from(raw & mask);
            let value = if rounding {
                (wide + (1u128 << (amount - 1))) >> amount
            } else {
                wide >> amount
            };
            value as u64
        } else {
            let wide = signed_lane(raw, size);
            let value = if rounding {
                (wide + (1i128 << (amount - 1))) >> amount
            } else {
                wide >> amount
            };
            value as u64
        };
        let acc = dst.lane(size, e);
        dst.set_lane(size, e, acc.wrapping_add(shifted) & mask);
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// URSHR: unsigned rounding shift right by immediate, merging inactive elements.
fn exec_sve2_pred_shift_round_u(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    size: SveSize,
    shift: u8,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let mut dst = state.zr(zdn);
    let mask = lane_mask(size);
    let amount = u32::from(shift);
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let raw = u128::from(dst.lane(size, e) & mask);
        let value = ((raw + (1u128 << (amount - 1))) >> amount) as u64;
        dst.set_lane(size, e, value & mask);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// CADD/SQCADD: complex add with a 90 or 270 degree rotation of Zm.
fn exec_sve2_cadd(
    state: &mut CpuState,
    zdn: Reg,
    zm: Reg,
    size: SveSize,
    rot: u16,
    saturating: bool,
) -> Result<(), Trap> {
    let src = state.zr(zm);
    let mut dst = state.zr(zdn);
    let bits = size.bits();
    for p in 0..elements(state, size) / 2 {
        let base = 2 * p;
        let a_real = dst.lane(size, base);
        let a_imag = dst.lane(size, base + 1);
        let b_real = src.lane(size, base);
        let b_imag = src.lane(size, base + 1);
        let add = |a: u64, b: u64| {
            if saturating {
                rox_sem::sve_sat_add(a, b, bits, true)
            } else {
                a.wrapping_add(b) & lane_mask(size)
            }
        };
        let sub = |a: u64, b: u64| {
            if saturating {
                rox_sem::sve_sat_sub(a, b, bits, true)
            } else {
                a.wrapping_sub(b) & lane_mask(size)
            }
        };
        let (real, imag) = if rot == 270 {
            (add(a_real, b_imag), sub(a_imag, b_real))
        } else {
            (sub(a_real, b_imag), add(a_imag, b_real))
        };
        dst.set_lane(size, base, real);
        dst.set_lane(size, base + 1, imag);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// CMLA (vectors and indexed): one multiply per destination element, following the
/// architecture's rotation rules.
fn exec_sve2_cmla(
    state: &mut CpuState,
    zdn: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    rot: u16,
    index: Option<u8>,
) -> Result<(), Trap> {
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zdn);
    let mask = lane_mask(size);
    let sel_a = u32::from(rot == 90 || rot == 270);
    let sel_b = sel_a ^ 1;
    let sub_r = rot == 90 || rot == 180;
    let sub_i = rot >= 180;
    let pairspersegment = 128 / (2 * size.bits());
    let pairs = elements(state, size) / 2;
    for p in 0..pairs {
        let s = match index {
            Some(index) => (p - p % pairspersegment) + u32::from(index),
            None => p,
        };
        let n = first.lane(size, 2 * p + sel_a);
        let m_r = second.lane(size, 2 * s + sel_a);
        let m_i = second.lane(size, 2 * s + sel_b);
        let product_r = (signed_lane(n, size) * signed_lane(m_r, size)) as u64 & mask;
        let product_i = (signed_lane(n, size) * signed_lane(m_i, size)) as u64 & mask;
        let acc_r = dst.lane(size, 2 * p);
        let acc_i = dst.lane(size, 2 * p + 1);
        dst.set_lane(
            size,
            2 * p,
            if sub_r {
                acc_r.wrapping_sub(product_r)
            } else {
                acc_r.wrapping_add(product_r)
            } & mask,
        );
        dst.set_lane(
            size,
            2 * p + 1,
            if sub_i {
                acc_i.wrapping_sub(product_i)
            } else {
                acc_i.wrapping_add(product_i)
            } & mask,
        );
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// CDOT (vectors and indexed): accumulate the real or imaginary part of two complex
/// products per destination element.
fn exec_sve2_cdot(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    rot: u16,
    index: Option<u8>,
) -> Result<(), Trap> {
    let sub = match size {
        SveSize::S => SveSize::B,
        SveSize::D => SveSize::H,
        _ => return Ok(()),
    };
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zda);
    let mask = lane_mask(size);
    let sel_a = rot == 90 || rot == 270;
    let sel_b = !sel_a;
    let sub_i = rot == 0 || rot == 270;
    let groups_per_segment = 128 / size.bits();
    for e in 0..elements(state, size) {
        let group = match index {
            Some(index) => (e - e % groups_per_segment) + u32::from(index),
            None => e,
        };
        let packed = second.lane(size, group);
        let mut acc = i128::from(dst.lane(size, e));
        for i in 0..2u32 {
            let n_r = signed_lane(first.lane(sub, 4 * e + 2 * i), sub);
            let n_i = signed_lane(first.lane(sub, 4 * e + 2 * i + 1), sub);
            let base_shift = i * (size.bits() / 2);
            let imag_offset = size.bits() / 4;
            let shift_a = base_shift + u32::from(sel_a) * imag_offset;
            let shift_b = base_shift + u32::from(sel_b) * imag_offset;
            let width = size.bits() / 4;
            let m_a = rox_sem::sign_extend((packed >> shift_a) & lane_mask_bits(width), width)
                as i64 as i128;
            let m_b = rox_sem::sign_extend((packed >> shift_b) & lane_mask_bits(width), width)
                as i64 as i128;
            acc = acc.wrapping_add(n_r.wrapping_mul(m_a));
            if sub_i {
                acc = acc.wrapping_sub(n_i.wrapping_mul(m_b));
            } else {
                acc = acc.wrapping_add(n_i.wrapping_mul(m_b));
            }
        }
        dst.set_lane(size, e, acc as u64 & mask);
    }
    state.set_zr(zda, dst);
    Ok(())
}

#[inline]
fn lane_mask_bits(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// WHILERW/WHILEWR: build the prefix predicate from the byte distance between two pointer
/// registers, rounded down to a whole element.
fn exec_while_ptr(
    state: &mut CpuState,
    pd: Reg,
    rn: Reg,
    rm: Reg,
    size: SveSize,
    rw: bool,
) -> Result<(), Trap> {
    let vl = u64::from(state.vl_bytes());
    let esize = u64::from(size.bytes());
    let a = state.xr(rn);
    let b = state.xr(rm);
    let mut diff = if rw {
        if a == b { vl } else { a.abs_diff(b) }
    } else if a >= b {
        vl
    } else {
        b - a
    };
    diff &= !(esize - 1);
    diff = diff.min(vl);
    let count = (diff / esize) as u32;
    let mask = prefix_mask(state, size, count);
    state.set_pred(pd, mask);
    pred_test_flags(state, PReg::ALL, mask, size);
    Ok(())
}

/// Vector-base non-temporal load/store: the base comes from a vector lane and the offset is an
/// unscaled scalar register.
#[allow(clippy::too_many_arguments)]
fn exec_ldnt1_base(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    zn: Reg,
    rm: Reg,
    msize: SveSize,
    esize: SveSize,
    store: bool,
    signed: bool,
) -> Result<(), Trap> {
    let base = state.zr(zn);
    let offset = state.xr(rm);
    let p = state.pred(pg);
    let count = elements(state, esize);
    let mbytes = msize.bytes() as u8;
    let address = |e: u32| base.lane(esize, e).wrapping_add(offset);
    if store {
        let src = state.zr(zt);
        let mut probe = [0u8; 8];
        for e in 0..count {
            if active(p, esize, e) {
                let a = address(e);
                mem.read(a, &mut probe[..mbytes as usize])
                    .map_err(|error| crate::mem_trap(a, error))?;
            }
        }
        for e in 0..count {
            if active(p, esize, e) {
                write_value(mem, address(e), mbytes, src.lane(esize, e))?;
            }
        }
    } else {
        let mut dst = ZReg::ZERO;
        for e in 0..count {
            if !active(p, esize, e) {
                continue;
            }
            let a = address(e);
            let value = read_value(mem, a, mbytes)?;
            let value = if signed {
                rox_sem::sign_extend(value, msize.bits())
            } else {
                value
            };
            dst.set_lane(esize, e, value);
        }
        state.set_zr(zt, dst);
    }
    Ok(())
}

/// SADDWB/T, SSUBWB/T, UADDWB/T, USUBWB/T: add or subtract the selected narrow half
/// of Zm, extended to the destination width, to the full-width Zn element.
#[allow(clippy::too_many_arguments)]
fn exec_sve2_wide_word(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
    sub: bool,
    unsigned: bool,
) -> Result<(), Trap> {
    let Some(narrow) = size.narrow() else {
        return Ok(());
    };
    let wide = state.zr(zn);
    let small = state.zr(zm);
    let mask = lane_mask(size);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let a = wide.lane(size, e);
        let b = small.lane(narrow, half_element(e, top));
        let value = if unsigned {
            let a = a & mask;
            let b = b & lane_mask(narrow);
            if sub {
                a.wrapping_sub(b)
            } else {
                a.wrapping_add(b)
            }
        } else {
            let value = if sub {
                signed_lane(a, size) - signed_lane(b, narrow)
            } else {
                signed_lane(a, size) + signed_lane(b, narrow)
            };
            value as u64
        };
        dst.set_lane(size, e, value & mask);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// SABALB/T (long) and SABA/UABA: accumulate the absolute difference into Zda.
#[allow(clippy::too_many_arguments)]
fn exec_sve2_abs_acc(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
    long: bool,
    unsigned: bool,
) -> Result<(), Trap> {
    let (src, dest) = if long {
        let Some(src) = size.narrow() else {
            return Ok(());
        };
        (src, size)
    } else {
        (size, size)
    };
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zda);
    let mask = lane_mask(dest);
    for e in 0..elements(state, dest) {
        let index = if long { half_element(e, top) } else { e };
        let value = rox_sem::sve_abs_diff(
            first.lane(src, index),
            second.lane(src, index),
            src.bits(),
            !unsigned,
        );
        let acc = dst.lane(dest, e);
        dst.set_lane(dest, e, acc.wrapping_add(value) & mask);
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// SBCLB/T: subtract with carry long. The carry input is bit 0 of the odd element of Zm;
/// the carry output replaces the odd element of the destination pair.
fn exec_sve2_sbc(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = state.zr(zda);
    let sel = u32::from(top);
    let pairs = state.vl_bytes() / (size.bytes() * 2);
    match size {
        SveSize::S => {
            for p in 0..pairs {
                let element1 = dst.lane(SveSize::S, 2 * p);
                let element2 = a.lane(SveSize::S, 2 * p + sel);
                let carry = b.lane(SveSize::S, 2 * p + 1) & 1;
                let sum = element1 + ((!element2) & 0xffff_ffff) + carry;
                dst.set_lane(SveSize::S, 2 * p, sum & 0xffff_ffff);
                dst.set_lane(SveSize::S, 2 * p + 1, (sum >> 32) & 1);
            }
        }
        SveSize::D => {
            for p in 0..pairs {
                let element1 = u128::from(dst.lane(SveSize::D, 2 * p));
                let element2 = u128::from(a.lane(SveSize::D, 2 * p + sel));
                let carry = u128::from(b.lane(SveSize::D, 2 * p + 1) & 1);
                let sum = element1 + ((!element2) & u128::from(u64::MAX)) + carry;
                dst.set_lane(SveSize::D, 2 * p, sum as u64);
                dst.set_lane(SveSize::D, 2 * p + 1, (sum >> 64) as u64 & 1);
            }
        }
        _ => return Ok(()),
    }
    state.set_zr(zda, dst);
    Ok(())
}

fn exec_sve2_pmul(state: &mut CpuState, zd: Reg, zn: Reg, zm: Reg) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, SveSize::B) {
        let product = rox_sem::sve_polymul(a.lane(SveSize::B, e), b.lane(SveSize::B, e), 8);
        dst.set_lane(SveSize::B, e, product);
    }
    state.set_zr(zd, dst);
    Ok(())
}

fn exec_sve2_mul_high(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    unsigned: bool,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mask = lane_mask(size);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let value = if unsigned {
            let product = u128::from(a.lane(size, e) & mask) * u128::from(b.lane(size, e) & mask);
            (product >> size.bits()) as u64
        } else {
            let product = signed_lane(a.lane(size, e), size) * signed_lane(b.lane(size, e), size);
            (product >> size.bits()) as u64
        };
        dst.set_lane(size, e, value & mask);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// EORBT/EORTB write only the even or odd half of the destination; the other half keeps its
/// previous value.
fn exec_sve2_eorbt(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = state.zr(zd);
    let sel = u32::from(top);
    let other = 1 - sel;
    for e in 0..elements(state, size) / 2 {
        dst.set_lane(
            size,
            2 * e + sel,
            a.lane(size, 2 * e + sel) ^ b.lane(size, 2 * e + other),
        );
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// TBX: like TBL but an out-of-range index preserves the destination element.
fn exec_sve_tbx(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let index = state.zr(zm);
    let table = state.zr(zn);
    let mut dst = state.zr(zd);
    let count = elements(state, size);
    for e in 0..count {
        let entry = index.lane(size, e);
        if entry >= u64::from(count) {
            continue;
        }
        dst.set_lane(size, e, table.lane(size, entry as u32));
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// Constructive EXT: shift the concatenation of Zn and Zn+1 down by imm bytes. An immediate
/// at or past the vector length copies Zn unchanged, per the architecture's rule.
fn exec_sve_ext_construct(state: &mut CpuState, zd: Reg, zn: Reg, imm: u16) -> Result<(), Trap> {
    let bytes = state.vl_bytes();
    let first = state.zr(zn);
    let second = state.zr((zn.wrapping_add(1)) % 32);
    let mut dst = ZReg::ZERO;
    let start = u32::from(imm);
    for b in 0..bytes {
        let index = if start >= bytes { b } else { start + b };
        let value = if index < bytes {
            first.lane(SveSize::B, index)
        } else {
            second.lane(SveSize::B, index - bytes)
        };
        dst.set_lane(SveSize::B, b, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// SPLICE: copy the active span of Zdn starting at its first active element, then fill the
/// rest from Zm. With no active elements the whole destination becomes Zm.
fn exec_sve_splice(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let count = elements(state, size);
    let mut first_active = None;
    let mut last_active = 0u32;
    for e in 0..count {
        if active(p, size, e) {
            if first_active.is_none() {
                first_active = Some(e);
            }
            last_active = e;
        }
    }
    let mut dst = ZReg::ZERO;
    let Some(first_active) = first_active else {
        state.set_zr(zdn, second);
        return Ok(());
    };
    let len = last_active - first_active + 1;
    for e in 0..count {
        let value = if e < len {
            first.lane(size, first_active + e)
        } else {
            second.lane(size, e - len)
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// Indexed widening multiply/multiply-accumulate long: the selected element of `Zm` is
/// taken from the same 128-bit segment as the destination element, which is the architectural
/// `segmentbase + index` rule the indexed dot products already follow.
#[allow(clippy::too_many_arguments)]
fn exec_sve2_wide_indexed(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
    index: u8,
    op: Sve2WideIndexedOp,
) -> Result<(), Trap> {
    let Some(dest) = size.widen() else {
        return Ok(());
    };
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zda);
    let mask = lane_mask(dest);
    let source_mask = lane_mask(size);
    let per_segment = 128 / dest.bits();
    for e in 0..elements(state, dest) {
        let segment = e - e % per_segment;
        let a = first.lane(size, half_element(e, top));
        let b = second.lane(size, half_element(segment, false) + u32::from(index));
        let acc = dst.lane(dest, e);
        let value = if op.is_doubling() {
            if op.accumulates() {
                rox_sem::sve_sat_dmul_long_acc(acc, a, b, size.bits(), op.subtracts())
            } else {
                rox_sem::sve_sat_dmul_long(a, b, size.bits())
            }
        } else if op.is_unsigned() {
            let product = u128::from(a & source_mask) * u128::from(b & source_mask);
            if op.accumulates() {
                if op.subtracts() {
                    acc.wrapping_sub(product as u64)
                } else {
                    acc.wrapping_add(product as u64)
                }
            } else {
                product as u64
            }
        } else {
            let product = (signed_lane(a, size) * signed_lane(b, size)) as u64;
            if op.accumulates() {
                if op.subtracts() {
                    acc.wrapping_sub(product & mask)
                } else {
                    acc.wrapping_add(product & mask)
                }
            } else {
                product
            }
        } & mask;
        dst.set_lane(dest, e, value);
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// `PMULLB/T`: carry-less multiply the selected half-width source elements into double-width
/// destination elements.
fn exec_sve2_pmull(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
) -> Result<(), Trap> {
    let Some(dest) = size.widen() else {
        return Ok(());
    };
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, dest) {
        let index = half_element(e, top);
        let value = rox_sem::sve_polymul(
            first.lane(size, index),
            second.lane(size, index),
            size.bits(),
        );
        dst.set_lane(dest, e, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `XAR Zdn.T, Zdn.T, Zm.T, #shift`: exclusive-OR the two sources and rotate each element right.
fn exec_sve2_xar(
    state: &mut CpuState,
    zdn: Reg,
    zm: Reg,
    size: SveSize,
    shift: u8,
) -> Result<(), Trap> {
    let first = state.zr(zdn);
    let second = state.zr(zm);
    let bits = size.bits();
    let amount = u32::from(shift) % bits;
    let mask = lane_mask(size);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let value = (first.lane(size, e) ^ second.lane(size, e)) & mask;
        let rotated = if amount == 0 {
            value
        } else {
            ((value >> amount) | (value << (bits - amount))) & mask
        };
        dst.set_lane(size, e, rotated);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `SSHLLB/T` and `USHLLB/T`: widen the selected half of each source element and shift it left.
fn exec_sve2_shift_long(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    size: SveSize,
    top: bool,
    shift: u8,
    unsigned: bool,
) -> Result<(), Trap> {
    let Some(dest) = size.widen() else {
        return Ok(());
    };
    let src = state.zr(zn);
    let mask = lane_mask(dest);
    let shift = u32::from(shift);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, dest) {
        let index = half_element(e, top);
        let value = src.lane(size, index);
        let widened = if unsigned {
            (u128::from(value & lane_mask(size)) << shift) as u64
        } else {
            (signed_lane(value, size) << shift) as u64
        };
        dst.set_lane(dest, e, widened & mask);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `SHRNB/T`, `SQSHRNB/T`, `SQRSHRNB/T`, ...: shift the wide source element right and narrow it.
///
/// The destination is viewed at the *source* element width. The `B` form writes the zero-extended
/// narrow result into the bottom half of each element (clearing the top half); the `T` form writes
/// the result into the top half and leaves the bottom half unchanged.
fn exec_sve2_shift_narrow(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    size: SveSize,
    top: bool,
    shift: u8,
    op: Sve2NarrowOp,
) -> Result<(), Trap> {
    let Some(source) = size.widen() else {
        return Ok(());
    };
    let src = state.zr(zn);
    let old = state.zr(zd);
    let mut dst = old;
    let narrow_mask = lane_mask(size);
    let shift_bits = u32::from(shift);
    let rounding = 1i128 << (shift_bits - 1);
    for e in 0..elements(state, source) {
        let raw = src.lane(source, e);
        let signed = signed_lane(raw, source);
        let value = match op {
            Sve2NarrowOp::Shrn => (raw >> shift_bits) & narrow_mask,
            Sve2NarrowOp::Sqshrn => rox_sem::sve_signed_sat(signed >> shift_bits, size.bits()),
            Sve2NarrowOp::Sqshrun => rox_sem::sve_unsigned_sat(signed >> shift_bits, size.bits()),
            Sve2NarrowOp::Uqshrn => (raw >> shift_bits).min(narrow_mask),
            Sve2NarrowOp::Sqrshrn => {
                rox_sem::sve_signed_sat((signed + rounding) >> shift_bits, size.bits())
            }
            Sve2NarrowOp::Uqrshrn => ((u128::from(raw) + rounding as u128) >> shift_bits)
                .min(u128::from(narrow_mask)) as u64,
            Sve2NarrowOp::Sqrshrun => {
                rox_sem::sve_unsigned_sat((signed + rounding) >> shift_bits, size.bits())
            }
            Sve2NarrowOp::Rshrn => {
                (((u128::from(raw) + rounding as u128) >> shift_bits) as u64) & narrow_mask
            }
        };
        let element = if top {
            (value << size.bits()) | (old.lane(source, e) & narrow_mask)
        } else {
            value
        };
        dst.set_lane(source, e, element);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `SQXTNB/T`, `SQXTUNB/T`, `UQXTNB/T`: saturating narrowing extract, with the same destination
/// layout as the narrowing shifts.
fn exec_sve2_xtn(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    size: SveSize,
    top: bool,
    op: Sve2XtnOp,
) -> Result<(), Trap> {
    let Some(source) = size.widen() else {
        return Ok(());
    };
    let src = state.zr(zn);
    let old = state.zr(zd);
    let mut dst = old;
    let narrow_mask = lane_mask(size);
    for e in 0..elements(state, source) {
        let raw = src.lane(source, e);
        let value = match op {
            Sve2XtnOp::Sqxtn => rox_sem::sve_signed_sat(signed_lane(raw, source), size.bits()),
            Sve2XtnOp::Sqxtun => rox_sem::sve_unsigned_sat(signed_lane(raw, source), size.bits()),
            Sve2XtnOp::Uqxtn => raw.min(narrow_mask),
        };
        let element = if top {
            (value << size.bits()) | (old.lane(source, e) & narrow_mask)
        } else {
            value
        };
        dst.set_lane(source, e, element);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `SXTB/UXTB/SXTH/UXTH/SXTW/UXTW Zdn.T, Pg/M, Zn.T`: extend the low half of each active element
/// back to the element width, merging inactive elements.
/// `AND/ORR/EOR/BIC/ORN Pd.B, Pg/Z, Pn.B, Pm.B`.
fn exec_pred_logic(
    state: &mut CpuState,
    pd: Reg,
    pg: Reg,
    pn: Reg,
    pm: Reg,
    op: SvePredLogicOp,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let a = state.pred(pn);
    let b = state.pred(pm);
    let mut result = PReg::ZERO;
    for e in 0..elements(state, SveSize::B) {
        if !active(mask, SveSize::B, e) {
            continue;
        }
        let lhs = a.bit(e);
        let rhs = b.bit(e);
        let value = match op {
            SvePredLogicOp::And => lhs && rhs,
            SvePredLogicOp::Orr => lhs || rhs,
            SvePredLogicOp::Eor => lhs != rhs,
            SvePredLogicOp::Bic => lhs && !rhs,
            SvePredLogicOp::Orn => lhs || !rhs,
            SvePredLogicOp::Nor => !(lhs || rhs),
            SvePredLogicOp::Nand => !(lhs && rhs),
        };
        result.set_bit(e, value);
    }
    state.set_pred(pd, result);
    Ok(())
}

/// `SEL Pd.B, Pg, Pn.B, Pm.B`: active bits take `Pn`, inactive bits take `Pm`.
fn exec_pred_sel(state: &mut CpuState, pd: Reg, pg: Reg, pn: Reg, pm: Reg) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let a = state.pred(pn);
    let b = state.pred(pm);
    let mut result = PReg::ZERO;
    for e in 0..elements(state, SveSize::B) {
        let value = if active(mask, SveSize::B, e) {
            a.bit(e)
        } else {
            b.bit(e)
        };
        result.set_bit(e, value);
    }
    state.set_pred(pd, result);
    Ok(())
}

/// `CNTP Xd, Pg, Pn.T`: count of elements active in both predicates.
fn exec_cntp(state: &mut CpuState, rd: Reg, pg: Reg, pn: Reg, size: SveSize) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let operand = state.pred(pn);
    let mut count = 0u64;
    for e in 0..elements(state, size) {
        if active(mask, size, e) && operand.bit(pred_index(size, e)) {
            count += 1;
        }
    }
    state.set_xr(rd, count);
    Ok(())
}

/// `INCP Xdn, Pn.T`: add the number of true predicate elements to the scalar.
fn exec_incp(state: &mut CpuState, rd: Reg, pn: Reg, size: SveSize) -> Result<(), Trap> {
    let operand = state.pred(pn);
    let mut count = 0u64;
    for e in 0..elements(state, size) {
        if operand.bit(pred_index(size, e)) {
            count += 1;
        }
    }
    let value = state.xr(rd).wrapping_add(count);
    state.set_xr(rd, value);
    Ok(())
}

/// `PFIRST Pdn.B, Pg, Pdn.B`: set the first element `Pg` activates in the old `Pdn`.
fn exec_pfirst(state: &mut CpuState, pdn: Reg, pg: Reg) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let mut result = state.pred(pdn);
    for e in 0..elements(state, SveSize::B) {
        if active(mask, SveSize::B, e) {
            result.set_bit(e, true);
            break;
        }
    }
    pred_test_flags(state, mask, result, SveSize::B);
    state.set_pred(pdn, result);
    Ok(())
}

/// `PNEXT Pdn.T, Pv, Pdn.T`: the next element `Pv` activates after the old `Pdn`.
fn exec_pnext(state: &mut CpuState, pdn: Reg, pv: Reg, size: SveSize) -> Result<(), Trap> {
    let mask = state.pred(pv);
    let old = state.pred(pdn);
    let elements = elements(state, size);
    let mut last: Option<u32> = None;
    for e in 0..elements {
        if old.bit(pred_index(size, e)) {
            last = Some(e);
        }
    }
    let mut next = last.map_or(0, |e| e + 1);
    while next < elements && !active(mask, size, next) {
        next += 1;
    }
    let mut result = PReg::ZERO;
    if next < elements {
        result.set_bit(pred_index(size, next), true);
    }
    pred_test_flags(state, mask, result, size);
    state.set_pred(pdn, result);
    Ok(())
}

/// `BRKA/BRKB Pd.B, Pg/{M,Z}, Pn.B`: prefix through the first active true element.
pub(crate) fn exec_brk(
    state: &mut CpuState,
    pd: Reg,
    pg: Reg,
    pn: Reg,
    merging: bool,
    before: bool,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let operand = state.pred(pn);
    let old = state.pred(pd);
    let mut result = PReg::ZERO;
    let mut broken = false;
    for e in 0..elements(state, SveSize::B) {
        if active(mask, SveSize::B, e) {
            let element = operand.bit(e);
            let bit = if before {
                broken = broken || element;
                !broken
            } else {
                let bit = !broken;
                broken = broken || element;
                bit
            };
            result.set_bit(e, bit);
        } else if merging {
            result.set_bit(e, old.bit(e));
        }
    }
    state.set_pred(pd, result);
    Ok(())
}

/// Integer reduction to a SIMD&FP scalar register.
/// The default NaN encoding of one element size (positive quiet NaN).
fn fp_default_nan_bits(size: SveSize) -> u64 {
    match size {
        SveSize::D => 0x7ff8_0000_0000_0000,
        SveSize::H => 0x7e00,
        _ => 0x7fc0_0000,
    }
}

/// Recursive pairwise floating-point reduction over values, in place.
///
/// This is the architectural FPReduce tree: adjacent pairs are combined at each level and
/// an odd tail element is carried to the next level, so both the rounding steps and the NaN
/// propagation order match the architecture.
fn fp_reduce_values(
    size: SveSize,
    values: &mut [u64],
    binary: SveFpBinaryOp,
    env: FpEnv,
) -> (u64, FpFlags) {
    let mut len = values.len();
    if len == 0 {
        return (0, FpFlags::empty());
    }
    let mut flags = FpFlags::empty();
    while len > 1 {
        let mut next = 0;
        for pair in 0..len / 2 {
            let (value, raised) =
                fp_binary_lane(size, values[2 * pair], values[2 * pair + 1], binary, env);
            values[next] = value;
            flags |= raised;
            next += 1;
        }
        if len % 2 == 1 {
            values[next] = values[len - 1];
            next += 1;
        }
        len = next;
    }
    (values[0], flags)
}

/// FEAT_SVE2p1 quadword integer reductions: ADDQV, ANDQV, EORQV, ORQV and the four
/// min/max forms.
///
/// Element e of the result is the reduction of element e of every 128-bit segment,
/// governed by the predicate at the absolute lane index. Inactive elements take the
/// operation identity (zero for add/or/eor, all-ones for and, and the signed/unsigned
/// extreme for the min/max forms), exactly as the Arm pseudocode initialises dtmp.
fn exec_quad_reduce(
    state: &mut CpuState,
    vd: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    op: SveReduceOp,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let src = state.zr(zn);
    let bits = size.bits();
    let per_segment = 128 / bits;
    let segments = state.vl_bits() / 128;
    let lane_mask = lane_mask(size);
    let mut result: u128 = 0;
    for e in 0..per_segment {
        let value: u64 = match op {
            SveReduceOp::SAdd | SveReduceOp::UAdd => {
                let mut sum: u128 = 0;
                for s in 0..segments {
                    let lane = s * per_segment + e;
                    if active(mask, size, lane) {
                        sum = sum.wrapping_add(u128::from(src.lane(size, lane) & lane_mask));
                    }
                }
                (sum & u128::from(lane_mask)) as u64
            }
            SveReduceOp::And => {
                let mut value = lane_mask;
                for s in 0..segments {
                    let lane = s * per_segment + e;
                    if active(mask, size, lane) {
                        value &= src.lane(size, lane);
                    }
                }
                value
            }
            SveReduceOp::Orr | SveReduceOp::Eor => {
                let mut value = 0u64;
                for s in 0..segments {
                    let lane = s * per_segment + e;
                    if active(mask, size, lane) {
                        if op == SveReduceOp::Orr {
                            value |= src.lane(size, lane);
                        } else {
                            value ^= src.lane(size, lane);
                        }
                    }
                }
                value
            }
            SveReduceOp::SMax | SveReduceOp::SMin | SveReduceOp::UMax | SveReduceOp::UMin => {
                let signed = matches!(op, SveReduceOp::SMax | SveReduceOp::SMin);
                let maximum = matches!(op, SveReduceOp::SMax | SveReduceOp::UMax);
                let mut best: i128 = match (signed, maximum) {
                    (true, true) => -((1i128) << (bits - 1)),
                    (true, false) => (1i128 << (bits - 1)) - 1,
                    (false, true) => 0,
                    (false, false) => i128::from(lane_mask),
                };
                for s in 0..segments {
                    let lane = s * per_segment + e;
                    if active(mask, size, lane) {
                        let raw = src.lane(size, lane) & lane_mask;
                        let value = if signed {
                            signed_lane(raw, size)
                        } else {
                            i128::from(raw)
                        };
                        best = if maximum {
                            best.max(value)
                        } else {
                            best.min(value)
                        };
                    }
                }
                (best as u64) & lane_mask
            }
        };
        result |= u128::from(value) << (e * bits);
    }
    set_scalar_vector(state, vd, result);
    Ok(())
}

/// FEAT_SVE2p1 quadword floating-point reductions: FADDQV, FMAXQV, FMINQV, FMAXNMQV and
/// FMINNMQV.
///
/// Element e of the result is the recursive pairwise reduction of element e of every
/// 128-bit segment. Inactive elements take the identity from the pseudocode: +0.0 for
/// FADDQV, -infinity for FMAXQV, +infinity for FMINQV and the default NaN for both
/// max/min-number forms.
fn exec_fp_quad_reduce(
    state: &mut CpuState,
    vd: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    op: SveFpQuadReduceOp,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let pred = state.pred(pg);
    let src = state.zr(zn);
    let bits = size.bits();
    let per_segment = 128 / bits;
    let segments = (state.vl_bits() / 128) as usize;
    let identity = match op {
        SveFpQuadReduceOp::Add => 0,
        SveFpQuadReduceOp::Max => fp_inf_bits(size, true),
        SveFpQuadReduceOp::Min => fp_inf_bits(size, false),
        SveFpQuadReduceOp::MaxNm | SveFpQuadReduceOp::MinNm => fp_default_nan_bits(size),
    };
    let binary = match op {
        SveFpQuadReduceOp::Add => SveFpBinaryOp::Add,
        SveFpQuadReduceOp::Max => SveFpBinaryOp::Max,
        SveFpQuadReduceOp::Min => SveFpBinaryOp::Min,
        SveFpQuadReduceOp::MaxNm => SveFpBinaryOp::MaxNm,
        SveFpQuadReduceOp::MinNm => SveFpBinaryOp::MinNm,
    };
    let mut values = [0u64; 16];
    let mut result: u128 = 0;
    let mut flags = FpFlags::empty();
    for e in 0..per_segment {
        for (s, slot) in values.iter_mut().enumerate().take(segments) {
            let lane = (s as u32) * per_segment + e;
            *slot = if active(pred, size, lane) {
                src.lane(size, lane)
            } else {
                identity
            };
        }
        let (value, raised) = fp_reduce_values(size, &mut values[..segments], binary, env);
        flags |= raised;
        result |= u128::from(value) << (e * bits);
    }
    set_scalar_vector(state, vd, result);
    fp_flags(state, flags);
    Ok(())
}

fn exec_reduce(
    state: &mut CpuState,
    vd: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    op: SveReduceOp,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let src = state.zr(zn);
    let elements = elements(state, size);
    let bits = size.bits();
    let lane_mask = lane_mask(size);
    let value: u64 = match op {
        SveReduceOp::SAdd | SveReduceOp::UAdd => {
            let mut sum: i128 = 0;
            if op == SveReduceOp::SAdd {
                for e in 0..elements {
                    if active(mask, size, e) {
                        sum += signed_lane(src.lane(size, e), size);
                    }
                }
            } else {
                for e in 0..elements {
                    if active(mask, size, e) {
                        sum += i128::from(src.lane(size, e) & lane_mask);
                    }
                }
            }
            sum as u64
        }
        SveReduceOp::And => {
            let mut value = lane_mask;
            for e in 0..elements {
                if active(mask, size, e) {
                    value &= src.lane(size, e);
                }
            }
            value
        }
        SveReduceOp::Orr | SveReduceOp::Eor => {
            let mut value = 0u64;
            for e in 0..elements {
                if active(mask, size, e) {
                    if op == SveReduceOp::Orr {
                        value |= src.lane(size, e);
                    } else {
                        value ^= src.lane(size, e);
                    }
                }
            }
            value
        }
        SveReduceOp::SMax | SveReduceOp::SMin | SveReduceOp::UMax | SveReduceOp::UMin => {
            let signed = matches!(op, SveReduceOp::SMax | SveReduceOp::SMin);
            let maximum = matches!(op, SveReduceOp::SMax | SveReduceOp::UMax);
            let mut best: i128 = match (signed, maximum) {
                (true, true) => -((1i128) << (bits - 1)),
                (true, false) => (1i128 << (bits - 1)) - 1,
                (false, true) => 0,
                (false, false) => i128::from(lane_mask),
            };
            for e in 0..elements {
                if !active(mask, size, e) {
                    continue;
                }
                let element = if signed {
                    signed_lane(src.lane(size, e), size)
                } else {
                    i128::from(src.lane(size, e) & lane_mask)
                };
                if (maximum && element > best) || (!maximum && element < best) {
                    best = element;
                }
            }
            best as u64 & lane_mask
        }
    };
    let stored = if matches!(op, SveReduceOp::SAdd | SveReduceOp::UAdd) {
        u128::from(value)
    } else {
        u128::from(value & lane_mask)
    };
    set_scalar_vector(state, vd, stored);
    Ok(())
}

/// Write a SIMD&FP scalar result into both the V register view and the low bits of the Z
/// register view. `CpuState` keeps `v` and `z` as separate arrays, so a scalar write has to
/// update both to stay observable from SVE vector instructions; the architectural upper bits
/// of Z are zeroed by the reduction.
pub(crate) fn set_scalar_vector(state: &mut CpuState, r: Reg, value: u128) {
    state.set_vr(r, value);
    state.set_zr(
        r,
        ZReg::from_words([value as u64, (value >> 64) as u64, 0, 0]),
    );
}

/// The binary32/binary64/binary16 infinity encoding.
fn fp_inf_bits(size: SveSize, negative: bool) -> u64 {
    let magnitude = match size {
        SveSize::D => 0x7ff0_0000_0000_0000,
        SveSize::H => 0x7c00,
        _ => 0x7f80_0000,
    };
    if negative {
        magnitude
            | match size {
                SveSize::D => 1u64 << 63,
                SveSize::H => 1u64 << 15,
                _ => 1u64 << 31,
            }
    } else {
        magnitude
    }
}

/// Recursive pairwise floating-point reduction. Inactive elements take the identity the
/// pseudocode passes to FPReduce: minus infinity for FMAXV, plus infinity for FMINV and the
/// default NaN for both number-selecting forms (FMAXNMV/FMINNMV), since those propagate NaNs
/// and must not let an infinity identity replace an all-inactive (or all-NaN) reduction.
fn exec_fp_reduce(
    state: &mut CpuState,
    vd: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    op: SveFpReduceOp,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let pred = state.pred(pg);
    let src = state.zr(zn);
    let count = elements(state, size) as usize;
    let identity = match op {
        SveFpReduceOp::Add => 0,
        SveFpReduceOp::Max => fp_inf_bits(size, true),
        SveFpReduceOp::Min => fp_inf_bits(size, false),
        SveFpReduceOp::MaxNm | SveFpReduceOp::MinNm => fp_default_nan_bits(size),
    };
    let binary = match op {
        SveFpReduceOp::Add => SveFpBinaryOp::Add,
        SveFpReduceOp::Max => SveFpBinaryOp::Max,
        SveFpReduceOp::Min => SveFpBinaryOp::Min,
        SveFpReduceOp::MaxNm => SveFpBinaryOp::MaxNm,
        SveFpReduceOp::MinNm => SveFpBinaryOp::MinNm,
    };
    let mut values = [0u64; 256];
    for (e, slot) in values.iter_mut().enumerate().take(count) {
        *slot = if active(pred, size, e as u32) {
            src.lane(size, e as u32)
        } else {
            identity
        };
    }
    let mut len = count;
    let mut flags = FpFlags::empty();
    while len > 1 {
        let mut next = 0;
        for pair in 0..len / 2 {
            let (value, raised) =
                fp_binary_lane(size, values[2 * pair], values[2 * pair + 1], binary, env);
            values[next] = value;
            flags |= raised;
            next += 1;
        }
        if len % 2 == 1 {
            values[next] = values[len - 1];
            next += 1;
        }
        len = next;
    }
    set_scalar_vector(state, vd, u128::from(values[0]));
    fp_flags(state, flags);
    Ok(())
}

/// SADALP/UADALP: pairwise add and accumulate long.
fn exec_add_long_pair(
    state: &mut CpuState,
    zda: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    unsigned: bool,
) -> Result<(), Trap> {
    let pred = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = state.zr(zda);
    let half = size.narrow().unwrap_or(SveSize::B);
    let mask = lane_mask(size);
    for e in 0..elements(state, size) {
        if !active(pred, size, e) {
            continue;
        }
        let lo = src.lane(half, 2 * e);
        let hi = src.lane(half, 2 * e + 1);
        let sum: i128 = if unsigned {
            i128::from(lo) + i128::from(hi)
        } else {
            signed_lane(lo, half) + signed_lane(hi, half)
        };
        let old = dst.lane(size, e);
        dst.set_lane(size, e, old.wrapping_add(sum as u64) & mask);
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// `BRKPA/BRKPB`: break after (or before) the first true condition, propagating the break
/// from the previous partition.
///
/// If the last active element of the governing predicate is false in `Pn`, the destination is
/// all-false. Otherwise the destination is true from the first active element through the
/// first active true element of `Pm` (inclusive for BRKPA, exclusive for BRKPB), with every
/// inactive destination element zeroed.
pub(crate) fn exec_brk_prop(
    state: &mut CpuState,
    pd: Reg,
    pg: Reg,
    pn: Reg,
    pm: Reg,
    before: bool,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let operand = state.pred(pn);
    let other = state.pred(pm);
    let elements = elements(state, SveSize::B);
    let mut last = false;
    for e in (0..elements).rev() {
        if mask.bit(e) {
            last = operand.bit(e);
            break;
        }
    }
    let mut result = PReg::ZERO;
    if before {
        // BRKPB: update the break state before writing, so the first active true element of
        // Pm is already false and the initial last-active gate still applies.
        let mut last = last;
        for e in 0..elements {
            if !mask.bit(e) {
                continue;
            }
            last = last && !other.bit(e);
            result.set_bit(e, last);
        }
    } else {
        // BRKPA: a partition's bit is propagated until the first true element, but only
        // when the last active element of the governing predicate is true in Pn.
        for e in 0..elements {
            if !mask.bit(e) {
                continue;
            }
            result.set_bit(e, last);
            last = last && !other.bit(e);
        }
    }
    state.set_pred(pd, result);
    Ok(())
}

/// `BRKN/BRKNS`: propagate the break to the next partition.
fn exec_brkn(state: &mut CpuState, pdm: Reg, pg: Reg, pn: Reg, setflags: bool) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let operand = state.pred(pn);
    let elements = elements(state, SveSize::B);
    let mut last = false;
    for e in (0..elements).rev() {
        if mask.bit(e) {
            last = operand.bit(e);
            break;
        }
    }
    let result = if last { state.pred(pdm) } else { PReg::ZERO };
    state.set_pred(pdm, result);
    if setflags {
        pred_test_flags(state, PReg::ALL, result, SveSize::B);
    }
    Ok(())
}

/// Architectural `PredTest()`: N is the first active result bit, Z is "no active result
/// bit", C is the inverse of the last active result bit, and V is zero.
pub(crate) fn pred_test_flags(state: &mut CpuState, mask: PReg, result: PReg, size: SveSize) {
    let element_bit = |p: PReg, e: u32| p.bit(pred_index(size, e));
    let elements = elements(state, size);
    let mut n = false;
    for e in 0..elements {
        if element_bit(mask, e) {
            n = element_bit(result, e);
            break;
        }
    }
    let mut z = true;
    for e in 0..elements {
        if element_bit(mask, e) && element_bit(result, e) {
            z = false;
            break;
        }
    }
    let mut c = true;
    for e in (0..elements).rev() {
        if element_bit(mask, e) {
            c = !element_bit(result, e);
            break;
        }
    }
    state.set_flags(n, z, c, false);
}

/// `MATCH/NMATCH Pd.T, Pg/Z, Zn.T, Zm.T`: segment-local equality search.
fn exec_match(
    state: &mut CpuState,
    pd: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    negate: bool,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let a = state.zr(zn);
    let b = state.zr(zm);
    let elements = elements(state, size);
    let per_segment = 128 / size.bits();
    let mut result = PReg::ZERO;
    for e in 0..elements {
        if !active(mask, size, e) {
            continue;
        }
        let base = e - e % per_segment;
        let mut found = false;
        for i in base..base + per_segment {
            if a.lane(size, e) == b.lane(size, i) {
                found = true;
            }
        }
        if found != negate {
            result.set_bit(pred_index(size, e), true);
        }
    }
    pred_test_flags(state, mask, result, size);
    state.set_pred(pd, result);
    Ok(())
}

/// `HISTCNT Zd.T, Pg/Z, Zn.T, Zm.T`: prefix histogram count over the active elements.
fn exec_histcnt(
    state: &mut CpuState,
    zd: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let a = state.zr(zn);
    let b = state.zr(zm);
    let elements = elements(state, size);
    let mut dst = ZReg::ZERO;
    for e in 0..elements {
        let mut count = 0u64;
        if active(mask, size, e) {
            for i in 0..=e {
                if active(mask, size, i) && a.lane(size, e) == b.lane(size, i) {
                    count += 1;
                }
            }
        }
        dst.set_lane(size, e, count);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `HISTSEG Zd.B, Zn.B, Zm.B`: per-128-bit-segment histogram count.
fn exec_histseg(state: &mut CpuState, zd: Reg, zn: Reg, zm: Reg) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let segments = state.vl_bytes() / 16;
    let mut dst = ZReg::ZERO;
    for segment in 0..segments {
        let base = segment * 16;
        for s in 0..16u32 {
            let e = base + s;
            let mut count = 0u64;
            for i in 0..16u32 {
                if a.lane(SveSize::B, e) == b.lane(SveSize::B, base + i) {
                    count += 1;
                }
            }
            dst.set_lane(SveSize::B, e, count);
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `COMPACT Zd.T, Pg, Zn.T`: pack active elements to the bottom and zero the remainder.
fn exec_compact(
    state: &mut CpuState,
    zd: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = ZReg::ZERO;
    let mut index = 0u32;
    for e in 0..elements(state, size) {
        if active(mask, size, e) {
            dst.set_lane(size, index, src.lane(size, e));
            index += 1;
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// Integer dot product: four half-width products accumulate into each element.
///
/// The vector form pairs element `4*e + i` of both sources; the indexed form takes its group
/// from the same 128-bit segment as `e` (`index` groups into that segment), which is the
/// architectural `segmentbase + index` rule. The accumulator is `zda`, so the destination
/// is read as well as written.
fn exec_dot(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    kind: SveDotKind,
    index: Option<u8>,
) -> Result<(), Trap> {
    let sub = match size {
        SveSize::S => SveSize::B,
        _ => SveSize::H,
    };
    let accumulator = state.zr(zda);
    let a = state.zr(zn);
    let b = state.zr(zm);
    let elements = elements(state, size);
    let per_segment = 128 / size.bits();
    let mut dst = ZReg::ZERO;
    for e in 0..elements {
        let group = match index {
            Some(index) => (e - e % per_segment) + u32::from(index),
            None => e,
        };
        let mut sum: i128 = 0;
        for i in 0..4 {
            let lhs = a.lane(sub, 4 * e + i);
            let rhs = b.lane(sub, 4 * group + i);
            let lhs = match kind {
                SveDotKind::Signed | SveDotKind::SignedByUnsigned => signed_lane(lhs, sub),
                SveDotKind::Unsigned | SveDotKind::UnsignedBySigned => lhs as i128,
            };
            let rhs = match kind {
                SveDotKind::Signed | SveDotKind::UnsignedBySigned => signed_lane(rhs, sub),
                SveDotKind::Unsigned | SveDotKind::SignedByUnsigned => rhs as i128,
            };
            sum = sum.wrapping_add(lhs.wrapping_mul(rhs));
        }
        let value = accumulator.lane(size, e).wrapping_add(sum as u64);
        dst.set_lane(size, e, value);
    }
    state.set_zr(zda, dst);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn exec_sve2_extend(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    source: SveSize,
    unsigned: bool,
    merging: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = if merging { state.zr(zdn) } else { ZReg::ZERO };
    let mask = lane_mask(source);
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let raw = src.lane(size, e) & mask;
        let value = if unsigned {
            raw
        } else {
            rox_sem::sign_extend(raw, source.bits())
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `TBL Zd.T, {Zn.T[, Zn+1.T]}, Zm.T`.
///
/// Every destination element is written: out-of-range indices produce zero, which is the
/// architectural difference from NEON's `TBX` (SVE has no `TBX`). Table registers are
/// consecutive modulo 32, matching the encodings the assembler emits for a wrapping list.
fn exec_sve_tbl(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    count: u8,
) -> Result<(), Trap> {
    let index = state.zr(zm);
    let elements = elements(state, size);
    let tables = u32::from(count).clamp(1, 2);
    let entries = u128::from(elements) * u128::from(tables);
    let mut dst = ZReg::ZERO;
    for e in 0..elements {
        let entry = u128::from(index.lane(size, e));
        if entry >= entries {
            continue;
        }
        let entry = entry as u32;
        let register = (u32::from(zn) + entry / elements) % 32;
        let lane = entry % elements;
        dst.set_lane(size, e, state.zr(register as Reg).lane(size, lane));
    }
    state.set_zr(zd, dst);
    Ok(())
}
/// ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 Zd.T, Zn.T, Zm.T (unpredicated vector permute).
fn exec_permute(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    kind: SvePermuteKind,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let count = elements(state, size);
    let half = count / 2;
    let mut dst = ZReg::ZERO;
    for i in 0..half {
        match kind {
            SvePermuteKind::Uzp1 => {
                dst.set_lane(size, i, a.lane(size, 2 * i));
                dst.set_lane(size, i + half, b.lane(size, 2 * i));
            }
            SvePermuteKind::Uzp2 => {
                dst.set_lane(size, i, a.lane(size, 2 * i + 1));
                dst.set_lane(size, i + half, b.lane(size, 2 * i + 1));
            }
            _ => {
                let (x, y) = match kind {
                    SvePermuteKind::Zip1 => (a.lane(size, i), b.lane(size, i)),
                    SvePermuteKind::Zip2 => (a.lane(size, i + half), b.lane(size, i + half)),
                    SvePermuteKind::Trn1 => (a.lane(size, 2 * i), b.lane(size, 2 * i)),
                    SvePermuteKind::Trn2 => (a.lane(size, 2 * i + 1), b.lane(size, 2 * i + 1)),
                    _ => unreachable!(),
                };
                dst.set_lane(size, 2 * i, x);
                dst.set_lane(size, 2 * i + 1, y);
            }
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `DUPQ Zd.T, Zn.T[index]` (FEAT_SVE2p1): broadcast the indexed element of each 128-bit
/// source segment to every element of the corresponding destination segment. The index is
/// segment-local, so the same element slot is selected in every segment.
fn exec_dupq(state: &mut CpuState, zd: Reg, zn: Reg, size: SveSize, index: u8) -> Result<(), Trap> {
    let src = state.zr(zn);
    let per_segment = 128 / size.bits();
    let segments = state.vl_bits() / 128;
    let mut dst = ZReg::ZERO;
    for s in 0..segments {
        let base = s * per_segment;
        let element = src.lane(size, base + u32::from(index));
        for e in 0..per_segment {
            dst.set_lane(size, base + e, element);
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `EXTQ Zdn.B, Zdn.B, Zm.B, #imm` (FEAT_SVE2p1): for each 128-bit segment, take the 16-byte
/// window starting at byte `imm * 16` of the 32-byte concatenation of the two source
/// segments, zero-filling any part of the window that falls past the pair.
fn exec_extq(state: &mut CpuState, zdn: Reg, zm: Reg, imm: u8) -> Result<(), Trap> {
    let low = state.zr(zdn);
    let high = state.zr(zm);
    let segments = state.vl_bytes() / 16;
    let mut dst = ZReg::ZERO;
    for s in 0..segments {
        let base = s * 16;
        for k in 0..16 {
            let position = u32::from(imm) + k;
            let value = if position < 16 {
                low.lane(SveSize::B, base + position)
            } else if position < 32 {
                high.lane(SveSize::B, base + position - 16)
            } else {
                0
            };
            dst.set_lane(SveSize::B, base + k, value);
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `ZIPQ1/ZIPQ2/UZPQ1/UZPQ2 Zd.T, Zn.T, Zm.T` (FEAT_SVE2p1): apply the byte-granular
/// ZIP/UZP half selection independently inside each 128-bit segment.
fn exec_quad_permute(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    kind: SveQuadPermuteKind,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let per_segment = 128 / size.bits();
    let pairs = per_segment / 2;
    let segments = state.vl_bits() / 128;
    let mut dst = ZReg::ZERO;
    for s in 0..segments {
        let base = s * per_segment;
        match kind {
            SveQuadPermuteKind::Zip1 | SveQuadPermuteKind::Zip2 => {
                let part = if kind == SveQuadPermuteKind::Zip1 {
                    0
                } else {
                    1
                };
                let source = base + part * pairs;
                for p in 0..pairs {
                    dst.set_lane(size, base + 2 * p, a.lane(size, source + p));
                    dst.set_lane(size, base + 2 * p + 1, b.lane(size, source + p));
                }
            }
            SveQuadPermuteKind::Uzp1 | SveQuadPermuteKind::Uzp2 => {
                let part = if kind == SveQuadPermuteKind::Uzp1 {
                    0
                } else {
                    1
                };
                for p in 0..pairs {
                    dst.set_lane(size, base + p, a.lane(size, base + 2 * p + part));
                    dst.set_lane(size, base + p + pairs, b.lane(size, base + 2 * p + part));
                }
            }
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `SQRSHRN/UQRSHRN/SQRSHRUN Zd.H, {Zn.S, Zn+1.S}, #shift` (FEAT_SVE2p1):
/// rounding saturating narrowing shift from a register pair.
fn exec_cvtn_shift(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    op: SveCvtnShiftOp,
    shift: u8,
) -> Result<(), Trap> {
    let low = state.zr(zn);
    let high = state.zr((zn + 1) % 32);
    let mut dst = ZReg::ZERO;
    let rounding = 1i128 << (shift - 1);
    let narrow = |raw: u64| -> u64 {
        match op {
            SveCvtnShiftOp::Sqshrn => {
                let value = (signed_lane(raw, SveSize::S) + rounding) >> shift;
                rox_sem::sve_signed_sat(value, 16)
            }
            SveCvtnShiftOp::Uqshrn => {
                let value = (i128::from(raw as u32) + rounding) >> shift;
                value.min(0xffff) as u64
            }
            SveCvtnShiftOp::Sqshrun => {
                let value = (signed_lane(raw, SveSize::S) + rounding) >> shift;
                rox_sem::sve_unsigned_sat(value, 16)
            }
        }
    };
    let n = elements(state, SveSize::S);
    for e in 0..n {
        dst.set_lane(SveSize::H, 2 * e, narrow(low.lane(SveSize::S, e)));
        dst.set_lane(SveSize::H, 2 * e + 1, narrow(high.lane(SveSize::S, e)));
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `SCLAMP/UCLAMP Zdn.T, Zn.T, Zm.T` (FEAT_SVE2p1): clamp the destructive destination
/// between the two source elements.
fn exec_clamp(
    state: &mut CpuState,
    zdn: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    unsigned: bool,
) -> Result<(), Trap> {
    let lower = state.zr(zn);
    let upper = state.zr(zm);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        let value = if unsigned {
            dst.lane(size, e)
                .max(lower.lane(size, e))
                .min(upper.lane(size, e))
        } else {
            let clamped = signed_lane(dst.lane(size, e), size)
                .max(signed_lane(lower.lane(size, e), size))
                .min(signed_lane(upper.lane(size, e), size));
            (clamped as u64) & lane_mask(size)
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// `FCLAMP Zdn.T, Zn.T, Zm.T` (FEAT_SVE2p1): `FPMinNum(FPMaxNum(Zn, Zd), Zm)`.
fn exec_fp_clamp(
    state: &mut CpuState,
    zdn: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let lower = state.zr(zn);
    let upper = state.zr(zm);
    let mut dst = state.zr(zdn);
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        let (high, raised) = fp_binary_lane(
            size,
            lower.lane(size, e),
            dst.lane(size, e),
            SveFpBinaryOp::MaxNm,
            env,
        );
        let (value, raised2) =
            fp_binary_lane(size, high, upper.lane(size, e), SveFpBinaryOp::MinNm, env);
        dst.set_lane(size, e, value);
        flags |= raised | raised2;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// `REVD Zd.Q, Pg/M, Zn.Q` (FEAT_SVE2p1): reverse the two 64-bit doublewords in every
/// active 128-bit element, merging inactive elements.
fn exec_revd(state: &mut CpuState, zd: Reg, pg: Reg, zn: Reg, merging: bool) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = if merging { state.zr(zd) } else { ZReg::ZERO };
    for e in 0..state.vl_bits() / 128 {
        if !mask.bit(e * 16) {
            continue;
        }
        let word = (e * 2) as usize;
        dst.words[word] = src.words[word + 1];
        dst.words[word + 1] = src.words[word];
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// FIRSTP/LASTP: index of the first/last element active in both Pg and Pn, or -1.
fn exec_findp(
    state: &mut CpuState,
    rd: Reg,
    pg: Reg,
    pn: Reg,
    size: SveSize,
    last: bool,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let operand = state.pred(pn);
    let count = elements(state, size);
    let mut index: i64 = -1;
    if last {
        for e in (0..count).rev() {
            if active(mask, size, e) && active(operand, size, e) {
                index = i64::from(e);
                break;
            }
        }
    } else {
        for e in 0..count {
            if active(mask, size, e) && active(operand, size, e) {
                index = i64::from(e);
                break;
            }
        }
    }
    state.set_xr(rd, index as u64);
    Ok(())
}

/// One lane of FPRoundIntN: round to an integral value that fits in a signed `intsize`,
/// producing the most negative representable integer (as a float) for NaN, infinity and
/// out-of-range values, exactly as the Arm ARM 2025-12 shared pseudocode specifies.
fn fp_round_int_lane(
    size: SveSize,
    raw: u64,
    intsize: u8,
    mode: IntRound,
    env: FpEnv,
) -> (u64, FpFlags) {
    match size {
        SveSize::D => {
            let value = F64::from_bits(raw);
            let special = 0x8000_0000_0000_0000u64 | (u64::from(1022 + u32::from(intsize)) << 52);
            if value.is_nan() || value.to_primitive().is_infinite() {
                return (special, FpFlags::IOC);
            }
            let (rounded, mut flags) = value.round_to_integral(mode, false, env);
            let integral = rounded.to_primitive();
            // int_result > 2^(intsize-1)-1 || int_result < -2^(intsize-1).
            let limit = if intsize == 32 {
                2_147_483_648.0
            } else {
                9_223_372_036_854_775_808.0
            };
            if integral >= limit || integral < -limit {
                return (special, FpFlags::IOC);
            }
            if integral != value.to_primitive() {
                flags |= FpFlags::IXC;
            }
            (rounded.to_bits(), flags)
        }
        _ => {
            let value = F32::from_bits(raw as u32);
            let special = 0x8000_0000u64 | (u64::from(126 + u32::from(intsize)) << 23);
            if value.is_nan() || value.to_primitive().is_infinite() {
                return (special, FpFlags::IOC);
            }
            let (rounded, mut flags) = value.round_to_integral(mode, false, env);
            let integral = f64::from(rounded.to_primitive());
            let limit = if intsize == 32 {
                2_147_483_648.0
            } else {
                9_223_372_036_854_775_808.0
            };
            if integral >= limit || integral < -limit {
                return (special, FpFlags::IOC);
            }
            if integral != f64::from(value.to_primitive()) {
                flags |= FpFlags::IXC;
            }
            (u64::from(rounded.to_bits()), flags)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_fp_round_int(
    state: &mut CpuState,
    zd: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    intsize: u8,
    fpcr_rounding: bool,
    merging: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let mask = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = if merging { state.zr(zd) } else { ZReg::ZERO };
    let mode = if fpcr_rounding {
        IntRound::from(env.rm)
    } else {
        IntRound::TowardZero
    };
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(mask, size, e) {
            continue;
        }
        let (value, raised) = fp_round_int_lane(size, src.lane(size, e), intsize, mode, env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zd, dst);
    fp_flags(state, flags);
    Ok(())
}

/// `SQCVTN/UQCVTN/SQCVTUN Zd.T, {Zn.T2, Zn+1.T2}` (FEAT_SVE2p1): interleave the
/// saturating narrows of the two consecutive source registers.
fn exec_cvtn(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    size: SveSize,
    op: SveCvtnOp,
) -> Result<(), Trap> {
    let Some(source) = size.widen() else {
        return Ok(());
    };
    let low = state.zr(zn);
    let high = state.zr((zn + 1) % 32);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, source) {
        let narrow = |raw: u64| match op {
            SveCvtnOp::Sqcvtn => rox_sem::sve_signed_sat(signed_lane(raw, source), size.bits()),
            SveCvtnOp::Uqcvtn => raw.min(lane_mask(size)),
            SveCvtnOp::Sqcvtun => rox_sem::sve_unsigned_sat(signed_lane(raw, source), size.bits()),
        };
        dst.set_lane(size, 2 * e, narrow(low.lane(source, e)));
        dst.set_lane(size, 2 * e + 1, narrow(high.lane(source, e)));
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `TBLQ/TBXQ Zd.T, Zn.T, Zm.T` (FEAT_SVE2p1): every destination segment indexes only
/// the corresponding table segment. `TBLQ` zeroes out-of-range lanes, `TBXQ` keeps them.
fn exec_tblq(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    merge: bool,
) -> Result<(), Trap> {
    let table = state.zr(zn);
    let indexes = state.zr(zm);
    let old = state.zr(zd);
    let mut dst = if merge { old } else { ZReg::ZERO };
    let per_segment = 128 / size.bits();
    let segments = state.vl_bits() / 128;
    for s in 0..segments {
        let base = s * per_segment;
        for e in 0..per_segment {
            let index = indexes.lane(size, base + e);
            if index < u64::from(per_segment) {
                dst.set_lane(size, base + e, table.lane(size, base + index as u32));
            } else if !merge {
                dst.set_lane(size, base + e, 0);
            }
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// Result of the architectural `CounterToPredicate` decode over the low 16 bits of a
/// predicate-as-counter register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodedCounter {
    /// Number of true elements, expressed in the consumer's element size.
    pub(crate) count: u32,
    /// Element stride for a counter whose element size is wider than the consumer's.
    pub(crate) stride: u32,
    /// The predicate is the bitwise complement of the prefix of `count` elements.
    pub(crate) invert: bool,
}

/// Decode a predicate-as-counter value for a consumer of element size `esz_log2`.
///
/// This follows the Arm `CounterToPredicate` pseudocode as implemented by qemu: the low
/// four bits hold a one-hot element-size selector, the count starts above it, and bit 15
/// complements the prefix. A count wider than the consumer is rounded up; a narrower one is
/// scaled and consumed with an element stride.
pub(crate) fn decode_counter(png: u16, vl_bits: u32, esz_log2: u32) -> DecodedCounter {
    let zero = DecodedCounter {
        count: 0,
        stride: 1,
        invert: false,
    };
    if png & 0xf == 0 {
        return zero;
    }
    let p_esz = (png & 0xf).trailing_zeros();
    // The counter field spans log2(VL * 8) bits.
    let mask = vl_bits.wrapping_mul(8).wrapping_sub(1);
    let raw = (u32::from(png) & mask) >> (p_esz + 1);
    let invert = png & 0x8000 != 0;
    let (count, stride) = if p_esz < esz_log2 {
        let shift = esz_log2 - p_esz;
        let truncated = raw >> shift;
        (truncated + u32::from(raw != truncated << shift), 1)
    } else if p_esz > esz_log2 {
        let shift = p_esz - esz_log2;
        (raw << shift, 1 << shift)
    } else {
        (raw, 1)
    };
    DecodedCounter {
        count,
        stride,
        invert,
    }
}

/// Whether element `index` of the counter's expanded predicate is true.
pub(crate) fn counter_active(counter: DecodedCounter, index: u32) -> bool {
    (index < counter.count && index.is_multiple_of(counter.stride)) != counter.invert
}

/// `PMOV Zd.T, Pn.T` (FEAT_SVE2p1): copy predicate element bits into bit plane `index`
/// of the vector. An index of zero clears the whole destination first; other planes merge.
fn exec_pmov_to_vec(
    state: &mut CpuState,
    zd: Reg,
    pn: Reg,
    size: SveSize,
    index: u8,
) -> Result<(), Trap> {
    let elements = elements(state, size);
    let mask = state.pred(pn);
    let mut dst = if index == 0 { ZReg::ZERO } else { state.zr(zd) };
    for e in 0..elements {
        let bit = elements * u32::from(index) + e;
        let word = (bit / 64) as usize;
        let field = 1u64 << (bit % 64);
        if active(mask, size, e) {
            dst.words[word] |= field;
        } else {
            dst.words[word] &= !field;
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// `PMOV Pd.T, Zn.T` (FEAT_SVE2p1): extract bit plane `index` of the vector into the
/// predicate's element bits.
fn exec_pmov_to_pred(
    state: &mut CpuState,
    pd: Reg,
    zn: Reg,
    size: SveSize,
    index: u8,
) -> Result<(), Trap> {
    let elements = elements(state, size);
    let src = state.zr(zn);
    let mut result = PReg::ZERO;
    for e in 0..elements {
        let bit = elements * u32::from(index) + e;
        let value = (src.words[(bit / 64) as usize] >> (bit % 64)) & 1 != 0;
        result.set_bit(e * size.bytes(), value);
    }
    state.set_pred(pd, result);
    Ok(())
}

/// Number of leading (`less`) or trailing elements for which the WHILE comparison holds
/// over `elements` positions; `a` is the first operand before the per-element step.
fn while_count(elements: u32, a: u64, b: u64, unsigned: bool, or_equal: bool, less: bool) -> u32 {
    let mut operand = a;
    if less {
        for e in 0..elements {
            if !compare_while(operand, b, true, unsigned, or_equal, less) {
                return e;
            }
            operand = operand.wrapping_add(1);
        }
        elements
    } else {
        let mut count = 0;
        for _ in 0..elements {
            if !compare_while(operand, b, true, unsigned, or_equal, less) {
                break;
            }
            count += 1;
            operand = operand.wrapping_sub(1);
        }
        count
    }
}

/// `PredCountTest` flags for a count over `elements` positions.
fn set_count_flags(state: &mut CpuState, elements: u32, count: u32, invert: bool) {
    if count == 0 {
        state.set_flags(false, true, true, false);
    } else if !invert {
        state.set_flags(true, false, count != elements, false);
    } else {
        state.set_flags(count == elements, false, false, false);
    }
}

/// `EncodePredCount`: the low 16 bits of a predicate-as-counter register.
fn encode_pred_count(elements: u32, count: u32, esz_log2: u32, invert: bool) -> u16 {
    if count == 0 {
        return 0;
    }
    let (count, invert) = if invert {
        (elements - count, true)
    } else if count == elements {
        (0, true)
    } else {
        (count, false)
    };
    let mut value = ((count << 1) | 1) << esz_log2;
    if invert {
        value |= 0x8000;
    }
    value as u16
}

/// `PTRUE Pn.T` (FEAT_SVE2p1): canonical all-true counter value.
fn exec_ptrue_counter(state: &mut CpuState, pd: Reg, size: SveSize) -> Result<(), Trap> {
    let value = 0x8000u32 | (1 << size.log2_bytes());
    state.set_pred(pd, PReg::from_u32(value));
    Ok(())
}

/// `CNTP Xd, PNn.T, vlx2|vlx4` (FEAT_SVE2p1).
fn exec_cntp_counter(
    state: &mut CpuState,
    rd: Reg,
    pn: Reg,
    size: SveSize,
    width_log2: u8,
) -> Result<(), Trap> {
    let counter = decode_counter(
        state.pred(pn).low_u32() as u16,
        state.vl_bits(),
        size.log2_bytes(),
    );
    let max_elements = (state.vl_bits() >> (size.log2_bytes() + 3)) << width_log2;
    let count = if counter.invert {
        max_elements.saturating_sub(counter.count)
    } else {
        counter.count.min(max_elements)
    };
    state.set_xr(rd, u64::from(count / counter.stride));
    Ok(())
}

/// Suffix predicate of `count` elements.
fn suffix_mask(state: &CpuState, size: SveSize, count: u32) -> PReg {
    let elements = elements(state, size);
    let mut mask = PReg::ZERO;
    for e in elements.saturating_sub(count)..elements {
        mask.set_bit(pred_index(size, e), true);
    }
    mask
}

/// `WHILE<cc> {Pd, Pd+1}, Xn, Xm` (FEAT_SVE2p1).
#[allow(clippy::too_many_arguments)]
fn exec_while_pair(
    state: &mut CpuState,
    pd: Reg,
    rn: Reg,
    rm: Reg,
    size: SveSize,
    unsigned: bool,
    or_equal: bool,
    less: bool,
) -> Result<(), Trap> {
    let elements = elements(state, size);
    let total = 2 * elements;
    let count = while_count(total, state.xr(rn), state.xr(rm), unsigned, or_equal, less);
    let (first, second) = if less {
        (
            prefix_mask(state, size, count.min(elements)),
            prefix_mask(state, size, count.saturating_sub(elements)),
        )
    } else if count <= elements {
        (PReg::ZERO, suffix_mask(state, size, count))
    } else {
        (
            suffix_mask(state, size, count - elements),
            prefix_mask(state, size, elements),
        )
    };
    state.set_pred(pd, first);
    state.set_pred((pd + 1) % 16, second);
    set_count_flags(state, total, count, !less);
    Ok(())
}

/// `WHILE<cc> PNd.T, Xn, Xm, vlx2|vlx4` (FEAT_SVE2p1).
#[allow(clippy::too_many_arguments)]
fn exec_while_counter(
    state: &mut CpuState,
    pd: Reg,
    rn: Reg,
    rm: Reg,
    size: SveSize,
    unsigned: bool,
    or_equal: bool,
    less: bool,
    width_log2: u8,
) -> Result<(), Trap> {
    let total = (state.vl_bits() >> (size.log2_bytes() + 3)) << width_log2;
    let count = while_count(total, state.xr(rn), state.xr(rm), unsigned, or_equal, less);
    let value = encode_pred_count(total, count, size.log2_bytes(), !less);
    state.set_pred(pd, PReg::from_u32(u32::from(value)));
    set_count_flags(state, total, count, !less);
    Ok(())
}

/// `PEXT Pd.T, PNn.T[imm]` (FEAT_SVE2p1): extract one or two destination predicates from
/// the four-predicate expansion of a predicate-as-counter value.
fn exec_pext(
    state: &mut CpuState,
    pd: Reg,
    pn: Reg,
    size: SveSize,
    imm: u8,
    count: u8,
) -> Result<(), Trap> {
    let counter = decode_counter(
        state.pred(pn).low_u32() as u16,
        state.vl_bits(),
        size.log2_bytes(),
    );
    let elements = elements(state, size);
    for i in 0..count {
        let part = u32::from(imm) * u32::from(count) + u32::from(i);
        let mut result = PReg::ZERO;
        for e in 0..elements {
            if counter_active(counter, part * elements + e) {
                result.set_bit(e * size.bytes(), true);
            }
        }
        state.set_pred((pd + i) % 16, result);
    }
    Ok(())
}

/// `PSEL Pd.T, Pn.T, Pm.T[Wv, #imm]` (FEAT_SVE2p1): copy `Pn` when the indexed element
/// of `Pm` is active, else write an all-false predicate.
fn exec_psel(
    state: &mut CpuState,
    pd: Reg,
    pn: Reg,
    pm: Reg,
    size: SveSize,
    rv: u8,
    imm: u8,
) -> Result<(), Trap> {
    let elements = elements(state, size);
    let index = state.xr(12 + rv).wrapping_add(u64::from(imm)) % u64::from(elements);
    let mask = state.pred(pm);
    let result = if active(mask, size, index as u32) {
        state.pred(pn).with_bits(state.vl_bytes())
    } else {
        PReg::ZERO
    };
    state.set_pred(pd, result);
    Ok(())
}

/// `BFMLSLB/T Zda.S, Zn.H, Zm.H` (FEAT_SVE2p1): widen the selected bfloat16 pair,
/// negate the first source and fused-multiply-subtract it from the accumulator.
/// EXPAND (FEAT_SVE2p2): compact the active source elements into the low destination
/// elements and zero every inactive destination element.
fn exec_expand(state: &mut CpuState, zd: Reg, pg: Reg, zn: Reg, size: SveSize) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = ZReg::ZERO;
    let mut x = 0u32;
    for e in 0..elements(state, size) {
        if active(p, size, e) {
            dst.set_lane(size, e, src.lane(size, x));
            x += 1;
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// LUTI6 (FEAT_SVE2p3): look up 8- or 16-bit elements in the low 256/512 bits of the two
/// table registers using packed 6-bit indices. The instruction is undefined below its
/// architectural minimum vector length.
fn exec_luti6(
    state: &mut CpuState,
    inst: &Inst,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    index: Option<u8>,
) -> Result<(), Trap> {
    let minimum = match size {
        SveSize::B => 256,
        _ => 512,
    };
    if state.vl_bits() < minimum {
        return Err(Trap::Undefined {
            pc: inst.addr,
            word: inst.word,
        });
    }
    let first = state.zr(zn);
    let second = state.zr(zn.wrapping_add(1));
    let indexes = state.zr(zm);
    let elements = elements(state, size) as usize;
    let isize_bits = 6;
    let ibase = match index {
        Some(part) => elements * usize::from(part),
        None => 0,
    };
    let mut dst = ZReg::ZERO;
    // The table is the low 256 bits of each register for .B and the low 512 bits for .H,
    // so both forms hold 32 elements per register and 64 indexed elements in total.
    let table_bits = if size == SveSize::B { 256 } else { 512 };
    let per_register = table_bits / size.bits() as usize;
    for e in 0..elements {
        let bit = (ibase + e) * isize_bits;
        let mut index = 0u32;
        for k in 0..isize_bits {
            index |= (((indexes.words[(bit + k) / 64] >> ((bit + k) % 64)) & 1) as u32) << k;
        }
        let table_element = index as usize;
        let (source, lane_base) = if table_element < per_register {
            (&first, 0)
        } else {
            (&second, per_register)
        };
        let value = source.lane(size, (table_element - lane_base) as u32);
        dst.set_lane(size, e as u32, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// FDOT (2-way, FP8 to FP16): one fused E5M2 dot product per 16-bit element.
fn exec_fp8_dot(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    index: Option<u8>,
) -> Result<(), Trap> {
    let fpmr = crate::fpmr::read(state);
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zda);
    let mut flags = FpFlags::empty();
    let per_segment = 128 / SveSize::H.bits();
    for e in 0..elements(state, SveSize::H) {
        let key = if let Some(index) = index {
            let segment = e - e % per_segment;
            segment + u32::from(index)
        } else {
            e
        };
        let acc = dst.lane(SveSize::H, e) as u16;
        let op1 = first.lane(SveSize::H, e) as u16;
        let op2 = second.lane(SveSize::H, key) as u16;
        let (result, raised) = crate::fp8::fp8_dot_f16(acc, op1, op2, fpmr);
        dst.set_lane(SveSize::H, e, u64::from(result));
        flags |= raised;
    }
    state.set_zr(zda, dst);
    fp_flags(state, flags);
    Ok(())
}
/// `FDOT Zda.S, Zn.B, Zm.B` (4-way, FEAT_FP8DOT4): four E5M2 products plus a binary32
/// addend, one rounding, vector and indexed.
fn exec_fp8_dot_f32(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    index: Option<u8>,
) -> Result<(), Trap> {
    let fpmr = crate::fpmr::read(state);
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zda);
    let mut flags = FpFlags::empty();
    let per_segment = 128 / SveSize::S.bits();
    for e in 0..elements(state, SveSize::S) {
        let key = match index {
            Some(index) => (e / per_segment) * per_segment + u32::from(index),
            None => e,
        };
        let acc = dst.lane(SveSize::S, e) as u32;
        let op1 = first.lane(SveSize::S, e) as u32;
        let op2 = second.lane(SveSize::S, key) as u32;
        let (result, raised) = crate::fp8::fp8_dot_f32(acc, op1, op2, fpmr);
        dst.set_lane(SveSize::S, e, u64::from(result));
        flags |= raised;
    }
    state.set_zr(zda, dst);
    fp_flags(state, flags);
    Ok(())
}

/// `FMLALB/T` (binary16) and `FMLALL*` (binary32): one E5M2 product plus the addend.
fn exec_fp8_mla(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    offset: u8,
    index: Option<u8>,
) -> Result<(), Trap> {
    let fpmr = crate::fpmr::read(state);
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zda);
    let mut flags = FpFlags::empty();
    let per_segment = 128 / size.bits();
    let container_bytes = size.bytes();
    for e in 0..elements(state, size) {
        // The vector forms read the same container byte from both sources. The indexed
        // forms are asymmetric: the first source still reads the container byte selected
        // by the encoding (offset), while the second source supplies the element at
        // index inside the corresponding 128-bit segment. The two bytes are independent,
        // as in the Arm ARM FMLALB/FMLALL* pseudocode.
        let a_byte = e * container_bytes + u32::from(offset);
        let b_byte = match index {
            Some(index) => (e / per_segment) * 16 + u32::from(index),
            None => a_byte,
        };
        let a = first.lane(SveSize::B, a_byte) as u8;
        let b = second.lane(SveSize::B, b_byte) as u8;
        let acc = dst.lane(size, e);
        let (result, raised) = match size {
            SveSize::H => {
                let (value, raised) = crate::fp8::fp8_muladd_f16(acc as u16, a, b, fpmr);
                (u64::from(value), raised)
            }
            _ => {
                let (value, raised) = crate::fp8::fp8_muladd_f32(acc as u32, a, b, fpmr);
                (u64::from(value), raised)
            }
        };
        dst.set_lane(size, e, result);
        flags |= raised;
    }
    state.set_zr(zda, dst);
    fp_flags(state, flags);
    Ok(())
}

/// F1CVT/F2CVT/BF1CVT/BF2CVT: the low byte of each 16-bit element is an FP8 value whose
/// encoding and downscale come from FPMR.F8S1/F8S2 and FPMR.LSCALE/LSCALE2.
fn exec_fp8_up(state: &mut CpuState, zd: Reg, zn: Reg, kind: SveFp8UpKind) -> Result<(), Trap> {
    let fpmr = crate::fpmr::read(state);
    let src = state.zr(zn);
    let mut dst = ZReg::ZERO;
    let mut flags = FpFlags::empty();
    let src2 = matches!(kind, SveFp8UpKind::F2 | SveFp8UpKind::Bf2);
    let is_bf16 = matches!(kind, SveFp8UpKind::Bf1 | SveFp8UpKind::Bf2);
    for e in 0..elements(state, SveSize::H) {
        let byte = src.lane(SveSize::B, 2 * e) as u8;
        let dest = if is_bf16 {
            crate::fp8::UpDest::Bf16
        } else {
            crate::fp8::UpDest::F16
        };
        let (value, raised) = crate::fp8::fp8_up(byte, src2, fpmr, dest);
        dst.set_lane(SveSize::H, e, u64::from(value as u16));
        flags |= raised;
    }
    state.set_zr(zd, dst);
    fp_flags(state, flags);
    Ok(())
}

/// FCVTN/FCVTNB/FCVTNT/BFCVTN: narrow two sources to interleaved FP8 bytes selected by
/// FPMR.F8D, scaled by FPMR.NSCALE and with FPMR.OSC selecting the overflow result.
fn exec_fp8_down(state: &mut CpuState, zd: Reg, zn: Reg, kind: SveFp8DownKind) -> Result<(), Trap> {
    let fpmr = crate::fpmr::read(state);
    let first = state.zr(zn);
    let second = state.zr(zn.wrapping_add(1));
    // FCVTNT leaves the even-numbered destination bytes unchanged; the other three write
    // every byte (FCVTNB additionally zeroes the odd-numbered bytes).
    let mut dst = if kind == SveFp8DownKind::CvtnT {
        state.zr(zd)
    } else {
        ZReg::ZERO
    };
    let mut flags = FpFlags::empty();
    match kind {
        SveFp8DownKind::CvtnT | SveFp8DownKind::CvtnB => {
            let base = if kind == SveFp8DownKind::CvtnT { 1 } else { 0 };
            for e in 0..elements(state, SveSize::S) {
                let (low, a) = crate::fp8::fp8_down(
                    u64::from(first.lane(SveSize::S, e) as u32),
                    crate::fp8::DownSource::F32,
                    fpmr,
                );
                let (high, b) = crate::fp8::fp8_down(
                    u64::from(second.lane(SveSize::S, e) as u32),
                    crate::fp8::DownSource::F32,
                    fpmr,
                );
                dst.set_lane(SveSize::B, 4 * e + base, u64::from(low));
                dst.set_lane(SveSize::B, 4 * e + base + 2, u64::from(high));
                flags |= a | b;
            }
        }
        _ => {
            let source = if kind == SveFp8DownKind::BfCvtn {
                crate::fp8::DownSource::Bf16
            } else {
                crate::fp8::DownSource::F16
            };
            for e in 0..elements(state, SveSize::H) {
                let a = first.lane(SveSize::H, e) as u16;
                let b = second.lane(SveSize::H, e) as u16;
                let (low, fa) = crate::fp8::fp8_down(u64::from(a), source, fpmr);
                let (high, fb) = crate::fp8::fp8_down(u64::from(b), source, fpmr);
                dst.set_lane(SveSize::B, 2 * e, u64::from(low));
                dst.set_lane(SveSize::B, 2 * e + 1, u64::from(high));
                flags |= fa | fb;
            }
        }
    }
    state.set_zr(zd, dst);
    fp_flags(state, flags);
    Ok(())
}
/// PMULL/PMLAL (FEAT_SVE_AES2): polynomial multiply of even/odd D elements into the
/// two 128-bit destination registers, optionally XOR-accumulating.
fn exec_aes_pmull(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    accumulate: bool,
) -> Result<(), Trap> {
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut lo = if accumulate { state.zr(zd) } else { ZReg::ZERO };
    let next = zd.wrapping_add(1);
    let mut hi = if accumulate {
        state.zr(next)
    } else {
        ZReg::ZERO
    };
    for e in 0..state.vl_bits() / 128 {
        let pair = 2 * e;
        let even = rox_sem::clmul64(first.lane(SveSize::D, pair), second.lane(SveSize::D, pair));
        let odd = rox_sem::clmul64(
            first.lane(SveSize::D, pair + 1),
            second.lane(SveSize::D, pair + 1),
        );
        let at = (2 * e) as usize;
        if accumulate {
            lo.words[at] ^= even as u64;
            lo.words[at + 1] ^= (even >> 64) as u64;
            hi.words[at] ^= odd as u64;
            hi.words[at + 1] ^= (odd >> 64) as u64;
        } else {
            lo.words[at] = even as u64;
            lo.words[at + 1] = (even >> 64) as u64;
            hi.words[at] = odd as u64;
            hi.words[at + 1] = (odd >> 64) as u64;
        }
    }
    state.set_zr(zd, lo);
    state.set_zr(next, hi);
    Ok(())
}
/// One 128-bit segment of a Z register.
pub(crate) fn z_segment(z: ZReg, segment: u32) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&z.words[(2 * segment) as usize].to_le_bytes());
    out[8..].copy_from_slice(&z.words[(2 * segment + 1) as usize].to_le_bytes());
    out
}

fn set_z_segment(z: &mut ZReg, segment: u32, value: [u8; 16]) {
    let mut lo = [0u8; 8];
    let mut hi = [0u8; 8];
    lo.copy_from_slice(&value[..8]);
    hi.copy_from_slice(&value[8..]);
    z.words[(2 * segment) as usize] = u64::from_le_bytes(lo);
    z.words[(2 * segment + 1) as usize] = u64::from_le_bytes(hi);
}

fn aes_round(op: SveAesOp, state: [u8; 16], key: [u8; 16]) -> [u8; 16] {
    match op {
        SveAesOp::Ese => sem::aese(state, key),
        SveAesOp::Dse => sem::aesd(state, key),
        SveAesOp::Emc => sem::aesmc(sem::aese(state, key)),
        SveAesOp::Dmc => sem::aesimc(sem::aesd(state, key)),
    }
}

/// AESE/AESD (vector) and the AES2 indexed two/four-register forms. Every 128-bit
/// segment is an independent state array; the indexed forms take their round key from
/// `index` within each 512-bit portion of Zm, and VLs below 512 ignore the high index bits
/// as the architecture specifies.
fn exec_aes(
    state: &mut CpuState,
    zdn: Reg,
    zm: Reg,
    op: SveAesOp,
    nreg: u8,
    index: u8,
) -> Result<(), Trap> {
    let segments = state.vl_bits() / 128;
    let key = state.zr(zm);
    let mut index = u32::from(index);
    if segments == 1 {
        index = 0;
    } else if segments == 2 {
        index %= 2;
    }
    for r in 0..u32::from(nreg) {
        let mut dst = state.zr(zdn + r as Reg);
        for s in 0..segments {
            let keyindex = if nreg == 1 { s } else { s - s % 4 + index };
            let result = aes_round(op, z_segment(dst, s), z_segment(key, keyindex));
            set_z_segment(&mut dst, s, result);
        }
        state.set_zr(zdn + r as Reg, dst);
    }
    Ok(())
}
fn exec_bf_mla_long(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    top: bool,
    index: Option<u8>,
    negate: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let src = state.zr(zn);
    let mul = state.zr(zm);
    let mut dst = state.zr(zda);
    let mut flags = FpFlags::empty();
    let per_segment = 128 / SveSize::S.bits();
    for e in 0..elements(state, SveSize::S) {
        let other = if let Some(index) = index {
            let segment = e - e % per_segment;
            2 * segment + u32::from(index)
        } else {
            2 * e + u32::from(top)
        };
        let own = 2 * e + u32::from(top);
        // Default FPCR.AH == 0: the negate applies to the first source operand.
        let a_bits = (src.lane(SveSize::H, own) as u16) ^ if negate { 0x8000 } else { 0 };
        let a = F32::from_bits(u32::from(a_bits) << 16);
        let b = F32::from_bits((mul.lane(SveSize::H, other) as u32) << 16);
        let acc = F32::from_bits(dst.lane(SveSize::S, e) as u32);
        let (result, raised) = a.fma(b, acc, env);
        dst.set_lane(SveSize::S, e, u64::from(result.to_bits()));
        flags |= raised;
    }
    state.set_zr(zda, dst);
    fp_flags(state, flags);
    Ok(())
}

fn exec_bfmlsl(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    top: bool,
    index: Option<u8>,
) -> Result<(), Trap> {
    exec_bf_mla_long(state, zda, zn, zm, top, index, true)
}

/// ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 Pd.B, Pn.B, Pm.B over the predicate bits.
fn exec_ppermute(
    state: &mut CpuState,
    pd: Reg,
    pn: Reg,
    pm: Reg,
    kind: SvePermuteKind,
) -> Result<(), Trap> {
    let a = state.pred(pn);
    let b = state.pred(pm);
    let bits = state.vl_bytes();
    let half = bits / 2;
    let mut dst = PReg::ZERO;
    for i in 0..half {
        match kind {
            SvePermuteKind::Zip1 => {
                dst.set_bit(2 * i, a.bit(i));
                dst.set_bit(2 * i + 1, b.bit(i));
            }
            SvePermuteKind::Zip2 => {
                dst.set_bit(2 * i, a.bit(i + half));
                dst.set_bit(2 * i + 1, b.bit(i + half));
            }
            SvePermuteKind::Uzp1 => {
                dst.set_bit(i, a.bit(2 * i));
                dst.set_bit(i + half, b.bit(2 * i));
            }
            SvePermuteKind::Uzp2 => {
                dst.set_bit(i, a.bit(2 * i + 1));
                dst.set_bit(i + half, b.bit(2 * i + 1));
            }
            SvePermuteKind::Trn1 => {
                dst.set_bit(2 * i, a.bit(2 * i));
                dst.set_bit(2 * i + 1, b.bit(2 * i));
            }
            SvePermuteKind::Trn2 => {
                dst.set_bit(2 * i, a.bit(2 * i + 1));
                dst.set_bit(2 * i + 1, b.bit(2 * i + 1));
            }
        }
    }
    state.set_pred(pd, dst);
    Ok(())
}

/// BSL/EOR3/BCAX Zdn.D, Zdn.D, Zm.D, Zk.D (unpredicated bitwise ternary).
fn exec_bitwise(
    state: &mut CpuState,
    zdn: Reg,
    zm: Reg,
    zk: Reg,
    op: SveBitwiseOp,
) -> Result<(), Trap> {
    let a = state.zr(zdn);
    let b = state.zr(zm);
    let c = state.zr(zk);
    let lanes = state.vl_bytes() / 8;
    let mut dst = ZReg::ZERO;
    for i in 0..lanes {
        let x = a.lane(SveSize::D, i);
        let y = b.lane(SveSize::D, i);
        let z = c.lane(SveSize::D, i);
        let value = match op {
            SveBitwiseOp::Bsl => (x & z) | (y & !z),
            SveBitwiseOp::Eor3 => x ^ y ^ z,
            SveBitwiseOp::Bcax => x ^ (y & !z),
            SveBitwiseOp::Bsl1n => (!x & z) | (y & !z),
            SveBitwiseOp::Bsl2n => (x & z) | (!y & !z),
            SveBitwiseOp::Nbsl => (!x & z) | (!y & !z),
        };
        dst.set_lane(SveSize::D, i, value);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// REV Zd.T, Zn.T: reverse the element order of the whole vector.
fn exec_rev(state: &mut CpuState, zd: Reg, zn: Reg, size: SveSize) -> Result<(), Trap> {
    let src = state.zr(zn);
    let count = elements(state, size);
    let mut dst = ZReg::ZERO;
    for i in 0..count {
        dst.set_lane(size, i, src.lane(size, count - 1 - i));
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// REVB/REVH/REVW Zdn.T, Pg/M, Zm.T: reverse the units inside each active element.
fn exec_rev_elem(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    unit: SveSize,
    merging: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut dst = if merging { state.zr(zdn) } else { ZReg::ZERO };
    let esize = size.bits();
    // REVB reverses bytes, REVH halfwords and REVW words, so the chunk width is half the
    // encoded unit (H -> 8, S -> 16, D -> 32 bits).
    let chunk_bits = unit.bits() / 2;
    let chunks = esize / chunk_bits;
    let chunk_mask = rox_sem::lane_mask(chunk_bits);
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let value = src.lane(size, e);
        let mut result = 0u64;
        for k in 0..chunks {
            let chunk = (value >> (k * chunk_bits)) & chunk_mask;
            result |= chunk << ((chunks - 1 - k) * chunk_bits);
        }
        dst.set_lane(size, e, result);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// LD1RB/RH/RW/RD and LD1RQB/RQH/RQW/RQD: broadcast one element or one quadword.
#[allow(clippy::too_many_arguments)]
fn exec_ld1r(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    rn: Reg,
    msize: SveSize,
    imm: u8,
    quad: bool,
) -> Result<(), Trap> {
    let base = state.xr_sp(rn);
    // LD1RQ* carries a signed imm4 (two's complement in `imm`) in units of 16 bytes.
    let ea = if quad {
        base.wrapping_add_signed(i64::from(imm as i8) * 16)
    } else {
        base.wrapping_add(u64::from(imm) * u64::from(msize.bytes()))
    };
    let p = state.pred(pg);
    let count = elements(state, msize);
    // LD1RQ* consults only the first 128-bit segment's predicate elements.
    let any_active = if quad {
        (0..16 / msize.bytes()).any(|e| active(p, msize, e))
    } else {
        (0..count).any(|e| active(p, msize, e))
    };
    let mut dst = ZReg::ZERO;
    if any_active {
        if quad {
            let mut bytes = [0u8; 16];
            mem.read(ea, &mut bytes)
                .map_err(|error| crate::mem_trap(ea, error))?;
            let per = 16 / msize.bytes();
            for e in 0..count {
                if !active(p, msize, e % per) {
                    continue;
                }
                let mut value = 0u64;
                let start = (e as usize * msize.bytes() as usize) % 16;
                for b in 0..msize.bytes() as usize {
                    value |= u64::from(bytes[(start + b) % 16]) << (8 * b);
                }
                dst.set_lane(msize, e, value);
            }
        } else {
            let value = read_value(mem, ea, msize.bytes() as u8)?;
            for e in 0..count {
                if active(p, msize, e) {
                    dst.set_lane(msize, e, value);
                }
            }
        }
    }
    state.set_zr(zt, dst);
    Ok(())
}

/// LD2/LD3/LD4 and ST2/ST3/ST4: predicated interleaved structure accesses.
#[allow(clippy::too_many_arguments)]
fn exec_ldst_multi(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    rn: Reg,
    msize: SveSize,
    nregs: u8,
    addr: SveAddr,
    store: bool,
) -> Result<(), Trap> {
    let base = state.xr_sp(rn);
    let nregs = nregs.clamp(2, 4);
    let mbytes = msize.bytes();
    let stride = u64::from(mbytes);
    let ea = match addr {
        SveAddr::MulVl(imm) => base
            .wrapping_add_signed(i64::from(imm) * i64::from(nregs) * i64::from(state.vl_bytes())),
        SveAddr::Scalar { rm } => base.wrapping_add(state.xr(rm).wrapping_shl(msize.log2_bytes())),
    };
    let p = state.pred(pg);
    let count = elements(state, msize);
    let reg = |r: u8| -> Reg { (zt + r) % 32 };

    if store {
        let mut probe = [0u8; 8];
        for e in 0..count {
            if !active(p, msize, e) {
                continue;
            }
            for r in 0..nregs {
                let address =
                    ea.wrapping_add((u64::from(e) * u64::from(nregs) + u64::from(r)) * stride);
                mem.read(address, &mut probe[..mbytes as usize])
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
        for e in 0..count {
            if !active(p, msize, e) {
                continue;
            }
            for r in 0..nregs {
                let address =
                    ea.wrapping_add((u64::from(e) * u64::from(nregs) + u64::from(r)) * stride);
                write_value(mem, address, mbytes as u8, state.zr(reg(r)).lane(msize, e))?;
            }
        }
    } else {
        let mut staged = [ZReg::ZERO; 4];
        for e in 0..count {
            if !active(p, msize, e) {
                continue;
            }
            for r in 0..nregs {
                let address =
                    ea.wrapping_add((u64::from(e) * u64::from(nregs) + u64::from(r)) * stride);
                let value = read_value(mem, address, mbytes as u8)?;
                staged[r as usize].set_lane(msize, e, value);
            }
        }
        for r in 0..nregs {
            state.set_zr(reg(r), staged[r as usize]);
        }
    }
    Ok(())
}

/// `SDOT/UDOT Zda.S, Zn.H, Zm.H` (FEAT_SVE2p1): two-way halfword dot product. The
/// indexed form selects a two-halfword group relative to each 128-bit segment.
fn exec_sve2p1_dot(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    kind: SveDotKind,
    index: Option<u8>,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = state.zr(zda);
    for e in 0..elements(state, SveSize::S) {
        let base = if let Some(index) = index {
            let segment = e - e % 4;
            2 * segment + 2 * u32::from(index)
        } else {
            2 * e
        };
        let mut sum = dst.lane(SveSize::S, e) as u32;
        for i in 0..2 {
            let (x, y) = (a.lane(SveSize::H, base + i), b.lane(SveSize::H, base + i));
            let product = if kind == SveDotKind::Unsigned {
                u32::from(x as u16) * u32::from(y as u16)
            } else {
                (i64::from(x as u16 as i16) * i64::from(y as u16 as i16)) as u32
            };
            sum = sum.wrapping_add(product);
        }
        dst.set_lane(SveSize::S, e, u64::from(sum));
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// `LD1W/LD1D` and `ST1W/ST1D` with a 128-bit destination element (FEAT_SVE2p1).
#[allow(clippy::too_many_arguments)]
fn exec_ldst_quad_element(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    rn: Reg,
    msize: SveSize,
    addr: SveAddr,
    store: bool,
) -> Result<(), Trap> {
    let base = state.xr_sp(rn);
    // The immediate counts whole transfers: one msize element per 128-bit container.
    let ea = match addr {
        SveAddr::MulVl(imm) => base
            .wrapping_add_signed(i64::from(imm) * i64::from(state.vl_bits() / 128 * msize.bytes())),
        SveAddr::Scalar { rm } => base.wrapping_add(state.xr(rm).wrapping_shl(msize.log2_bytes())),
    };
    let mask = state.pred(pg);
    let elements = state.vl_bits() / 128;
    let mbytes = msize.bytes();
    if store {
        let mut probe = [0u8; 8];
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            let address = ea.wrapping_add(u64::from(e) * 16);
            mem.read(address, &mut probe[..mbytes as usize])
                .map_err(|error| crate::mem_trap(address, error))?;
        }
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            let address = ea.wrapping_add(u64::from(e) * 16);
            write_value(
                mem,
                address,
                mbytes as u8,
                state.zr(zt).words[(e * 2) as usize],
            )?;
        }
    } else {
        let mut dst = ZReg::ZERO;
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            let address = ea.wrapping_add(u64::from(e) * 16);
            let value = read_value(mem, address, mbytes as u8)?;
            dst.words[(e * 2) as usize] = value;
        }
        state.set_zr(zt, dst);
    }
    Ok(())
}

/// `LD1Q/ST1Q` (FEAT_SVE2p1): a per-lane 128-bit gather/scatter from the vector of
/// 64-bit addresses in `Zn` plus the scalar offset `Xm`.
fn exec_ldst_gather_q(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    zn: Reg,
    rm: Reg,
    store: bool,
) -> Result<(), Trap> {
    let mask = state.pred(pg);
    let elements = state.vl_bits() / 128;
    let offset = state.xr(rm);
    let addresses = state.zr(zn);
    if store {
        let mut probe = [0u8; 16];
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            let address = addresses.lane(SveSize::D, e).wrapping_add(offset);
            mem.read(address, &mut probe)
                .map_err(|error| crate::mem_trap(address, error))?;
        }
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            let address = addresses.lane(SveSize::D, e).wrapping_add(offset);
            let z = state.zr(zt);
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&z.words[(e * 2) as usize].to_le_bytes());
            bytes[8..].copy_from_slice(&z.words[(e * 2 + 1) as usize].to_le_bytes());
            mem.write(address, &bytes)
                .map_err(|error| crate::mem_trap(address, error))?;
        }
    } else {
        let mut dst = ZReg::ZERO;
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            let address = addresses.lane(SveSize::D, e).wrapping_add(offset);
            let mut bytes = [0u8; 16];
            mem.read(address, &mut bytes)
                .map_err(|error| crate::mem_trap(address, error))?;
            let mut low = [0u8; 8];
            let mut high = [0u8; 8];
            low.copy_from_slice(&bytes[..8]);
            high.copy_from_slice(&bytes[8..]);
            dst.words[(e * 2) as usize] = u64::from_le_bytes(low);
            dst.words[(e * 2 + 1) as usize] = u64::from_le_bytes(high);
        }
        state.set_zr(zt, dst);
    }
    Ok(())
}

/// `LD1B/H/W/D` and `ST1B/H/W/D` with two or four consecutive registers
/// (FEAT_SVE2p1). The predicate-as-counter expands over `nregs * VL` bits and the
/// accesses are contiguous: register-major within each element position.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn exec_ldst_consecutive(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pn: Reg,
    rn: Reg,
    msize: SveSize,
    nregs: u8,
    stride: u8,
    nontemporal: bool,
    addr: SveAddr,
    store: bool,
) -> Result<(), Trap> {
    // The consecutive groups are shared with FEAT_SVE2p1 (CheckSVEEnabled); the strided
    // groups are FEAT_SME2 only and are checked for streaming mode by the caller.
    let _ = nontemporal;
    let base = state.xr_sp(rn);
    let nregs = nregs.clamp(2, 4);
    let mbytes = msize.bytes();
    let ea = match addr {
        SveAddr::MulVl(imm) => base
            .wrapping_add_signed(i64::from(imm) * i64::from(nregs) * i64::from(state.vl_bytes())),
        SveAddr::Scalar { rm } => base.wrapping_add(state.xr(rm).wrapping_shl(msize.log2_bytes())),
    };
    let counter = decode_counter(
        state.pred(pn).low_u32() as u16,
        state.vl_bits(),
        msize.log2_bytes(),
    );
    let elements = elements(state, msize);
    let reg = |r: u8| -> Reg { (zt + r * stride) % 32 };

    if store {
        let mut probe = [0u8; 8];
        for r in 0..nregs {
            for e in 0..elements {
                if !counter_active(counter, u32::from(r) * elements + e) {
                    continue;
                }
                let address = ea.wrapping_add(
                    (u64::from(r) * u64::from(elements) + u64::from(e)) * u64::from(mbytes),
                );
                mem.read(address, &mut probe[..mbytes as usize])
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
        for r in 0..nregs {
            for e in 0..elements {
                if !counter_active(counter, u32::from(r) * elements + e) {
                    continue;
                }
                let address = ea.wrapping_add(
                    (u64::from(r) * u64::from(elements) + u64::from(e)) * u64::from(mbytes),
                );
                write_value(mem, address, mbytes as u8, state.zr(reg(r)).lane(msize, e))?;
            }
        }
    } else {
        let mut staged = [ZReg::ZERO; 4];
        for r in 0..u32::from(nregs) {
            for e in 0..elements {
                if !counter_active(counter, r * elements + e) {
                    continue;
                }
                let address = ea.wrapping_add(
                    (u64::from(r) * u64::from(elements) + u64::from(e)) * u64::from(mbytes),
                );
                let value = read_value(mem, address, mbytes as u8)?;
                staged[r as usize].set_lane(msize, e, value);
            }
        }
        for r in 0..u32::from(nregs) {
            state.set_zr(reg(r as u8), staged[r as usize]);
        }
    }
    Ok(())
}

/// `LD2Q/LD3Q/LD4Q` and `ST2Q/ST3Q/ST4Q` (FEAT_SVE2p1): 128-bit-element structure
/// accesses. Each register is transferred as VL/8 bytes of 16-byte lanes; the register
/// list wraps modulo 32 and the immediate is in units of `nregs * VL` bytes.
#[allow(clippy::too_many_arguments)]
fn exec_ldst_quad(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    rn: Reg,
    nregs: u8,
    addr: SveAddr,
    store: bool,
) -> Result<(), Trap> {
    let base = state.xr_sp(rn);
    let nregs = nregs.clamp(2, 4);
    let ea = match addr {
        SveAddr::MulVl(imm) => base
            .wrapping_add_signed(i64::from(imm) * i64::from(nregs) * i64::from(state.vl_bytes())),
        SveAddr::Scalar { rm } => base.wrapping_add(state.xr(rm).wrapping_shl(4)),
    };
    let mask = state.pred(pg);
    let elements = state.vl_bits() / 128;
    let reg = |r: u8| -> Reg { (zt + r) % 32 };

    if store {
        let mut probe = [0u8; 16];
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            for r in 0..u32::from(nregs) {
                let address =
                    ea.wrapping_add((u64::from(e) * u64::from(nregs) + u64::from(r)) * 16);
                mem.read(address, &mut probe)
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            for r in 0..u32::from(nregs) {
                let address =
                    ea.wrapping_add((u64::from(e) * u64::from(nregs) + u64::from(r)) * 16);
                let words = state.zr(reg(r as u8));
                let low = words.words[(e * 2) as usize].to_le_bytes();
                let high = words.words[(e * 2 + 1) as usize].to_le_bytes();
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&low);
                bytes[8..].copy_from_slice(&high);
                mem.write(address, &bytes)
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
    } else {
        let mut staged = [ZReg::ZERO; 4];
        for e in 0..elements {
            if !mask.bit(e * 16) {
                continue;
            }
            for r in 0..u32::from(nregs) {
                let address =
                    ea.wrapping_add((u64::from(e) * u64::from(nregs) + u64::from(r)) * 16);
                let mut bytes = [0u8; 16];
                mem.read(address, &mut bytes)
                    .map_err(|error| crate::mem_trap(address, error))?;
                let mut low = [0u8; 8];
                let mut high = [0u8; 8];
                low.copy_from_slice(&bytes[..8]);
                high.copy_from_slice(&bytes[8..]);
                staged[r as usize].words[(e * 2) as usize] = u64::from_le_bytes(low);
                staged[r as usize].words[(e * 2 + 1) as usize] = u64::from_le_bytes(high);
            }
        }
        for r in 0..nregs {
            state.set_zr(reg(r), staged[r as usize]);
        }
    }
    Ok(())
}

/// Gather/scatter LD1*/ST1* with a vector index.
#[allow(clippy::too_many_arguments)]
fn exec_gather(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    rn: Reg,
    zm: Reg,
    msize: SveSize,
    esize: SveSize,
    store: bool,
    signed: bool,
    index_signed: bool,
) -> Result<(), Trap> {
    let base = state.xr_sp(rn);
    let index = state.zr(zm);
    let p = state.pred(pg);
    let count = elements(state, esize);
    let mbytes = msize.bytes() as u8;

    let offset = |raw: u64| -> u64 {
        if esize == SveSize::S {
            if index_signed {
                rox_sem::sign_extend(raw & 0xffff_ffff, 32)
            } else {
                raw & 0xffff_ffff
            }
        } else {
            raw
        }
    };
    let address = |e: u32| base.wrapping_add(offset(index.lane(esize, e)));

    if store {
        let src = state.zr(zt);
        let mut probe = [0u8; 8];
        for e in 0..count {
            if active(p, esize, e) {
                let a = address(e);
                mem.read(a, &mut probe[..mbytes as usize])
                    .map_err(|error| crate::mem_trap(a, error))?;
            }
        }
        for e in 0..count {
            if active(p, esize, e) {
                write_value(mem, address(e), mbytes, src.lane(esize, e))?;
            }
        }
    } else {
        let mut dst = ZReg::ZERO;
        for e in 0..count {
            if !active(p, esize, e) {
                continue;
            }
            let a = address(e);
            let value = read_value(mem, a, mbytes)?;
            let value = if signed {
                rox_sem::sign_extend(value, msize.bits())
            } else {
                value
            };
            dst.set_lane(esize, e, value);
        }
        state.set_zr(zt, dst);
    }
    Ok(())
}

/// LDFF1* (first-fault) and LDNF1* (non-fault) contiguous loads.
#[allow(clippy::too_many_arguments)]
fn exec_ldff(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    rn: Reg,
    rm: Reg,
    imm: i8,
    msize: SveSize,
    esize: SveSize,
    signed: bool,
    first_fault: bool,
) -> Result<(), Trap> {
    let base = state.xr_sp(rn);
    let mbytes = msize.bytes();
    let start = if first_fault {
        base.wrapping_add(state.xr(rm).wrapping_mul(u64::from(mbytes)))
    } else {
        base.wrapping_add_signed(i64::from(imm) * i64::from(state.vl_bytes()))
    };
    let p = state.pred(pg);
    let count = elements(state, esize);
    let mut dst = ZReg::ZERO;
    let mut ffr = state.ffr_pred();
    let mut faulted = false;
    let mut first_active = true;
    for e in 0..count {
        let address = start.wrapping_add(u64::from(e) * u64::from(mbytes));
        let mut data = [0u8; 8];
        let mut loaded = false;
        if active(p, esize, e) {
            if first_fault && first_active {
                // Up to and including the first active element the architecture performs a
                // normal access: a fault is a real translation fault.
                first_active = false;
                mem.read(address, &mut data[..mbytes as usize])
                    .map_err(|error| crate::mem_trap(address, error))?;
                loaded = true;
            } else {
                loaded = mem.read(address, &mut data[..mbytes as usize]).is_ok();
                if !loaded {
                    faulted = true;
                }
            }
        }
        if faulted {
            ffr.set_bit(pred_index(esize, e), false);
        }
        if loaded {
            let mut word = [0u8; 8];
            word[..mbytes as usize].copy_from_slice(&data[..mbytes as usize]);
            let value = u64::from_le_bytes(word);
            let value = if signed {
                rox_sem::sign_extend(value, msize.bits())
            } else {
                value
            };
            dst.set_lane(esize, e, value);
        }
    }
    state.set_ffr_pred(ffr);
    state.set_zr(zt, dst);
    Ok(())
}
// ---------------------------------------------------------------- floating point
//
// Every SVE floating-point lane goes through rox-softfloat, so the rounding mode (FPCR.RMode),
// flush-to-zero (FPCR.FZ) and default-NaN (FPCR.DN) behaviour is the same one the scalar FP and
// AdvSIMD paths use. Each lane returns the exception flags it raised and they are OR-ed into
// the architectural FPSR at the AArch64 bit positions. QC is never set by a floating-point
// operation; only the saturating integer families touch it.

/// SVE's environment view: the same FPCR decoding the scalar path uses.
#[inline]
pub(crate) fn fp_env(state: &CpuState) -> FpEnv {
    crate::fp_env(state)
}

#[inline]
pub(crate) fn fp_flags(state: &mut CpuState, flags: FpFlags) {
    crate::fpsr_insert(state, flags);
}

/// FPNeg on one element: a pure sign-bit flip that raises nothing and leaves NaN payloads
/// untouched.
#[inline]
fn fp_neg_bits(size: SveSize, bits: u64) -> u64 {
    let sign = match size {
        SveSize::D => 1u64 << 63,
        SveSize::H => 1u64 << 15,
        _ => 1u64 << 31,
    };
    bits ^ sign
}

/// The 16-bit half-precision view of an element.
#[inline]
fn fp16(bits: u64) -> F16 {
    F16::from_bits(bits as u16)
}

/// FADD on raw element bits, used by the complex FCADD pairs.
#[inline]
fn fp_add_bits(size: SveSize, a: u64, b: u64, env: FpEnv) -> (u64, FpFlags) {
    fp_binary_lane(size, a, b, SveFpBinaryOp::Add, env)
}

/// FMA on raw element bits: round(a * b + c) with a single rounding error. Used by FCMLA,
/// whose pseudocode spells the accumulator as the fused addend.
#[inline]
fn fp_fma3_bits(size: SveSize, a: u64, b: u64, c: u64, env: FpEnv) -> (u64, FpFlags) {
    match size {
        SveSize::D => {
            let (r, flags) = F64::from_bits(a).fma(F64::from_bits(b), F64::from_bits(c), env);
            (r.to_bits(), flags)
        }
        SveSize::H => {
            let (r, flags) = fp16(a).fma(fp16(b), fp16(c), env);
            (u64::from(r.to_bits()), flags)
        }
        _ => {
            let (r, flags) = F32::from_bits(a as u32).fma(
                F32::from_bits(b as u32),
                F32::from_bits(c as u32),
                env,
            );
            (u64::from(r.to_bits()), flags)
        }
    }
}

/// FABD: the absolute difference, Abs(a - b) with a single rounding.
///
/// The subtraction supplies all of the NaN and infinity behaviour: a quiet NaN propagates its
/// payload, a signalling NaN is quieted and raises Invalid Operation, and inf - inf produces the
/// default NaN. Only the sign of the result is discarded.
fn fp_abd_lane(size: SveSize, a: u64, b: u64, env: FpEnv) -> (u64, FpFlags) {
    match size {
        SveSize::D => {
            let (r, flags) = F64::from_bits(a).sub(F64::from_bits(b), env);
            (r.abs().to_bits(), flags)
        }
        SveSize::H => {
            let (r, flags) = fp16(a).sub(fp16(b), env);
            (u64::from(r.abs().to_bits()), flags)
        }
        _ => {
            let (r, flags) = F32::from_bits(a as u32).sub(F32::from_bits(b as u32), env);
            (u64::from(r.abs().to_bits()), flags)
        }
    }
}

/// One SVE floating-point binary operation on raw element bits.
pub(crate) fn fp_binary_lane(
    size: SveSize,
    a: u64,
    b: u64,
    op: SveFpBinaryOp,
    env: FpEnv,
) -> (u64, FpFlags) {
    if matches!(op, SveFpBinaryOp::Abd) {
        return fp_abd_lane(size, a, b, env);
    }
    if matches!(op, SveFpBinaryOp::AbsMax | SveFpBinaryOp::AbsMin) {
        return fp_abs_minmax_lane(size, a, b, env, op == SveFpBinaryOp::AbsMax);
    }
    match op {
        SveFpBinaryOp::SubR => return fp_binary_lane(size, b, a, SveFpBinaryOp::Sub, env),
        SveFpBinaryOp::DivR => return fp_binary_lane(size, b, a, SveFpBinaryOp::Div, env),
        _ => {}
    }
    match size {
        SveSize::D => {
            let (x, y) = (F64::from_bits(a), F64::from_bits(b));
            let (r, flags) = match op {
                SveFpBinaryOp::Add => x.add(y, env),
                SveFpBinaryOp::Sub => x.sub(y, env),
                SveFpBinaryOp::Mul => x.mul(y, env),
                SveFpBinaryOp::Div => x.div(y, env),
                SveFpBinaryOp::Max => x.max(y, env),
                SveFpBinaryOp::Min => x.min(y, env),
                SveFpBinaryOp::MaxNm => x.maxnum(y, env),
                SveFpBinaryOp::MinNm => x.minnum(y, env),
                SveFpBinaryOp::Mulx => crate::fmulx64(x, y, env),
                SveFpBinaryOp::Abd
                | SveFpBinaryOp::AbsMax
                | SveFpBinaryOp::AbsMin
                | SveFpBinaryOp::SubR
                | SveFpBinaryOp::DivR => unreachable!(),
            };
            (r.to_bits(), flags)
        }
        SveSize::H => {
            let (x, y) = (fp16(a), fp16(b));
            let (r, flags) = match op {
                SveFpBinaryOp::Add => x.add(y, env),
                SveFpBinaryOp::Sub => x.sub(y, env),
                SveFpBinaryOp::Mul => x.mul(y, env),
                SveFpBinaryOp::Div => x.div(y, env),
                SveFpBinaryOp::Max => x.max(y, env),
                SveFpBinaryOp::Min => x.min(y, env),
                SveFpBinaryOp::MaxNm => x.maxnum(y, env),
                SveFpBinaryOp::MinNm => x.minnum(y, env),
                SveFpBinaryOp::Mulx => crate::simd_fp::fmulx16(x, y, env),
                SveFpBinaryOp::Abd
                | SveFpBinaryOp::AbsMax
                | SveFpBinaryOp::AbsMin
                | SveFpBinaryOp::SubR
                | SveFpBinaryOp::DivR => unreachable!(),
            };
            (u64::from(r.to_bits()), flags)
        }
        _ => {
            let (x, y) = (F32::from_bits(a as u32), F32::from_bits(b as u32));
            let (r, flags) = match op {
                SveFpBinaryOp::Add => x.add(y, env),
                SveFpBinaryOp::Sub => x.sub(y, env),
                SveFpBinaryOp::Mul => x.mul(y, env),
                SveFpBinaryOp::Div => x.div(y, env),
                SveFpBinaryOp::Max => x.max(y, env),
                SveFpBinaryOp::Min => x.min(y, env),
                SveFpBinaryOp::MaxNm => x.maxnum(y, env),
                SveFpBinaryOp::MinNm => x.minnum(y, env),
                SveFpBinaryOp::Mulx => crate::fmulx32(x, y, env),
                SveFpBinaryOp::Abd
                | SveFpBinaryOp::AbsMax
                | SveFpBinaryOp::AbsMin
                | SveFpBinaryOp::SubR
                | SveFpBinaryOp::DivR => unreachable!(),
            };
            (u64::from(r.to_bits()), flags)
        }
    }
}

/// `FAMAX`/`FAMIN` on one element: `FPAbsMax`/`FPAbsMin` from the Arm pseudocode.
///
/// The operands are compared by absolute value and the winning *absolute* value is the
/// result, so the sign bit is always clear. FPCR.{FZ,FZ16} are ignored for this pair of
/// instructions (denormals are never flushed and never raise IDC), and no rounding happens.
/// NaN handling is FPProcessNaNs: a signalling NaN wins over a quiet NaN and over the other
/// operand (raising Invalid Operation after being quieted), a lone quiet NaN is propagated,
/// and FPCR.DN replaces either with the positive default NaN.
fn fp_abs_minmax_lane(size: SveSize, a: u64, b: u64, env: FpEnv, is_max: bool) -> (u64, FpFlags) {
    let env = env.flushing(false).flushing16(false);

    macro_rules! lane {
        ($ty:ty, $bits:ty, $sign:expr, $quiet:expr) => {{
            let x = <$ty>::from_bits(a as $bits);
            let y = <$ty>::from_bits(b as $bits);
            let x_abs = x.to_bits() & !($sign as $bits);
            let y_abs = y.to_bits() & !($sign as $bits);
            let mut flags = FpFlags::empty();
            if x.is_nan() || y.is_nan() {
                let (nan_bits, signaling) = if x.is_signaling_nan() {
                    (x.to_bits(), true)
                } else if y.is_signaling_nan() {
                    (y.to_bits(), true)
                } else if x.is_quiet_nan() {
                    (x.to_bits(), false)
                } else {
                    (y.to_bits(), false)
                };
                if signaling {
                    flags |= FpFlags::IOC;
                }
                if env.dn {
                    return (<$ty>::DEFAULT_NAN.to_bits() as u64, flags);
                }
                let bits = if signaling {
                    nan_bits | ($quiet as $bits)
                } else {
                    nan_bits
                };
                return (bits as u64, flags);
            }
            let take_first = if is_max { x_abs > y_abs } else { x_abs < y_abs };
            let bits = if take_first { x_abs } else { y_abs };
            (bits as u64, flags)
        }};
    }

    match size {
        SveSize::D => lane!(F64, u64, 1u64 << 63, 1u64 << 51),
        SveSize::H => lane!(F16, u16, 1u16 << 15, 1u16 << 9),
        _ => lane!(F32, u32, 1u32 << 31, 1u32 << 22),
    }
}

/// One SVE floating-point unary operation on raw element bits. The conversions interpret the
/// input and the result in the element size named by size.
/// SCVTF/UCVTF with an independently encoded source width: sign- or zero-extend the source
/// element, then run one integer-to-floating-point rounding into the destination format.
fn int_to_fp(dst: SveSize, src: SveSize, raw: u64, unsigned: bool, env: FpEnv) -> (u64, FpFlags) {
    let width = src.bits();
    let signed = match width {
        8 => i64::from(raw as u8 as i8),
        16 => i64::from(raw as u16 as i16),
        32 => i64::from(raw as u32 as i32),
        _ => raw as i64,
    };
    let zero_extended = match width {
        8 => u64::from(raw as u8),
        16 => u64::from(raw as u16),
        32 => u64::from(raw as u32),
        _ => raw,
    };
    match dst {
        SveSize::H => {
            let (r, f) = if unsigned {
                F16::from_u64(zero_extended, env)
            } else {
                F16::from_i64(signed, env)
            };
            (u64::from(r.to_bits()), f)
        }
        SveSize::S => {
            let (r, f) = if unsigned {
                F32::from_u64(zero_extended, env)
            } else {
                F32::from_i64(signed, env)
            };
            (u64::from(r.to_bits()), f)
        }
        SveSize::D => {
            let (r, f) = if unsigned {
                F64::from_u64(zero_extended, env)
            } else {
                F64::from_i64(signed, env)
            };
            (r.to_bits(), f)
        }
        SveSize::B => unreachable!("no byte floating-point destination"),
    }
}

/// The FPCR-aware format parameters used by FPClampScale: (exponent bits, fraction bits).
fn fp_format(size: SveSize) -> (u32, u32) {
    match size {
        SveSize::D => (11, 52),
        SveSize::S => (8, 23),
        _ => (5, 10),
    }
}

/// FPClampScale: clamp the integer scale so the scaled result stays inside the format's
/// representable exponent range.
fn fp_clamp_scale(size: SveSize, raw: u64, scale_in: i64) -> i64 {
    let (exp_bits, frac_bits) = fp_format(size);
    let emax = (1i64 << exp_bits) - 1;
    let exp = ((raw >> frac_bits) & ((1u64 << exp_bits) - 1)) as i64;
    let min_scale = -i64::from(frac_bits + 1);
    let max_scale = emax + i64::from(frac_bits + 1);
    (min_scale - exp).max((max_scale - exp).min(scale_in))
}

/// One FPScale operation: scale the destination element by 2^scale with a single
/// rounding. Chunked power-of-two multiplications stay exact for normal results, which
/// keeps the last step the only one that can round (or flush) the result.
fn fp_scale_lane(size: SveSize, raw: u64, scale_in: i64, env: FpEnv) -> (u64, FpFlags) {
    let (exp_bits, frac_bits) = fp_format(size);
    let exp_all = (1u64 << exp_bits) - 1;
    let exp_field = (raw >> frac_bits) & exp_all;
    let frac = raw & ((1u64 << frac_bits) - 1);
    let quiet = 1u64 << (frac_bits - 1);
    if exp_field == exp_all && frac != 0 {
        let mut flags = FpFlags::empty();
        if raw & quiet == 0 {
            flags |= FpFlags::IOC;
        }
        if env.dn {
            let nan = match size {
                SveSize::D => F64::DEFAULT_NAN.to_bits(),
                SveSize::S => u64::from(F32::DEFAULT_NAN.to_bits()),
                _ => u64::from(F16::DEFAULT_NAN.to_bits()),
            };
            return (nan, flags);
        }
        return (raw | quiet, flags);
    }
    if exp_field == exp_all {
        return (raw, FpFlags::empty());
    }
    if exp_field == 0 && frac == 0 {
        return (raw, FpFlags::empty());
    }
    let scale = fp_clamp_scale(size, raw, scale_in);
    match size {
        SveSize::D => {
            let mut value = F64::from_bits(raw);
            let mut flags = FpFlags::empty();
            let mut k = scale;
            while k > 0 {
                let step = k.min(1023);
                let (r, f) = value.mul(F64::from_bits(((step + 1023) as u64) << 52), env);
                value = r;
                flags |= f;
                k -= step;
            }
            while k < 0 {
                let step = k.max(-1022);
                let (r, f) = value.mul(F64::from_bits(((step + 1023) as u64) << 52), env);
                value = r;
                flags |= f;
                k -= step;
            }
            (value.to_bits(), flags)
        }
        SveSize::S => {
            let (wide, mut flags) = F32::from_bits(raw as u32).to_f64(env);
            let factor = f64::from_bits(((scale + 1023) as u64) << 52);
            let scaled = wide.to_primitive() * factor;
            let (r, f) = F32::from_f64(F64::from_bits(scaled.to_bits()), env);
            flags |= f;
            (u64::from(r.to_bits()), flags)
        }
        _ => {
            let (wide, mut flags) = F16::from_bits(raw as u16).to_f64(env);
            let factor = f64::from_bits(((scale + 1023) as u64) << 52);
            let scaled = wide.to_primitive() * factor;
            let (r, f) = F16::from_f64(F64::from_bits(scaled.to_bits()), env);
            flags |= f;
            (u64::from(r.to_bits()), flags)
        }
    }
}

/// `FSCALE Zdn.T, Pg/M, Zdn.T, Zm.T`: destructive predicated scaling, merging inactive
/// elements.
fn exec_fp_scale(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let scales = state.zr(zm);
    let mut dst = state.zr(zdn);
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let scale = signed_lane(scales.lane(size, e), size) as i64;
        let (value, raised) = fp_scale_lane(size, dst.lane(size, e), scale, env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// FRECPX: copy the sign, invert the exponent field and zero the fraction. A zero exponent
/// (zero or denormal) becomes the largest exponent (one less than infinity); a NaN goes
/// through FPProcessNaN via a self-add.
fn frecpx_lane(size: SveSize, a: u64, env: FpEnv) -> (u64, FpFlags) {
    let (ebits, fbits) = match size {
        SveSize::H => (5u32, 10u32),
        SveSize::S => (8, 23),
        _ => (11, 52),
    };
    // FPRecipExponent applies the format's flush-to-zero control to its source before it
    // derives the exponent, which is what raises IDC for a denormal input. The flushed zero
    // has the same zero exponent field as the denormal, so only the flag changes here.
    let mut flags = FpFlags::empty();
    let a = match size {
        SveSize::H => u64::from(crate::flush_fp16(fp16(a), env.fz16, &mut flags).to_bits()),
        SveSize::S => {
            u64::from(crate::flush_fp32(F32::from_bits(a as u32), env.fz, &mut flags).to_bits())
        }
        _ => crate::flush_fp64(F64::from_bits(a), env.fz, &mut flags).to_bits(),
    };
    let exp_mask = (1u64 << ebits) - 1;
    let frac_mask = (1u64 << fbits) - 1;
    let sign = a & (1u64 << (ebits + fbits));
    let exp = (a >> fbits) & exp_mask;
    if exp == exp_mask && a & frac_mask != 0 {
        return match size {
            SveSize::H => {
                let (r, f) = fp16(a).add(fp16(a), env);
                (u64::from(r.to_bits()), flags.union(f))
            }
            SveSize::S => {
                let v = F32::from_bits(a as u32);
                let (r, f) = v.add(v, env);
                (u64::from(r.to_bits()), flags.union(f))
            }
            _ => {
                let v = F64::from_bits(a);
                let (r, f) = v.add(v, env);
                (r.to_bits(), flags.union(f))
            }
        };
    }
    let new_exp = if exp == 0 {
        exp_mask - 1
    } else {
        !exp & exp_mask
    };
    (sign | (new_exp << fbits), flags)
}

/// One FP-to-integer conversion with independently encoded source and destination widths.
///
/// The result is sign- or zero-extended to 64 bits so the caller can truncate it into the
/// architectural container (Extend{esize}(res, unsigned) in the pseudocode). Saturation of
/// out-of-range values and the Invalid Operation flag come from the softfloat conversion.
fn fp_to_int_lane(
    dst: SveSize,
    src: SveSize,
    raw: u64,
    unsigned: bool,
    env: FpEnv,
) -> (u64, FpFlags) {
    match src {
        SveSize::H => {
            let value = fp16(raw);
            match (dst, unsigned) {
                (SveSize::H, false) => {
                    let (r, f) = value.to_i16(IntRound::TowardZero, env);
                    (r as i64 as u64, f)
                }
                (SveSize::H, true) => {
                    let (r, f) = value.to_u16(IntRound::TowardZero, env);
                    (u64::from(r), f)
                }
                (SveSize::S, false) => {
                    let (r, f) = value.to_i32(IntRound::TowardZero, env);
                    (r as i64 as u64, f)
                }
                (SveSize::S, true) => {
                    let (r, f) = value.to_u32(IntRound::TowardZero, env);
                    (u64::from(r), f)
                }
                (SveSize::D, false) => {
                    let (r, f) = value.to_i64(IntRound::TowardZero, env);
                    (r as u64, f)
                }
                (SveSize::D, true) => {
                    let (r, f) = value.to_u64(IntRound::TowardZero, env);
                    (r, f)
                }
                _ => unreachable!(),
            }
        }
        SveSize::S => {
            let value = F32::from_bits(raw as u32);
            match (dst, unsigned) {
                (SveSize::H, false) => {
                    let (r, f) = value.to_i16(IntRound::TowardZero, env);
                    (r as i64 as u64, f)
                }
                (SveSize::H, true) => {
                    let (r, f) = value.to_u16(IntRound::TowardZero, env);
                    (u64::from(r), f)
                }
                (SveSize::S, false) => {
                    let (r, f) = value.to_i32(IntRound::TowardZero, env);
                    (r as i64 as u64, f)
                }
                (SveSize::S, true) => {
                    let (r, f) = value.to_u32(IntRound::TowardZero, env);
                    (u64::from(r), f)
                }
                (SveSize::D, false) => {
                    let (r, f) = value.to_i64(IntRound::TowardZero, env);
                    (r as u64, f)
                }
                (SveSize::D, true) => {
                    let (r, f) = value.to_u64(IntRound::TowardZero, env);
                    (r, f)
                }
                _ => unreachable!(),
            }
        }
        SveSize::B | SveSize::D => {
            let value = F64::from_bits(raw);
            match (dst, unsigned) {
                (SveSize::H, false) => {
                    let (r, f) = value.to_i16(IntRound::TowardZero, env);
                    (r as i64 as u64, f)
                }
                (SveSize::H, true) => {
                    let (r, f) = value.to_u16(IntRound::TowardZero, env);
                    (u64::from(r), f)
                }
                (SveSize::S, false) => {
                    let (r, f) = value.to_i32(IntRound::TowardZero, env);
                    (r as i64 as u64, f)
                }
                (SveSize::S, true) => {
                    let (r, f) = value.to_u32(IntRound::TowardZero, env);
                    (u64::from(r), f)
                }
                (SveSize::D, false) => {
                    let (r, f) = value.to_i64(IntRound::TowardZero, env);
                    (r as u64, f)
                }
                (SveSize::D, true) => {
                    let (r, f) = value.to_u64(IntRound::TowardZero, env);
                    (r, f)
                }
                _ => unreachable!(),
            }
        }
    }
}

fn fp_unary_lane(size: SveSize, a: u64, op: SveFpUnaryOp, env: FpEnv) -> (u64, FpFlags) {
    // FABS and FNEG are pure bit operations.
    if op == SveFpUnaryOp::Abs {
        let mask = match size {
            SveSize::D => !(1u64 << 63),
            SveSize::H => !(1u64 << 15),
            _ => !(1u64 << 31),
        };
        return (a & mask, FpFlags::empty());
    }
    if op == SveFpUnaryOp::Neg {
        return (fp_neg_bits(size, a), FpFlags::empty());
    }
    if op == SveFpUnaryOp::Recpx {
        return frecpx_lane(size, a, env);
    }
    // Conversions interpret their operands at fixed widths, so they do not consult the
    // encoded element size.
    match op {
        SveFpUnaryOp::CvtSFromD => {
            let (r, flags) = F64::from_bits(a).to_f32(env);
            return (u64::from(r.to_bits()), flags);
        }
        SveFpUnaryOp::CvtDFromS => {
            let (r, flags) = F32::from_bits(a as u32).to_f64(env);
            return (r.to_bits(), flags);
        }
        SveFpUnaryOp::CvtHFromS | SveFpUnaryOp::CvtNtH => {
            let (r, flags) = F32::from_bits(a as u32).to_f16(env);
            return (u64::from(r.to_bits()), flags);
        }
        SveFpUnaryOp::CvtSFromH | SveFpUnaryOp::CvtLtS => {
            let (r, flags) = fp16(a).to_f32(env);
            return (u64::from(r.to_bits()), flags);
        }
        SveFpUnaryOp::CvtHFromD => {
            let (r, flags) = F64::from_bits(a).to_f16(env);
            return (u64::from(r.to_bits()), flags);
        }
        SveFpUnaryOp::CvtDFromH => {
            let (r, flags) = fp16(a).to_f64(env);
            return (r.to_bits(), flags);
        }
        SveFpUnaryOp::Bfcvt | SveFpUnaryOp::Bfcvtnt => {
            let (r, flags) = F32::from_bits(a as u32).to_bf16(env);
            return (u64::from(r), flags);
        }
        SveFpUnaryOp::CvtNtS => {
            let (r, flags) = F64::from_bits(a).to_f32(env);
            return (u64::from(r.to_bits()), flags);
        }
        SveFpUnaryOp::CvtLtD => {
            let (r, flags) = F32::from_bits(a as u32).to_f64(env);
            return (r.to_bits(), flags);
        }
        SveFpUnaryOp::CvtX | SveFpUnaryOp::CvtXnt => {
            let (r, flags) = F64::from_bits(a).to_f32_odd(env);
            return (u64::from(r.to_bits()), flags);
        }
        _ => {}
    }
    match size {
        SveSize::D => {
            let value = F64::from_bits(a);
            match op {
                SveFpUnaryOp::Sqrt => {
                    let (r, f) = value.sqrt(env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::RintN => {
                    let (r, f) = value.frintn(env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::RintP => {
                    let (r, f) = value.frintp(env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::RintM => {
                    let (r, f) = value.frintm(env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::RintZ => {
                    let (r, f) = value.frintz(env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::RintA => {
                    let (r, f) = value.frinta(env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::RintX => {
                    let (r, f) = value.frintx(env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::RintI => {
                    // FRINTI rounds with FPCR.RMode but is the exact variant: it must not
                    // raise Inexact (FRINTX is the one that does).
                    let (r, f) = value.round_to_integral(IntRound::from(env.rm), false, env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::CvtZs => {
                    let (r, f) = value.to_i64(IntRound::TowardZero, env);
                    (r as u64, f)
                }
                SveFpUnaryOp::CvtZu => {
                    let (r, f) = value.to_u64(IntRound::TowardZero, env);
                    (r, f)
                }
                SveFpUnaryOp::Scvtf => {
                    let (r, f) = F64::from_i64(a as i64, env);
                    (r.to_bits(), f)
                }
                SveFpUnaryOp::Ucvtf => {
                    let (r, f) = F64::from_u64(a, env);
                    (r.to_bits(), f)
                }
                _ => unreachable!(),
            }
        }
        SveSize::H => {
            let value = fp16(a);
            match op {
                SveFpUnaryOp::Sqrt => {
                    let (r, f) = value.sqrt(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintN => {
                    let (r, f) = value.frintn(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintP => {
                    let (r, f) = value.frintp(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintM => {
                    let (r, f) = value.frintm(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintZ => {
                    let (r, f) = value.frintz(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintA => {
                    let (r, f) = value.frinta(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintX => {
                    let (r, f) = value.frintx(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintI => {
                    // FRINTI is the exact round-to-integral variant: no Inexact.
                    let (r, f) = value.round_to_integral(IntRound::from(env.rm), false, env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::CvtZs => {
                    let (r, f) = value.to_i16(IntRound::TowardZero, env);
                    (u64::from(r as u16), f)
                }
                SveFpUnaryOp::CvtZu => {
                    let (r, f) = value.to_u16(IntRound::TowardZero, env);
                    (u64::from(r), f)
                }
                SveFpUnaryOp::Scvtf => {
                    let (r, f) = F16::from_i32(i32::from(a as u16 as i16), env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::Ucvtf => {
                    let (r, f) = F16::from_u32((a & 0xffff) as u32, env);
                    (u64::from(r.to_bits()), f)
                }
                _ => unreachable!(),
            }
        }
        _ => {
            let value = F32::from_bits(a as u32);
            match op {
                SveFpUnaryOp::Sqrt => {
                    let (r, f) = value.sqrt(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintN => {
                    let (r, f) = value.frintn(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintP => {
                    let (r, f) = value.frintp(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintM => {
                    let (r, f) = value.frintm(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintZ => {
                    let (r, f) = value.frintz(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintA => {
                    let (r, f) = value.frinta(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintX => {
                    let (r, f) = value.frintx(env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::RintI => {
                    // FRINTI is the exact round-to-integral variant: no Inexact.
                    let (r, f) = value.round_to_integral(IntRound::from(env.rm), false, env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::CvtZs => {
                    let (r, f) = value.to_i32(IntRound::TowardZero, env);
                    (u64::from(r as u32), f)
                }
                SveFpUnaryOp::CvtZu => {
                    let (r, f) = value.to_u32(IntRound::TowardZero, env);
                    (u64::from(r), f)
                }
                SveFpUnaryOp::Scvtf => {
                    let (r, f) = F32::from_i32(a as u32 as i32, env);
                    (u64::from(r.to_bits()), f)
                }
                SveFpUnaryOp::Ucvtf => {
                    let (r, f) = F32::from_u32(a as u32, env);
                    (u64::from(r.to_bits()), f)
                }
                _ => unreachable!(),
            }
        }
    }
}

/// One SVE floating-point fused multiply-add on raw element bits.
///
/// For the FMLA family the multiplicands are the two encoded vector operands and the addend is
/// the destination; for the FMAD family the first multiplicand is the destination and the
/// addend is the third encoded register. The negated forms use the same operand selection as
/// the scalar FMADD/FMSUB/FNMADD/FNMSUB path, so NaN payload signs agree with it.
pub(crate) fn fp_fma_lane(
    size: SveSize,
    zdn: u64,
    zn: u64,
    zm: u64,
    op: SveFpFmaOp,
    env: FpEnv,
) -> (u64, FpFlags) {
    let (a, b, c) = if op.is_mla_family() {
        (zn, zm, zdn)
    } else {
        (zdn, zm, zn)
    };
    match size {
        SveSize::D => {
            let (a, b, c) = (F64::from_bits(a), F64::from_bits(b), F64::from_bits(c));
            let (r, flags) = match op {
                SveFpFmaOp::Mla | SveFpFmaOp::Mad => crate::fused_mul_add64(a, b, c, false, env),
                SveFpFmaOp::Mls | SveFpFmaOp::Msb => crate::fused_mul_add64(a, b, c, true, env),
                SveFpFmaOp::Nmla | SveFpFmaOp::Nmad => {
                    crate::fused_mul_add64(a, b, c.neg(), true, env)
                }
                SveFpFmaOp::Nmls | SveFpFmaOp::Nmsb => {
                    crate::fused_mul_add64(a, b, c.neg(), false, env)
                }
            };
            (r.to_bits(), flags)
        }
        SveSize::H => {
            let (a, b, c) = (fp16(a), fp16(b), fp16(c));
            // Use the shared binary16 FMA helper: softfloat's own exact-zero sign rule is
            // incomplete for FPCR.RMode == round-toward-negative (it returns +0 where the
            // architecture requires -0 for a -0 product plus a +0 addend).
            let (r, flags) = match op {
                SveFpFmaOp::Mla | SveFpFmaOp::Mad => crate::simd_fp::fma16(a, b, c, false, env),
                SveFpFmaOp::Mls | SveFpFmaOp::Msb => crate::simd_fp::fma16(a, b, c, true, env),
                SveFpFmaOp::Nmla | SveFpFmaOp::Nmad => {
                    crate::simd_fp::fma16(a, b, c.neg(), true, env)
                }
                SveFpFmaOp::Nmls | SveFpFmaOp::Nmsb => {
                    crate::simd_fp::fma16(a, b, c.neg(), false, env)
                }
            };
            (u64::from(r.to_bits()), flags)
        }
        _ => {
            let (a, b, c) = (
                F32::from_bits(a as u32),
                F32::from_bits(b as u32),
                F32::from_bits(c as u32),
            );
            let (r, flags) = match op {
                SveFpFmaOp::Mla | SveFpFmaOp::Mad => crate::fused_mul_add32(a, b, c, false, env),
                SveFpFmaOp::Mls | SveFpFmaOp::Msb => crate::fused_mul_add32(a, b, c, true, env),
                SveFpFmaOp::Nmla | SveFpFmaOp::Nmad => {
                    crate::fused_mul_add32(a, b, c.neg(), true, env)
                }
                SveFpFmaOp::Nmls | SveFpFmaOp::Nmsb => {
                    crate::fused_mul_add32(a, b, c.neg(), false, env)
                }
            };
            (u64::from(r.to_bits()), flags)
        }
    }
}

/// One SVE floating-point comparison: the quiet equals/not-equals and unordered tests, plus
/// the signaling ordering relations. FCMGE/FCMGT/FCMLT/FCMLE and the absolute-value forms use
/// `FPCompare` (signaling), so *any* NaN operand raises Invalid Operation; only FCMEQ/FCMNE
/// and FCMUO are quiet.
fn fp_compare_lane(
    size: SveSize,
    a: u64,
    b: u64,
    kind: SveFpCmpKind,
    env: FpEnv,
) -> (bool, FpFlags) {
    // The ordering relations share the FPCompare(Signaling) result; map the architectural
    // relation back onto the shared ordering value.
    fn signaling_holds(ordering: Option<Ordering>, kind: SveFpCmpKind) -> bool {
        match kind {
            SveFpCmpKind::Gt | SveFpCmpKind::AbsGt => ordering == Some(Ordering::Greater),
            SveFpCmpKind::Ge | SveFpCmpKind::AbsGe => {
                matches!(ordering, Some(Ordering::Greater | Ordering::Equal))
            }
            SveFpCmpKind::Lt => ordering == Some(Ordering::Less),
            SveFpCmpKind::Le => matches!(ordering, Some(Ordering::Less | Ordering::Equal)),
            SveFpCmpKind::Eq | SveFpCmpKind::Ne | SveFpCmpKind::Uo => {
                unreachable!("quiet relation reached the signaling path")
            }
        }
    }

    fn ordered<F>(
        kind: SveFpCmpKind,
        x: (F, F),
        env: FpEnv,
        compare_signaling: impl Fn(F, F, FpEnv) -> (Option<Ordering>, FpFlags),
    ) -> (bool, FpFlags) {
        let (ordering, flags) = compare_signaling(x.0, x.1, env);
        (signaling_holds(ordering, kind), flags)
    }

    let absolute = matches!(kind, SveFpCmpKind::AbsGe | SveFpCmpKind::AbsGt);
    match size {
        SveSize::D => {
            let (x, y) = (F64::from_bits(a), F64::from_bits(b));
            match kind {
                SveFpCmpKind::Eq => x.compare_eq(y, env),
                SveFpCmpKind::Ne => x.compare_ne(y, env),
                SveFpCmpKind::Uo => {
                    let (_, flags) = x.compare(y, env);
                    (x.is_nan() || y.is_nan(), flags)
                }
                _ => {
                    let (x, y) = if absolute { (x.abs(), y.abs()) } else { (x, y) };
                    ordered(kind, (x, y), env, |x, y, env| x.compare_signaling(y, env))
                }
            }
        }
        SveSize::H => {
            let (x, y) = (fp16(a), fp16(b));
            match kind {
                SveFpCmpKind::Eq => x.compare_eq(y, env),
                SveFpCmpKind::Ne => x.compare_ne(y, env),
                SveFpCmpKind::Uo => {
                    let (_, flags) = x.compare(y, env);
                    (x.is_nan() || y.is_nan(), flags)
                }
                _ => {
                    let (x, y) = if absolute { (x.abs(), y.abs()) } else { (x, y) };
                    ordered(kind, (x, y), env, |x, y, env| x.compare_signaling(y, env))
                }
            }
        }
        _ => {
            let (x, y) = (F32::from_bits(a as u32), F32::from_bits(b as u32));
            match kind {
                SveFpCmpKind::Eq => x.compare_eq(y, env),
                SveFpCmpKind::Ne => x.compare_ne(y, env),
                SveFpCmpKind::Uo => {
                    let (_, flags) = x.compare(y, env);
                    (x.is_nan() || y.is_nan(), flags)
                }
                _ => {
                    let (x, y) = if absolute { (x.abs(), y.abs()) } else { (x, y) };
                    ordered(kind, (x, y), env, |x, y, env| x.compare_signaling(y, env))
                }
            }
        }
    }
}

// ---------------------------------------------------------------- floating point execution

/// Shared lane loop for the predicated destructive binary forms: active elements compute
/// Zdn op Zm, inactive elements keep the old destination (merging).
fn exec_fp_binary(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    op: SveFpBinaryOp,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut dst = state.zr(zdn);
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let (value, raised) = fp_binary_lane(size, dst.lane(size, e), src.lane(size, e), op, env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// Round a binary32 result to BFloat16 with the architectural FPCR controls.
///
/// The caller produces the exact (or round-to-odd binary32) result of a BF16 operation; this
/// is the only rounding that affects the BF16 destination. It applies FPCR.RMode, FZ, DN and
/// returns the BF16 exception flags (Invalid for a signalling NaN, Overflow with Inexact, and
/// Underflow with Inexact for a tiny result).
fn bf16_round_f32(bits: u32, op_flags: FpFlags, overflowed: bool, env: FpEnv) -> (u16, FpFlags) {
    let mut flags = FpFlags::empty();
    if op_flags.contains(FpFlags::IOC) {
        flags |= FpFlags::IOC;
    }
    let neg = bits & 0x8000_0000 != 0;
    let sign: u16 = if neg { 0x8000 } else { 0 };
    let exp = (bits >> 23) & 0xff;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        if frac == 0 {
            return (sign | 0x7f80, flags);
        }
        let snan = frac & 0x0040_0000 == 0;
        if snan {
            flags |= FpFlags::IOC;
        }
        if snan || env.dn {
            return (0x7fc0, flags);
        }
        return (sign | 0x7f80 | ((frac >> 16) as u16 & 0x7f) | 0x40, flags);
    }
    let overflow = |flags: &mut FpFlags| -> u16 {
        *flags |= FpFlags::OFC | FpFlags::IXC;
        let to_inf = match env.rm {
            RoundingMode::NearestEven => true,
            RoundingMode::TowardZero | RoundingMode::Odd => false,
            RoundingMode::TowardPositive => !neg,
            RoundingMode::TowardNegative => neg,
        };
        if to_inf { sign | 0x7f80 } else { sign | 0x7f7f }
    };
    if overflowed {
        return (overflow(&mut flags), flags);
    }
    let q = frac >> 16;
    let rem = frac & 0xffff;
    let round_up = match env.rm {
        RoundingMode::NearestEven => rem > 0x8000 || (rem == 0x8000 && q & 1 == 1),
        RoundingMode::TowardPositive => !neg,
        RoundingMode::TowardNegative => neg,
        RoundingMode::TowardZero => false,
        RoundingMode::Odd => rem != 0 && q & 1 == 0,
    };
    if exp == 0 {
        if frac == 0 {
            return (sign, flags);
        }
        if env.fz {
            flags |= FpFlags::UFC | FpFlags::IXC;
            return (sign, flags);
        }
        let mut f = q + u32::from(round_up);
        let mut e = 0u32;
        if f >= 0x80 {
            f = 0;
            e = 1;
        }
        if rem != 0 {
            flags |= FpFlags::UFC | FpFlags::IXC;
        }
        return (sign | ((e as u16) << 7) | f as u16, flags);
    }
    let mut e = exp;
    let mut f = q + u32::from(round_up);
    if f == 0x80 {
        f = 0;
        e += 1;
    }
    if e >= 0xff {
        return (overflow(&mut flags), flags);
    }
    if rem != 0 {
        flags |= FpFlags::IXC;
    }
    (sign | ((e as u16) << 7) | f as u16, flags)
}

/// One FEAT_SVE_B16B16 non-widening binary operation with a single BF16 rounding.
fn bf16_binary_lane(a: u64, b: u64, op: SveFpBinaryOp, env: FpEnv) -> (u64, FpFlags) {
    let lhs = F32::from_bits(u32::from(a as u16) << 16);
    let rhs = F32::from_bits(u32::from(b as u16) << 16);
    // Round-to-odd at binary32 keeps the sticky bits needed for a single BF16 rounding; the
    // intermediate rounds must not flush the BF16 subnormal range.
    let odd = FpEnv {
        rm: RoundingMode::Odd,
        fz: false,
        fz16: false,
        dn: false,
    };
    let (value, op_flags) = match op {
        SveFpBinaryOp::Add => lhs.add(rhs, odd),
        SveFpBinaryOp::Sub => lhs.sub(rhs, odd),
        SveFpBinaryOp::Mul => lhs.mul(rhs, odd),
        SveFpBinaryOp::Max => lhs.max(rhs, env),
        SveFpBinaryOp::Min => lhs.min(rhs, env),
        SveFpBinaryOp::MaxNm => lhs.maxnum(rhs, env),
        SveFpBinaryOp::MinNm => lhs.minnum(rhs, env),
        _ => unreachable!("unallocated BF16 binary operation"),
    };
    let (out, flags) = bf16_round_f32(
        value.to_bits(),
        op_flags,
        op_flags.contains(FpFlags::OFC),
        env,
    );
    (u64::from(out), flags)
}

/// One FEAT_SVE_B16B16 non-widening fused multiply-add with a single BF16 rounding.
fn bf16_fma_lane(zdn: u64, zn: u64, zm: u64, op: SveFpFmaOp, env: FpEnv) -> (u64, FpFlags) {
    let addend = F32::from_bits(u32::from(zdn as u16) << 16);
    let lhs = F32::from_bits(u32::from(zn as u16) << 16);
    let rhs = F32::from_bits(u32::from(zm as u16) << 16);
    let odd = FpEnv {
        rm: RoundingMode::Odd,
        fz: false,
        fz16: false,
        dn: false,
    };
    let (value, op_flags) = match op {
        SveFpFmaOp::Mla => lhs.fma(rhs, addend, odd),
        SveFpFmaOp::Mls => lhs.neg().fma(rhs, addend, odd),
        _ => unreachable!("unallocated BF16 FMA operation"),
    };
    let (out, flags) = bf16_round_f32(
        value.to_bits(),
        op_flags,
        op_flags.contains(FpFlags::OFC),
        env,
    );
    (u64::from(out), flags)
}

/// Predicated BFloat16 binary arithmetic (FEAT_SVE_B16B16), merging inactive elements.
fn exec_bf_binary(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    op: SveFpBinaryOp,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut dst = state.zr(zdn);
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, SveSize::H) {
        if !active(p, SveSize::H, e) {
            continue;
        }
        let (value, raised) =
            bf16_binary_lane(dst.lane(SveSize::H, e), src.lane(SveSize::H, e), op, env);
        dst.set_lane(SveSize::H, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// Predicated BFloat16 fused multiply-add (FEAT_SVE_B16B16), merging inactive elements.
fn exec_bf_fma(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    za: Reg,
    op: SveFpFmaOp,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let src = state.zr(zm);
    let second = state.zr(za);
    let mut dst = state.zr(zdn);
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, SveSize::H) {
        if !active(p, SveSize::H, e) {
            continue;
        }
        let (value, raised) = bf16_fma_lane(
            dst.lane(SveSize::H, e),
            second.lane(SveSize::H, e),
            src.lane(SveSize::H, e),
            op,
            env,
        );
        dst.set_lane(SveSize::H, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// Predicated single-source forms (FABS/FNEG/FSQRT/FRINT*/FCVT*/SCVTF/UCVTF), merging
/// inactive elements.
///
/// The precision conversions come in four shapes. The "low half" narrowing forms write the
/// narrow result to element 2e and clear 2e+1, the widening forms read narrow element 2e, the
/// odd-half FCVTNT/BFCVTNT forms write only element 2e+1, and FCVTLT reads element 2e+1. The
/// predicate always applies at the encoded (wide) element size, as the architecture specifies.
#[allow(clippy::too_many_arguments)]
fn exec_fp_unary(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    src_size: Option<SveSize>,
    op: SveFpUnaryOp,
    merging: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = if merging { state.zr(zdn) } else { ZReg::ZERO };
    let mut flags = FpFlags::empty();
    let narrow = match size {
        SveSize::D => SveSize::S,
        SveSize::S => SveSize::H,
        _ => size,
    };
    // SCVTF/UCVTF can convert from an independently encoded source width, so they read the
    // source lane at `src_size` and round once into the destination format.
    if matches!(op, SveFpUnaryOp::Scvtf | SveFpUnaryOp::Ucvtf) {
        // The architectural element is the larger of the two widths ("esize" in the
        // pseudocode): the source integer occupies its low bits and the result is
        // zero-extended into the same container, so lanes are not packed below VL.
        let source = src_size.unwrap_or(size);
        let container = if size.bytes() >= source.bytes() {
            size
        } else {
            source
        };
        for e in 0..elements(state, container) {
            if !active(p, container, e) {
                continue;
            }
            let raw = src.lane(container, e);
            let (value, raised) = int_to_fp(size, source, raw, op == SveFpUnaryOp::Ucvtf, env);
            dst.set_lane(container, e, value);
            flags |= raised;
        }
        state.set_zr(zdn, dst);
        fp_flags(state, flags);
        return Ok(());
    }
    // FCVTZS/FCVTZU encode the source floating-point width and the destination integer width
    // independently. The architectural element is the larger of the two ("esize" in the
    // pseudocode): the source occupies the low bits of the container and the integer result is
    // sign- or zero-extended back into it.
    if matches!(op, SveFpUnaryOp::CvtZs | SveFpUnaryOp::CvtZu) {
        let source = src_size.unwrap_or(size);
        let container = if size.bytes() >= source.bytes() {
            size
        } else {
            source
        };
        let mask = lane_mask(container);
        for e in 0..elements(state, container) {
            if !active(p, container, e) {
                continue;
            }
            let raw = src.lane(container, e) & lane_mask(source);
            let (value, raised) = fp_to_int_lane(size, source, raw, op == SveFpUnaryOp::CvtZu, env);
            dst.set_lane(container, e, value & mask);
            flags |= raised;
        }
        state.set_zr(zdn, dst);
        fp_flags(state, flags);
        return Ok(());
    }
    match op {
        SveFpUnaryOp::CvtX => {
            // FCVTX is fixed D to S, and its operands are binary64 even though the encoding's
            // size field is not the usual 11.
            for e in 0..elements(state, SveSize::D) {
                if !active(p, SveSize::D, e) {
                    continue;
                }
                let raw = src.lane(SveSize::D, e);
                let (value, raised) = fp_unary_lane(SveSize::D, raw, op, env);
                dst.set_lane(SveSize::S, 2 * e, value);
                dst.set_lane(SveSize::S, 2 * e + 1, 0);
                flags |= raised;
            }
        }
        SveFpUnaryOp::CvtSFromD
        | SveFpUnaryOp::CvtHFromS
        | SveFpUnaryOp::CvtHFromD
        | SveFpUnaryOp::Bfcvt => {
            for e in 0..elements(state, size) {
                if !active(p, size, e) {
                    continue;
                }
                let raw = src.lane(size, e);
                let (value, raised) = fp_unary_lane(size, raw, op, env);
                dst.set_lane(narrow, 2 * e, value);
                dst.set_lane(narrow, 2 * e + 1, 0);
                flags |= raised;
            }
        }
        SveFpUnaryOp::CvtDFromS | SveFpUnaryOp::CvtSFromH | SveFpUnaryOp::CvtDFromH => {
            for e in 0..elements(state, size) {
                if !active(p, size, e) {
                    continue;
                }
                let raw = src.lane(narrow, 2 * e);
                let (value, raised) = fp_unary_lane(size, raw, op, env);
                dst.set_lane(size, e, value);
                flags |= raised;
            }
        }
        SveFpUnaryOp::CvtNtH
        | SveFpUnaryOp::CvtNtS
        | SveFpUnaryOp::Bfcvtnt
        | SveFpUnaryOp::CvtXnt => {
            for e in 0..elements(state, size) {
                if !active(p, size, e) {
                    continue;
                }
                let raw = src.lane(size, e);
                let (value, raised) = fp_unary_lane(size, raw, op, env);
                dst.set_lane(narrow, 2 * e + 1, value);
                flags |= raised;
            }
        }
        SveFpUnaryOp::CvtLtS | SveFpUnaryOp::CvtLtD => {
            for e in 0..elements(state, size) {
                if !active(p, size, e) {
                    continue;
                }
                let raw = src.lane(narrow, 2 * e + 1);
                let (value, raised) = fp_unary_lane(size, raw, op, env);
                dst.set_lane(size, e, value);
                flags |= raised;
            }
        }
        _ => {
            for e in 0..elements(state, size) {
                if !active(p, size, e) {
                    continue;
                }
                let raw = src.lane(size, e);
                let (value, raised) = fp_unary_lane(size, raw, op, env);
                dst.set_lane(size, e, value);
                flags |= raised;
            }
        }
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// Predicated fused multiply-add, merging inactive elements.
fn exec_fp_fma(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    za: Reg,
    size: SveSize,
    op: SveFpFmaOp,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let zm = state.zr(zm);
    let za = state.zr(za);
    let mut dst = state.zr(zdn);
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let (value, raised) = fp_fma_lane(
            size,
            dst.lane(size, e),
            za.lane(size, e),
            zm.lane(size, e),
            op,
            env,
        );
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// Unpredicated three-register FADD/FSUB/FMUL: every element is written.
fn exec_fp_arith(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    op: SveFpBinaryOp,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = ZReg::ZERO;
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        let (value, raised) = fp_binary_lane(size, a.lane(size, e), b.lane(size, e), op, env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zd, dst);
    fp_flags(state, flags);
    Ok(())
}

/// Predicate-writing compares. Active elements of Pg that satisfy the relation set their
/// byte-lane bit; every other destination bit is zeroed (Pg/Z), and no NZCV flags are written.
/// The #0.0 forms compare against +0.0, which is bit zero, so -0.0 still compares equal.
#[allow(clippy::too_many_arguments)]
fn exec_fp_compare(
    state: &mut CpuState,
    pd: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    kind: SveFpCmpKind,
    zero: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut result = PReg::ZERO;
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let rhs = if zero { 0 } else { b.lane(size, e) };
        let (truth, raised) = fp_compare_lane(size, a.lane(size, e), rhs, kind, env);
        if truth {
            result.set_bit(pred_index(size, e), true);
        }
        flags |= raised;
    }
    state.set_pred(pd, result);
    fp_flags(state, flags);
    Ok(())
}

/// FMLALB/FMLALT/FMLSLB/FMLSLT: widening half-precision fused multiply-add/subtract.
///
/// The half sources are widened exactly and the multiply-add rounds once in single precision,
/// which is the architectural FPMulAddH behaviour. The indexed forms select the half element
/// relative to the 128-bit segment, matching the vector form's pair layout.
fn exec_fp_mla_long(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    top: bool,
    index: Option<u8>,
    sub: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let src = state.zr(zn);
    let mul = state.zr(zm);
    let mut dst = state.zr(zda);
    let mut flags = FpFlags::empty();
    let per_segment = 128 / SveSize::S.bits();
    for e in 0..elements(state, SveSize::S) {
        let other = if let Some(index) = index {
            let segment = e - e % per_segment;
            2 * segment + u32::from(index)
        } else {
            2 * e + u32::from(top)
        };
        let own = 2 * e + u32::from(top);
        let mut a = src.lane(SveSize::H, own);
        if sub {
            a = fp_neg_bits(SveSize::H, a);
        }
        let b = mul.lane(SveSize::H, other);
        let (wide_a, raised_a) = F32::from_f16(fp16(a), env);
        let (wide_b, raised_b) = F32::from_f16(fp16(b), env);
        let addend = F32::from_bits(dst.lane(SveSize::S, e) as u32);
        let (result, raised) = wide_a.fma(wide_b, addend, env);
        dst.set_lane(SveSize::S, e, u64::from(result.to_bits()));
        flags |= raised_a | raised_b | raised;
    }
    state.set_zr(zda, dst);
    fp_flags(state, flags);
    Ok(())
}

/// BFloat16 environment for the non-EBF16 dot and matrix forms: round to odd, flush
/// denormal inputs and results, always generate the default NaN and discard exception flags.
fn bf_env() -> FpEnv {
    FpEnv {
        rm: RoundingMode::Odd,
        fz: true,
        fz16: false,
        dn: true,
    }
}

fn bf16_lane(raw: u64) -> F32 {
    F32::from_bits((raw as u32) << 16)
}

/// One BFDOT element: two unfused BFloat16 products, an unfused sum, then accumulation.
///
/// The products of two BFloat16 values are exact in binary32, but the architecture still
/// defines the operation as unfused (products rounded before the sum, sum rounded before the
/// accumulation) with round-to-odd, so the intermediate sums are rounded separately.
fn bf_pair_add(acc: u32, a0: u64, a1: u64, b0: u64, b1: u64) -> u32 {
    let env = bf_env();
    let (p0, _) = bf16_lane(a0).mul(bf16_lane(b0), env);
    let (p1, _) = bf16_lane(a1).mul(bf16_lane(b1), env);
    let (sum, _) = p0.add(p1, env);
    let (result, _) = sum.add(F32::from_bits(acc), env);
    result.to_bits()
}

/// FDOT: the fused two-way half-precision sum-of-products, then the single-precision add.
fn f16_pair_add(acc: u32, a0: u64, a1: u64, b0: u64, b1: u64, env: FpEnv) -> (u32, FpFlags) {
    let (wa0, f0) = F32::from_f16(fp16(a0), env);
    let (wa1, f1) = F32::from_f16(fp16(a1), env);
    let (wb0, f2) = F32::from_f16(fp16(b0), env);
    let (wb1, f3) = F32::from_f16(fp16(b1), env);
    // The half products are exact in binary32, so the fused multiply-add of the first pair
    // into the second product rounds the sum of products exactly once.
    let (product1, f4) = wa1.mul(wb1, env);
    let (dot, f5) = wa0.fma(wb0, product1, env);
    let (result, f6) = dot.add(F32::from_bits(acc), env);
    (result.to_bits(), f0 | f1 | f2 | f3 | f4 | f5 | f6)
}

/// FDOT and BFDOT, vector and indexed.
fn exec_fp_dot(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    index: Option<u8>,
    kind: SveFpDotKind,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let src = state.zr(zn);
    let mul = state.zr(zm);
    let mut dst = state.zr(zda);
    let mut flags = FpFlags::empty();
    let per_segment = 128 / SveSize::S.bits();
    for e in 0..elements(state, SveSize::S) {
        let pair = if let Some(index) = index {
            let segment = e - e % per_segment;
            segment + u32::from(index)
        } else {
            e
        };
        let own = 2 * e;
        let other = 2 * pair;
        let acc = dst.lane(SveSize::S, e) as u32;
        let (value, raised) = match kind {
            SveFpDotKind::F16 => f16_pair_add(
                acc,
                src.lane(SveSize::H, own),
                src.lane(SveSize::H, own + 1),
                mul.lane(SveSize::H, other),
                mul.lane(SveSize::H, other + 1),
                env,
            ),
            SveFpDotKind::Bf16 => (
                bf_pair_add(
                    acc,
                    src.lane(SveSize::H, own),
                    src.lane(SveSize::H, own + 1),
                    mul.lane(SveSize::H, other),
                    mul.lane(SveSize::H, other + 1),
                ),
                FpFlags::empty(),
            ),
        };
        dst.set_lane(SveSize::S, e, u64::from(value));
        flags |= raised;
    }
    state.set_zr(zda, dst);
    fp_flags(state, flags);
    Ok(())
}

/// BFMMLA: 2x4 by 4x2 BFloat16 matrix multiply-accumulate per 128-bit segment.
///
/// The first source is row-major (two rows of four BFloat16), the second is column-major
/// (two columns of four BFloat16) and the destination is a row-major 2x2 matrix of singles.
/// Each element is the unfused two-pair dot product of a row and a column.
fn exec_bfmmla(state: &mut CpuState, zda: Reg, zn: Reg, zm: Reg) -> Result<(), Trap> {
    let env = bf_env();
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = state.zr(zda);
    for s in 0..elements(state, SveSize::S) / 4 {
        let base = 8 * s;
        for row in 0..2 {
            for column in 0..2 {
                let mut product = [0u64; 4];
                for k in 0..4 {
                    let (p, _) = bf16_lane(a.lane(SveSize::H, base + 4 * row + k))
                        .mul(bf16_lane(b.lane(SveSize::H, base + 4 * column + k)), env);
                    product[k as usize] = u64::from(p.to_bits());
                }
                let (s0, _) =
                    F32::from_bits(product[0] as u32).add(F32::from_bits(product[1] as u32), env);
                let (s1, _) =
                    F32::from_bits(product[2] as u32).add(F32::from_bits(product[3] as u32), env);
                let (sum, _) = s0.add(s1, env);
                let acc = dst.lane(SveSize::S, 4 * s + 2 * row + column);
                let (result, _) = sum.add(F32::from_bits(acc as u32), env);
                dst.set_lane(
                    SveSize::S,
                    4 * s + 2 * row + column,
                    u64::from(result.to_bits()),
                );
            }
        }
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// FMMLA: 2x2 matrix multiply-accumulate per segment.
///
/// The non-widening forms work on four `S` or `D` elements per segment: the first source is
/// row-major, the second column-major, and the two products of each row/column pair are
/// rounded before being summed and then accumulated (the architectural two-way dot product).
/// The widening form multiplies a 2x4 half matrix by a 4x2 half matrix whose columns are the
/// second source, with each two-way pair computed fused and the pair sums rounded before the
/// accumulator add.
fn exec_fmmla(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    kind: SveFmmlaKind,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = state.zr(zda);
    let mut flags = FpFlags::empty();
    match kind {
        SveFmmlaKind::F16ToF32 => {
            for s in 0..elements(state, SveSize::S) / 4 {
                let base = 4 * s;
                for row in 0..2 {
                    for column in 0..2 {
                        let ra = |k: u32| {
                            F32::from_f16(fp16(a.lane(SveSize::H, 8 * s + 4 * row + k)), env)
                        };
                        let cb = |k: u32| {
                            F32::from_f16(fp16(b.lane(SveSize::H, 8 * s + 4 * column + k)), env)
                        };
                        let (a0, fa0) = ra(0);
                        let (a1, fa1) = ra(1);
                        let (a2, fa2) = ra(2);
                        let (a3, fa3) = ra(3);
                        let (b0, fb0) = cb(0);
                        let (b1, fb1) = cb(1);
                        let (b2, fb2) = cb(2);
                        let (b3, fb3) = cb(3);
                        let (pair0, f0) = a1.mul(b1, env);
                        let (sum0, f1) = a0.fma(b0, pair0, env);
                        let (pair1, f2) = a3.mul(b3, env);
                        let (sum1, f3) = a2.fma(b2, pair1, env);
                        let (sum, f4) = sum0.add(sum1, env);
                        let acc = dst.lane(SveSize::S, base + 2 * row + column);
                        let (result, f5) = sum.add(F32::from_bits(acc as u32), env);
                        flags |= fa0
                            | fa1
                            | fa2
                            | fa3
                            | fb0
                            | fb1
                            | fb2
                            | fb3
                            | f0
                            | f1
                            | f2
                            | f3
                            | f4
                            | f5;
                        dst.set_lane(
                            SveSize::S,
                            base + 2 * row + column,
                            u64::from(result.to_bits()),
                        );
                    }
                }
            }
        }
        SveFmmlaKind::F32 => {
            for s in 0..elements(state, SveSize::S) / 4 {
                let base = 4 * s;
                for row in 0..2 {
                    for column in 0..2 {
                        let (p0, f0) = F32::from_bits(a.lane(SveSize::S, 4 * s + 2 * row) as u32)
                            .mul(
                                F32::from_bits(b.lane(SveSize::S, 4 * s + 2 * column) as u32),
                                env,
                            );
                        let (p1, f1) =
                            F32::from_bits(a.lane(SveSize::S, 4 * s + 2 * row + 1) as u32).mul(
                                F32::from_bits(b.lane(SveSize::S, 4 * s + 2 * column + 1) as u32),
                                env,
                            );
                        let (sum, f2) = p0.add(p1, env);
                        let acc = dst.lane(SveSize::S, base + 2 * row + column);
                        let (result, f3) = sum.add(F32::from_bits(acc as u32), env);
                        flags |= f0 | f1 | f2 | f3;
                        dst.set_lane(
                            SveSize::S,
                            base + 2 * row + column,
                            u64::from(result.to_bits()),
                        );
                    }
                }
            }
        }
        SveFmmlaKind::F64 => {
            for s in 0..elements(state, SveSize::D) / 4 {
                let base = 4 * s;
                for row in 0..2 {
                    for column in 0..2 {
                        let (p0, f0) = F64::from_bits(a.lane(SveSize::D, 4 * s + 2 * row))
                            .mul(F64::from_bits(b.lane(SveSize::D, 4 * s + 2 * column)), env);
                        let (p1, f1) = F64::from_bits(a.lane(SveSize::D, 4 * s + 2 * row + 1)).mul(
                            F64::from_bits(b.lane(SveSize::D, 4 * s + 2 * column + 1)),
                            env,
                        );
                        let (sum, f2) = p0.add(p1, env);
                        let acc = dst.lane(SveSize::D, base + 2 * row + column);
                        let (result, f3) = sum.add(F64::from_bits(acc), env);
                        flags |= f0 | f1 | f2 | f3;
                        dst.set_lane(SveSize::D, base + 2 * row + column, result.to_bits());
                    }
                }
            }
        }
    }
    state.set_zr(zda, dst);
    fp_flags(state, flags);
    Ok(())
}

/// FCADD: complex add of the destination and a 90 or 270 degree rotation of Zm.
///
/// The predicate is evaluated per element, not per pair: an active element is written even when
/// its partner is inactive, while both elements of the pair are still read as sources. Inactive
/// elements merge. (qemu's SVE and AdvSIMD FCADD helpers behave the same way, and the
/// differential guest covers an odd-only and an even-only predicate.)
fn exec_fp_cadd(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
    rot270: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let src = state.zr(zm);
    let old = state.zr(zdn);
    let mut dst = old;
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let base = e & !1;
        let a_real = old.lane(size, base);
        let a_imag = old.lane(size, base + 1);
        let b_real = src.lane(size, base);
        let b_imag = src.lane(size, base + 1);
        // #90 rotates Zm by +90 degrees: (b_real + i*b_imag) * i = -b_imag + i*b_real.
        let (value, raised) = if e % 2 == 0 {
            if rot270 {
                fp_add_bits(size, a_real, b_imag, env)
            } else {
                fp_add_bits(size, a_real, fp_neg_bits(size, b_imag), env)
            }
        } else if rot270 {
            fp_add_bits(size, a_imag, fp_neg_bits(size, b_real), env)
        } else {
            fp_add_bits(size, a_imag, b_real, env)
        };
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// FCMLA: complex multiply-accumulate with a 0, 90, 180 or 270 degree rotation of Zn.
///
/// FCMLA (vectors) performs a *single* fused multiply-add per element: the rotation selects
/// which half of the Zn pair is used and which half of the Zm pair multiplies it, so a full
/// complex multiplication is the sum of the `#0` and `#90` forms. The predicate is evaluated
/// per element and both halves of each pair are read regardless. This matches qemu's SVE
/// helper (and qemu's AdvSIMD FCMLA) element for element, which the differential guest pins.
fn exec_fp_cmla(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    rot: u16,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let src = state.zr(zn);
    let mul = state.zr(zm);
    let old = state.zr(zdn);
    let mut dst = old;
    let mut flags = FpFlags::empty();
    let flip = !rot.is_multiple_of(180);
    let neg_real = rot == 90 || rot == 180;
    let neg_imag = rot >= 180;
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let base = e & !1;
        let n_real = src.lane(size, base);
        let n_imag = src.lane(size, base + 1);
        let m_real = mul.lane(size, base);
        let m_imag = mul.lane(size, base + 1);
        let multiplicand = if flip { n_imag } else { n_real };
        let partner = if flip { m_imag } else { m_real };
        let other = if flip { m_real } else { m_imag };
        let (value, raised) = if e % 2 == 0 {
            let factor = if neg_real {
                fp_neg_bits(size, partner)
            } else {
                partner
            };
            fp_fma3_bits(size, multiplicand, factor, old.lane(size, base), env)
        } else {
            let factor = if neg_imag {
                fp_neg_bits(size, other)
            } else {
                other
            };
            fp_fma3_bits(size, multiplicand, factor, old.lane(size, base + 1), env)
        };
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}
/// FRECPE/FRSQRTE: the unpredicated reciprocal estimates, which write every element.
fn exec_fp_estimate(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    size: SveSize,
    rsqrt: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let src = state.zr(zn);
    let mut dst = ZReg::ZERO;
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        let raw = src.lane(size, e);
        let (value, raised) = match size {
            SveSize::D => {
                let value = F64::from_bits(raw);
                if rsqrt {
                    let (r, f) = value.rsqrt_estimate(env);
                    (r.to_bits(), f)
                } else {
                    let (r, f) = value.recip_estimate(env);
                    (r.to_bits(), f)
                }
            }
            _ => {
                let value = F32::from_bits(raw as u32);
                if rsqrt {
                    let (r, f) = value.rsqrt_estimate(env);
                    (u64::from(r.to_bits()), f)
                } else {
                    let (r, f) = value.recip_estimate(env);
                    (u64::from(r.to_bits()), f)
                }
            }
        };
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zd, dst);
    fp_flags(state, flags);
    Ok(())
}

/// FRECPS/FRSQRTS: the unpredicated reciprocal step used by the Newton-Raphson refinement
/// loops (2.0 - a*b and (3.0 - a*b)/2, both with the multiply fused).
fn exec_fp_step(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    rsqrt: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = ZReg::ZERO;
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        let (x, y) = (a.lane(size, e), b.lane(size, e));
        // The architecture treats an infinity multiplied by a zero as a zero product for the
        // reciprocal steps, so the result is exactly 2.0 (FRECPS) or 1.5 (FRSQRTS) and no
        // Invalid Operation is raised. The differential guest pins both cases.
        let inf_times_zero = match size {
            SveSize::D => {
                let (x, y) = (F64::from_bits(x), F64::from_bits(y));
                (x.is_inf() && y.is_zero()) || (x.is_zero() && y.is_inf())
            }
            _ => {
                let (x, y) = (F32::from_bits(x as u32), F32::from_bits(y as u32));
                (x.is_inf() && y.is_zero()) || (x.is_zero() && y.is_inf())
            }
        };
        let (value, raised) = if inf_times_zero {
            let special = match (size, rsqrt) {
                (SveSize::D, false) => 0x4000_0000_0000_0000u64,
                (SveSize::D, true) => 0x3ff8_0000_0000_0000,
                (_, false) => 0x4000_0000,
                (_, true) => 0x3fc0_0000,
            };
            (special, FpFlags::empty())
        } else {
            match size {
                SveSize::D => {
                    let (x, y) = (F64::from_bits(x), F64::from_bits(y));
                    let (r, f) = if rsqrt {
                        crate::frsqrts64(x, y, env)
                    } else {
                        crate::frecps64(x, y, env)
                    };
                    (r.to_bits(), f)
                }
                _ => {
                    let (x, y) = (F32::from_bits(x as u32), F32::from_bits(y as u32));
                    let (r, f) = if rsqrt {
                        crate::frsqrts32(x, y, env)
                    } else {
                        crate::frecps32(x, y, env)
                    };
                    (u64::from(r.to_bits()), f)
                }
            }
        };
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zd, dst);
    fp_flags(state, flags);
    Ok(())
}

/// FDUP (assembled as FMOV): broadcast an expanded floating-point immediate to every element.
fn exec_fp_dup_imm(state: &mut CpuState, zd: Reg, imm8: u8, size: SveSize) -> Result<(), Trap> {
    let value = crate::fp_expand_imm_size(imm8, size);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        dst.set_lane(size, e, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// LDR/STR of a whole Z (VL bytes) or P (VL / 8 bytes) register at `Xn + imm * size`.
///
/// The whole range is read before anything is written, so a fault leaves neither a partial
/// store in memory nor a partially loaded register.
fn exec_ldr_str(
    state: &mut CpuState,
    mem: &mut impl Memory,
    rt: Reg,
    rn: Reg,
    imm: i16,
    pred: bool,
    store: bool,
) -> Result<(), Trap> {
    let len = if pred {
        state.vl_bytes() / 8
    } else {
        state.vl_bytes()
    } as usize;
    let ea = state
        .xr_sp(rn)
        .wrapping_add_signed(i64::from(imm) * len as i64);
    let mut buf = [0u8; 256];
    let buf = &mut buf[..len];
    mem.read(ea, buf).map_err(|e| crate::mem_trap(ea, e))?;
    if store {
        if pred {
            let p = state.pred(rt);
            for (j, byte) in buf.iter_mut().enumerate() {
                *byte = (0..8).fold(0u8, |acc, b| acc | (u8::from(p.bit(j as u32 * 8 + b)) << b));
            }
        } else {
            let z = state.zr(rt);
            for (j, byte) in buf.iter_mut().enumerate() {
                *byte = z.lane(SveSize::B, j as u32) as u8;
            }
        }
        for (j, byte) in buf.iter().enumerate() {
            let address = ea.wrapping_add(j as u64);
            crate::write_value(mem, address, 1, u64::from(*byte))?;
        }
    } else if pred {
        let mut p = PReg::ZERO;
        for (j, byte) in buf.iter().enumerate() {
            for b in 0..8 {
                p.set_bit(j as u32 * 8 + b, byte >> b & 1 != 0);
            }
        }
        state.set_pred(rt, p);
    } else {
        let mut z = ZReg::ZERO;
        for (j, byte) in buf.iter().enumerate() {
            z.set_lane(SveSize::B, j as u32, u64::from(*byte));
        }
        state.set_zr(rt, z);
    }
    Ok(())
}

/// DUP (indexed): broadcast element `index` of Zn (`esize_log2` 4 is a 128-bit element) over
/// the live VL; an element at or beyond the VL gives zero.
fn exec_dup_indexed(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    esize_log2: u8,
    index: u8,
) -> Result<(), Trap> {
    let vl = state.vl_bytes() as usize;
    let esize = 1usize << esize_log2;
    let src = state.zr(zn);
    let mut dst = ZReg::ZERO;
    let start = usize::from(index) * esize;
    if start + esize <= vl {
        // Bytes of the element, repeated over the live VL (lane loop on the byte view).
        for b in 0..vl {
            let byte = src.lane(SveSize::B, (start + b % esize) as u32);
            dst.set_lane(SveSize::B, b as u32, byte);
        }
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// The bit pattern of 0.0, 0.5, 1.0 or 2.0 in the element format.
fn fp_small_const(size: SveSize, value: f64) -> u64 {
    match size {
        SveSize::D => value.to_bits(),
        SveSize::S => u64::from((value as f32).to_bits()),
        // Every constant is a power of two (or zero) well inside the binary16 range.
        _ => {
            if value == 0.0 {
                0
            } else {
                let exp = (value.to_bits() >> 52) as i64 - 1023;
                ((exp + 15) as u64) << 10
            }
        }
    }
}

/// The predicated FP operations with a constant operand (`FADD Zdn.T, Pg/M, Zdn.T, #0.5`, ...).
fn exec_fp_arith_imm(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    size: SveSize,
    op: SveFpBinaryOp,
    reversed: bool,
    one: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let imm = fp_small_const(size, op.imm_constant(one));
    let mut dst = state.zr(zdn);
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let lane = dst.lane(size, e);
        let (a, b) = if reversed { (imm, lane) } else { (lane, imm) };
        let (value, raised) = fp_binary_lane(size, a, b, op, env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// FCPY (assembled as FMOV with a predicate): write an expanded immediate to the active
/// elements and merge the inactive ones.
fn exec_fp_cpy_imm(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    imm8: u8,
    size: SveSize,
) -> Result<(), Trap> {
    let value = crate::fp_expand_imm_size(imm8, size);
    let p = state.pred(pg);
    let mut dst = state.zr(zdn);
    for e in 0..elements(state, size) {
        if active(p, size, e) {
            dst.set_lane(size, e, value);
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}

// ---------------------------------------------------------------- remaining floating point
//
// The trigonometric helpers (FEXPA/FTSSEL/FTMAD/FTSMUL) and the accumulating reduction FADDA
// follow the Arm pseudocode tables and operand rules; the FLOGB integer semantics are the
// SVE2 base-2 logarithm, and the integer groups (ADCLB/ADCLT, SQRDMLAH/SQRDMLSH) use their
// architectural saturating forms.

/// The sign bit of an element at the given size.
#[inline]
fn fp_sign_mask(size: SveSize) -> u64 {
    match size {
        SveSize::D => 1u64 << 63,
        SveSize::H => 1u64 << 15,
        _ => 1u64 << 31,
    }
}

/// The encoding of 1.0 at the given element size.
#[inline]
fn fp_one_bits(size: SveSize) -> u64 {
    match size {
        SveSize::D => 0x3ff0_0000_0000_0000,
        SveSize::H => 0x3c00,
        _ => 0x3f80_0000,
    }
}

/// FADDA: strictly ordered sum of the active elements, accumulated into the scalar register.
fn exec_fp_fadda(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let src = state.zr(zm);
    let mut acc = match size {
        SveSize::D => state.vr(zdn) as u64,
        SveSize::H => state.vr(zdn) as u16 as u64,
        _ => state.vr(zdn) as u32 as u64,
    };
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let (value, raised) = match size {
            SveSize::D => {
                let (r, f) = F64::from_bits(acc).add(F64::from_bits(src.lane(size, e)), env);
                (r.to_bits(), f)
            }
            SveSize::H => {
                let (r, f) = fp16(acc).add(fp16(src.lane(size, e)), env);
                (u64::from(r.to_bits()), f)
            }
            _ => {
                let (r, f) =
                    F32::from_bits(acc as u32).add(F32::from_bits(src.lane(size, e) as u32), env);
                (u64::from(r.to_bits()), f)
            }
        };
        acc = value;
        flags |= raised;
    }
    match size {
        SveSize::D => state.set_vr(zdn, u128::from(acc)),
        SveSize::H => state.set_vr(zdn, u128::from(acc as u16)),
        _ => state.set_vr(zdn, u128::from(acc as u32)),
    }
    fp_flags(state, flags);
    Ok(())
}

/// One FLOGB lane: the base-2 logarithm of the magnitude as a signed integer.
fn flogb_lane(size: SveSize, raw: u64, env: FpEnv) -> (u64, FpFlags) {
    let flush = match size {
        SveSize::H => env.fz16,
        _ => env.fz,
    };
    match size {
        SveSize::H => {
            let exp = (raw >> 10) & 0x1f;
            let frac = raw & 0x3ff;
            let frac_top = (frac as u32) << 22;
            if exp == 0 {
                if frac != 0 {
                    if flush {
                        return (0x8000, FpFlags::IDC | FpFlags::IOC);
                    }
                    let value = -15i32 - frac_top.leading_zeros() as i32;
                    return (u64::from(value as i16 as u16), FpFlags::empty());
                }
            } else if exp == 0x1f {
                if frac == 0 {
                    return (0x7fff, FpFlags::empty());
                }
            } else {
                return (
                    u64::from(((exp as i32) - 15) as i16 as u16),
                    FpFlags::empty(),
                );
            }
            (0x8000, FpFlags::IOC)
        }
        SveSize::S => {
            let exp = (raw >> 23) & 0xff;
            let frac = raw & 0x7f_ffff;
            let frac_top = (frac as u32) << 9;
            if exp == 0 {
                if frac != 0 {
                    if flush {
                        return (u64::from(0x8000_0000u32), FpFlags::IDC | FpFlags::IOC);
                    }
                    let value = -127i32 - frac_top.leading_zeros() as i32;
                    return (u64::from(value as u32), FpFlags::empty());
                }
            } else if exp == 0xff {
                if frac == 0 {
                    return (u64::from(0x7fff_ffffu32), FpFlags::empty());
                }
            } else {
                return (u64::from(((exp as i32) - 127) as u32), FpFlags::empty());
            }
            (u64::from(0x8000_0000u32), FpFlags::IOC)
        }
        _ => {
            let exp = (raw >> 52) & 0x7ff;
            let frac = raw & 0xf_ffff_ffff_ffff;
            let frac_top = frac << 12;
            if exp == 0 {
                if frac != 0 {
                    if flush {
                        return (i64::MIN as u64, FpFlags::IDC | FpFlags::IOC);
                    }
                    let value = -1023i64 - frac_top.leading_zeros() as i64;
                    return (value as u64, FpFlags::empty());
                }
            } else if exp == 0x7ff {
                if frac == 0 {
                    return (i64::MAX as u64, FpFlags::empty());
                }
            } else {
                return (((exp as i64) - 1023) as u64, FpFlags::empty());
            }
            (i64::MIN as u64, FpFlags::IOC)
        }
    }
}

/// FLOGB: predicated integer base-2 logarithm, merging inactive elements.
fn exec_fp_flogb(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    merging: bool,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let p = state.pred(pg);
    let src = state.zr(zn);
    let mut dst = if merging { state.zr(zdn) } else { ZReg::ZERO };
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let (value, raised) = flogb_lane(size, src.lane(size, e), env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// The 64 FEXPA coefficients of binary32 and binary64, and the 32 of binary16, straight from
/// the architectural pseudocode.
const FEXPA_S: [u32; 64] = [
    0x000000, 0x0164d2, 0x02cd87, 0x043a29, 0x05aac3, 0x071f62, 0x08980f, 0x0a14d5, 0x0b95c2,
    0x0d1adf, 0x0ea43a, 0x1031dc, 0x11c3d3, 0x135a2b, 0x14f4f0, 0x16942d, 0x1837f0, 0x19e046,
    0x1b8d3a, 0x1d3eda, 0x1ef532, 0x20b051, 0x227043, 0x243516, 0x25fed7, 0x27cd94, 0x29a15b,
    0x2b7a3a, 0x2d583f, 0x2f3b79, 0x3123f6, 0x3311c4, 0x3504f3, 0x36fd92, 0x38fbaf, 0x3aff5b,
    0x3d08a4, 0x3f179a, 0x412c4d, 0x4346cd, 0x45672a, 0x478d75, 0x49b9be, 0x4bec15, 0x4e248c,
    0x506334, 0x52a81e, 0x54f35b, 0x5744fd, 0x599d16, 0x5bfbb8, 0x5e60f5, 0x60ccdf, 0x633f89,
    0x65b907, 0x68396a, 0x6ac0c7, 0x6d4f30, 0x6fe4ba, 0x728177, 0x75257d, 0x77d0df, 0x7a83b3,
    0x7d3e0c,
];

const FEXPA_D: [u64; 64] = [
    0x0000000000000,
    0x02C9A3E778061,
    0x059B0D3158574,
    0x0874518759BC8,
    0x0B5586CF9890F,
    0x0E3EC32D3D1A2,
    0x11301D0125B51,
    0x1429AAEA92DE0,
    0x172B83C7D517B,
    0x1A35BEB6FCB75,
    0x1D4873168B9AA,
    0x2063B88628CD6,
    0x2387A6E756238,
    0x26B4565E27CDD,
    0x29E9DF51FDEE1,
    0x2D285A6E4030B,
    0x306FE0A31B715,
    0x33C08B26416FF,
    0x371A7373AA9CB,
    0x3A7DB34E59FF7,
    0x3DEA64C123422,
    0x4160A21F72E2A,
    0x44E086061892D,
    0x486A2B5C13CD0,
    0x4BFDAD5362A27,
    0x4F9B2769D2CA7,
    0x5342B569D4F82,
    0x56F4736B527DA,
    0x5AB07DD485429,
    0x5E76F15AD2148,
    0x6247EB03A5585,
    0x6623882552225,
    0x6A09E667F3BCD,
    0x6DFB23C651A2F,
    0x71F75E8EC5F74,
    0x75FEB564267C9,
    0x7A11473EB0187,
    0x7E2F336CF4E62,
    0x82589994CCE13,
    0x868D99B4492ED,
    0x8ACE5422AA0DB,
    0x8F1AE99157736,
    0x93737B0CDC5E5,
    0x97D829FDE4E50,
    0x9C49182A3F090,
    0xA0C667B5DE565,
    0xA5503B23E255D,
    0xA9E6B5579FDBF,
    0xAE89F995AD3AD,
    0xB33A2B84F15FB,
    0xB7F76F2FB5E47,
    0xBCC1E904BC1D2,
    0xC199BDD85529C,
    0xC67F12E57D14B,
    0xCB720DCEF9069,
    0xD072D4A07897C,
    0xD5818DCFBA487,
    0xDA9E603DB3285,
    0xDFC97337B9B5F,
    0xE502EE78B3FF6,
    0xEA4AFA2A490DA,
    0xEFA1BEE615A27,
    0xF50765B6E4540,
    0xFA7C1819E90D8,
];

const FEXPA_H: [u16; 32] = [
    0x0000, 0x0016, 0x002d, 0x0045, 0x005d, 0x0075, 0x008e, 0x00a8, 0x00c2, 0x00dc, 0x00f8, 0x0114,
    0x0130, 0x014d, 0x016b, 0x0189, 0x01a8, 0x01c8, 0x01e8, 0x0209, 0x022b, 0x024e, 0x0271, 0x0295,
    0x02ba, 0x02e0, 0x0306, 0x032e, 0x0356, 0x037f, 0x03a9, 0x03d4,
];

/// FEXPA: rebuild a value from the exponential accelerator table and the source exponent.
fn exec_fp_fexpa(state: &mut CpuState, zd: Reg, zn: Reg, size: SveSize) -> Result<(), Trap> {
    let src = state.zr(zn);
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let raw = src.lane(size, e);
        let value = match size {
            SveSize::D => {
                let index = (raw & 0x3f) as usize;
                let exp = (raw >> 6) & 0x7ff;
                FEXPA_D[index] | (exp << 52)
            }
            SveSize::H => {
                let index = (raw & 0x1f) as usize;
                let exp = (raw >> 5) & 0x1f;
                u64::from(FEXPA_H[index] | ((exp as u16) << 10))
            }
            _ => {
                let index = (raw & 0x3f) as usize;
                let exp = (raw >> 6) & 0xff;
                u64::from(FEXPA_S[index] | ((exp as u32) << 23))
            }
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// FTSSEL: select a trigonometric coefficient from the second source.
fn exec_fp_ftssel(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let shift = match size {
        SveSize::D => 62,
        SveSize::H => 14,
        _ => 30,
    };
    let mut dst = ZReg::ZERO;
    for e in 0..elements(state, size) {
        let mut value = a.lane(size, e);
        let selector = b.lane(size, e);
        if selector & 1 != 0 {
            value = fp_one_bits(size);
        }
        value ^= (selector & 2) << shift;
        dst.set_lane(size, e, value);
    }
    state.set_zr(zd, dst);
    Ok(())
}

/// FTSMUL: square the first source and take the sign from the second source's low bit.
fn exec_fp_ftsmul(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let a = state.zr(zn);
    let b = state.zr(zm);
    let mut dst = ZReg::ZERO;
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        let x = a.lane(size, e);
        let (square, raised) = fp_binary_lane(size, x, x, SveFpBinaryOp::Mul, env);
        flags |= raised;
        let value = if matches!(
            size,
            SveSize::H if fp16(square).is_nan()
        ) || (size != SveSize::H
            && match size {
                SveSize::D => F64::from_bits(square).is_nan(),
                _ => F32::from_bits(square as u32).is_nan(),
            }) {
            square
        } else {
            let sign = fp_sign_mask(size);
            (square & !sign) | ((b.lane(size, e) & 1) << (sign.trailing_zeros()))
        };
        dst.set_lane(size, e, value);
    }
    state.set_zr(zd, dst);
    fp_flags(state, flags);
    Ok(())
}

/// The FTMAD coefficient tables, indexed by the immediate (0-7) or by immediate + 8 for a
/// negative multiplier.
const FTMAD_H: [u16; 16] = [
    0x3c00, 0xb155, 0x2030, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x3c00, 0xb800, 0x293a, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000,
];
const FTMAD_S: [u32; 16] = [
    0x3f800000, 0xbe2aaaab, 0x3c088886, 0xb95008b9, 0x36369d6d, 0x00000000, 0x00000000, 0x00000000,
    0x3f800000, 0xbf000000, 0x3d2aaaa6, 0xbab60705, 0x37cd37cc, 0x00000000, 0x00000000, 0x00000000,
];
const FTMAD_D: [u64; 16] = [
    0x3ff0000000000000,
    0xbfc5555555555543,
    0x3f8111111110f30c,
    0xbf2a01a019b92fc6,
    0x3ec71de351f3d22b,
    0xbe5ae5e2b60f7b91,
    0x3de5d8408868552f,
    0x0000000000000000,
    0x3ff0000000000000,
    0xbfe0000000000000,
    0x3fa5555555555536,
    0xbf56c16c16c13a0b,
    0x3efa01a019b1e8d8,
    0xbe927e4f7282f468,
    0x3e21ee96d2641b13,
    0xbda8f76380fbb401,
];

/// FTMAD: Zdn = Zn * |Zm| + coefficient, fused, with the coefficient chosen by the immediate
/// and by the sign bit of Zm.
fn exec_fp_ftmad(
    state: &mut CpuState,
    zdn: Reg,
    zm: Reg,
    imm3: u8,
    size: SveSize,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let src = state.zr(zdn);
    let m = state.zr(zm);
    let mut dst = ZReg::ZERO;
    let mut flags = FpFlags::empty();
    for e in 0..elements(state, size) {
        let mm = m.lane(size, e);
        let negative = mm & fp_sign_mask(size) != 0;
        let magnitude = mm & !fp_sign_mask(size);
        let index = usize::from(imm3 & 7) + if negative { 8 } else { 0 };
        let coefficient = match size {
            SveSize::D => FTMAD_D[index],
            SveSize::H => u64::from(FTMAD_H[index]),
            _ => u64::from(FTMAD_S[index]),
        };
        let (value, raised) = fp_fma3_bits(size, src.lane(size, e), magnitude, coefficient, env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// FCMLA (by element): one fused multiply-add per element against the indexed element pair.
fn exec_fp_cmla_elem(
    state: &mut CpuState,
    zdn: Reg,
    zn: Reg,
    zm: Reg,
    index: u8,
    rot: u16,
    size: SveSize,
) -> Result<(), Trap> {
    let env = fp_env(state);
    let src = state.zr(zn);
    let mul = state.zr(zm);
    let old = state.zr(zdn);
    let mut dst = old;
    let mut flags = FpFlags::empty();
    let flip = rot == 90 || rot == 270;
    let neg_real = rot == 90 || rot == 180;
    let neg_imag = rot == 180 || rot == 270;
    // The index addresses a pair inside each 128-bit segment, not the whole vector.
    let per_segment = 16 / size.bytes();
    let index = u32::from(index) * 2;
    for e in 0..elements(state, size) {
        let segment = e / per_segment * per_segment;
        let base = segment + index;
        let m_real = mul.lane(size, base);
        let m_imag = mul.lane(size, base + 1);
        let pair = e & !1;
        let n_real = src.lane(size, pair);
        let n_imag = src.lane(size, pair + 1);
        let multiplicand = if flip { n_imag } else { n_real };
        let (factor, addend) = if e % 2 == 0 {
            let factor = if neg_real {
                fp_neg_bits(size, if flip { m_imag } else { m_real })
            } else if flip {
                m_imag
            } else {
                m_real
            };
            (factor, old.lane(size, pair))
        } else {
            let factor = if neg_imag {
                fp_neg_bits(size, if flip { m_real } else { m_imag })
            } else if flip {
                m_real
            } else {
                m_imag
            };
            (factor, old.lane(size, pair + 1))
        };
        let (value, raised) = fp_fma3_bits(size, multiplicand, factor, addend, env);
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    state.set_zr(zdn, dst);
    fp_flags(state, flags);
    Ok(())
}

/// MUL/MLA/MLS/SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH Zd.T, Zn.T, Zm.T[index]: the indexed
/// integer multiply family. The selected Zm element is segmentbase + index, with the
/// segment being the 128-bit block that contains the destination element.
fn exec_sve2_indexed_int(
    state: &mut CpuState,
    zdn: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    index: u8,
    op: Sve2IndexedIntOp,
) -> Result<(), Trap> {
    let first = state.zr(zn);
    let second = state.zr(zm);
    let old = state.zr(zdn);
    let mut dst = old;
    let bits = size.bits();
    let mask = rox_sem::lane_mask(bits);
    let per_segment = 128 / bits;
    for e in 0..elements(state, size) {
        let segment = e - e % per_segment;
        let a = first.lane(size, e);
        let b = second.lane(size, segment + u32::from(index));
        let acc = old.lane(size, e);
        let product = a.wrapping_mul(b);
        let value = match op {
            Sve2IndexedIntOp::Mul => product,
            Sve2IndexedIntOp::Mla => acc.wrapping_add(product),
            Sve2IndexedIntOp::Mls => acc.wrapping_sub(product),
            Sve2IndexedIntOp::Sqdmulh => rox_sem::sve_dmulh(a, b, bits, false),
            Sve2IndexedIntOp::Sqrdmulh => rox_sem::sve_dmulh(a, b, bits, true),
            // The SVE SQRDMLAH/SQRDMLSH pseudocode saturates with SignedSat but never
            // writes PSTATE.QC (unlike the Advanced SIMD forms), so the saturation is
            // silent and FPSR.QC must stay clear.
            Sve2IndexedIntOp::Sqrdmlah | Sve2IndexedIntOp::Sqrdmlsh => {
                sqrdml_lane(size, a, b, acc, op.subtracts()).0
            }
        };
        dst.set_lane(size, e, value & mask);
    }
    state.set_zr(zdn, dst);
    Ok(())
}

/// SQRDCMLAH (vectors and indexed): saturating rounding doubling complex integer
/// multiply-add high. Each complex pair is a real/imaginary pair of elements; the rotation
/// selects which component of the first source multiplies which component of the second.
fn exec_sve2_sqrdcmlah(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    rot: u16,
    index: Option<u8>,
) -> Result<(), Trap> {
    let first = state.zr(zn);
    let second = state.zr(zm);
    let old = state.zr(zda);
    let mut dst = old;
    let bits = size.bits();
    let rotation = ((rot / 90) & 3) as u32;
    let sel_a = rotation & 1;
    let sel_b = sel_a ^ 1;
    let sub_r = (rotation & 1) != ((rotation >> 1) & 1);
    let sub_i = (rotation & 2) != 0;
    let pairs_per_segment = 128 / (2 * bits);
    for pair in 0..elements(state, size) / 2 {
        let segment = pair - pair % pairs_per_segment;
        let selected = match index {
            Some(index) => segment + u32::from(index),
            None => pair,
        };
        let a = first.lane(size, 2 * pair + sel_a);
        let b_r = second.lane(size, 2 * selected + sel_a);
        let b_i = second.lane(size, 2 * selected + sel_b);
        let acc_r = old.lane(size, 2 * pair);
        let acc_i = old.lane(size, 2 * pair + 1);
        let (r, _) = sqrdcmlah_component(size, a, b_r, acc_r, sub_r);
        let (i, _) = sqrdcmlah_component(size, a, b_i, acc_i, sub_i);
        dst.set_lane(size, 2 * pair, r);
        dst.set_lane(size, 2 * pair + 1, i);
    }
    state.set_zr(zda, dst);
    // SQRDCMLAH's SignedSat saturation does not update PSTATE.QC.
    Ok(())
}

/// One real or imaginary component of SQRDCMLAH:
/// SignedSat((acc << esize) +/- 2*a*b + (1 << (esize-1))) >> esize).
fn sqrdcmlah_component(size: SveSize, a: u64, b: u64, acc: u64, sub: bool) -> (u64, bool) {
    let bits = size.bits();
    let a = rox_sem::sve_signed(a, bits);
    let b = rox_sem::sve_signed(b, bits);
    let acc = rox_sem::sve_signed(acc, bits);
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    let rounding = 1i128 << (bits - 1);
    let product = match (a * b).checked_mul(2) {
        Some(product) => product,
        // Only INT_MIN * INT_MIN * 2 overflows: the doubled product is exactly 2^127,
        // so the result always saturates in the direction of the operation.
        None => {
            return if sub {
                ((min as u64) & rox_sem::lane_mask(bits), true)
            } else {
                ((max as u64) & rox_sem::lane_mask(bits), true)
            };
        }
    };
    let addend = acc << bits;
    let sum = if sub {
        match addend.checked_sub(product) {
            Some(sum) => sum,
            // addend - product overflows above i128::MAX only for a negative product,
            // and below i128::MIN only for a positive one.
            None => return saturating_cmlah(max, min, product < 0),
        }
    } else {
        match addend.checked_add(product) {
            Some(sum) => sum,
            None => return saturating_cmlah(max, min, addend >= 0),
        }
    };
    let rounded = match sum.checked_add(rounding) {
        Some(rounded) => rounded,
        None => return saturating_cmlah(max, min, true),
    };
    let shifted = rounded >> bits;
    if shifted < min {
        saturating_cmlah(max, min, false)
    } else if shifted > max {
        saturating_cmlah(max, min, true)
    } else {
        ((shifted as u64) & rox_sem::lane_mask(bits), false)
    }
}

#[inline]
fn saturating_cmlah(max: i128, min: i128, positive: bool) -> (u64, bool) {
    let value = if positive { max } else { min } as u64;
    (value, true)
}

/// SMMLA/UMMLA/USMMLA Zda.S, Zn.B, Zm.B (FEAT_I8MM): each 128-bit segment holds a 2x8
/// row-major matrix in Zn (two rows of eight bytes), an 8x2 column-major matrix in Zm
/// (two columns of eight bytes) and a 2x2 row-major matrix of 32-bit accumulators in Zda.
/// The signedness of each source is selected by the opcode.
fn exec_sve2_matmul(
    state: &mut CpuState,
    zda: Reg,
    zn: Reg,
    zm: Reg,
    op: Sve2MatMulOp,
) -> Result<(), Trap> {
    let first = state.zr(zn);
    let second = state.zr(zm);
    let mut dst = state.zr(zda);
    for segment in 0..state.vl_bytes() / 16 {
        for row in 0..2u32 {
            for col in 0..2u32 {
                let mut sum = 0i64;
                for k in 0..8u32 {
                    let a = first.lane(SveSize::B, segment * 16 + row * 8 + k);
                    let b = second.lane(SveSize::B, segment * 16 + col * 8 + k);
                    let a = if op.first_unsigned() {
                        i64::from(a as u8)
                    } else {
                        i64::from(a as u8 as i8)
                    };
                    let b = if op.second_unsigned() {
                        i64::from(b as u8)
                    } else {
                        i64::from(b as u8 as i8)
                    };
                    sum += a * b;
                }
                let index = segment * 4 + row * 2 + col;
                let acc = dst.lane(SveSize::S, index) as u32 as i32;
                dst.set_lane(
                    SveSize::S,
                    index,
                    (acc.wrapping_add(sum as i32) as u32).into(),
                );
            }
        }
    }
    state.set_zr(zda, dst);
    Ok(())
}

/// SQDMLAH/SQRDMLSH: signed saturating rounding doubling multiply-accumulate high half.
///
/// The 128-bit form cannot be computed with wrapping arithmetic without losing the saturation
/// decision, so the 64-bit lane uses checked 128-bit addition and saturates on overflow.
fn sqrdml_lane(size: SveSize, n: u64, m: u64, a: u64, sub: bool) -> (u64, bool) {
    match size {
        SveSize::H => {
            let n = i64::from(n as u16 as i16);
            let m = i64::from(m as u16 as i16);
            let a = i64::from(a as u16 as i16);
            let mut ret = n * m;
            if sub {
                ret = -ret;
            }
            ret += (a << 15) + (1 << 14);
            ret >>= 15;
            let saturated = ret < i64::from(i16::MIN) || ret > i64::from(i16::MAX);
            let value = ret.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
            (u64::from(value as i16 as u16), saturated)
        }
        SveSize::S => {
            let n = i64::from(n as u32 as i32);
            let m = i64::from(m as u32 as i32);
            let a = i64::from(a as u32 as i32);
            let mut ret = n * m;
            if sub {
                ret = -ret;
            }
            ret += (a << 31) + (1 << 30);
            ret >>= 31;
            let saturated = ret < i64::from(i32::MIN) || ret > i64::from(i32::MAX);
            let value = ret.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
            (u64::from(value as i32 as u32), saturated)
        }
        _ => {
            let n = n as i64;
            let m = m as i64;
            let a = a as i64;
            let mut product = (n as i128) * (m as i128);
            if sub {
                product = -product;
            }
            let addend = (a as i128) << 63;
            let rounding = 1i128 << 62;
            let (sum, overflow) = product.overflowing_add(addend);
            let (sum, overflow2) = sum.overflowing_add(rounding);
            if overflow || overflow2 {
                return (i64::MAX as u64, true);
            }
            let shifted = sum >> 63;
            if shifted > i128::from(i64::MAX) {
                (i64::MAX as u64, true)
            } else if shifted < i128::from(i64::MIN) {
                (i64::MIN as u64, true)
            } else {
                (shifted as i64 as u64, false)
            }
        }
    }
}

/// SQRDMLAH/SQRDMLSH Zda.T, Zn.T, Zm.T (SVE2): every element is written, FPSR.QC is
/// cumulative and set when any lane saturates.
fn exec_sve2_sqrdml(
    state: &mut CpuState,
    zdn: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    sub: bool,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let old = state.zr(zdn);
    let mut dst = old;
    for e in 0..elements(state, size) {
        let (value, _) = sqrdml_lane(
            size,
            a.lane(size, e),
            b.lane(size, e),
            old.lane(size, e),
            sub,
        );
        dst.set_lane(size, e, value);
    }
    state.set_zr(zdn, dst);
    // SignedSat results are not accompanied by a PSTATE.QC update in the SVE pseudocode.
    Ok(())
}

/// ADCLB/ADCLT: add with carry long. The single form works on 32-bit halves inside each
/// 64-bit group, the double form on 64-bit elements inside each 128-bit pair; the carry in
/// comes from bit 0 of the following element of Zm, and the whole sum is written back.
fn exec_sve2_adcl(
    state: &mut CpuState,
    zdn: Reg,
    zn: Reg,
    zm: Reg,
    size: SveSize,
    top: bool,
) -> Result<(), Trap> {
    let a = state.zr(zn);
    let b = state.zr(zm);
    let old = state.zr(zdn);
    let mut dst = old;
    let sel = u32::from(top);
    if size == SveSize::S {
        for group in 0..state.vl_bytes() / 8 {
            let a_low = old.lane(SveSize::S, 2 * group);
            let n_elem = a.lane(SveSize::S, 2 * group + sel);
            let carry = b.lane(SveSize::S, 2 * group + 1) & 1;
            let sum = carry + a_low + n_elem;
            dst.set_lane(SveSize::D, group, sum);
        }
    } else {
        for pair in 0..state.vl_bytes() / 8 / 2 {
            let e1 = old.lane(SveSize::D, 2 * pair);
            let e2 = a.lane(SveSize::D, 2 * pair + sel);
            let carry = b.lane(SveSize::D, 2 * pair + 1) & 1;
            let sum = u128::from(e1) + u128::from(e2) + u128::from(carry);
            dst.set_lane(SveSize::D, 2 * pair, sum as u64);
            dst.set_lane(SveSize::D, 2 * pair + 1, (sum >> 64) as u64);
        }
    }
    state.set_zr(zdn, dst);
    Ok(())
}
