//! T0 execution of the FEAT_SVE forms decoded by `rox_a64`'s `decode_sve_gap`: indexed FP
//! multiplies, unsigned and wide compares, the full gather/scatter family, CLAST/LAST, CPY
//! from a scalar, unpacks, saturating arithmetic and increments, the reversed and remaining
//! predicated integer forms, predicate logic and permutes, LD1R widening, ADR, INSR, EXT and
//! the INCP/DECP family. The semantics follow the Arm pseudocode; every lane loop runs at the
//! current vector length.

use rox_a64::{
    Inst, Op, Reg, SveCmpUKind, SveCmpWideCond, SveFpBinaryOp, SveFpFmaOp, SveFpIndexedOp,
    SveGatherMode, SveLastDest, SvePredLogicOp, SvePredPermuteKind, SveRevOp, SveSatOp, SveSize,
};
use rox_mem::Memory;
use rox_state::{CpuState, PReg, ZReg};

use crate::sve::{
    active, elements, exec_brk, exec_brk_prop, fp_binary_lane, fp_env, fp_flags, fp_fma_lane,
    pred_index, pred_test_flags, set_scalar_vector,
};
use crate::{Trap, next_pc, read_value, write_value};

/// Execute one of the gap operations, or return `None` for any other operation.
pub(crate) fn exec(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
) -> Option<Result<u64, Trap>> {
    let result = match inst.op {
        Op::SveFpIndexed {
            zd,
            zn,
            zm,
            index,
            size,
            op,
        } => {
            fp_indexed(state, zd, zn, zm, index, size, op);
            Ok(())
        }
        Op::SveCmpU {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        } => {
            let b = state.zr(zm);
            compare(state, pd, pg, zn, size, |e, a| {
                unsigned_rel(kind, a, b.lane(size, e))
            });
            Ok(())
        }
        Op::SveCmpUImm {
            pd,
            pg,
            zn,
            imm,
            size,
            kind,
        } => {
            compare(state, pd, pg, zn, size, |_, a| {
                unsigned_rel(kind, a, u64::from(imm))
            });
            Ok(())
        }
        Op::SveCmpWide {
            pd,
            pg,
            zn,
            zm,
            size,
            cond,
        } => {
            let b = state.zr(zm);
            let per = 8 / size.bytes();
            compare(state, pd, pg, zn, size, |e, a| {
                let wide = b.lane(SveSize::D, e / per);
                wide_rel(cond, a, size, wide)
            });
            Ok(())
        }
        Op::SveGatherExt {
            zt,
            pg,
            rn,
            zm,
            imm,
            mode,
            scaled,
            msize,
            esize,
            store,
            signed,
            first_fault,
        } => gather(
            state,
            mem,
            Gather {
                zt,
                pg,
                rn,
                zm,
                imm,
                mode,
                scaled,
                msize,
                esize,
                store,
                signed,
                first_fault,
            },
        ),
        Op::SveLast {
            rd,
            pg,
            zn,
            size,
            after,
            conditional,
            dest,
        } => {
            last(state, rd, pg, zn, size, after, conditional, dest);
            Ok(())
        }
        Op::SveCpyScalar {
            zd,
            pg,
            rn,
            size,
            simd,
        } => {
            let value = if simd {
                state.vr(rn) as u64
            } else {
                state.xr_sp(rn)
            };
            let p = state.pred(pg);
            let mut dst = state.zr(zd);
            for e in 0..elements(state, size) {
                if active(p, size, e) {
                    dst.set_lane(size, e, value);
                }
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::SveUnpack {
            zd,
            zn,
            size,
            unsigned,
            high,
        } => {
            let half = size.narrow().unwrap_or(SveSize::B);
            let src = state.zr(zn);
            let count = elements(state, size);
            let base = if high { count } else { 0 };
            let mut dst = ZReg::ZERO;
            for e in 0..count {
                let v = src.lane(half, base + e);
                let v = if unsigned {
                    v
                } else {
                    rox_sem::sign_extend(v, half.bits())
                };
                dst.set_lane(size, e, v);
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::SveSatArith {
            zd,
            zn,
            zm,
            size,
            op,
        } => {
            let a = state.zr(zn);
            let b = state.zr(zm);
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                dst.set_lane(size, e, sat_op(op, a.lane(size, e), b.lane(size, e), size));
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::SveSatImm { zdn, imm, size, op } => {
            let a = state.zr(zdn);
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                dst.set_lane(size, e, sat_imm(op, a.lane(size, e), u64::from(imm), size));
            }
            state.set_zr(zdn, dst);
            Ok(())
        }
        Op::SvePredRev {
            zdn,
            pg,
            zm,
            za,
            size,
            op,
        } => {
            pred_rev(state, zdn, pg, zm, za, size, op);
            Ok(())
        }
        Op::SveShiftWide {
            zd,
            zn,
            zm,
            size,
            op,
        } => {
            let a = state.zr(zn);
            let b = state.zr(zm);
            let per = 8 / size.bytes();
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                let amount = b.lane(SveSize::D, e / per);
                dst.set_lane(size, e, shift_wide(op, a.lane(size, e), amount, size));
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::SvePredLogicExt {
            pd,
            pg,
            pn,
            pm,
            op,
            flags,
        } => {
            let g = state.pred(pg);
            let n = state.pred(pn);
            let m = state.pred(pm);
            let mut dst = PReg::ZERO;
            for i in 0..elements(state, SveSize::B) {
                if !g.bit(i) {
                    continue;
                }
                let (a, b) = (n.bit(i), m.bit(i));
                let v = match op {
                    SvePredLogicOp::And => a & b,
                    SvePredLogicOp::Orr => a | b,
                    SvePredLogicOp::Eor => a ^ b,
                    SvePredLogicOp::Bic => a & !b,
                    SvePredLogicOp::Orn => a | !b,
                    SvePredLogicOp::Nor => !(a | b),
                    SvePredLogicOp::Nand => !(a & b),
                };
                dst.set_bit(i, v);
            }
            state.set_pred(pd, dst);
            if flags {
                pred_test_flags(state, g, dst, SveSize::B);
            }
            Ok(())
        }
        Op::SveSatIncDec {
            rd,
            size,
            dec,
            unsigned,
            is_64,
            vector,
            pattern,
            mul,
        } => {
            let delta = u64::from(pattern.count(size, state.vl_bits())) * u64::from(mul);
            if vector {
                let mut v = state.zr(rd);
                for e in 0..elements(state, size) {
                    let x = v.lane(size, e);
                    v.set_lane(size, e, sat_step(x, delta, dec, unsigned, size.bits()));
                }
                state.set_zr(rd, v);
            } else {
                let width = if is_64 { 64 } else { 32 };
                let x = state.xr(rd);
                let r = sat_step(x, delta, dec, unsigned, width);
                let r = if width == 32 && !unsigned {
                    rox_sem::sign_extend(r, 32)
                } else {
                    r
                };
                state.set_xr(rd, r);
            }
            Ok(())
        }
        Op::SveIncDecP {
            rd,
            pm,
            size,
            dec,
            sat,
            is_64,
            vector,
        } => {
            let p = state.pred(pm);
            let count = (0..elements(state, size))
                .filter(|&e| active(p, size, e))
                .count() as u64;
            if vector {
                let mut v = state.zr(rd);
                for e in 0..elements(state, size) {
                    let x = v.lane(size, e);
                    let r = match sat {
                        None if dec => x.wrapping_sub(count),
                        None => x.wrapping_add(count),
                        Some(unsigned) => sat_step(x, count, dec, unsigned, size.bits()),
                    };
                    v.set_lane(size, e, r);
                }
                state.set_zr(rd, v);
            } else {
                let x = state.xr(rd);
                let r = match sat {
                    None if dec => x.wrapping_sub(count),
                    None => x.wrapping_add(count),
                    Some(unsigned) => {
                        let width = if is_64 { 64 } else { 32 };
                        let r = sat_step(x, count, dec, unsigned, width);
                        if width == 32 && !unsigned {
                            rox_sem::sign_extend(r, 32)
                        } else {
                            r
                        }
                    }
                };
                state.set_xr(rd, r);
            }
            Ok(())
        }
        Op::SveAdr {
            zd,
            zn,
            zm,
            size,
            extend,
            shift,
        } => {
            let a = state.zr(zn);
            let b = state.zr(zm);
            let mut dst = ZReg::ZERO;
            for e in 0..elements(state, size) {
                let off = b.lane(size, e);
                let off = match extend {
                    Some(true) => rox_sem::sign_extend(off & 0xffff_ffff, 32),
                    Some(false) => off & 0xffff_ffff,
                    None => off,
                };
                dst.set_lane(size, e, a.lane(size, e).wrapping_add(off << shift));
            }
            state.set_zr(zd, dst);
            Ok(())
        }
        Op::SveInsr {
            zdn,
            rm,
            size,
            simd,
        } => {
            let value = if simd {
                state.vr(rm) as u64
            } else {
                state.xr(rm)
            };
            let src = state.zr(zdn);
            let mut dst = ZReg::ZERO;
            let count = elements(state, size);
            for e in 1..count {
                dst.set_lane(size, e, src.lane(size, e - 1));
            }
            dst.set_lane(size, 0, value);
            state.set_zr(zdn, dst);
            Ok(())
        }
        Op::SveLd1rExt {
            zt,
            pg,
            rn,
            rm,
            imm,
            msize,
            esize,
            signed,
            quad,
        } => ld1r_ext(state, mem, zt, pg, rn, rm, imm, msize, esize, signed, quad),
        Op::SvePredPermute {
            pd,
            pn,
            pm,
            size,
            kind,
        } => {
            pred_permute(state, pd, pn, pm, size, kind);
            Ok(())
        }
        Op::SveBrkFlags {
            pd,
            pg,
            pn,
            pm,
            before,
        } => {
            let mask = state.pred(pg);
            let done = match pm {
                None => exec_brk(state, pd, pg, pn, false, before),
                Some(pm) => exec_brk_prop(state, pd, pg, pn, pm, before),
            };
            done.map(|()| {
                let result = state.pred(pd);
                pred_test_flags(state, mask, result, SveSize::B);
            })
        }
        Op::SveRdffrs { pd, pg } => {
            let mask = state.pred(pg);
            let value = state.ffr_pred() & mask;
            state.set_pred(pd, value);
            pred_test_flags(state, mask, value, SveSize::B);
            Ok(())
        }
        Op::SveExt { zdn, zm, imm } => {
            let a = state.zr(zdn);
            let b = state.zr(zm);
            let n = state.vl_bytes();
            let pos = if u32::from(imm) >= n {
                0
            } else {
                u32::from(imm)
            };
            let mut dst = ZReg::ZERO;
            for i in 0..n {
                let j = pos + i;
                let byte = if j < n {
                    a.lane(SveSize::B, j)
                } else {
                    b.lane(SveSize::B, j - n)
                };
                dst.set_lane(SveSize::B, i, byte);
            }
            state.set_zr(zdn, dst);
            Ok(())
        }
        _ => return None,
    };
    Some(result.map(|()| next_pc(inst)))
}

fn fp_indexed(
    state: &mut CpuState,
    zd: Reg,
    zn: Reg,
    zm: Reg,
    index: u8,
    size: SveSize,
    op: SveFpIndexedOp,
) {
    let env = fp_env(state);
    let a = state.zr(zn);
    let m = state.zr(zm);
    let mut dst = state.zr(zd);
    let per_segment = 16 / size.bytes();
    let mut flags = rox_softfloat::FpFlags::empty();
    for e in 0..elements(state, size) {
        let segment_base = e - e % per_segment;
        let b = m.lane(size, segment_base + u32::from(index));
        let (value, raised) = match op {
            SveFpIndexedOp::Mul => {
                fp_binary_lane(size, a.lane(size, e), b, SveFpBinaryOp::Mul, env)
            }
            SveFpIndexedOp::Mla => fp_fma_lane(
                size,
                dst.lane(size, e),
                a.lane(size, e),
                b,
                SveFpFmaOp::Mla,
                env,
            ),
            SveFpIndexedOp::Mls => fp_fma_lane(
                size,
                dst.lane(size, e),
                a.lane(size, e),
                b,
                SveFpFmaOp::Mls,
                env,
            ),
        };
        dst.set_lane(size, e, value);
        flags |= raised;
    }
    if op == SveFpIndexedOp::Mul {
        // FMUL (indexed) is unpredicated and constructive: every element was written above,
        // and the bits above the live vector length are zeroed by `set_zr`'s contract.
    }
    state.set_zr(zd, dst);
    fp_flags(state, flags);
}

/// The predicate-writing compare loop: active elements set their bit when `rel` holds,
/// every other bit is zero, and NZCV follows `PredTest(Pg, result)`.
fn compare(
    state: &mut CpuState,
    pd: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    mut rel: impl FnMut(u32, u64) -> bool,
) {
    let p = state.pred(pg);
    let a = state.zr(zn);
    let mut dst = PReg::ZERO;
    for e in 0..elements(state, size) {
        if active(p, size, e) && rel(e, a.lane(size, e)) {
            dst.set_bit(pred_index(size, e), true);
        }
    }
    state.set_pred(pd, dst);
    pred_test_flags(state, p, dst, size);
}

fn unsigned_rel(kind: SveCmpUKind, a: u64, b: u64) -> bool {
    match kind {
        SveCmpUKind::Hs => a >= b,
        SveCmpUKind::Hi => a > b,
        SveCmpUKind::Lo => a < b,
        SveCmpUKind::Ls => a <= b,
    }
}

fn wide_rel(cond: SveCmpWideCond, a: u64, size: SveSize, b: u64) -> bool {
    let sa = rox_sem::sign_extend(a, size.bits()) as i64;
    let sb = b as i64;
    match cond {
        SveCmpWideCond::Eq => sa == sb,
        SveCmpWideCond::Ne => sa != sb,
        SveCmpWideCond::Gt => sa > sb,
        SveCmpWideCond::Ge => sa >= sb,
        SveCmpWideCond::Lt => sa < sb,
        SveCmpWideCond::Le => sa <= sb,
        SveCmpWideCond::Hi => a > b,
        SveCmpWideCond::Hs => a >= b,
        SveCmpWideCond::Lo => a < b,
        SveCmpWideCond::Ls => a <= b,
    }
}

struct Gather {
    zt: Reg,
    pg: Reg,
    rn: Reg,
    zm: Reg,
    imm: u8,
    mode: SveGatherMode,
    scaled: bool,
    msize: SveSize,
    esize: SveSize,
    store: bool,
    signed: bool,
    first_fault: bool,
}

fn gather(state: &mut CpuState, mem: &mut impl Memory, g: Gather) -> Result<(), Trap> {
    let p = state.pred(g.pg);
    let count = elements(state, g.esize);
    let mbytes = g.msize.bytes() as usize;
    let shift = if g.scaled { g.msize.log2_bytes() } else { 0 };
    let offsets = state.zr(g.zm);
    let bases = state.zr(g.rn);
    let scalar = state.xr_sp(g.rn);
    let esize = g.esize;
    let address = |e: u32| -> u64 {
        match g.mode {
            SveGatherMode::VecImm => {
                let base = bases.lane(esize, e);
                base.wrapping_add(u64::from(g.imm) * mbytes as u64)
            }
            SveGatherMode::Off64 => scalar.wrapping_add(offsets.lane(esize, e) << shift),
            SveGatherMode::Uxtw => {
                scalar.wrapping_add((offsets.lane(esize, e) & 0xffff_ffff) << shift)
            }
            SveGatherMode::Sxtw => scalar.wrapping_add(
                rox_sem::sign_extend(offsets.lane(esize, e) & 0xffff_ffff, 32) << shift,
            ),
        }
    };
    if g.store {
        let src = state.zr(g.zt);
        let mut probe = [0u8; 8];
        for e in 0..count {
            if active(p, esize, e) {
                let a = address(e);
                mem.read(a, &mut probe[..mbytes])
                    .map_err(|error| crate::mem_trap(a, error))?;
            }
        }
        for e in 0..count {
            if active(p, esize, e) {
                write_value(mem, address(e), mbytes as u8, src.lane(esize, e))?;
            }
        }
        return Ok(());
    }
    let extend = |value: u64| -> u64 {
        if g.signed {
            rox_sem::sign_extend(value, g.msize.bits())
        } else {
            value
        }
    };
    let mut dst = ZReg::ZERO;
    if !g.first_fault {
        for e in 0..count {
            if active(p, esize, e) {
                dst.set_lane(esize, e, extend(read_value(mem, address(e), mbytes as u8)?));
            }
        }
        state.set_zr(g.zt, dst);
        return Ok(());
    }
    // LDFF1*: the first active element faults normally; a later fault clears FFR from that
    // element onwards and leaves the destination elements from there zero.
    let mut ffr = state.ffr_pred();
    let mut first = true;
    let mut faulted = false;
    for e in 0..count {
        if !faulted && active(p, esize, e) {
            let a = address(e);
            if first {
                first = false;
                dst.set_lane(esize, e, extend(read_value(mem, a, mbytes as u8)?));
            } else {
                let mut data = [0u8; 8];
                if mem.read(a, &mut data[..mbytes]).is_ok() {
                    dst.set_lane(esize, e, extend(u64::from_le_bytes(data)));
                } else {
                    faulted = true;
                }
            }
        }
        if faulted {
            ffr.set_bit(pred_index(esize, e), false);
        }
    }
    state.set_ffr_pred(ffr);
    state.set_zr(g.zt, dst);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn last(
    state: &mut CpuState,
    rd: Reg,
    pg: Reg,
    zn: Reg,
    size: SveSize,
    after: bool,
    conditional: bool,
    dest: SveLastDest,
) {
    let p = state.pred(pg);
    let count = elements(state, size);
    let last_active = (0..count).rev().find(|&e| active(p, size, e));
    let mask = if size == SveSize::D {
        u64::MAX
    } else {
        (1u64 << size.bits()) - 1
    };
    let src = state.zr(zn);
    let index = match (last_active, conditional) {
        (None, true) => None,
        (None, false) => Some(if after { 0 } else { count - 1 }),
        (Some(e), _) => Some(if after { (e + 1) % count } else { e }),
    };
    match dest {
        SveLastDest::Vector => {
            if let Some(i) = index {
                let value = src.lane(size, i);
                let mut dst = ZReg::ZERO;
                for e in 0..count {
                    dst.set_lane(size, e, value);
                }
                state.set_zr(rd, dst);
            }
        }
        SveLastDest::Gpr => {
            let value = match index {
                Some(i) => src.lane(size, i),
                None => state.xr(rd) & mask,
            };
            state.set_xr(rd, value);
        }
        SveLastDest::Simd => {
            let value = match index {
                Some(i) => src.lane(size, i),
                None => state.vr(rd) as u64 & mask,
            };
            set_scalar_vector(state, rd, u128::from(value));
        }
    }
}

/// Signed or unsigned saturating `x ± delta` at `width` bits (`x` holds the low bits).
fn sat_step(x: u64, delta: u64, dec: bool, unsigned: bool, width: u32) -> u64 {
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    if unsigned {
        let x = u128::from(x & mask);
        let r = if dec {
            x.saturating_sub(u128::from(delta))
        } else {
            (x + u128::from(delta)).min(u128::from(mask))
        };
        r as u64
    } else {
        let x = rox_sem::sign_extend(x & mask, width) as i64 as i128;
        let max = (1i128 << (width - 1)) - 1;
        let min = -(1i128 << (width - 1));
        let r = if dec {
            x - i128::from(delta)
        } else {
            x + i128::from(delta)
        };
        (r.clamp(min, max) as u64) & mask
    }
}

fn sat_op(op: SveSatOp, a: u64, b: u64, size: SveSize) -> u64 {
    let bits = size.bits();
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let s = |v: u64| rox_sem::sign_extend(v & mask, bits) as i64 as i128;
    let smax = (1i128 << (bits - 1)) - 1;
    let smin = -(1i128 << (bits - 1));
    match op {
        SveSatOp::Sqadd => ((s(a) + s(b)).clamp(smin, smax) as u64) & mask,
        SveSatOp::Sqsub => ((s(a) - s(b)).clamp(smin, smax) as u64) & mask,
        SveSatOp::Uqadd => {
            (u128::from(a & mask) + u128::from(b & mask)).min(u128::from(mask)) as u64
        }
        SveSatOp::Uqsub => (a & mask).saturating_sub(b & mask),
        SveSatOp::Subr => b.wrapping_sub(a) & mask,
    }
}

/// The immediate forms: the immediate is an unsigned value even for SQADD/SQSUB.
fn sat_imm(op: SveSatOp, a: u64, imm: u64, size: SveSize) -> u64 {
    let bits = size.bits();
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let s = rox_sem::sign_extend(a & mask, bits) as i64 as i128;
    let smax = (1i128 << (bits - 1)) - 1;
    let smin = -(1i128 << (bits - 1));
    match op {
        SveSatOp::Sqadd => ((s + i128::from(imm)).clamp(smin, smax) as u64) & mask,
        SveSatOp::Sqsub => ((s - i128::from(imm)).clamp(smin, smax) as u64) & mask,
        _ => sat_op(op, a, imm, size),
    }
}

fn shift_wide(op: SveRevOp, value: u64, amount: u64, size: SveSize) -> u64 {
    let bits = u64::from(size.bits());
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    match op {
        SveRevOp::AsrWide => {
            let s = rox_sem::sign_extend(value, size.bits()) as i64;
            (s >> amount.min(bits - 1)) as u64 & mask
        }
        SveRevOp::LsrWide => {
            if amount >= bits {
                0
            } else {
                (value & mask) >> amount
            }
        }
        _ => {
            if amount >= bits {
                0
            } else {
                (value << amount) & mask
            }
        }
    }
}

fn pred_rev(
    state: &mut CpuState,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    za: Reg,
    size: SveSize,
    op: SveRevOp,
) {
    let p = state.pred(pg);
    let m = state.zr(zm);
    let a = state.zr(za);
    let mut dst = state.zr(zdn);
    let bits = size.bits();
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let per = 8 / size.bytes();
    for e in 0..elements(state, size) {
        if !active(p, size, e) {
            continue;
        }
        let d = dst.lane(size, e);
        let s = m.lane(size, e);
        let sx = |v: u64| rox_sem::sign_extend(v, bits) as i64;
        let shift = |value: u64, amount: u64, kind: u8| -> u64 {
            let amount_bits = u64::from(bits);
            match kind {
                0 => (sx(value) >> amount.min(amount_bits - 1)) as u64 & mask,
                1 => {
                    if amount >= amount_bits {
                        0
                    } else {
                        value >> amount
                    }
                }
                _ => {
                    if amount >= amount_bits {
                        0
                    } else {
                        (value << amount) & mask
                    }
                }
            }
        };
        let r = match op {
            SveRevOp::Bic => d & !s & mask,
            SveRevOp::Smulh => (((i128::from(sx(d)) * i128::from(sx(s))) >> bits) as u64) & mask,
            SveRevOp::Umulh => ((u128::from(d) * u128::from(s)) >> bits) as u64 & mask,
            SveRevOp::AsrWide | SveRevOp::LsrWide | SveRevOp::LslWide => {
                let amount = m.lane(SveSize::D, e / per);
                shift_wide(op, d, amount, size)
            }
            SveRevOp::Subr => s.wrapping_sub(d) & mask,
            SveRevOp::Asrr => shift(s, d, 0),
            SveRevOp::Lsrr => shift(s, d, 1),
            SveRevOp::Lslr => shift(s, d, 2),
            SveRevOp::Sdivr => {
                let (n, q) = (sx(s), sx(d));
                if q == 0 {
                    0
                } else {
                    (n.wrapping_div(q) as u64) & mask
                }
            }
            SveRevOp::Udivr => {
                if d == 0 {
                    0
                } else {
                    s / d
                }
            }
            SveRevOp::Msb => a.lane(size, e).wrapping_sub(d.wrapping_mul(s)) & mask,
        };
        dst.set_lane(size, e, r);
    }
    state.set_zr(zdn, dst);
}

#[allow(clippy::too_many_arguments)]
fn ld1r_ext(
    state: &mut CpuState,
    mem: &mut impl Memory,
    zt: Reg,
    pg: Reg,
    rn: Reg,
    rm: Reg,
    imm: u8,
    msize: SveSize,
    esize: SveSize,
    signed: bool,
    quad: bool,
) -> Result<(), Trap> {
    let p = state.pred(pg);
    let count = elements(state, esize);
    let any = (0..count).any(|e| active(p, esize, e));
    let mut dst = ZReg::ZERO;
    let any = if quad {
        (0..16 / msize.bytes()).any(|e| active(p, esize, e))
    } else {
        any
    };
    if any {
        let base = state.xr_sp(rn);
        if quad {
            let ea = base.wrapping_add(state.xr(rm) << msize.log2_bytes());
            let mut bytes = [0u8; 16];
            mem.read(ea, &mut bytes)
                .map_err(|error| crate::mem_trap(ea, error))?;
            // Only the first 128-bit segment's predicate elements are consulted: the loaded
            // quadword (zero in its inactive elements) is replicated to every segment.
            let per = 16 / msize.bytes();
            for e in 0..count {
                if active(p, esize, e % per) {
                    let start = ((e % per) * msize.bytes()) as usize;
                    let mut word = [0u8; 8];
                    word[..msize.bytes() as usize]
                        .copy_from_slice(&bytes[start..start + msize.bytes() as usize]);
                    dst.set_lane(esize, e, u64::from_le_bytes(word));
                }
            }
        } else {
            let ea = base.wrapping_add(u64::from(imm) * u64::from(msize.bytes()));
            let value = read_value(mem, ea, msize.bytes() as u8)?;
            let value = if signed {
                rox_sem::sign_extend(value, msize.bits())
            } else {
                value
            };
            for e in 0..count {
                if active(p, esize, e) {
                    dst.set_lane(esize, e, value);
                }
            }
        }
    }
    state.set_zr(zt, dst);
    Ok(())
}

fn pred_permute(
    state: &mut CpuState,
    pd: Reg,
    pn: Reg,
    pm: Reg,
    size: SveSize,
    kind: SvePredPermuteKind,
) {
    let a = state.pred(pn);
    let b = state.pred(pm);
    let count = elements(state, size);
    let half = count / 2;
    // A predicate element is `size.bytes()` bits wide and the permutes move whole elements.
    let width = size.bytes();
    let get = |p: PReg, e: u32| -> u8 {
        let mut v = 0u8;
        for k in 0..width {
            v |= u8::from(p.bit(pred_index(size, e) + k)) << k;
        }
        v
    };
    let mut dst = PReg::ZERO;
    let mut put = |e: u32, v: u8| {
        for k in 0..width {
            dst.set_bit(pred_index(size, e) + k, v >> k & 1 != 0);
        }
    };
    match kind {
        SvePredPermuteKind::PunpkLo | SvePredPermuteKind::PunpkHi => {
            let base = if kind == SvePredPermuteKind::PunpkHi {
                count
            } else {
                0
            };
            for e in 0..count {
                put(e, u8::from(a.bit(base + e)));
            }
        }
        SvePredPermuteKind::Rev => {
            for e in 0..count {
                put(e, get(a, count - 1 - e));
            }
        }
        _ => {
            for i in 0..half {
                match kind {
                    SvePredPermuteKind::Zip1 => {
                        put(2 * i, get(a, i));
                        put(2 * i + 1, get(b, i));
                    }
                    SvePredPermuteKind::Zip2 => {
                        put(2 * i, get(a, i + half));
                        put(2 * i + 1, get(b, i + half));
                    }
                    SvePredPermuteKind::Uzp1 => {
                        put(i, get(a, 2 * i));
                        put(i + half, get(b, 2 * i));
                    }
                    SvePredPermuteKind::Uzp2 => {
                        put(i, get(a, 2 * i + 1));
                        put(i + half, get(b, 2 * i + 1));
                    }
                    SvePredPermuteKind::Trn1 => {
                        put(2 * i, get(a, 2 * i));
                        put(2 * i + 1, get(b, 2 * i));
                    }
                    _ => {
                        put(2 * i, get(a, 2 * i + 1));
                        put(2 * i + 1, get(b, 2 * i + 1));
                    }
                }
            }
        }
    }
    state.set_pred(pd, dst);
}
