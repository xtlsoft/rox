//! T0 execution of the SME foundation and the spec-pinned SME2 subset.
//!
//! The FEAT_SME1 surface is complete: streaming mode and ZA state (`SMSTART/SMSTOP`),
//! `ZERO`, `MOVA` between a ZA tile slice and a Z register, the ZA forms of
//! `LD1B/H/W/D`/`ST1B/H/W/D`, the quadword `MOVA`/`LD1Q`/`ST1Q` forms, `LDR/STR ZA`,
//! `ADDHA/ADDVA`, the signed/unsigned/mixed-signedness integer outer products, the
//! single-precision and double-precision floating-point outer products, and the bf16-widening
//! `BFMOPA/BFMOPS`.
//!
//! The SME2 subset is `LDR/STR ZT0`, `ZERO {ZT0}`, FEAT_SME_LUTv2's vector `MOVT`, the
//! consecutive `LUTI2`/`LUTI4` forms and the two-way 16-bit-source integer outer products.
//! The scalar `MOVT` encodings are decoded but execute as UNDEFINED because the Arm ARM
//! defines them as Non-debug-state-only and rox models no Debug state. ZT0 access is gated by
//! `SMCR_EL1.EZT0 && SMCR_EL3.EZT0`; HWCAP_SME2 remains clear because the rest of the SME2
//! surface (multi-vector predicate-as-counter loads/stores and the optional FP16/bf16/FP8
//! groups) is not implemented.
//!
//! ZA is the architectural SVL-byte square (64 rows of 64 bytes at SVL = 512 bits). For an
//! element size of `2^esz` bytes there are `2^esz` tiles and `64 / 2^esz` rows per tile; tile
//! `T`, slice `N` maps to ZA row `T + N * 2^esz`. A horizontal slice covers a whole ZA row; a
//! vertical slice has element `e` in ZA row `T + e * 2^esz` at the slice's column. This is the
//! same mapping qemu 8.2.2 uses and the one described in `docs/SME.md`.
//!
//! Predicates follow the SVE byte-lane rule: element `e` of size `2^esz` bytes is active iff
//! predicate bit `e << esz` is set. While PSTATE.SM is set the predicate width is the SVL, so
//! \`PTRUE\` and the rest of SVE build predicates at streaming width.
//!
//! A ZA access with PSTATE.ZA clear (and, for `MOVA`/\`LD1\`/\`ST1\`, with PSTATE.SM clear too) is
//! UNDEFINED, matching the architecture and qemu's `SME_ET_InactiveZA`/`SME_ET_NotStreaming`
//! traps. A load stages its active elements before touching ZA and a store probes every active
//! element before writing, so a fault leaves architectural state unchanged.

use rox_a64::{
    Inst, Op, Reg, Sme2ClampOp, Sme2CvtOp, Sme2DotOp, Sme2PermuteOp, Sme2RshrOp, Sme2VecOp,
    Sme2WidenMacOp, Sme2ZaForm, Sme2ZaMlaOp, Sme2ZaOp, SmeOuter4FpKind, SmeOuterFpKind, SveSize,
};
use rox_mem::Memory;
use rox_softfloat::{F16, F32, F64, FpEnv, FpFlags, IntRound, RoundingMode};
use rox_state::{CpuState, SVL_BYTES, ZA_ROWS, ZReg};

use crate::{Trap, next_pc};

/// Execute one SME instruction, or return `None` when the operation is not SME.
pub(crate) fn exec(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
) -> Option<Result<u64, Trap>> {
    let result = match inst.op {
        Op::SmeSvcr { sm, za, start } => {
            exec_svcr(state, sm, za, start);
            Ok(())
        }
        Op::SmeZero { mask } => exec_zero(state, inst, mask),
        Op::SmeMova {
            size,
            tile,
            off,
            ws,
            vertical,
            pg,
            zr,
            to_vec,
        } => exec_mova(state, inst, size, tile, off, ws, vertical, pg, zr, to_vec),
        Op::SmeLdSt1 {
            size,
            tile,
            off,
            ws,
            vertical,
            pg,
            rn,
            rm,
            store,
        } => exec_ldst1(
            state, mem, inst, size, tile, off, ws, vertical, pg, rn, rm, store,
        ),
        Op::SmeMovaQ {
            tile,
            ws,
            vertical,
            pg,
            zr,
            to_vec,
        } => exec_mova_q(state, inst, tile, ws, vertical, pg, zr, to_vec),
        Op::SmeMovaMulti {
            to_vec,
            zero,
            array,
            quad,
            size,
            nreg,
            tile,
            off,
            ws,
            vertical,
            zr,
        } => exec_mova_multi(
            state, inst, to_vec, zero, array, quad, size, nreg, tile, off, ws, vertical, zr,
        ),
        Op::SmeLdStQ {
            tile,
            ws,
            vertical,
            pg,
            rn,
            rm,
            store,
        } => exec_ldst_q(state, mem, inst, tile, ws, vertical, pg, rn, rm, store),
        Op::SmeZaMem { store, rv, rn, imm } => exec_za_mem(state, mem, inst, store, rv, rn, imm),
        Op::SmeAddVec {
            va,
            size,
            zad,
            zn,
            pn,
            pm,
        } => exec_add_vec(state, inst, va, size, zad, zn, pn, pm),
        Op::SmeOuterInt {
            size,
            zad,
            zn,
            zm,
            pn,
            pm,
            unsigned_n,
            unsigned_m,
            sub,
        } => exec_outer_int(
            state, inst, size, zad, zn, zm, pn, pm, unsigned_n, unsigned_m, sub,
        ),
        Op::SmeOuterFp {
            size,
            zad,
            zn,
            zm,
            pn,
            pm,
            sub,
        } => exec_outer_fp(state, inst, size, zad, zn, zm, pn, pm, sub),
        Op::SmeOuterBf {
            zad,
            zn,
            zm,
            pn,
            pm,
            sub,
        } => exec_outer_bf(state, inst, zad, zn, zm, pn, pm, sub),
        Op::SmeZt0Mem { store, rn } => exec_zt0_mem(state, mem, inst, store, rn),
        Op::SmeZt0Zero => exec_zt0_zero(state, inst),
        // The scalar MOVT forms are architecturally UNDEFINED in Non-debug state, and rox has
        // no Debug-state model.
        Op::SmeZt0MovtScalar { .. } => Err(undefined(inst)),
        Op::SmeZt0MovtVector { off, zt } => exec_zt0_movt_vector(state, inst, off, zt),
        Op::SmeLuti {
            lut4,
            size,
            nreg,
            dstride,
            two_source,
            imm,
            zd,
            zn,
        } => exec_luti(
            state, inst, lut4, size, nreg, dstride, two_source, imm, zd, zn,
        ),
        Op::SmeLuti6Table {
            nreg,
            dstride,
            zd,
            zn,
        } => exec_luti6_table(state, inst, nreg, dstride, zd, zn),
        Op::SmeOuter4 {
            size,
            dest_size,
            zad,
            zn,
            zm,
            nreg_n,
            nreg_m,
            unsigned_n,
            unsigned_m,
            sub,
        } => exec_outer4(
            state, inst, size, dest_size, zad, zn, zm, nreg_n, nreg_m, unsigned_n, unsigned_m, sub,
        ),
        Op::SmeOuterInt2 {
            zad,
            zn,
            zm,
            pn,
            pm,
            unsigned,
            sub,
        } => exec_outer_int2(state, inst, zad, zn, zm, pn, pm, unsigned, sub),
        Op::SmeOuterFp2 {
            dest,
            src,
            kind,
            zad,
            zn,
            zm,
            pn,
            pm,
            sub,
        } => exec_outer_fp2(state, inst, dest, src, kind, zad, zn, zm, pn, pm, sub),
        Op::SmeOuter4Fp {
            dest,
            src,
            kind,
            zad,
            zn,
            zm,
            nreg_n,
            nreg_m,
            sub,
        } => exec_outer4_fp(
            state, inst, dest, src, kind, zad, zn, zm, nreg_n, nreg_m, sub,
        ),
        Op::Sme2VecArith {
            op,
            size,
            bf16,
            nreg,
            multi,
            zdn,
            zm,
        } => exec_sme2_vec_arith(state, inst, op, size, bf16, nreg, multi, zdn, zm),
        Op::Sme2ZaArith {
            op,
            size,
            bf16,
            nreg,
            form,
            rv,
            off,
            zn,
            zm,
        } => exec_sme2_za_arith(state, inst, op, size, bf16, nreg, form, rv, off, zn, zm),
        Op::Sme2WidenMac {
            op,
            dest,
            src,
            nreg,
            multi,
            indexed,
            index,
            rv,
            off,
            zn,
            zm,
        } => exec_sme2_widen_mac(
            state, inst, op, dest, src, nreg, multi, indexed, index, rv, off, zn, zm,
        ),
        Op::Sme2ZaMla {
            op,
            size,
            nreg,
            multi,
            rv,
            off,
            zn,
            zm,
        } => exec_sme2_za_mla(state, inst, op, size, nreg, multi, rv, off, zn, zm),
        Op::Sme2ZaMlaIndexed {
            op,
            size,
            nreg,
            rv,
            off,
            index,
            zn,
            zm,
        } => exec_sme2_za_mla_indexed(state, inst, op, size, nreg, rv, off, index, zn, zm),
        Op::Sme2Dot {
            op,
            dest,
            src,
            nreg,
            multi,
            rv,
            off,
            zn,
            zm,
        } => exec_sme2_dot(state, inst, op, dest, src, nreg, multi, rv, off, zn, zm),
        Op::Sme2DotIndexed {
            op,
            dest,
            src,
            nreg,
            vertical,
            rv,
            off,
            zn,
            zm,
            index,
        } => exec_sme2_dot_indexed(
            state, inst, op, dest, src, nreg, vertical, rv, off, zn, zm, index,
        ),
        Op::Sme2Cvt {
            op,
            to,
            from,
            nreg,
            nsrc,
            zd,
            zn,
        } => exec_sme2_cvt(state, inst, op, to, from, nreg, nsrc, zd, zn),
        Op::Sme2Clamp {
            op,
            size,
            bf16,
            nreg,
            zd,
            zn,
            zm,
        } => exec_sme2_clamp(state, inst, op, size, bf16, nreg, zd, zn, zm),
        Op::Sme2Permute {
            op,
            size,
            quad,
            nreg,
            zd,
            zn,
            zm,
        } => exec_sme2_permute(state, inst, op, size, quad, nreg, zd, zn, zm),
        Op::Sme2Unpack {
            unsigned,
            size,
            nreg,
            zd,
            zn,
        } => exec_sme2_unpack(state, inst, unsigned, size, nreg, zd, zn),
        Op::Sme2Bmop {
            sub,
            zad,
            pn,
            pm,
            zn,
            zm,
        } => exec_sme2_bmop(state, inst, sub, zad, pn, pm, zn, zm),
        Op::Sme2Fvdot {
            bf16,
            rv,
            off,
            zn,
            zm,
            index,
        } => exec_sme2_fvdot(state, inst, bf16, rv, off, zn, zm, index),
        Op::Sme2FvdotFp8 {
            dest,
            top,
            rv,
            off,
            zn,
            zm,
            index,
        } => exec_sme2_fvdot_fp8(state, inst, dest, top, rv, off, zn, zm, index),
        Op::Sme2Rshr {
            op,
            size,
            src,
            nsrc,
            interleaved,
            shift,
            zd,
            zn,
        } => exec_sme2_rshr(state, inst, op, size, src, nsrc, interleaved, shift, zd, zn),
        Op::Sme2Sel {
            pn,
            size,
            nreg,
            zd,
            zn,
            zm,
        } => exec_sme2_sel(state, inst, pn, size, nreg, zd, zn, zm),
        _ => return None,
    };
    Some(result.map(|()| next_pc(inst)))
}

#[inline]
fn undefined(inst: &Inst) -> Trap {
    Trap::Undefined {
        pc: inst.addr,
        word: inst.word,
    }
}

/// Execute `SMSTART/SMSTOP`: MSR SVCR{SM,ZA}, #imm.
fn exec_svcr(state: &mut CpuState, sm: bool, za: bool, start: bool) {
    let mut mask = 0u64;
    if sm {
        mask |= u64::from(rox_state::SVCR_SM);
    }
    if za {
        mask |= u64::from(rox_state::SVCR_ZA);
    }
    // The immediate is 0 for SMSTOP and 1 for SMSTART on every selected field.
    let value = if start { mask } else { 0 };
    state.write_svcr(value, mask);
}

/// Execute `ZERO {<mask>}`: requires PSTATE.ZA, not streaming mode.
fn exec_zero(state: &mut CpuState, inst: &Inst, mask: u8) -> Result<(), Trap> {
    if !state.za_enabled() {
        return Err(undefined(inst));
    }
    state.za.clear_mask(mask);
    Ok(())
}

/// Geometry of one ZA tile slice.
struct Slice {
    /// First ZA row covered by the slice (horizontal) or by element 0 (vertical).
    base_row: u32,
    /// ZA row stride between consecutive elements of a vertical slice.
    row_stride: u32,
    /// Byte column of element 0 within its ZA row (0 for a horizontal slice).
    base_column: u32,
    /// Bytes per element.
    element_bytes: u32,
    /// Number of elements in the slice.
    elements: u32,
    vertical: bool,
}

impl Slice {
    fn new(size: SveSize, tile: u8, off: u8, ws_value: u64, vertical: bool) -> Slice {
        Slice::with_esz(size.log2_bytes(), tile, off, ws_value, vertical)
    }

    /// Build a slice for an element size of `2^esz` bytes. `esz = 4` is the quadword form:
    /// sixteen tiles of four 16-byte elements, with the slice index still `(Ws + off) mod 4`.
    fn with_esz(esz: u32, tile: u8, off: u8, ws_value: u64, vertical: bool) -> Slice {
        let tiles = 1u32 << esz;
        let rows_per_tile = (ZA_ROWS as u32) >> esz;
        let index = (ws_value as u32).wrapping_add(u32::from(off)) % rows_per_tile;
        let element_bytes = 1u32 << esz;
        if vertical {
            Slice {
                base_row: u32::from(tile),
                row_stride: tiles,
                base_column: index * element_bytes,
                element_bytes,
                elements: rows_per_tile,
                vertical: true,
            }
        } else {
            Slice {
                base_row: u32::from(tile) + index * tiles,
                row_stride: 0,
                base_column: 0,
                element_bytes,
                elements: rows_per_tile,
                vertical: false,
            }
        }
    }

    /// Build the slice with a caller-supplied slice index (the multi-vector forms round the
    /// index to the destination group size before applying the immediate).
    fn for_index(esz: u32, tile: u8, index: u32, vertical: bool) -> Slice {
        let tiles = 1u32 << esz;
        let rows_per_tile = (ZA_ROWS as u32) >> esz;
        let element_bytes = 1u32 << esz;
        if vertical {
            Slice {
                base_row: u32::from(tile),
                row_stride: tiles,
                base_column: index * element_bytes,
                element_bytes,
                elements: rows_per_tile,
                vertical: true,
            }
        } else {
            Slice {
                base_row: u32::from(tile) + index * tiles,
                row_stride: 0,
                base_column: 0,
                element_bytes,
                elements: rows_per_tile,
                vertical: false,
            }
        }
    }

    /// ZA row holding element `e`.
    #[inline]
    fn row(&self, e: u32) -> u32 {
        self.base_row + e * self.row_stride
    }

    /// ZA column holding the first byte of element `e`.
    ///
    /// A horizontal slice walks along one row; a vertical slice is a fixed column with the
    /// elements striding down rows.
    #[inline]
    fn column(&self, e: u32) -> u32 {
        if self.vertical {
            self.base_column
        } else {
            self.base_column + e * self.element_bytes
        }
    }

    /// Predicate bit governing element `e`.
    #[inline]
    fn pred_bit(&self, e: u32) -> u32 {
        e * self.element_bytes
    }
}

/// Execute `MOVA` between a ZA tile slice and a vector register.
#[allow(clippy::too_many_arguments)]
fn exec_mova(
    state: &mut CpuState,
    inst: &Inst,
    size: SveSize,
    tile: u8,
    off: u8,
    ws: Reg,
    vertical: bool,
    pg: Reg,
    zr: Reg,
    to_vec: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let ws_value = state.xr(ws);
    let slice = Slice::new(size, tile, off, ws_value, vertical);
    let p = state.pred(pg);

    if to_vec {
        // Inactive lanes keep their old vector value (MOVA is the /M form).
        let mut dst = state.zr(zr);
        for e in 0..slice.elements {
            if p.bit(slice.pred_bit(e)) {
                let mut value = 0u64;
                for b in 0..slice.element_bytes {
                    value |= u64::from(state.za.byte(slice.row(e), slice.column(e) + b)) << (8 * b);
                }
                dst.set_lane(size, e, value);
            }
        }
        state.set_zr(zr, dst);
    } else {
        // Inactive elements keep the old ZA contents.
        let src = state.zr(zr);
        for e in 0..slice.elements {
            if p.bit(slice.pred_bit(e)) {
                let value = src.lane(size, e);
                for b in 0..slice.element_bytes {
                    state
                        .za
                        .set_byte(slice.row(e), slice.column(e) + b, (value >> (8 * b)) as u8);
                }
            }
        }
    }
    Ok(())
}

/// Execute `LD1B/H/W/D` or `ST1B/H/W/D` on a ZA tile slice.
#[allow(clippy::too_many_arguments)]
fn exec_ldst1(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    size: SveSize,
    tile: u8,
    off: u8,
    ws: Reg,
    vertical: bool,
    pg: Reg,
    rn: Reg,
    rm: Reg,
    store: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let ea = state
        .xr_sp(rn)
        .wrapping_add(state.xr(rm).wrapping_shl(size.log2_bytes()));
    let ws_value = state.xr(ws);
    let slice = Slice::new(size, tile, off, ws_value, vertical);
    let p = state.pred(pg);
    let esz = slice.element_bytes as usize;

    if store {
        // Probe every active element before writing anything, matching the contiguous SVE
        // store contract: a fault cannot leave a partial store behind.
        let mut probe = [0u8; 8];
        for e in 0..slice.elements {
            if p.bit(slice.pred_bit(e)) {
                let address = ea.wrapping_add(u64::from(e) * slice.element_bytes as u64);
                mem.read(address, &mut probe[..esz])
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
        for e in 0..slice.elements {
            if p.bit(slice.pred_bit(e)) {
                let address = ea.wrapping_add(u64::from(e) * slice.element_bytes as u64);
                let mut value = [0u8; 8];
                for (b, byte) in value.iter_mut().take(esz).enumerate() {
                    *byte = state.za.byte(slice.row(e), slice.column(e) + b as u32);
                }
                mem.write(address, &value[..esz])
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
    } else {
        // Stage the whole slice first: LD1 is /Z, so inactive elements load zero, and a fault
        // must leave ZA unchanged.
        let mut stage = [0u8; SVL_BYTES as usize];
        for e in 0..slice.elements {
            if p.bit(slice.pred_bit(e)) {
                let address = ea.wrapping_add(u64::from(e) * slice.element_bytes as u64);
                let start = e as usize * esz;
                mem.read(address, &mut stage[start..start + esz])
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
        for e in 0..slice.elements {
            let start = e as usize * esz;
            let row = slice.row(e);
            let column = slice.column(e) as usize;
            state.za.row_mut(row)[column..column + esz].copy_from_slice(&stage[start..start + esz]);
        }
    }
    Ok(())
}

/// Execute the quadword `MOVA` form between a ZA tile slice and a Z register.
///
/// A quadword element is 16 bytes. There are sixteen tiles, each with four slices; the slice
/// index is `Ws mod 4`, tile `T` slice `N` lives at ZA row `T + 16N`, and the horizontal
/// element `e` is the 16 bytes at column `16e`. Inactive lanes merge, exactly like the other
/// MOVA forms.
#[allow(clippy::too_many_arguments)]
fn exec_mova_q(
    state: &mut CpuState,
    inst: &Inst,
    tile: u8,
    ws: Reg,
    vertical: bool,
    pg: Reg,
    zr: Reg,
    to_vec: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let ws_value = state.xr(ws);
    let slice = Slice::with_esz(4, tile, 0, ws_value, vertical);
    let pred = state.pred(pg);
    if to_vec {
        let mut dst = state.zr(zr);
        for e in 0..slice.elements {
            if pred.bit(e * 16) {
                let mut value = 0u128;
                for b in 0..16u32 {
                    value |=
                        u128::from(state.za.byte(slice.row(e), slice.column(e) + b)) << (8 * b);
                }
                dst.words[2 * e as usize] = value as u64;
                dst.words[2 * e as usize + 1] = (value >> 64) as u64;
            }
        }
        state.set_zr(zr, dst);
    } else {
        let src = state.zr(zr);
        for e in 0..slice.elements {
            if pred.bit(e * 16) {
                let value = (u128::from(src.words[2 * e as usize + 1]) << 64)
                    | u128::from(src.words[2 * e as usize]);
                for b in 0..16u32 {
                    state
                        .za
                        .set_byte(slice.row(e), slice.column(e) + b, (value >> (8 * b)) as u8);
                }
            }
        }
    }
    Ok(())
}

/// Execute `LD1Q`/`ST1Q` on a quadword ZA tile slice.
///
/// The address is `Xn + (Xm << 4)`. LD1 is `Pg/Z`: it stages every active element and zeroes
/// inactive ones. ST1 probes every active element before writing any of them.
#[allow(clippy::too_many_arguments)]
fn exec_ldst_q(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    tile: u8,
    ws: Reg,
    vertical: bool,
    pg: Reg,
    rn: Reg,
    rm: Reg,
    store: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let base = state.xr_sp(rn).wrapping_add(state.xr(rm).wrapping_shl(4));
    let ws_value = state.xr(ws);
    let slice = Slice::with_esz(4, tile, 0, ws_value, vertical);
    let pred = state.pred(pg);
    if store {
        let mut probe = [0u8; 16];
        for e in 0..slice.elements {
            if pred.bit(e * 16) {
                let address = base.wrapping_add(u64::from(e) * 16);
                mem.read(address, &mut probe)
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
        for e in 0..slice.elements {
            if pred.bit(e * 16) {
                let address = base.wrapping_add(u64::from(e) * 16);
                let mut value = [0u8; 16];
                for (b, byte) in value.iter_mut().enumerate() {
                    *byte = state.za.byte(slice.row(e), slice.column(e) + b as u32);
                }
                mem.write(address, &value)
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
    } else {
        let mut stage = [0u8; 64];
        for e in 0..slice.elements {
            if pred.bit(e * 16) {
                let address = base.wrapping_add(u64::from(e) * 16);
                let start = e as usize * 16;
                mem.read(address, &mut stage[start..start + 16])
                    .map_err(|error| crate::mem_trap(address, error))?;
            }
        }
        for e in 0..slice.elements {
            let start = e as usize * 16;
            let row = slice.row(e);
            let column = slice.column(e) as usize;
            state.za.row_mut(row)[column..column + 16].copy_from_slice(&stage[start..start + 16]);
        }
    }
    Ok(())
}

/// Execute `LDR/STR ZA`: move one complete ZA row to or from memory.
///
/// The row is `(Wv + imm) mod (SVL / 8)` and the address is `Xn + imm * (SVL / 8)`, which is
/// the architectural `#imm, MUL VL` scaling. Only PSTATE.ZA is required. A load stages the
/// whole row before committing it and a store probes it before writing, so a fault leaves both
/// ZA and memory unchanged.
fn exec_za_mem(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    store: bool,
    rv: Reg,
    rn: Reg,
    imm: u8,
) -> Result<(), Trap> {
    if !state.za_enabled() {
        return Err(undefined(inst));
    }
    let offset = u64::from(imm);
    let row = (state.xr(rv) as u32).wrapping_add(imm as u32) % SVL_BYTES;
    let address = state
        .xr_sp(rn)
        .wrapping_add(offset.wrapping_mul(u64::from(SVL_BYTES)));
    let mut buffer = [0u8; SVL_BYTES as usize];
    if store {
        buffer.copy_from_slice(state.za.row(row));
        let mut probe = [0u8; SVL_BYTES as usize];
        mem.read(address, &mut probe)
            .map_err(|error| crate::mem_trap(address, error))?;
        mem.write(address, &buffer)
            .map_err(|error| crate::mem_trap(address, error))?;
    } else {
        mem.read(address, &mut buffer)
            .map_err(|error| crate::mem_trap(address, error))?;
        state.za.row_mut(row).copy_from_slice(&buffer);
    }
    Ok(())
}

/// Read an unsigned integer element of `bytes` bytes from ZA.
#[inline]
fn za_read(state: &CpuState, row: u32, column: u32, bytes: u32) -> u64 {
    let mut value = 0u64;
    for b in 0..bytes {
        value |= u64::from(state.za.byte(row, column + b)) << (8 * b);
    }
    value
}

/// Write the low `bytes` bytes of `value` into ZA.
#[inline]
fn za_write(state: &mut CpuState, row: u32, column: u32, bytes: u32, value: u64) {
    for b in 0..bytes {
        state.za.set_byte(row, column + b, (value >> (8 * b)) as u8);
    }
}

/// Execute `ADDHA/ADDVA <ZAda>.<T>, <Pn>/M, <Pm>/M, <Zn>.<T>`.
///
/// ADDHA adds the column element `Zn[c]` to every active element of the tile, so each active
/// row receives the same vector; ADDVA adds the row element `Zn[r]` across the row. Predicate
/// bit `r * element_bytes` selects row `r` and `c * element_bytes` selects column `c`,
/// matching the SVE byte-lane rule and qemu's `sme_addha_s`/`sme_addva_s` helpers.
#[allow(clippy::too_many_arguments)]
fn exec_add_vec(
    state: &mut CpuState,
    inst: &Inst,
    va: bool,
    size: SveSize,
    zad: u8,
    zn: Reg,
    pn: Reg,
    pm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let bytes = size.bytes();
    let elements = SVL_BYTES / bytes;
    let pred_n = state.pred(pn);
    let pred_m = state.pred(pm);
    let src = state.zr(zn);
    for r in 0..elements {
        if !pred_n.bit(r * bytes) {
            continue;
        }
        let row = u32::from(zad) + r * bytes;
        for c in 0..elements {
            if !pred_m.bit(c * bytes) {
                continue;
            }
            let addend = src.lane(size, if va { r } else { c });
            let column = c * bytes;
            let old = za_read(state, row, column, bytes);
            let value = if bytes == 4 {
                u64::from((old as u32).wrapping_add(addend as u32))
            } else {
                old.wrapping_add(addend)
            };
            za_write(state, row, column, bytes, value);
        }
    }
    Ok(())
}

/// Execute an integer outer product: `SMOPA/SMOPS`, `UMOPA/UMOPS`, `SUMOPA/SUMOPS` and
/// `USMOPA/USMOPS`.
///
/// For a destination element at row `r`, column `c` the instruction adds (or subtracts) the
/// dot product of four consecutive source elements `Zn[r*4+k] * Zm[c*4+k]`. Following the Arm
/// pseudocode, term `k` is gated by predicate bits `(r*4+k)*src_bytes` and
/// `(c*4+k)*src_bytes`: the predicate is per source element, not merely per destination row or
/// column. Each source has its own signedness, so the two flags are independent (SUMOPA is
/// signed Zn by unsigned Zm; USMOPA is the other mix). The destination is a 32-bit ZA tile for
/// byte sources and the FEAT_SME_I16I64 64-bit ZA tile for halfword sources; row `r` of tile
/// `zad` lives at ZA row `zad + r*4` or `zad + r*8` respectively.
#[allow(clippy::too_many_arguments)]
fn exec_outer_int(
    state: &mut CpuState,
    inst: &Inst,
    size: SveSize,
    zad: u8,
    zn: Reg,
    zm: Reg,
    pn: Reg,
    pm: Reg,
    unsigned_n: bool,
    unsigned_m: bool,
    sub: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let src_bytes = size.bytes();
    let dest_bytes = if size == SveSize::B { 4 } else { 8 };
    let count = dest_bytes / src_bytes;
    let elements = SVL_BYTES / dest_bytes;
    let pred_n = state.pred(pn);
    let pred_m = state.pred(pm);
    let src_n = state.zr(zn);
    let src_m = state.zr(zm);
    for r in 0..elements {
        for c in 0..elements {
            let mut sum = 0i64;
            for k in 0..count {
                let n_index = r * count + k;
                let m_index = c * count + k;
                if !pred_n.bit(n_index * src_bytes) || !pred_m.bit(m_index * src_bytes) {
                    continue;
                }
                let a = src_n.lane(size, n_index);
                let b = src_m.lane(size, m_index);
                // Each source has its own signedness; the pseudocode calls Int(elem, unsigned).
                let (a, b) = if size == SveSize::B {
                    let a = if unsigned_n {
                        i64::from(a as u8)
                    } else {
                        i64::from(a as u8 as i8)
                    };
                    let b = if unsigned_m {
                        i64::from(b as u8)
                    } else {
                        i64::from(b as u8 as i8)
                    };
                    (a, b)
                } else {
                    let a = if unsigned_n {
                        i64::from(a as u16)
                    } else {
                        i64::from(a as u16 as i16)
                    };
                    let b = if unsigned_m {
                        i64::from(b as u16)
                    } else {
                        i64::from(b as u16 as i16)
                    };
                    (a, b)
                };
                sum = sum.wrapping_add(a.wrapping_mul(b));
            }
            let row = u32::from(zad) + r * dest_bytes;
            let column = c * dest_bytes;
            let old = za_read(state, row, column, dest_bytes);
            let value = if sub {
                old.wrapping_sub(sum as u64)
            } else {
                old.wrapping_add(sum as u64)
            };
            za_write(state, row, column, dest_bytes, value);
        }
    }
    Ok(())
}

/// Execute a floating-point outer product: `FMOPA/FMOPS <ZAda>.<T>, Pn/M, Pm/M, Zn.T, Zm.T`.
///
/// ZA element `(r, c)` becomes `Zn[r] * Zm[c] + ZA[r][c]`, fused with a single rounding step.
/// Predicate bit `r * element_bytes` selects rows and `c * element_bytes` selects columns (one
/// bit per destination element, unlike the integer forms). FMOPS flips the sign bit of `Zn`
/// instead of using a separate negate, which is what the Arm pseudocode and qemu do. The
/// operation uses FPCR's rounding mode, flush-to-zero and default-NaN controls and does
/// **not** update the cumulative FPSR exception flags.
#[allow(clippy::too_many_arguments)]
fn exec_outer_fp(
    state: &mut CpuState,
    inst: &Inst,
    size: SveSize,
    zad: u8,
    zn: Reg,
    zm: Reg,
    pn: Reg,
    pm: Reg,
    sub: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let bytes = size.bytes();
    let elements = SVL_BYTES / bytes;
    let pred_n = state.pred(pn);
    let pred_m = state.pred(pm);
    let src_n = state.zr(zn);
    let src_m = state.zr(zm);
    let env = crate::fp_env(state);
    for r in 0..elements {
        if !pred_n.bit(r * bytes) {
            continue;
        }
        let row = u32::from(zad) + r * bytes;
        for c in 0..elements {
            if !pred_m.bit(c * bytes) {
                continue;
            }
            let column = c * bytes;
            let addend = za_read(state, row, column, bytes);
            let n = src_n.lane(size, r);
            let m = src_m.lane(size, c);
            let result = match size {
                SveSize::S => {
                    let n = (n as u32) ^ (u32::from(sub) << 31);
                    let (value, _) = F32::from_bits(n).fma(
                        F32::from_bits(m as u32),
                        F32::from_bits(addend as u32),
                        env,
                    );
                    u64::from(value.to_bits())
                }
                SveSize::D => {
                    let n = n ^ (u64::from(sub) << 63);
                    let (value, _) =
                        F64::from_bits(n).fma(F64::from_bits(m), F64::from_bits(addend), env);
                    value.to_bits()
                }
                _ => return Err(undefined(inst)),
            };
            za_write(state, row, column, bytes, result);
        }
    }
    Ok(())
}

/// Execute a bf16 widening outer product: `BFMOPA/BFMOPS <ZAda>.S, Pn/M, Pm/M, Zn.H, Zm.H`.
///
/// This is the FEAT_SME widening form (the non-widening `.H` form is SME2). Each destination
/// element is the two-way dot product of a bf16 row pair and a bf16 column pair added to the
/// existing 32-bit ZA element:
///
/// ```text
/// sum = ZA[row][col]
/// sum = BFDotAdd(sum, Zn[2*row], Zn[2*row+1], Zm[2*col], Zm[2*col+1], FPCR)
/// ```
///
/// Per the Arm pseudocode the row/column predicates are per *16-bit source element*: element
/// `2r+k` is active iff predicate bit `(2r+k)*2`. An inactive element is treated as +0.0, and
/// the destination element is written only when at least one of the two pairs is active. BFMOPS
/// negates the (active) row elements, which is exactly the qemu helper's unconditional
/// `xor 0x8000_8000` followed by the predicate masking.
///
/// BFDotAdd follows the standard (EBF=0) BFloat16 rules: each product is rounded to odd, the
/// two products are summed, and the accumulator is added last, all with fixed flush-to-zero,
/// default-NaN and overflow to infinity; FPSR is never updated. `bf16_dot_add` is the same
/// helper the Advanced SIMD BFDOT/BFMMLA paths use.
#[allow(clippy::too_many_arguments)]
fn exec_outer_bf(
    state: &mut CpuState,
    inst: &Inst,
    zad: u8,
    zn: Reg,
    zm: Reg,
    pn: Reg,
    pm: Reg,
    sub: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let dim = SVL_BYTES / 4;
    let pred_n = state.pred(pn);
    let pred_m = state.pred(pm);
    let src_n = state.zr(zn);
    let src_m = state.zr(zm);
    for row in 0..dim {
        // A 32-bit destination element consumes 16-bit source elements 2*row and 2*row+1, so
        // their predicate bits are (2*row)*2 and (2*row+1)*2.
        let prow_0 = pred_n.bit(4 * row);
        let prow_1 = pred_n.bit(4 * row + 2);
        let mut row_pair =
            src_n.lane(SveSize::H, 2 * row) | (src_n.lane(SveSize::H, 2 * row + 1) << 16);
        if sub {
            row_pair ^= 0x8000_8000;
        }
        if !prow_0 {
            row_pair &= 0xffff_0000;
        }
        if !prow_1 {
            row_pair &= 0x0000_ffff;
        }
        for col in 0..dim {
            let pcol_0 = pred_m.bit(4 * col);
            let pcol_1 = pred_m.bit(4 * col + 2);
            if !((prow_0 && pcol_0) || (prow_1 && pcol_1)) {
                continue;
            }
            let mut col_pair =
                src_m.lane(SveSize::H, 2 * col) | (src_m.lane(SveSize::H, 2 * col + 1) << 16);
            if !pcol_0 {
                col_pair &= 0xffff_0000;
            }
            if !pcol_1 {
                col_pair &= 0x0000_ffff;
            }
            let row_za = u32::from(zad) + row * 4;
            let column = col * 4;
            let acc = za_read(state, row_za, column, 4) as u32;
            let value = crate::simd_fp::bf16_dot_add(acc, row_pair as u32, col_pair as u32);
            za_write(state, row_za, column, 4, u64::from(value));
        }
    }
    Ok(())
}

/// Execute `LDR/STR ZT0, [<Xn|SP>]` (FEAT_SME2).
///
/// The whole 512-bit table register moves as 64 byte accesses. The instruction needs both
/// EZT0 enable bits but neither PSTATE.SM nor PSTATE.ZA. A store probes all 64 bytes before
/// writing and a load stages them before committing, so a fault leaves ZT0 and memory
/// unchanged. rox's memory abstraction does not expose an alignment-enforcement switch, so
/// the architectural 16-byte alignment check is not applied (the same choice as the SVE
/// contiguous loads).
fn exec_zt0_mem(
    state: &mut CpuState,
    mem: &mut impl Memory,
    inst: &Inst,
    store: bool,
    rn: Reg,
) -> Result<(), Trap> {
    if !state.ezt0_enabled() {
        return Err(undefined(inst));
    }
    let address = state.xr_sp(rn);
    if store {
        let mut buffer = [0u8; rox_state::ZT0_BYTES];
        buffer.copy_from_slice(&state.zt0.bytes);
        let mut probe = [0u8; rox_state::ZT0_BYTES];
        mem.read(address, &mut probe)
            .map_err(|error| crate::mem_trap(address, error))?;
        mem.write(address, &buffer)
            .map_err(|error| crate::mem_trap(address, error))?;
    } else {
        let mut buffer = [0u8; rox_state::ZT0_BYTES];
        mem.read(address, &mut buffer)
            .map_err(|error| crate::mem_trap(address, error))?;
        state.zt0.bytes = buffer;
    }
    Ok(())
}

/// Execute `ZERO {ZT0}` (FEAT_SME2). Requires EZT0, not PSTATE.ZA or PSTATE.SM.
fn exec_zt0_zero(state: &mut CpuState, inst: &Inst) -> Result<(), Trap> {
    if !state.ezt0_enabled() {
        return Err(undefined(inst));
    }
    state.zt0.clear();
    Ok(())
}

/// Execute `MOVT ZT0{[<offs>, MUL VL]}, <Zt>` (FEAT_SME_LUTv2).
///
/// The low SVL bits of `Zt` replace one `MUL VL` slot of ZT0. Index zero zeroes the whole
/// table first (so the bits above SVL are zero); a non-zero index preserves the slots it does
/// not address. The slot is `imm mod (512 / SVL)`.
fn exec_zt0_movt_vector(state: &mut CpuState, inst: &Inst, off: u8, zt: Reg) -> Result<(), Trap> {
    if !state.streaming() || !state.ezt0_enabled() {
        return Err(undefined(inst));
    }
    let bits = state.svl_bits() as usize;
    let bytes = bits / 8;
    let slots = 512 / bits;
    let offset = usize::from(off) % slots;
    let mut result = if off == 0 {
        [0u8; rox_state::ZT0_BYTES]
    } else {
        state.zt0.bytes
    };
    let source = state.zr(zt).to_bytes();
    let start = offset * bytes;
    result[start..start + bytes].copy_from_slice(&source[..bytes]);
    state.zt0.bytes = result;
    Ok(())
}

/// Execute the multi-vector MOVA/MOVAZ forms (FEAT_SME2 and FEAT_SME2p1).
///
/// The array forms move whole ZA rows: with SVL bytes there are SVL/8 vector groups, a
/// two-register group strides by half of them and a four-register group by a quarter. The
/// tile forms move a rounded group of consecutive slices: the first slice is
/// ((Ws - Ws MOD nreg) + off) MOD slices, and each later register uses the next slice. MOVAZ
/// additionally zeroes the source array rows or tile slices after the read.
#[allow(clippy::too_many_arguments)]
fn exec_mova_multi(
    state: &mut CpuState,
    inst: &Inst,
    to_vec: bool,
    zero: bool,
    array: bool,
    quad: bool,
    size: SveSize,
    nreg: u8,
    tile: u8,
    off: u8,
    ws: Reg,
    vertical: bool,
    zr: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let svl = SVL_BYTES;
    if array {
        let vectors = state.svl_bits() / 8;
        let stride = vectors / u32::from(nreg);
        let base = state.xr(ws) as u32;
        let mut vector = base.wrapping_add(u32::from(off)) % stride;
        for r in 0..u32::from(nreg) {
            if to_vec {
                let mut bytes = [0u8; rox_state::ZREG_BYTES];
                bytes[..svl as usize].copy_from_slice(state.za.row(vector));
                state.set_zr(zr + r as u8, ZReg::from_bytes(&bytes));
                if zero {
                    state.za.row_mut(vector)[..svl as usize].fill(0);
                }
            } else {
                let bytes = state.zr(zr + r as u8).to_bytes();
                state.za.row_mut(vector)[..svl as usize].copy_from_slice(&bytes[..svl as usize]);
            }
            vector += stride;
        }
        return Ok(());
    }

    let esz = if quad { 4 } else { size.log2_bytes() };
    let slices = svl >> esz;
    let index = state.xr(ws) as u32;
    let start = if nreg == 1 {
        index.wrapping_add(u32::from(off)) % slices
    } else {
        let group = u32::from(nreg);
        (index - index % group).wrapping_add(u32::from(off)) % slices
    };
    for r in 0..u32::from(nreg) {
        let slice = Slice::for_index(esz, tile, start + r, vertical);
        if to_vec {
            let mut dst = ZReg::ZERO;
            for e in 0..slice.elements {
                let value = slice_read(state, &slice, e);
                if quad {
                    dst.words[2 * e as usize] = value as u64;
                    dst.words[2 * e as usize + 1] = (value >> 64) as u64;
                } else {
                    dst.set_lane(size, e, value as u64);
                }
            }
            state.set_zr(zr + r as u8, dst);
            if zero {
                slice_zero(state, &slice);
            }
        } else {
            let src = state.zr(zr + r as u8);
            for e in 0..slice.elements {
                let value = if quad {
                    (u128::from(src.words[2 * e as usize + 1]) << 64)
                        | u128::from(src.words[2 * e as usize])
                } else {
                    u128::from(src.lane(size, e))
                };
                slice_write(state, &slice, e, value);
            }
        }
    }
    Ok(())
}

/// Read one element from a ZA slice.
#[inline]
fn slice_read(state: &CpuState, slice: &Slice, e: u32) -> u128 {
    let mut value = 0u128;
    for b in 0..slice.element_bytes {
        value |= u128::from(state.za.byte(slice.row(e), slice.column(e) + b)) << (8 * b);
    }
    value
}

/// Write one element of a ZA slice.
#[inline]
fn slice_write(state: &mut CpuState, slice: &Slice, e: u32, value: u128) {
    for b in 0..slice.element_bytes {
        state
            .za
            .set_byte(slice.row(e), slice.column(e) + b, (value >> (8 * b)) as u8);
    }
}

/// Zero every element of a ZA slice.
#[inline]
fn slice_zero(state: &mut CpuState, slice: &Slice) {
    for e in 0..slice.elements {
        for b in 0..slice.element_bytes {
            state.za.set_byte(slice.row(e), slice.column(e) + b, 0);
        }
    }
}

/// Read width bits starting at bit from a little-endian byte buffer.
#[inline]
fn read_bits(bytes: &[u8], bit: usize, width: usize) -> usize {
    let mut value = 0usize;
    for i in 0..width {
        let p = bit + i;
        value |= usize::from((bytes[p / 8] >> (p % 8)) & 1) << i;
    }
    value
}

/// Read width bits from two concatenated VL-bit vectors (the second follows the first).
#[inline]
fn read_bits_two(a: &ZReg, b: &ZReg, vl_bits: usize, bit: usize, width: usize) -> usize {
    let mut value = 0usize;
    for i in 0..width {
        let p = bit + i;
        let (reg, q) = if p < vl_bits {
            (a, p)
        } else {
            (b, p - vl_bits)
        };
        value |= (((reg.words[q / 64] >> (q % 64)) & 1) as usize) << i;
    }
    value
}

/// Execute a LUTI2/LUTI4 table lookup (FEAT_SME2 and FEAT_SME2p1).
///
/// ZT0 is viewed as sixteen little-endian 32-bit table entries. For each destination register
/// r and element e, the index is the isize-bit field at bit (base + e) * isize of the source
/// vector, where base = (segment * nreg + r) * elements; the destination element is the low
/// esize bits of table[index]. This mirrors the Arm pseudocode exactly, including the
/// segment = imm MOD (esize / (isize * nreg)) reduction. dstride is 1 for consecutive
/// destinations, 8 for the strided two-register group and 4 for the strided four-register
/// group. The FEAT_SME_LUTv2 two-source form reads its indices from two concatenated vectors
/// and has no segment selector.
#[allow(clippy::too_many_arguments)]
fn exec_luti(
    state: &mut CpuState,
    inst: &Inst,
    lut4: bool,
    size: SveSize,
    nreg: u8,
    dstride: u8,
    two_source: bool,
    imm: u8,
    zd: Reg,
    zn: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.ezt0_enabled() {
        return Err(undefined(inst));
    }
    let isize = if lut4 { 4 } else { 2 };
    let esize = size.bytes() as usize;
    let elements = (SVL_BYTES as usize) / esize;
    let mut table = [0u32; 16];
    for (index, chunk) in state.zt0.bytes.chunks_exact(4).enumerate() {
        table[index] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let index_mask = (1usize << isize) - 1;
    let vl_bits = state.svl_bits() as usize;

    if two_source {
        let first = state.zr(zn);
        let second = state.zr(zn.wrapping_add(1) % 32);
        for r in 0..usize::from(nreg) {
            let base = r * elements;
            let mut result = ZReg::ZERO;
            for e in 0..elements {
                let index =
                    read_bits_two(&first, &second, vl_bits, (base + e) * isize, isize) & index_mask;
                result.set_lane(size, e as u32, u64::from(table[index]));
            }
            state.set_zr(zd + (r as u8) * dstride, result);
        }
        return Ok(());
    }

    let segments = (8 * esize) / (isize * usize::from(nreg));
    if segments == 0 {
        return Err(undefined(inst));
    }
    let segment = usize::from(imm) % segments;
    let indexes = state.zr(zn);
    for r in 0..usize::from(nreg) {
        let base = (segment * usize::from(nreg) + r) * elements;
        let mut result = ZReg::ZERO;
        for e in 0..elements {
            let bit = (base + e) * isize;
            let index = ((indexes.words[bit / 64] >> (bit % 64)) as usize) & index_mask;
            result.set_lane(size, e as u32, u64::from(table[index]));
        }
        state.set_zr(zd + (r as u8) * dstride, result);
    }
    Ok(())
}

/// Execute a LUTI6 table lookup (FEAT_SME2p3).
///
/// ZT0 is the table of 64 byte entries. The single form reads 6-bit indices from the bottom
/// three quarters of one source vector; the four-register form reads them from three
/// concatenated source vectors, one quarter of the index stream per destination. Destinations
/// are consecutive (dstride 1) or strided by four (dstride 4).
fn exec_luti6_table(
    state: &mut CpuState,
    inst: &Inst,
    nreg: u8,
    dstride: u8,
    zd: Reg,
    zn: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.ezt0_enabled() {
        return Err(undefined(inst));
    }
    let svl = SVL_BYTES as usize;
    let elements = svl;
    let mut indexes = [0u8; 3 * SVL_BYTES as usize];
    let sources = if nreg == 1 { 1 } else { 3 };
    for i in 0..sources {
        let bytes = state.zr(zn + i as u8).to_bytes();
        indexes[i * svl..(i + 1) * svl].copy_from_slice(&bytes[..svl]);
    }
    let table = state.zt0.bytes;
    for r in 0..usize::from(nreg) {
        let base = if nreg == 1 { 0 } else { r * elements };
        let mut result = ZReg::ZERO;
        for e in 0..elements {
            let index = read_bits(&indexes, (base + e) * 6, 6);
            result.set_lane(SveSize::B, e as u32, u64::from(table[index]));
        }
        state.set_zr(zd + (r as u8) * dstride, result);
    }
    Ok(())
}

/// Execute a FEAT_SME_MOP4 integer quarter-tile outer product.
///
/// Each 32- or 64-bit ZA tile is split into four quarter tiles. For each quarter the
/// instruction forms dim x dim sums of count products (count 2 for the 16-bit 2-way form,
/// 4 for the byte or halfword 4-way forms). The source vector selected for the row or column
/// half depends on whether the corresponding operand is a single or multiple vector; the two
/// signedness flags are independent. Results accumulate or subtract with wrapping.
#[allow(clippy::too_many_arguments)]
fn exec_outer4(
    state: &mut CpuState,
    inst: &Inst,
    size: SveSize,
    dest_size: SveSize,
    zad: u8,
    zn: Reg,
    zm: Reg,
    nreg_n: u8,
    nreg_m: u8,
    unsigned_n: bool,
    unsigned_m: bool,
    sub: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let dest_bytes = dest_size.bytes();
    let src_bytes = size.bytes();
    let dim = (SVL_BYTES / 2) / dest_bytes;
    let count = dest_bytes / src_bytes;
    let sign_n = |value: u64| -> i64 {
        if unsigned_n {
            i64::from(value as u32)
        } else if src_bytes == 1 {
            i64::from(value as u8 as i8)
        } else {
            i64::from(value as u16 as i16)
        }
    };
    let sign_m = |value: u64| -> i64 {
        if unsigned_m {
            i64::from(value as u32)
        } else if src_bytes == 1 {
            i64::from(value as u8 as i8)
        } else {
            i64::from(value as u16 as i16)
        }
    };
    for outprod in 0..4u32 {
        let row_hv = outprod / 2;
        let col_hv = outprod % 2;
        let row_base = row_hv * dim;
        let col_base = col_hv * dim;
        let op1 = state.zr(zn + if nreg_n == 2 { col_hv as u8 } else { 0 });
        let op2 = state.zr(zm + if nreg_m == 2 { row_hv as u8 } else { 0 });
        for row in 0..dim {
            for col in 0..dim {
                let row_idx = row_base + row;
                let col_idx = col_base + col;
                let mut sum = 0i64;
                for k in 0..count {
                    let a = sign_n(op1.lane(size, count * row_idx + k));
                    let b = sign_m(op2.lane(size, count * col_idx + k));
                    sum = sum.wrapping_add(a.wrapping_mul(b));
                }
                let za_row = u32::from(zad) + row_idx * dest_bytes;
                let za_col = col_idx * dest_bytes;
                let old = za_read(state, za_row, za_col, dest_bytes);
                let value = if sub {
                    old.wrapping_sub(sum as u64)
                } else {
                    old.wrapping_add(sum as u64)
                };
                za_write(state, za_row, za_col, dest_bytes, value);
            }
        }
    }
    Ok(())
}

/// Round a binary32 value to BFloat16 under the ZA-targeting BFloat16 rules.
///
/// `BFMulAdd_ZA` forces FPCR.DN, uses the real FPCR rounding mode and flush-to-zero and
/// raises no exceptions. The value handed here is the round-to-odd binary32 result of the
/// fused multiply-add, so this final narrowing is the only rounding that matters.
fn bf16_round_za(bits: u32, env: FpEnv) -> u16 {
    let neg = ((bits >> 16) & 0x8000) as u16;
    let exp = (bits >> 23) & 0xff;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac != 0 { 0x7fc0 } else { neg | 0x7f80 };
    }
    let round_up = |q: u32, rem: u32| -> bool {
        if rem == 0 {
            return false;
        }
        match env.rm {
            RoundingMode::NearestEven => rem > 0x8000 || (rem == 0x8000 && q & 1 == 1),
            RoundingMode::TowardPositive => neg == 0,
            RoundingMode::TowardNegative => neg != 0,
            RoundingMode::TowardZero => false,
            RoundingMode::Odd => false,
        }
    };
    if exp == 0 {
        if frac == 0 || env.fz {
            return neg;
        }
        let q = frac >> 16;
        let rem = frac & 0xffff;
        let mut f = q + u32::from(round_up(q, rem));
        if env.rm == RoundingMode::Odd && rem != 0 && f & 1 == 0 {
            f += 1;
        }
        if f >= 0x80 {
            return neg | 0x0080;
        }
        return neg | f as u16;
    }
    let q = frac >> 16;
    let rem = frac & 0xffff;
    let mut e = exp;
    let mut f = q + u32::from(round_up(q, rem));
    if env.rm == RoundingMode::Odd && rem != 0 && f & 1 == 0 {
        f += 1;
    }
    if f == 0x80 {
        f = 0;
        e += 1;
    }
    if e >= 0xff {
        let to_inf = match env.rm {
            RoundingMode::NearestEven => true,
            RoundingMode::TowardZero | RoundingMode::Odd => false,
            RoundingMode::TowardPositive => neg == 0,
            RoundingMode::TowardNegative => neg != 0,
        };
        return if to_inf { neg | 0x7f80 } else { neg | 0x7f7f };
    }
    neg | ((e as u16) << 7) | (f as u16)
}

/// `BFMulAdd_ZA`: one non-widening BFloat16 fused multiply-add with a single rounding.
///
/// The fused operation is evaluated with round-to-odd binary32 arithmetic (the BF16 operands
/// widened to binary32 are exact) and the result is then narrowed to BFloat16 under the real
/// FPCR controls, which is the standard double-rounding-safe construction for a format whose
/// significand is much narrower than binary32.
fn bf16_mul_add_za(acc: u16, a: u16, b: u16, env: FpEnv) -> u16 {
    let odd = FpEnv {
        rm: RoundingMode::Odd,
        dn: true,
        ..env
    };
    let (value, _) = F32::from_bits(u32::from(a) << 16).fma(
        F32::from_bits(u32::from(b) << 16),
        F32::from_bits(u32::from(acc) << 16),
        odd,
    );
    bf16_round_za(value.to_bits(), env)
}

/// `FPDotAdd_ZA`: binary16 two-way dot product added to a binary32 accumulator.
///
/// FPDot forms the exact sum of the two products and rounds it to binary32 once; the
/// accumulator is then added with a second single rounding. Both roundings use FPCR with
/// DN forced and no exception generation. The implementation evaluates each product exactly
/// in binary64 and rounds the exact sum to odd at binary32 precision before the add, so the
/// narrowing cannot double-round.
fn fp16_dot_add_za(acc: u32, a0: u16, a1: u16, b0: u16, b1: u16, env: FpEnv) -> u32 {
    let conv = |bits: u16| -> f64 {
        let (value, _) = F16::from_bits(bits).to_f32(env);
        f64::from(value.to_primitive())
    };
    let p0 = conv(a0) * conv(b0);
    let p1 = conv(a1) * conv(b1);
    let odd = FpEnv {
        rm: RoundingMode::Odd,
        fz: env.fz,
        fz16: false,
        dn: true,
    };
    let (sum, _) = F64::from_bits(p0.to_bits()).add(F64::from_bits(p1.to_bits()), odd);
    let (prod, _) = sum.to_f32_odd(odd);
    let (result, _) = F32::from_bits(acc).add(prod, FpEnv { dn: true, ..env });
    result.to_bits()
}

/// Execute one of the optional floating-point/bf16/FP8 outer products.
#[allow(clippy::too_many_arguments)]
fn exec_outer_fp2(
    state: &mut CpuState,
    inst: &Inst,
    dest: SveSize,
    src: SveSize,
    kind: SmeOuterFpKind,
    zad: u8,
    zn: Reg,
    zm: Reg,
    pn: Reg,
    pm: Reg,
    sub: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let dest_bytes = dest.bytes();
    let dim = SVL_BYTES / dest_bytes;
    let pred_n = state.pred(pn);
    let pred_m = state.pred(pm);
    let src_n = state.zr(zn);
    let src_m = state.zr(zm);
    let env = crate::fp_env(state);
    let za_row = |row: u32| u32::from(zad) + row * dest_bytes;

    match kind {
        SmeOuterFpKind::F16F16 | SmeOuterFpKind::Bf16B16 => {
            let bf16 = kind == SmeOuterFpKind::Bf16B16;
            for row in 0..dim {
                if !pred_n.bit(row * dest_bytes) {
                    continue;
                }
                for col in 0..dim {
                    if !pred_m.bit(col * dest_bytes) {
                        continue;
                    }
                    let a = src_n.lane(src, row) as u16;
                    let b = src_m.lane(src, col) as u16;
                    let a = if sub { a ^ 0x8000 } else { a };
                    let acc = za_read(state, za_row(row), col * dest_bytes, dest_bytes) as u16;
                    let value = if bf16 {
                        bf16_mul_add_za(acc, a, b, env)
                    } else {
                        let (value, _) = F16::from_bits(a).fma(
                            F16::from_bits(b),
                            F16::from_bits(acc),
                            FpEnv { dn: true, ..env },
                        );
                        value.to_bits()
                    };
                    za_write(
                        state,
                        za_row(row),
                        col * dest_bytes,
                        dest_bytes,
                        u64::from(value),
                    );
                }
            }
        }
        SmeOuterFpKind::F16F32 => {
            for row in 0..dim {
                let prow = [pred_n.bit(4 * row), pred_n.bit(4 * row + 2)];
                if !prow[0] && !prow[1] {
                    continue;
                }
                for col in 0..dim {
                    let pcol = [pred_m.bit(4 * col), pred_m.bit(4 * col + 2)];
                    if !((prow[0] && pcol[0]) || (prow[1] && pcol[1])) {
                        continue;
                    }
                    let mut erow = [
                        src_n.lane(src, 2 * row) as u16,
                        src_n.lane(src, 2 * row + 1) as u16,
                    ];
                    let ecol = [
                        src_m.lane(src, 2 * col) as u16,
                        src_m.lane(src, 2 * col + 1) as u16,
                    ];
                    for k in 0..2 {
                        if sub && prow[k] {
                            erow[k] ^= 0x8000;
                        }
                        if !prow[k] {
                            erow[k] = 0;
                        }
                    }
                    let ecol = [
                        if pcol[0] { ecol[0] } else { 0 },
                        if pcol[1] { ecol[1] } else { 0 },
                    ];
                    let acc = za_read(state, za_row(row), col * dest_bytes, 4) as u32;
                    let value = fp16_dot_add_za(acc, erow[0], erow[1], ecol[0], ecol[1], env);
                    za_write(state, za_row(row), col * dest_bytes, 4, u64::from(value));
                }
            }
        }
        SmeOuterFpKind::F8F16 => {
            let fpmr = crate::fpmr::read(state);
            for row in 0..dim {
                let prow = [pred_n.bit(2 * row), pred_n.bit(2 * row + 1)];
                if !prow[0] && !prow[1] {
                    continue;
                }
                for col in 0..dim {
                    let pcol = [pred_m.bit(2 * col), pred_m.bit(2 * col + 1)];
                    if !((prow[0] && pcol[0]) || (prow[1] && pcol[1])) {
                        continue;
                    }
                    let mut rowop = 0u16;
                    let mut colop = 0u16;
                    for k in 0..2u32 {
                        if prow[k as usize] {
                            rowop |= (src_n.lane(src, 2 * row + k) as u16) << (8 * k);
                        }
                        if pcol[k as usize] {
                            colop |= (src_m.lane(src, 2 * col + k) as u16) << (8 * k);
                        }
                    }
                    let acc = za_read(state, za_row(row), col * dest_bytes, 2) as u16;
                    let (value, _) = crate::fp8::fp8_dot_f16(acc, rowop, colop, fpmr);
                    za_write(state, za_row(row), col * dest_bytes, 2, u64::from(value));
                }
            }
        }
        SmeOuterFpKind::F8F32 => {
            let fpmr = crate::fpmr::read(state);
            for row in 0..dim {
                let prow: [bool; 4] = core::array::from_fn(|k| pred_n.bit(4 * row + k as u32));
                if !prow.iter().any(|&p| p) {
                    continue;
                }
                for col in 0..dim {
                    let pcol: [bool; 4] = core::array::from_fn(|k| pred_m.bit(4 * col + k as u32));
                    if !(0..4).any(|k| prow[k] && pcol[k]) {
                        continue;
                    }
                    let mut rowop = 0u32;
                    let mut colop = 0u32;
                    for k in 0..4u32 {
                        if prow[k as usize] {
                            rowop |= (src_n.lane(src, 4 * row + k) as u32) << (8 * k);
                        }
                        if pcol[k as usize] {
                            colop |= (src_m.lane(src, 4 * col + k) as u32) << (8 * k);
                        }
                    }
                    let acc = za_read(state, za_row(row), col * dest_bytes, 4) as u32;
                    let (value, _) = crate::fp8::fp8_dot_f32(acc, rowop, colop, fpmr);
                    za_write(state, za_row(row), col * dest_bytes, 4, u64::from(value));
                }
            }
        }
    }
    Ok(())
}

/// Execute one of the optional floating-point/bf16/FP8 quarter-tile outer products.
#[allow(clippy::too_many_arguments)]
fn exec_outer4_fp(
    state: &mut CpuState,
    inst: &Inst,
    dest: SveSize,
    src: SveSize,
    kind: SmeOuter4FpKind,
    zad: u8,
    zn: Reg,
    zm: Reg,
    nreg_n: u8,
    nreg_m: u8,
    sub: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let dest_bytes = dest.bytes();
    let dim = (SVL_BYTES / 2) / dest_bytes;
    let env = crate::fp_env(state);
    let fpmr = crate::fpmr::read(state);
    for outprod in 0..4u32 {
        let row_hv = outprod / 2;
        let col_hv = outprod % 2;
        let op1 = state.zr(zn + if nreg_n == 2 { col_hv as u8 } else { 0 });
        let op2 = state.zr(zm + if nreg_m == 2 { row_hv as u8 } else { 0 });
        for row in 0..dim {
            let row_idx = row_hv * dim + row;
            for col in 0..dim {
                let col_idx = col_hv * dim + col;
                let za_row = u32::from(zad) + row_idx * dest_bytes;
                let za_col = col_idx * dest_bytes;
                let acc = za_read(state, za_row, za_col, dest_bytes);
                let value = match kind {
                    SmeOuter4FpKind::F32F32 | SmeOuter4FpKind::F64F64 => {
                        let a = op1.lane(src, row_idx);
                        let a = if sub {
                            a ^ match kind {
                                SmeOuter4FpKind::F32F32 => 1u64 << 31,
                                _ => 1u64 << 63,
                            }
                        } else {
                            a
                        };
                        let b = op2.lane(src, col_idx);
                        let addend = if dest == SveSize::S {
                            F32::from_bits(acc as u32)
                        } else {
                            F32::from_bits(0)
                        };
                        if dest == SveSize::S {
                            let (v, _) = F32::from_bits(a as u32).fma(
                                F32::from_bits(b as u32),
                                addend,
                                FpEnv { dn: true, ..env },
                            );
                            u64::from(v.to_bits())
                        } else {
                            let (v, _) = F64::from_bits(a).fma(
                                F64::from_bits(b),
                                F64::from_bits(acc),
                                FpEnv { dn: true, ..env },
                            );
                            v.to_bits()
                        }
                    }
                    SmeOuter4FpKind::F16F16 | SmeOuter4FpKind::Bf16B16 => {
                        let a = op1.lane(SveSize::H, row_idx) as u16;
                        let a = if sub { a ^ 0x8000 } else { a };
                        let b = op2.lane(SveSize::H, col_idx) as u16;
                        let acc = acc as u16;
                        if kind == SmeOuter4FpKind::Bf16B16 {
                            u64::from(bf16_mul_add_za(acc, a, b, env))
                        } else {
                            let (v, _) = F16::from_bits(a).fma(
                                F16::from_bits(b),
                                F16::from_bits(acc),
                                FpEnv { dn: true, ..env },
                            );
                            u64::from(v.to_bits())
                        }
                    }
                    SmeOuter4FpKind::F16F32 | SmeOuter4FpKind::Bf16F32 => {
                        let mut a = [
                            op1.lane(SveSize::H, 2 * row_idx) as u16,
                            op1.lane(SveSize::H, 2 * row_idx + 1) as u16,
                        ];
                        let b = [
                            op2.lane(SveSize::H, 2 * col_idx) as u16,
                            op2.lane(SveSize::H, 2 * col_idx + 1) as u16,
                        ];
                        for v in &mut a {
                            if sub {
                                *v ^= 0x8000;
                            }
                        }
                        if kind == SmeOuter4FpKind::Bf16F32 {
                            let n = u32::from(a[0]) | (u32::from(a[1]) << 16);
                            let m = u32::from(b[0]) | (u32::from(b[1]) << 16);
                            u64::from(crate::simd_fp::bf16_dot_add(acc as u32, n, m))
                        } else {
                            u64::from(fp16_dot_add_za(acc as u32, a[0], a[1], b[0], b[1], env))
                        }
                    }
                    SmeOuter4FpKind::F8F16 => {
                        let mut rowop = 0u16;
                        let mut colop = 0u16;
                        for k in 0..2 {
                            rowop |= (op1.lane(SveSize::B, 2 * row_idx + k) as u16) << (8 * k);
                            colop |= (op2.lane(SveSize::B, 2 * col_idx + k) as u16) << (8 * k);
                        }
                        let (v, _) = crate::fp8::fp8_dot_f16(acc as u16, rowop, colop, fpmr);
                        u64::from(v)
                    }
                    SmeOuter4FpKind::F8F32 => {
                        let mut rowop = 0u32;
                        let mut colop = 0u32;
                        for k in 0..4 {
                            rowop |= (op1.lane(SveSize::B, 4 * row_idx + k) as u32) << (8 * k);
                            colop |= (op2.lane(SveSize::B, 4 * col_idx + k) as u32) << (8 * k);
                        }
                        let (v, _) = crate::fp8::fp8_dot_f32(acc as u32, rowop, colop, fpmr);
                        u64::from(v)
                    }
                };
                za_write(state, za_row, za_col, dest_bytes, value);
            }
        }
    }
    Ok(())
}

/// Execute the SME2 two-way integer outer product:
/// `SMOPA/UMOPA/SMOPS/UMOPS <ZAda>.S, <Pn>/M, <Pm>/M, <Zn>.H, <Zm>.H`.
///
/// Destination element `(row, col)` accumulates `sum(k=0..1) Zn[2*row+k] * Zm[2*col+k]`.
/// Term `k` is active only when both 16-bit source-element predicate bits are set:
/// `(2*row+k) * 2` in `Pn` and `(2*col+k) * 2` in `Pm`. There is a single `unsigned` flag
/// (the 2-way form has no mixed-signedness variant) and `sub` selects the subtracting form.
#[allow(clippy::too_many_arguments)]
fn exec_outer_int2(
    state: &mut CpuState,
    inst: &Inst,
    zad: u8,
    zn: Reg,
    zm: Reg,
    pn: Reg,
    pm: Reg,
    unsigned: bool,
    sub: bool,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let dim = SVL_BYTES / 4;
    let pred_n = state.pred(pn);
    let pred_m = state.pred(pm);
    let src_n = state.zr(zn);
    let src_m = state.zr(zm);
    for row in 0..dim {
        for col in 0..dim {
            let mut sum = 0i64;
            for k in 0..2 {
                let n_index = 2 * row + k;
                let m_index = 2 * col + k;
                if !pred_n.bit(n_index * 2) || !pred_m.bit(m_index * 2) {
                    continue;
                }
                let a = src_n.lane(SveSize::H, n_index);
                let b = src_m.lane(SveSize::H, m_index);
                let (a, b) = if unsigned {
                    (i64::from(a as u16), i64::from(b as u16))
                } else {
                    (i64::from(a as u16 as i16), i64::from(b as u16 as i16))
                };
                sum = sum.wrapping_add(a.wrapping_mul(b));
            }
            let row_za = u32::from(zad) + row * 4;
            let column = col * 4;
            let old = za_read(state, row_za, column, 4);
            let value = if sub {
                old.wrapping_sub(sum as u64)
            } else {
                old.wrapping_add(sum as u64)
            };
            za_write(state, row_za, column, 4, value);
        }
    }
    Ok(())
}

/// Execute a FEAT_SME2 multi-vector Z-register arithmetic form.
///
/// `ADD { <Zdn1>.<T>-<ZdnN>.<T> }, { <Zdn1>.<T>-<ZdnN>.<T> }, <Zm>.<T>` computes
/// `Z[dn+r] = Z[dn+r] + Z[m]` for every element (wrapping at the element width). The
/// architecture stages all results before writing, which matters when `Zm` aliases the
/// destination group, so the implementation does the same. Only streaming mode is required.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_vec_arith(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2VecOp,
    size: SveSize,
    bf16: bool,
    nreg: u8,
    multi: bool,
    zdn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() {
        return Err(undefined(inst));
    }
    let elements = state.svl_bits() / size.bits();
    let env = crate::fp_env(state);
    let mut staged = [ZReg::ZERO; 4];
    for r in 0..u32::from(nreg) {
        let first = (u32::from(zdn) + r) % 32;
        let second = if multi {
            (u32::from(zm) + r) % 32
        } else {
            u32::from(zm)
        };
        let a = state.zr(first as Reg);
        let b = state.zr(second as Reg);
        let mut out = a;
        for e in 0..elements {
            let value = sme2_vec_element(op, size, bf16, a.lane(size, e), b.lane(size, e), env);
            out.set_lane(size, e, value);
        }
        staged[r as usize] = out;
    }
    for r in 0..u32::from(nreg) {
        state.set_zr(((u32::from(zdn) + r) % 32) as Reg, staged[r as usize]);
    }
    Ok(())
}

/// Copy one `esize`-byte element between two Z-register images.
#[inline]
fn copy_z_element(
    dst: &mut [u8; 256],
    dst_index: usize,
    src: &[u8; 256],
    src_index: usize,
    esize: usize,
) {
    let d = dst_index * esize;
    let s = src_index * esize;
    dst[d..d + esize].copy_from_slice(&src[s..s + esize]);
}

/// Execute a FEAT_SME2 multi-vector permute (`ZIP`/`UZP`).
///
/// The two-register class writes `Z(d)` and `Z(d+1)` from the two single source registers,
/// and the four-register class writes `Z(d..d+3)` from the source group `Z(n..n+3)`. The
/// architectural element count per register is `VL / esize`; the instruction is UNDEFINED
/// below `2 * esize` (two registers) or `4 * esize` (four registers), which matters for
/// the 128-bit form at SVL = 128.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn exec_sme2_permute(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2PermuteOp,
    size: SveSize,
    quad: bool,
    nreg: u8,
    zd: Reg,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() {
        return Err(undefined(inst));
    }
    let esize_bits = if quad { 128 } else { size.bits() };
    let vl = state.svl_bits();
    if vl < esize_bits * u32::from(nreg) {
        return Err(undefined(inst));
    }
    let esize = (esize_bits / 8) as usize;
    let elements = (vl / esize_bits) as usize;
    let mut staged = [[0u8; 256]; 4];
    if nreg == 2 {
        let a = state.zr(zn).to_bytes();
        let b = state.zr(zm).to_bytes();
        let pairs = elements / 2;
        match op {
            Sme2PermuteOp::Zip => {
                for r in 0..2 {
                    let base = r * pairs;
                    for p in 0..pairs {
                        copy_z_element(&mut staged[r], 2 * p, &a, base + p, esize);
                        copy_z_element(&mut staged[r], 2 * p + 1, &b, base + p, esize);
                    }
                }
            }
            Sme2PermuteOp::Uzp => {
                for r in 0..2 {
                    let operand = if r == 0 { &a } else { &b };
                    let base = r * pairs;
                    for p in 0..pairs {
                        copy_z_element(&mut staged[0], base + p, operand, 2 * p, esize);
                        copy_z_element(&mut staged[1], base + p, operand, 2 * p + 1, esize);
                    }
                }
            }
        }
    } else {
        let mut sources = [[0u8; 256]; 4];
        for (r, source) in sources.iter_mut().enumerate() {
            *source = state
                .zr(((u32::from(zn) + r as u32) % 32) as Reg)
                .to_bytes();
        }
        let quads = elements / 4;
        match op {
            Sme2PermuteOp::Zip => {
                for r in 0..4 {
                    let base = r * quads;
                    for q in 0..quads {
                        for k in 0..4 {
                            copy_z_element(&mut staged[r], 4 * q + k, &sources[k], base + q, esize);
                        }
                    }
                }
            }
            Sme2PermuteOp::Uzp => {
                for r in 0..4 {
                    let base = r * quads;
                    for q in 0..quads {
                        for k in 0..4 {
                            copy_z_element(&mut staged[k], base + q, &sources[r], 4 * q + k, esize);
                        }
                    }
                }
            }
        }
    }
    for r in 0..u32::from(nreg) {
        let reg = ((u32::from(zd) + r) % 32) as Reg;
        state.set_zr(reg, ZReg::from_bytes(&staged[r as usize]));
    }
    Ok(())
}

/// Expand a predicate-as-counter value to the number of active consumer elements.
///
/// This is the architectural `CounterToPredicate` followed by `ActivePredicateElement`:
/// the low nibble of the counter selects the counter element size (its trailing-one
/// position), the count sits above it up to `FloorLog2(PL * 4)`, and bit 15 inverts the
/// active prefix. Block `e` of the expanded predicate covers `cesize` bits, so consumer
/// element `c` is active iff `c * esize < count * cesize`. A zero low nibble is the
/// architectural all-false value and ignores the invert bit.
fn counter_prefix(png: u16, vl_bits: u32, esize_bits: u32, width_bits: u32) -> (u32, bool) {
    let low = png & 0xf;
    if low == 0 {
        return (0, false);
    }
    let pl = vl_bits / 8;
    let maxbit = 31 - (pl * 4).leading_zeros();
    let cesize_log2 = low.trailing_zeros();
    let cesize = 8u32 << cesize_log2;
    let sel = cesize_log2 + 1;
    let count = (u32::from(png) >> sel) & ((1u32 << (maxbit - sel + 1)) - 1);
    let invert = png & 0x8000 != 0;
    let span = count * cesize;
    let mut prefix = span / esize_bits + u32::from(!span.is_multiple_of(esize_bits));
    let max_elements = width_bits * 8 / esize_bits;
    if prefix > max_elements {
        prefix = max_elements;
    }
    (prefix, invert)
}

/// Saturate a signed value to an unsigned `bits`-bit integer.
#[inline]
fn unsigned_sat_width(value: i128, bits: u32) -> u64 {
    let max = (1i128 << bits) - 1;
    value.clamp(0, max) as u64
}

/// Saturate a signed value to a signed `bits`-bit integer.
#[inline]
fn signed_sat_width(value: i128, bits: u32) -> u64 {
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    let clamped = value.clamp(min, max) as i64 as u64;
    if bits == 64 {
        clamped
    } else {
        clamped & ((1u64 << bits) - 1)
    }
}

/// Execute a FEAT_SME2 saturating rounding shift-right-narrow.
///
/// Every source element is rounded by adding half an ulp before the arithmetic (signed
/// source) or logical (unsigned source) right shift, then saturated to the narrower
/// destination element. The four-register class packs its results consecutively and the
/// interleaved `N` forms four-way interleave them. Requires streaming mode.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_rshr(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2RshrOp,
    size: SveSize,
    src: SveSize,
    nsrc: u8,
    interleaved: bool,
    shift: u8,
    zd: Reg,
    zn: Reg,
) -> Result<(), Trap> {
    if !state.streaming() {
        return Err(undefined(inst));
    }
    let vl = state.svl_bits();
    let sb = src.bytes() as usize;
    let db = size.bytes() as usize;
    let shift_bits = u32::from(shift).max(1);
    // Each source register contributes VL / src-width elements, and the destination holds
    // nsrc times as many half/quarter-width results.
    let elements = (vl / src.bits()) as usize;
    let mut out = [0u8; 256];
    for r in 0..u32::from(nsrc) {
        let source = state.zr(((u32::from(zn) + r) % 32) as Reg).to_bytes();
        for e in 0..elements {
            let mut field = [0u8; 8];
            field[..sb].copy_from_slice(&source[e * sb..e * sb + sb]);
            let raw = u64::from_le_bytes(field);
            let extended = match op {
                Sme2RshrOp::Uq => (u128::from(raw) + (1u128 << (shift_bits - 1))) >> shift_bits,
                Sme2RshrOp::Sq | Sme2RshrOp::SqU => {
                    let sign = 64 - src.bits();
                    let signed = ((raw << sign) as i64 >> sign) as i128;
                    let rounded = (signed + (1i128 << (shift_bits - 1))) >> shift_bits;
                    match op {
                        Sme2RshrOp::Sq => {
                            let value = signed_sat_width(rounded, size.bits());
                            u128::from(value)
                        }
                        _ => u128::from(unsigned_sat_width(rounded, size.bits())),
                    }
                }
            };
            let value = match op {
                Sme2RshrOp::Uq => unsigned_sat_width(extended as i128, size.bits()),
                _ => extended as u64,
            };
            let index = if interleaved {
                e * usize::from(nsrc) + r as usize
            } else {
                r as usize * elements + e
            };
            out[index * db..index * db + db].copy_from_slice(&value.to_le_bytes()[..db]);
        }
    }
    state.set_zr(zd, ZReg::from_bytes(&out));
    Ok(())
}

/// Execute a FEAT_SME2 multi-vector unpack-and-extend (`SUNPK`/`UUNPK`).
///
/// The destination holds `VL / esize` elements, and each destination element is one
/// half-width source element sign- or zero-extended. The four-register class consumes the
/// two-register `Zn` group, one source register per destination pair. Requires streaming
/// mode.
fn exec_sme2_unpack(
    state: &mut CpuState,
    inst: &Inst,
    unsigned: bool,
    size: SveSize,
    nreg: u8,
    zd: Reg,
    zn: Reg,
) -> Result<(), Trap> {
    if !state.streaming() {
        return Err(undefined(inst));
    }
    let esize = size.bytes() as usize;
    let hsize = esize / 2;
    let elements = (state.svl_bits() / size.bits()) as usize;
    let mut staged = [[0u8; 256]; 4];
    for r in 0..u32::from(nreg / 2) {
        let source = state.zr(((u32::from(zn) + r) % 32) as Reg).to_bytes();
        for i in 0..2usize {
            let out = &mut staged[(2 * r) as usize + i];
            for e in 0..elements {
                let s = (i * elements + e) * hsize;
                let d = e * esize;
                let value = u64::from_le_bytes({
                    let mut field = [0u8; 8];
                    field[..hsize].copy_from_slice(&source[s..s + hsize]);
                    field
                });
                let extended = if unsigned {
                    value
                } else {
                    let shift = 64 - 8 * hsize as u32;
                    ((value << shift) as i64 >> shift) as u64
                };
                out[d..d + esize].copy_from_slice(&extended.to_le_bytes()[..esize]);
            }
        }
    }
    for r in 0..u32::from(nreg) {
        state.set_zr(
            ((u32::from(zd) + r) % 32) as Reg,
            ZReg::from_bytes(&staged[r as usize]),
        );
    }
    Ok(())
}

/// Execute a FEAT_SME2 multi-vector conditional select (`SEL`).
///
/// The predicate-as-counter register PN8-PN15 is expanded over `nreg` destination vectors;
/// each destination element selects the matching element of the `Zn` group when its
/// predicate element is true and of the `Zm` group otherwise. The two- and four-register
/// classes differ only in the group width. Requires streaming mode.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_sel(
    state: &mut CpuState,
    inst: &Inst,
    pn: Reg,
    size: SveSize,
    nreg: u8,
    zd: Reg,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() {
        return Err(undefined(inst));
    }
    let vl = state.svl_bits();
    let esize_bits = size.bits();
    let esize = (esize_bits / 8) as usize;
    let elements = (vl / esize_bits) as usize;
    let width_bits = (vl / 8) * u32::from(nreg);
    let (prefix, invert) = counter_prefix(state.pr(pn) as u16, vl, esize_bits, width_bits);
    for r in 0..u32::from(nreg) {
        let a = state.zr(((u32::from(zn) + r) % 32) as Reg).to_bytes();
        let b = state.zr(((u32::from(zm) + r) % 32) as Reg).to_bytes();
        let mut out = [0u8; 256];
        for e in 0..elements {
            let index = r * elements as u32 + e as u32;
            let active = (index < prefix) != invert;
            let source = if active { &a } else { &b };
            copy_z_element(&mut out, e, source, e, esize);
        }
        state.set_zr(((u32::from(zd) + r) % 32) as Reg, ZReg::from_bytes(&out));
    }
    Ok(())
}

/// Execute a FEAT_SME2 multi-vector conversion.
///
/// The narrowing forms pack nsrc source registers into one destination register, either
/// consecutively (FCVT, BFCVT, SQCVT, ...) or interleaved (FCVTN, BFCVTN, SQCVTN, ...); the
/// group forms convert elementwise between matching groups, and the widening FCVT splits its
/// doubled result across the two destination registers. Every form requires streaming mode.
/// The floating-point conversions accumulate FPSR flags exactly like their SVE counterparts,
/// while the saturating integer narrows raise none.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_cvt(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2CvtOp,
    to: SveSize,
    from: SveSize,
    nreg: u8,
    nsrc: u8,
    zd: Reg,
    zn: Reg,
) -> Result<(), Trap> {
    if !state.streaming() {
        return Err(undefined(inst));
    }
    let vl = state.svl_bits();
    let from_bits = from.bits();
    let to_bits = to.bits();
    let elements = vl / from_bits;
    let dest_elements = vl / to_bits;
    let interleaved = matches!(
        op,
        Sme2CvtOp::FCvtN
            | Sme2CvtOp::BfCvtN
            | Sme2CvtOp::SqCvtN
            | Sme2CvtOp::UqCvtN
            | Sme2CvtOp::SqCvtUN
    );
    let env = crate::fp_env(state);
    let mut staged = [ZReg::ZERO; 4];
    let mut flags = FpFlags::empty();
    for r in 0..u32::from(nsrc) {
        let src = state.zr(((u32::from(zn) + r) % 32) as Reg);
        for e in 0..elements {
            let (value, raised) = sme2_cvt_element(op, to_bits, from_bits, src.lane(from, e), env);
            flags |= raised;
            let index = if interleaved {
                e * u32::from(nsrc) + r
            } else {
                r * elements + e
            };
            staged[(index / dest_elements) as usize].set_lane(to, index % dest_elements, value);
        }
    }
    for r in 0..u32::from(nreg) {
        state.set_zr(((u32::from(zd) + r) % 32) as Reg, staged[r as usize]);
    }
    crate::fpsr_insert(state, flags);
    Ok(())
}

/// One element of a FEAT_SME2 multi-vector conversion.
///
/// The narrowing forms saturate (integer) or use the FPCR-controlled conversion
/// (floating-point); the group forms keep the element width and the widening FCVT is the
/// exact binary16 to binary32 conversion. Only the 32-bit integer and single-precision
/// floating-point forms are allocated by the decoded encodings.
#[inline]
fn sme2_cvt_element(
    op: Sme2CvtOp,
    to_bits: u32,
    from_bits: u32,
    raw: u64,
    env: FpEnv,
) -> (u64, FpFlags) {
    match op {
        Sme2CvtOp::FCvt | Sme2CvtOp::FCvtN => {
            let (value, flags) = F32::from_bits(raw as u32).to_f16(env);
            (u64::from(value.to_bits()), flags)
        }
        Sme2CvtOp::FCvtWiden => {
            let (value, flags) = F16::from_bits(raw as u16).to_f32(env);
            (u64::from(value.to_bits()), flags)
        }
        Sme2CvtOp::BfCvt | Sme2CvtOp::BfCvtN => {
            let (value, flags) = F32::from_bits(raw as u32).to_bf16(env);
            (u64::from(value), flags)
        }
        Sme2CvtOp::SqCvt | Sme2CvtOp::SqCvtN => (
            rox_sem::sve_signed_sat(rox_sem::sve_signed(raw, from_bits), to_bits),
            FpFlags::empty(),
        ),
        Sme2CvtOp::UqCvt | Sme2CvtOp::UqCvtN => (
            rox_sem::sve_unsigned_sat(raw as i128, to_bits),
            FpFlags::empty(),
        ),
        Sme2CvtOp::SqCvtU | Sme2CvtOp::SqCvtUN => (
            rox_sem::sve_unsigned_sat(rox_sem::sve_signed(raw, from_bits), to_bits),
            FpFlags::empty(),
        ),
        Sme2CvtOp::SCvtF => {
            let (value, flags) = F32::from_i32(raw as u32 as i32, env);
            (u64::from(value.to_bits()), flags)
        }
        Sme2CvtOp::UCvtF => {
            let (value, flags) = F32::from_u32(raw as u32, env);
            (u64::from(value.to_bits()), flags)
        }
        Sme2CvtOp::FCvtZs => {
            let (value, flags) = F32::from_bits(raw as u32).to_i32(IntRound::TowardZero, env);
            (u64::from(value as u32), flags)
        }
        Sme2CvtOp::FCvtZu => {
            let (value, flags) = F32::from_bits(raw as u32).to_u32(IntRound::TowardZero, env);
            (u64::from(value), flags)
        }
        Sme2CvtOp::FrintA => {
            let (value, flags) = F32::from_bits(raw as u32).frinta(env);
            (u64::from(value.to_bits()), flags)
        }
        Sme2CvtOp::FrintN => {
            let (value, flags) = F32::from_bits(raw as u32).frintn(env);
            (u64::from(value.to_bits()), flags)
        }
        Sme2CvtOp::FrintP => {
            let (value, flags) = F32::from_bits(raw as u32).frintp(env);
            (u64::from(value.to_bits()), flags)
        }
        Sme2CvtOp::FrintM => {
            let (value, flags) = F32::from_bits(raw as u32).frintm(env);
            (u64::from(value.to_bits()), flags)
        }
    }
}

/// Execute a FEAT_SME2 multi-vector integer dot product.
///
/// The destination is a group of two or four ZA array vectors starting at
/// `(Wv + offs) MOD (SVL/8/nreg)`, each member advancing by `SVL/8/nreg`. For destination
/// element `e` (32 or 64 bits) member `r` adds
/// `sum(i = 0..3) Zn[r][4e+i] * Zm[4e+i]` to the existing ZA element, interpreting the two
/// 8- or 16-bit source elements with the signedness selected by `op`; the accumulation wraps
/// at the destination width. When `multi` is set the second source is
/// `Z[(zm + r) MOD 32]` instead of the single `Zm`. The instruction is unpredicated and
/// requires streaming mode and PSTATE.ZA; it does not update FPSR.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_dot(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2DotOp,
    dest: SveSize,
    src: SveSize,
    nreg: u8,
    multi: bool,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if matches!(op, Sme2DotOp::F | Sme2DotOp::Bf | Sme2DotOp::F8) {
        return exec_sme2_dot_fp(state, inst, op, dest, src, nreg, multi, rv, off, zn, zm);
    }
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let (unsigned_n, unsigned_m) = match op {
        Sme2DotOp::S => (false, false),
        Sme2DotOp::U => (true, true),
        Sme2DotOp::SU => (false, true),
        Sme2DotOp::US => (true, false),
        // The FP and BFloat16 classes were dispatched above.
        _ => return Err(undefined(inst)),
    };
    let dest_bytes = dest.bytes();
    let elements = state.svl_bits() / dest.bits();
    let vstride = state.svl_bytes() / u32::from(nreg);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    for r in 0..u32::from(nreg) {
        let src_n = state.zr(((u32::from(zn) + r) % 32) as Reg);
        let m_reg = if multi {
            (u32::from(zm) + r) % 32
        } else {
            u32::from(zm)
        };
        let src_m = state.zr(m_reg as Reg);
        for e in 0..elements {
            let mut sum = i128::from(za_read(state, vec, e * dest_bytes, dest_bytes));
            // The dot length is the destination width divided by the source element width:
            // four bytes, two halves or four halves.
            let count = dest_bytes / src.bytes();
            for i in 0..count {
                let index = count * e + i;
                let a = dot_source_element(src_n.lane(src, index), src, unsigned_n);
                let b = dot_source_element(src_m.lane(src, index), src, unsigned_m);
                sum += a * b;
            }
            let mask = if dest.bits() == 64 {
                u64::MAX
            } else {
                (1u64 << dest.bits()) - 1
            };
            za_write(state, vec, e * dest_bytes, dest_bytes, sum as u64 & mask);
        }
        vec += vstride;
    }
    Ok(())
}

/// Execute a FEAT_SME2 by-element (indexed) integer dot product.
///
/// `index` selects one element group inside every 128-bit source segment: for destination
/// element `e` the group base is `s = (e - e MOD (128/dest_bits)) + index`, so the same
/// group position of each segment multiplies each destination element. A horizontal form
/// accumulates `sum(i) Z[zn+r][count*e+i] * Zm[count*s+i]`; the vertical SVDOT family takes
/// lane `count*e + r` from each of the `count` group registers `Z[zn+i]`, so each register
/// contributes one element of the same dot product. The destination rows walk
/// `(Wv + offs) MOD (SVL/8/nreg)` with a stride of `SVL/8/nreg`, and the sum wraps at the
/// destination width. Requires streaming mode and PSTATE.ZA; FPSR is not updated.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_dot_indexed(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2DotOp,
    dest: SveSize,
    src: SveSize,
    nreg: u8,
    vertical: bool,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
    index: u8,
) -> Result<(), Trap> {
    if matches!(op, Sme2DotOp::F | Sme2DotOp::Bf | Sme2DotOp::F8) {
        return exec_sme2_dot_fp_indexed(state, inst, op, dest, nreg, rv, off, zn, zm, index);
    }
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let (unsigned_n, unsigned_m) = match op {
        Sme2DotOp::S => (false, false),
        Sme2DotOp::U => (true, true),
        Sme2DotOp::SU => (false, true),
        Sme2DotOp::US => (true, false),
        // The FP and BFloat16 classes were dispatched above.
        _ => return Err(undefined(inst)),
    };
    let dest_bytes = dest.bytes();
    let count = dest_bytes / src.bytes();
    let elements = state.svl_bits() / dest.bits();
    let per_segment = 128 / dest.bits();
    let vstride = state.svl_bytes() / u32::from(nreg);
    let mask = if dest.bits() == 64 {
        u64::MAX
    } else {
        (1u64 << dest.bits()) - 1
    };
    let src_m = state.zr(zm);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    for r in 0..u32::from(nreg) {
        let src_n = state.zr(((u32::from(zn) + r) % 32) as Reg);
        for e in 0..elements {
            let mut sum = i128::from(za_read(state, vec, e * dest_bytes, dest_bytes));
            let s = e - e % per_segment + u32::from(index);
            for i in 0..count {
                // The horizontal classes take consecutive lanes of the member register;
                // the vertical families take lane count*e + r of each group register.
                let a = if vertical {
                    let reg = state.zr(((u32::from(zn) + i) % 32) as Reg);
                    dot_source_element(reg.lane(src, count * e + r), src, unsigned_n)
                } else {
                    dot_source_element(src_n.lane(src, count * e + i), src, unsigned_n)
                };
                let b = dot_source_element(src_m.lane(src, count * s + i), src, unsigned_m);
                sum += a * b;
            }

            za_write(state, vec, e * dest_bytes, dest_bytes, sum as u64 & mask);
        }
        vec += vstride;
    }
    Ok(())
}

/// Execute a FEAT_SME2 by-element (indexed) FP, BFloat16 or FP8 dot product.
///
/// Member `r` of the two- or four-register group walks the ZA array vectors from
/// `(Wv + offs) MOD (SVL/8/nreg)` with a stride of `SVL/8/nreg`. For destination element
/// `e` the second-source group base is `s = (e - e MOD (128/dest_bits)) + index`, so
/// `index` selects the same group position inside every 128-bit source segment. FDOT
/// (FP16 to FP32) and BFDOT consume two 16-bit source elements per 32-bit ZA element and
/// call `FPDotAdd_ZA`/`BFDotAdd`; FDOT (FP8 to FP16) consumes one 16-bit element (two FP8
/// bytes) per 16-bit ZA element and FDOT (FP8 to FP32) one 32-bit element (four FP8 bytes)
/// per 32-bit ZA element through `FP8DotAddFP` with the FPMR format, scale and overflow
/// controls. The instruction is unpredicated, requires streaming mode and PSTATE.ZA and
/// does not update FPSR.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_dot_fp_indexed(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2DotOp,
    dest: SveSize,
    nreg: u8,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
    index: u8,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let dest_bytes = dest.bytes();
    let elements = state.svl_bits() / dest.bits();
    let per_segment = 128 / dest.bits();
    let vstride = state.svl_bytes() / u32::from(nreg);
    let env = crate::fp_env(state);
    let fpmr = crate::fpmr::read(state);
    let src_m = state.zr(zm);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    for r in 0..u32::from(nreg) {
        let src_n = state.zr(((u32::from(zn) + r) % 32) as Reg);
        for e in 0..elements {
            let column = e * dest_bytes;
            let acc = za_read(state, vec, column, dest_bytes);
            let s = e - e % per_segment + u32::from(index);
            let value = match op {
                Sme2DotOp::F => {
                    let a0 = src_n.lane(SveSize::H, 2 * e) as u16;
                    let a1 = src_n.lane(SveSize::H, 2 * e + 1) as u16;
                    let b0 = src_m.lane(SveSize::H, 2 * s) as u16;
                    let b1 = src_m.lane(SveSize::H, 2 * s + 1) as u16;
                    u64::from(fp16_dot_add_za(acc as u32, a0, a1, b0, b1, env))
                }
                Sme2DotOp::Bf => {
                    let row =
                        src_n.lane(SveSize::H, 2 * e) | (src_n.lane(SveSize::H, 2 * e + 1) << 16);
                    let col =
                        src_m.lane(SveSize::H, 2 * s) | (src_m.lane(SveSize::H, 2 * s + 1) << 16);
                    u64::from(crate::simd_fp::bf16_dot_add(
                        acc as u32, row as u32, col as u32,
                    ))
                }
                Sme2DotOp::F8 if dest == SveSize::H => {
                    let a = src_n.lane(SveSize::H, e) as u16;
                    let b = src_m.lane(SveSize::H, s) as u16;
                    let (value, _) = crate::fp8::fp8_dot_f16(acc as u16, a, b, fpmr);
                    u64::from(value)
                }
                Sme2DotOp::F8 if dest == SveSize::S => {
                    let a = src_n.lane(SveSize::S, e) as u32;
                    let b = src_m.lane(SveSize::S, s) as u32;
                    let (value, _) = crate::fp8::fp8_dot_f32(acc as u32, a, b, fpmr);
                    u64::from(value)
                }
                _ => return Err(undefined(inst)),
            };
            za_write(state, vec, column, dest_bytes, value);
        }
        vec += vstride;
    }
    Ok(())
}

/// Execute a FEAT_SME2 bitwise XNOR population-count outer product.
///
/// Tile `zad` holds 32-bit elements; element `(row, col)` lives in ZA row
/// `zad + row*4` at column `col*4`. An element whose row or column predicate bit is clear
/// keeps its previous value; the active elements add (BMOPA) or subtract (BMOPS) the
/// population count of the 32-bit XNOR of the row and column sources. Requires streaming mode
/// and PSTATE.ZA.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_bmop(
    state: &mut CpuState,
    inst: &Inst,
    sub: bool,
    zad: u8,
    pn: Reg,
    pm: Reg,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let elements = state.svl_bits() / 32;
    let pred_n = state.pred(pn);
    let pred_m = state.pred(pm);
    let src_n = state.zr(zn);
    let src_m = state.zr(zm);
    for r in 0..elements {
        if !pred_n.bit(r * 4) {
            continue;
        }
        let row = u32::from(zad) + r * 4;
        let n = src_n.lane(SveSize::S, r) as u32;
        for c in 0..elements {
            if !pred_m.bit(c * 4) {
                continue;
            }
            let m = src_m.lane(SveSize::S, c) as u32;
            let count = (!(n ^ m)).count_ones();
            let addend = za_read(state, row, c * 4, 4) as u32;
            let value = if sub {
                addend.wrapping_sub(count)
            } else {
                addend.wrapping_add(count)
            };
            za_write(state, row, c * 4, 4, u64::from(value));
        }
    }
    Ok(())
}

/// Execute a FEAT_SME2 vertical dot product by indexed element (`FVDOT`/`BFVDOT`).
///
/// The first source is the two-register group `Z(zn), Z(zn+1)`; member r of the pair
/// consumes halfword lane `2*e + r` of each register, and the second source `Zm` supplies
/// the indexed halfword pair `2*s, 2*s+1` from every 128-bit segment, where
/// `s = (e - e MOD 4) + index`. The fused sum of the two products is added to the ZA.S
/// element of the vector-select-selected row; the second member walks the next
/// `SVL/16`-row half of the array. Requires streaming mode and PSTATE.ZA.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_fvdot(
    state: &mut CpuState,
    inst: &Inst,
    bf16: bool,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
    index: u8,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let elements = state.svl_bits() / 32;
    let vstride = (state.svl_bits() / 8) / 2;
    let env = crate::fp_env(state);
    let first = state.zr(zn);
    let second = state.zr(((u32::from(zn) + 1) % 32) as Reg);
    let indexed = state.zr(zm);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    for r in 0..2u32 {
        for e in 0..elements {
            let lane = 2 * e + r;
            let a0 = first.lane(SveSize::H, lane) as u16;
            let a1 = second.lane(SveSize::H, lane) as u16;
            let s = e - e % 4 + u32::from(index);
            let b0 = indexed.lane(SveSize::H, 2 * s) as u16;
            let b1 = indexed.lane(SveSize::H, 2 * s + 1) as u16;
            let acc = za_read(state, vec, e * 4, 4) as u32;
            let value = if bf16 {
                let row = u32::from(a0) | (u32::from(a1) << 16);
                let col = u32::from(b0) | (u32::from(b1) << 16);
                crate::simd_fp::bf16_dot_add(acc, row, col)
            } else {
                fp16_dot_add_za(acc, a0, a1, b0, b1, env)
            };
            za_write(state, vec, e * 4, 4, u64::from(value));
        }
        vec += vstride;
    }
    Ok(())
}

/// Execute a FEAT_SME_F8F16/F8F32 FP8 vertical dot product by indexed element
/// (`FVDOT` FP8 to FP16, `FVDOTB/FVDOTT` FP8 to FP32).
///
/// The first source is the two-register group `Z(zn), Z(zn+1)`. For destination element
/// `e` member `r` of the ZA group consumes byte `dest.bytes()*e + r` of each register and
/// packs the two bytes into one 16-bit `FP8DotAddFP` operand (low byte from `Z(zn)`, high
/// byte from `Z(zn+1)`). The indexed second operand is one 16-bit element of `Zm`:
/// `s = (e - e MOD (128/dest_bits)) + index` for the FP8-to-FP16 form (index 0-7) and
/// `s = 2*((e - e MOD 4) + index) + top` for the FP8-to-FP32 form (index 0-3, `top`
/// selecting FVDOTT's upper horizontal pair). The two-product sum is added to the ZA.H or
/// ZA.S element with `FP8DotAddFP`'s single rounding step, scaled by FPMR.LSCALE[3:0] for
/// binary16 and FPMR.LSCALE for binary32. Requires streaming mode and PSTATE.ZA.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_fvdot_fp8(
    state: &mut CpuState,
    inst: &Inst,
    dest: SveSize,
    top: bool,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
    index: u8,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let nreg = if dest == SveSize::H { 2 } else { 4 };
    let dest_bytes = dest.bytes();
    let elements = state.svl_bits() / dest.bits();
    let per_segment = 128 / dest.bits();
    let vstride = state.svl_bytes() / nreg;
    let fpmr = crate::fpmr::read(state);
    let first = state.zr(zn);
    let second = state.zr(((u32::from(zn) + 1) % 32) as Reg);
    let indexed = state.zr(zm);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    for r in 0..nreg {
        for e in 0..elements {
            let byte = dest_bytes * e + r;
            let op1 = u16::from(first.lane(SveSize::B, byte) as u8)
                | (u16::from(second.lane(SveSize::B, byte) as u8) << 8);
            let segment = e - e % per_segment;
            let s = if dest == SveSize::H {
                segment + u32::from(index)
            } else {
                2 * (segment + u32::from(index)) + u32::from(top)
            };
            let op2 = indexed.lane(SveSize::H, s) as u16;
            let acc = za_read(state, vec, e * dest_bytes, dest_bytes);
            let value = if dest == SveSize::H {
                u64::from(crate::fp8::fp8_dot_f16(acc as u16, op1, op2, fpmr).0)
            } else {
                u64::from(crate::fp8::fp8_dot2_f32(acc as u32, op1, op2, fpmr).0)
            };
            za_write(state, vec, e * dest_bytes, dest_bytes, value);
        }
        vec += vstride;
    }
    Ok(())
}

/// Execute a FEAT_SME2 multi-vector FP or BFloat16 dot product.
///
/// FDOT (2-way, FP16 to FP32) and BFDOT consume two 16-bit source elements per 32-bit ZA
/// element and call `FPDotAdd_ZA` or `BFDotAdd`; FDOT (2-way, FP8 to FP16) consumes one
/// 16-bit source element (two FP8 bytes) per 16-bit ZA element, and FDOT (4-way, FP8 to
/// FP32) one 32-bit source element (four FP8 bytes) per 32-bit ZA element. The FP8 forms
/// take their source formats and LSCALE from FPMR, use no predicates and do not update
/// FPSR. The destination-vector walk is the same (Wv + offs) MOD (SVL/8/nreg) walk as the
/// integer dot products.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_dot_fp(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2DotOp,
    dest: SveSize,
    _src: SveSize,
    nreg: u8,
    multi: bool,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let dest_bytes = dest.bytes();
    let elements = state.svl_bits() / if dest == SveSize::H { 16 } else { 32 };
    let vstride = state.svl_bytes() / u32::from(nreg);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    let env = crate::fp_env(state);
    let fpmr = crate::fpmr::read(state);
    for r in 0..u32::from(nreg) {
        let src_n = state.zr(((u32::from(zn) + r) % 32) as Reg);
        let m_reg = if multi {
            (u32::from(zm) + r) % 32
        } else {
            u32::from(zm)
        };
        let src_m = state.zr(m_reg as Reg);
        for e in 0..elements {
            let column = e * dest_bytes;
            let acc = za_read(state, vec, column, dest_bytes);
            let value = match op {
                Sme2DotOp::F => {
                    let a0 = src_n.lane(SveSize::H, 2 * e) as u16;
                    let a1 = src_n.lane(SveSize::H, 2 * e + 1) as u16;
                    let b0 = src_m.lane(SveSize::H, 2 * e) as u16;
                    let b1 = src_m.lane(SveSize::H, 2 * e + 1) as u16;
                    u64::from(fp16_dot_add_za(acc as u32, a0, a1, b0, b1, env))
                }
                Sme2DotOp::Bf => {
                    let row =
                        src_n.lane(SveSize::H, 2 * e) | (src_n.lane(SveSize::H, 2 * e + 1) << 16);
                    let col =
                        src_m.lane(SveSize::H, 2 * e) | (src_m.lane(SveSize::H, 2 * e + 1) << 16);
                    u64::from(crate::simd_fp::bf16_dot_add(
                        acc as u32, row as u32, col as u32,
                    ))
                }
                Sme2DotOp::F8 if dest == SveSize::H => {
                    let a = src_n.lane(SveSize::H, e) as u16;
                    let b = src_m.lane(SveSize::H, e) as u16;
                    let (value, _) = crate::fp8::fp8_dot_f16(acc as u16, a, b, fpmr);
                    u64::from(value)
                }
                Sme2DotOp::F8 => {
                    let a = src_n.lane(SveSize::S, e) as u32;
                    let b = src_m.lane(SveSize::S, e) as u32;
                    let (value, _) = crate::fp8::fp8_dot_f32(acc as u32, a, b, fpmr);
                    u64::from(value)
                }
                _ => 0,
            };
            za_write(state, vec, column, dest_bytes, value);
        }
        vec += vstride;
    }
    Ok(())
}

/// Sign-extend or zero-extend one 8- or 16-bit dot-product source element.
#[inline]
fn dot_source_element(value: u64, size: SveSize, unsigned: bool) -> i128 {
    match size {
        SveSize::B => {
            if unsigned {
                i128::from(value as u8)
            } else {
                i128::from(value as u8 as i8)
            }
        }
        SveSize::H => {
            if unsigned {
                i128::from(value as u16)
            } else {
                i128::from(value as u16 as i16)
            }
        }
        _ => 0,
    }
}

/// Sign-extend or zero-extend one widening multiply source element.
#[inline]
fn widen_mac_element(raw: u64, size: SveSize, unsigned: bool) -> i128 {
    match (size, unsigned) {
        (SveSize::B, false) => i128::from(raw as u8 as i8),
        (SveSize::B, true) => i128::from(raw as u8),
        (SveSize::H, false) => i128::from(raw as u16 as i16),
        _ => i128::from(raw as u16),
    }
}

/// Execute a FEAT_SME2 widening multiply-accumulate.
///
/// The selected ZA group covers `op.wide()` rows starting at
/// `(X[Wv] + off) MOD (SVL/8/nreg)`, aligned down to a multiple of that width; member r
/// of the group advances by `SVL/8/nreg` rows. For group row i (0..wide) and destination
/// element e, the first source lane is `wide*e + i` of Z[(zn+r) MOD 32] and the second is
/// the same lane of Zm (ZGx2/ZGx4 shapes use Z[(zm+r) MOD 32]). The indexed forms take
/// the second lane from group `wide*segmentbase + index` of each 128-bit source segment.
/// Integer products are widened to the destination width and added modulo that width; the
/// FP/BFloat16 classes widen each 16-bit source exactly to binary32 and perform one fused
/// multiply-add (subtract negates the first source), without updating FPSR.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_widen_mac(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2WidenMacOp,
    dest: SveSize,
    src: SveSize,
    nreg: u8,
    multi: bool,
    indexed: bool,
    index: u8,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let wide = u32::from(op.wide());
    let dest_bytes = dest.bytes();
    let elements = state.svl_bits() / dest.bits();
    let vstride = state.svl_bytes() / u32::from(nreg);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    vec -= vec % wide;
    let mask = if dest.bits() == 64 {
        u64::MAX
    } else {
        (1u64 << dest.bits()) - 1
    };
    let unsigned = matches!(
        op,
        Sme2WidenMacOp::Umlal
            | Sme2WidenMacOp::Umlsl
            | Sme2WidenMacOp::Umlall
            | Sme2WidenMacOp::Umlsll
    );
    // SUMLALL is signed Zn by unsigned Zm; USMLALL the opposite.
    let (unsigned_n, unsigned_m) = match op {
        Sme2WidenMacOp::SuMlall => (false, true),
        Sme2WidenMacOp::UsMlall => (true, false),
        _ => (unsigned, unsigned),
    };
    let sub = matches!(
        op,
        Sme2WidenMacOp::Smlsl
            | Sme2WidenMacOp::Umlsl
            | Sme2WidenMacOp::Smlsll
            | Sme2WidenMacOp::Umlsll
            | Sme2WidenMacOp::Fmlsl
            | Sme2WidenMacOp::Bfmlsl
    );
    let eltspersegment = 128 / dest.bits();
    let env = crate::fp_env(state);
    let fpmr = crate::fpmr::read(state);
    for r in 0..u32::from(nreg) {
        let src_n = state.zr(((u32::from(zn) + r) % 32) as Reg);
        let src_m = state.zr(if multi {
            ((u32::from(zm) + r) % 32) as Reg
        } else {
            zm
        });
        for i in 0..wide {
            let row = vec + i;
            for e in 0..elements {
                let lane = wide * e + i;
                let b_lane = if indexed {
                    let segmentbase = e - e % eltspersegment;
                    wide * segmentbase + u32::from(index)
                } else {
                    lane
                };
                let acc = za_read(state, row, e * dest_bytes, dest_bytes);
                let value = if op.is_fp8() {
                    // FEAT_SME_F8F16: the 8-bit sources are up-converted with FPMR.F8S1/
                    // F8S2 and the product is scaled by FPMR.LSCALE before the one
                    // half-precision rounding step (FP8MulAddFP{16}).
                    let a = src_n.lane(src, lane) as u8;
                    let b = src_m.lane(src, b_lane) as u8;
                    let (value, _) = crate::fp8::fp8_muladd_f16(acc as u16, a, b, fpmr);
                    u64::from(value)
                } else if op.is_fp() {
                    let (a, b) = (src_n.lane(src, lane), src_m.lane(src, b_lane));
                    let (a, b) = if matches!(op, Sme2WidenMacOp::Bfmlal | Sme2WidenMacOp::Bfmlsl) {
                        (
                            F32::from_bits((a as u32) << 16),
                            F32::from_bits((b as u32) << 16),
                        )
                    } else {
                        let (a, _) = F16::from_bits(a as u16).to_f32(env);
                        let (b, _) = F16::from_bits(b as u16).to_f32(env);
                        (a, b)
                    };
                    let acc = F32::from_bits(acc as u32);
                    let (value, _) = (if sub { a.neg() } else { a }).fma(b, acc, env);
                    u64::from(value.to_bits())
                } else {
                    let a = widen_mac_element(src_n.lane(src, lane), src, unsigned_n);
                    let b = widen_mac_element(src_m.lane(src, b_lane), src, unsigned_m);
                    let product = a * b;
                    let product = if sub { -product } else { product };
                    let sum = u128::from(acc).wrapping_add(product as u128);
                    sum as u64 & mask
                };
                za_write(state, row, e * dest_bytes, dest_bytes, value);
            }
        }
        vec += vstride;
    }
    Ok(())
}

/// Execute a FEAT_SME2 ZA-array multiply-accumulate "multiple and single vector" form.
///
/// The destination array vectors are (Wv + offs) MOD (SVL/8/nreg), each later member
/// advancing by SVL/8/nreg; every member multiplies its Zn group register by the same Zm
/// register (or, when multi is set, by the matching member of the Zm group) and accumulates
/// into the existing ZA vector. FMLA/FMLS use one fused rounding
/// step (FMLS negates the first source before it), and BFMLA/BFMLS use the FEAT_B16B16
/// non-widening BFloat16 rules: the exact product is added to the accumulator in binary32
/// with round-to-odd and then narrowed once. FPCR controls apply where the architecture
/// uses them and FPSR is not updated.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_za_mla(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2ZaMlaOp,
    size: SveSize,
    nreg: u8,
    multi: bool,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let bytes = size.bytes();
    let elements = state.svl_bits() / size.bits();
    let vectors = state.svl_bytes();
    let vstride = vectors / u32::from(nreg);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    let env = crate::fp_env(state);
    for r in 0..u32::from(nreg) {
        let src_n = state.zr(((u32::from(zn) + r) % 32) as Reg);
        let m_reg = if multi {
            ((u32::from(zm) + r) % 32) as Reg
        } else {
            zm
        };
        let src_m = state.zr(m_reg);
        for e in 0..elements {
            let column = e * bytes;
            let acc = za_read(state, vec, column, bytes);
            let a = src_n.lane(size, e);
            let b = src_m.lane(size, e);
            let value = sme2_za_mla_element(op, size, a, b, acc, env);
            za_write(state, vec, column, bytes, value);
        }
        vec += vstride;
    }
    Ok(())
}

/// Execute a by-element (indexed) FEAT_SME2/SME2p1 ZA-array multiply-accumulate.
///
/// The destination array vectors are (Wv + offs) MOD (SVL/8/nreg), each later member
/// advancing by SVL/8/nreg; member r multiplies Z[(zn + r) MOD 32] by the element of the one
/// Zm register selected by `index` inside every 128-bit source segment, and accumulates
/// into the ZA vector. The FP classes use one fused rounding step (FMLS negates the first
/// source first); BFMLA/BFMLS use the FEAT_B16B16 rules and do not update FPSR.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_za_mla_indexed(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2ZaMlaOp,
    size: SveSize,
    nreg: u8,
    rv: Reg,
    off: u8,
    index: u8,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let bytes = size.bytes();
    let elements = state.svl_bits() / size.bits();
    let vstride = state.svl_bytes() / u32::from(nreg);
    let eltspersegment = 128 / size.bits();
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    let env = crate::fp_env(state);
    for r in 0..u32::from(nreg) {
        let src_n = state.zr(((u32::from(zn) + r) % 32) as Reg);
        let src_m = state.zr(zm);
        for e in 0..elements {
            let segmentbase = e - e % eltspersegment;
            let column = e * bytes;
            let acc = za_read(state, vec, column, bytes);
            let a = src_n.lane(size, e);
            let b = src_m.lane(size, segmentbase + u32::from(index));
            let value = sme2_za_mla_element(op, size, a, b, acc, env);
            za_write(state, vec, column, bytes, value);
        }
        vec += vstride;
    }
    Ok(())
}

/// One element of a FEAT_SME2 ZA-array multiply-accumulate.
#[inline]
fn sme2_za_mla_element(
    op: Sme2ZaMlaOp,
    size: SveSize,
    a: u64,
    b: u64,
    acc: u64,
    env: FpEnv,
) -> u64 {
    let sub = matches!(op, Sme2ZaMlaOp::Fmls | Sme2ZaMlaOp::BfMls);
    if matches!(op, Sme2ZaMlaOp::BfMla | Sme2ZaMlaOp::BfMls) {
        let mut lhs = a as u16;
        if sub {
            lhs ^= 0x8000;
        }
        return u64::from(bf16_mul_add_za(acc as u16, lhs, b as u16, env));
    }
    match size {
        SveSize::H => {
            let mut lhs = F16::from_bits(a as u16);
            if sub {
                lhs = lhs.neg();
            }
            let (value, _) = crate::simd_fp::fma16(
                lhs,
                F16::from_bits(b as u16),
                F16::from_bits(acc as u16),
                false,
                env,
            );
            u64::from(value.to_bits())
        }
        SveSize::S => {
            let mut lhs = F32::from_bits(a as u32);
            if sub {
                lhs = lhs.neg();
            }
            let (value, _) = lhs.fma(F32::from_bits(b as u32), F32::from_bits(acc as u32), env);
            u64::from(value.to_bits())
        }
        SveSize::D => {
            let mut lhs = F64::from_bits(a);
            if sub {
                lhs = lhs.neg();
            }
            let (value, _) = lhs.fma(F64::from_bits(b), F64::from_bits(acc), env);
            value.to_bits()
        }
        SveSize::B => 0,
    }
}

/// Execute a FEAT_SME2 multi-vector arithmetic form against ZA array vectors.
///
/// The destination array vectors are selected by the sum of the runtime `Wv` value and
/// the encoded offset, modulo `SVL/8/nreg`; each later source vector adds
/// `SVL/8/nreg` to the index. This is the Arm ARM's `ZAvector{VL}(vec)` walk shared
/// by every member of the group. `Group` forms accumulate into ZA, `Single` forms
/// compute one group against a single `Zm` register, and `Multi` forms consume one
/// source vector per destination vector. The instructions require both streaming mode and
/// PSTATE.ZA.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_za_arith(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2ZaOp,
    size: SveSize,
    bf16: bool,
    nreg: u8,
    form: Sme2ZaForm,
    rv: Reg,
    off: u8,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() || !state.za_enabled() {
        return Err(undefined(inst));
    }
    let bytes = size.bytes();
    let elements = state.svl_bits() / size.bits();
    let vectors = state.svl_bytes();
    let vstride = vectors / u32::from(nreg);
    let mut vec = ((state.xr(rv) as u32).wrapping_add(u32::from(off))) % vstride;
    let env = crate::fp_env(state);
    for r in 0..u32::from(nreg) {
        let n_reg = (u32::from(zn) + r) % 32;
        let m_reg = match form {
            Sme2ZaForm::Multi => (u32::from(zm) + r) % 32,
            _ => u32::from(zm),
        };
        let src_n = state.zr(n_reg as Reg);
        let src_m = state.zr(m_reg as Reg);
        for e in 0..elements {
            let column = e * bytes;
            let (a, b) = match form {
                Sme2ZaForm::Group => (za_read(state, vec, column, bytes), src_n.lane(size, e)),
                Sme2ZaForm::Single | Sme2ZaForm::Indexed => {
                    (src_n.lane(size, e), src_m.lane(size, e))
                }
                Sme2ZaForm::Multi => (src_n.lane(size, e), src_m.lane(size, e)),
            };
            let value = sme2_za_element(op, size, bf16, a, b, env);
            za_write(state, vec, column, bytes, value);
        }
        vec += vstride;
    }
    Ok(())
}

/// One element of a FEAT_SME2 multi-vector arithmetic instruction.
#[inline]
fn sme2_za_element(op: Sme2ZaOp, size: SveSize, bf16: bool, a: u64, b: u64, env: FpEnv) -> u64 {
    let mask = if size.bits() == 64 {
        u64::MAX
    } else {
        (1u64 << size.bits()) - 1
    };
    match op {
        Sme2ZaOp::Add => a.wrapping_add(b) & mask,
        Sme2ZaOp::Sub => a.wrapping_sub(b) & mask,
        Sme2ZaOp::FAdd | Sme2ZaOp::FSub => {
            let sub = matches!(op, Sme2ZaOp::FSub);
            match (size, bf16) {
                (SveSize::H, true) => u64::from(bf16_add_sub(a as u16, b as u16, sub, env)),
                (SveSize::H, false) => {
                    let lhs = F16::from_bits(a as u16);
                    let rhs = F16::from_bits(b as u16);
                    let (value, _) = if sub {
                        lhs.sub(rhs, env)
                    } else {
                        lhs.add(rhs, env)
                    };
                    u64::from(value.to_bits())
                }
                (SveSize::S, false) => {
                    let lhs = F32::from_bits(a as u32);
                    let rhs = F32::from_bits(b as u32);
                    let (value, _) = if sub {
                        lhs.sub(rhs, env)
                    } else {
                        lhs.add(rhs, env)
                    };
                    u64::from(value.to_bits())
                }
                (SveSize::D, false) => {
                    let lhs = F64::from_bits(a);
                    let rhs = F64::from_bits(b);
                    let (value, _) = if sub {
                        lhs.sub(rhs, env)
                    } else {
                        lhs.add(rhs, env)
                    };
                    value.to_bits()
                }
                _ => 0,
            }
        }
    }
}

/// BFloat16 add/subtract with a single architectural rounding.
///
/// BFloat16 is the high half of a binary32, so widening both operands is exact. The sum is
/// rounded to odd at binary32 precision and then narrowed to BF16 with the FPCR rounding
/// mode, the standard double-rounding-free composition. FPCR.FZ still flushes BF16
/// subnormals because every BF16 subnormal is also a binary32 subnormal.
fn bf16_add_sub(a: u16, b: u16, sub: bool, env: FpEnv) -> u16 {
    let lhs = F32::from_bits(u32::from(a) << 16);
    let mut rhs = F32::from_bits(u32::from(b) << 16);
    if sub {
        rhs = rhs.neg();
    }
    let odd = FpEnv {
        rm: RoundingMode::Odd,
        ..env
    };
    let (sum, _) = lhs.add(rhs, odd);
    let (out, _) = sum.to_bf16(env);
    out
}

/// One element of a FEAT_SME2 multi-vector Z-register arithmetic instruction.
#[inline]
fn sme2_vec_element(op: Sme2VecOp, size: SveSize, bf16: bool, a: u64, b: u64, env: FpEnv) -> u64 {
    let bits = size.bits();
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    match op {
        Sme2VecOp::Add => a.wrapping_add(b) & mask,
        Sme2VecOp::Sub => a.wrapping_sub(b) & mask,
        Sme2VecOp::SMax => int_minmax(a, b, bits, false, true),
        Sme2VecOp::SMin => int_minmax(a, b, bits, false, false),
        Sme2VecOp::UMax => int_minmax(a, b, bits, true, true),
        Sme2VecOp::UMin => int_minmax(a, b, bits, true, false),
        Sme2VecOp::FMax => fp_minmax(size, bf16, a, b, env, FpMinMax::Max),
        Sme2VecOp::FMin => fp_minmax(size, bf16, a, b, env, FpMinMax::Min),
        Sme2VecOp::FMaxNm => fp_minmax(size, bf16, a, b, env, FpMinMax::MaxNum),
        Sme2VecOp::FMinNm => fp_minmax(size, bf16, a, b, env, FpMinMax::MinNum),
        Sme2VecOp::Sqdmulh => rox_sem::sve_dmulh(a, b, bits, false),
        Sme2VecOp::Srshl => rox_sem::sve_shift_rounding_left(a, b, bits, false),
        Sme2VecOp::Urshl => rox_sem::sve_shift_rounding_left(a, b, bits, true),
    }
}

/// Signed or unsigned integer maximum/minimum at the element width.
#[inline]
fn int_minmax(a: u64, b: u64, bits: u32, unsigned: bool, max: bool) -> u64 {
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let (a, b) = if unsigned {
        (a & mask, b & mask)
    } else {
        (
            (rox_sem::sve_signed(a, bits) as u64) & mask,
            (rox_sem::sve_signed(b, bits) as u64) & mask,
        )
    };
    let pick_a = if unsigned {
        if max { a >= b } else { a <= b }
    } else if max {
        rox_sem::sve_signed(a, bits) >= rox_sem::sve_signed(b, bits)
    } else {
        rox_sem::sve_signed(a, bits) <= rox_sem::sve_signed(b, bits)
    };
    if pick_a { a } else { b }
}

/// The four floating-point maximum/minimum variants used by the SME2 groups.
#[derive(Clone, Copy)]
enum FpMinMax {
    Max,
    Min,
    MaxNum,
    MinNum,
}

/// Floating-point maximum/minimum, including the BF16 form of the SME2 encoding.
fn fp_minmax(size: SveSize, bf16: bool, a: u64, b: u64, env: FpEnv, kind: FpMinMax) -> u64 {
    if bf16 {
        // BF16 is exactly representable in binary32, so widening both operands and applying
        // the binary32 operation gives the BF16 result; the narrowing is exact for every
        // maximum/minimum result except a generated default NaN, which narrows to the BF16
        // default NaN.
        let lhs = F32::from_bits(u32::from(a as u16) << 16);
        let rhs = F32::from_bits(u32::from(b as u16) << 16);
        let (value, _) = match kind {
            FpMinMax::Max => lhs.max(rhs, env),
            FpMinMax::Min => lhs.min(rhs, env),
            FpMinMax::MaxNum => lhs.maxnum(rhs, env),
            FpMinMax::MinNum => lhs.minnum(rhs, env),
        };
        let (out, _) = value.to_bf16(env);
        return u64::from(out);
    }
    match size {
        SveSize::H => {
            let lhs = F16::from_bits(a as u16);
            let rhs = F16::from_bits(b as u16);
            let (value, _) = match kind {
                FpMinMax::Max => lhs.max(rhs, env),
                FpMinMax::Min => lhs.min(rhs, env),
                FpMinMax::MaxNum => lhs.maxnum(rhs, env),
                FpMinMax::MinNum => lhs.minnum(rhs, env),
            };
            u64::from(value.to_bits())
        }
        SveSize::S => {
            let lhs = F32::from_bits(a as u32);
            let rhs = F32::from_bits(b as u32);
            let (value, _) = match kind {
                FpMinMax::Max => lhs.max(rhs, env),
                FpMinMax::Min => lhs.min(rhs, env),
                FpMinMax::MaxNum => lhs.maxnum(rhs, env),
                FpMinMax::MinNum => lhs.minnum(rhs, env),
            };
            u64::from(value.to_bits())
        }
        SveSize::D => {
            let lhs = F64::from_bits(a);
            let rhs = F64::from_bits(b);
            let (value, _) = match kind {
                FpMinMax::Max => lhs.max(rhs, env),
                FpMinMax::Min => lhs.min(rhs, env),
                FpMinMax::MaxNum => lhs.maxnum(rhs, env),
                FpMinMax::MinNum => lhs.minnum(rhs, env),
            };
            value.to_bits()
        }
        SveSize::B => 0,
    }
}

/// Execute a FEAT_SME2 multi-vector clamp form.
///
/// Every destination member is `Min(Max(Zn, Zd), Zm)` per element: the signed/unsigned
/// integer forms use integer comparison and the floating-point forms use the maximum-number
/// and minimum-number operations (the BF16 form of FCLAMP has the `00` size code). The whole
/// destination group is staged before writing.
#[allow(clippy::too_many_arguments)]
fn exec_sme2_clamp(
    state: &mut CpuState,
    inst: &Inst,
    op: Sme2ClampOp,
    size: SveSize,
    bf16: bool,
    nreg: u8,
    zd: Reg,
    zn: Reg,
    zm: Reg,
) -> Result<(), Trap> {
    if !state.streaming() {
        return Err(undefined(inst));
    }
    let elements = state.svl_bits() / size.bits();
    let src_n = state.zr(zn);
    let src_m = state.zr(zm);
    let env = crate::fp_env(state);
    let mut staged = [ZReg::ZERO; 4];
    for r in 0..u32::from(nreg) {
        let d = (u32::from(zd) + r) % 32;
        let src = state.zr(d as Reg);
        let mut out = src;
        for e in 0..elements {
            let low = src_n.lane(size, e);
            let high = src_m.lane(size, e);
            let value = src.lane(size, e);
            let clamped = match op {
                Sme2ClampOp::SClamp => {
                    let upper = int_minmax(low, value, size.bits(), false, true);
                    int_minmax(upper, high, size.bits(), false, false)
                }
                Sme2ClampOp::UClamp => {
                    let upper = int_minmax(low, value, size.bits(), true, true);
                    int_minmax(upper, high, size.bits(), true, false)
                }
                Sme2ClampOp::FClamp => {
                    let upper = fp_minmax(size, bf16, low, value, env, FpMinMax::MaxNum);
                    fp_minmax(size, bf16, upper, high, env, FpMinMax::MinNum)
                }
            };
            out.set_lane(size, e, clamped);
        }
        staged[r as usize] = out;
    }
    for r in 0..u32::from(nreg) {
        state.set_zr(((u32::from(zd) + r) % 32) as Reg, staged[r as usize]);
    }
    Ok(())
}
