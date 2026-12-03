//! Shared helpers for the rox-t2 lifter integration tests.
//!
//! Contains (a) hand encoders for the A64 subset under test, (b) a deterministic initial guest
//! state and data image, (c) a small test-only evaluator for the lifted IR, and (d) comparison
//! helpers against rox-interp.

#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]

use rox_a64::Persona;
use rox_ir::{
    AtomicRmwOp, BinOp, CallTarget, CastOp, CmpPred, CondCode, Constant, FlagBinOp, FlagField,
    Function, InstKind, MemoryOrder, RotateOp, ShiftOp, StateKey, StateLocation, Terminator, Type,
    UnaryOp, ValueId, VectorBinOp, VectorLane, VectorPairwiseOp, VectorPermuteOp, VectorReduceOp,
    VectorShiftOp,
};
use rox_mem::{FlatMemory, Memory};
use rox_state::CpuState;
use rox_t2::lifter::{LiftedRegion, RegionConfig, lift_region};

/// Guest address of the first instruction in every test.
pub const CODE: u64 = 0x1000;
/// Guest address of the scratch data page.
pub const DATA: u64 = 0x8000;
/// Size of the test address space.
pub const MEM_SIZE: usize = 0x10000;

// ---------------------------------------------------------------------------
// A64 encoders (only the forms the tests need)
// ---------------------------------------------------------------------------

pub fn movz(rd: u32, imm16: u32, shift: u32, is64: bool) -> u32 {
    let base = if is64 { 0xD280_0000 } else { 0x5280_0000 };
    base | (((shift / 16) & 3) << 21) | ((imm16 & 0xffff) << 5) | (rd & 31)
}

pub fn movn(rd: u32, imm16: u32, shift: u32, is64: bool) -> u32 {
    let base = if is64 { 0x9280_0000 } else { 0x1280_0000 };
    base | (((shift / 16) & 3) << 21) | ((imm16 & 0xffff) << 5) | (rd & 31)
}

pub fn movk(rd: u32, imm16: u32, shift: u32, is64: bool) -> u32 {
    let base = if is64 { 0xF280_0000 } else { 0x7280_0000 };
    base | (((shift / 16) & 3) << 21) | ((imm16 & 0xffff) << 5) | (rd & 31)
}

pub fn addsub_imm(
    rd: u32,
    rn: u32,
    imm12: u32,
    shift12: bool,
    sub: bool,
    setflags: bool,
    is64: bool,
) -> u32 {
    let base = match (is64, sub, setflags) {
        (true, false, false) => 0x9100_0000,
        (true, true, false) => 0xD100_0000,
        (true, false, true) => 0xB100_0000,
        (true, true, true) => 0xF100_0000,
        (false, false, false) => 0x1100_0000,
        (false, true, false) => 0x5100_0000,
        (false, false, true) => 0x3100_0000,
        (false, true, true) => 0x7100_0000,
    };
    base | (u32::from(shift12) << 22) | ((imm12 & 0xfff) << 10) | ((rn & 31) << 5) | (rd & 31)
}

pub fn addsub_reg(
    rd: u32,
    rn: u32,
    rm: u32,
    shift: u32,
    amount: u32,
    sub: bool,
    setflags: bool,
    is64: bool,
) -> u32 {
    let base = match (is64, sub, setflags) {
        (true, false, false) => 0x8B00_0000,
        (true, true, false) => 0xCB00_0000,
        (true, false, true) => 0xAB00_0000,
        (true, true, true) => 0xEB00_0000,
        (false, false, false) => 0x0B00_0000,
        (false, true, false) => 0x4B00_0000,
        (false, false, true) => 0x2B00_0000,
        (false, true, true) => 0x6B00_0000,
    };
    base | ((shift & 3) << 22)
        | ((rm & 31) << 16)
        | ((amount & 63) << 10)
        | ((rn & 31) << 5)
        | (rd & 31)
}

pub fn logical_imm(rd: u32, rn: u32, mask: u64, opc: u32, is64: bool) -> u32 {
    let base = if is64 { 0x9200_0000 } else { 0x1200_0000 };
    for n in 0..2u32 {
        for immr in 0..64u32 {
            for imms in 0..64u32 {
                let word = base
                    | ((opc & 3) << 29)
                    | (n << 22)
                    | (immr << 16)
                    | (imms << 10)
                    | ((rn & 31) << 5)
                    | (rd & 31);
                let inst = rox_a64::decode(word, CODE, &Persona::BASELINE);
                if let rox_a64::Op::LogicalImm { imm, .. } = inst.op
                    && imm == mask
                {
                    return word;
                }
            }
        }
    }
    panic!("no decoder-accepted logical-immediate encoding for {mask:#x}");
}

pub fn logical_reg(
    rd: u32,
    rn: u32,
    rm: u32,
    shift: u32,
    amount: u32,
    opc: u32,
    is64: bool,
) -> u32 {
    let base = if is64 { 0x8A00_0000 } else { 0x0A00_0000 };
    base | ((opc & 3) << 29)
        | (((opc >> 2) & 1) << 21)
        | ((shift & 3) << 22)
        | ((rm & 31) << 16)
        | ((amount & 63) << 10)
        | ((rn & 31) << 5)
        | (rd & 31)
}

pub fn cond_select(rd: u32, rn: u32, rm: u32, cond: u32, opc: u32, is64: bool) -> u32 {
    let base = if is64 { 0x9A80_0000 } else { 0x1A80_0000 };
    base | (((opc >> 1) & 1) << 30)
        | ((rm & 31) << 16)
        | ((cond & 0xf) << 12)
        | ((opc & 1) << 10)
        | ((rn & 31) << 5)
        | (rd & 31)
}

pub fn b(offset: i64) -> u32 {
    0x1400_0000 | (((offset >> 2) as u32) & 0x03ff_ffff)
}

pub fn bl(offset: i64) -> u32 {
    0x9400_0000 | (((offset >> 2) as u32) & 0x03ff_ffff)
}

pub fn b_cond(cond: u32, offset: i64) -> u32 {
    0x5400_0000 | ((((offset >> 2) as u32) & 0x7ffff) << 5) | (cond & 0xf)
}

pub fn cbz(rt: u32, offset: i64, nonzero: bool, is64: bool) -> u32 {
    let base = if is64 { 0xB400_0000 } else { 0x3400_0000 };
    base | (u32::from(nonzero) << 24) | ((((offset >> 2) as u32) & 0x7ffff) << 5) | (rt & 31)
}

pub fn tbz(rt: u32, bit: u32, offset: i64, nonzero: bool) -> u32 {
    let base = if nonzero { 0x3700_0000 } else { 0x3600_0000 };
    base | ((bit & 0x20) << 26)
        | ((bit & 0x1f) << 19)
        | ((((offset >> 2) as u32) & 0x3fff) << 5)
        | (rt & 31)
}

pub fn br(rn: u32) -> u32 {
    0xD61F_0000 | ((rn & 31) << 5)
}

pub fn blr(rn: u32) -> u32 {
    0xD63F_0000 | ((rn & 31) << 5)
}

pub fn ret(rn: u32) -> u32 {
    0xD65F_0000 | ((rn & 31) << 5)
}

pub const NOP: u32 = 0xD503_201F;

pub fn svc(imm: u16) -> u32 {
    0xD400_0001 | ((imm as u32) << 5)
}

pub fn hlt(imm: u16) -> u32 {
    0xD440_0000 | ((imm as u32) << 5)
}

fn ldst_opc(load: bool, signed: bool, reg64: bool) -> u32 {
    if !load {
        0
    } else if !signed {
        1
    } else if reg64 {
        2
    } else {
        3
    }
}

fn size_bits(size: u8) -> u32 {
    match size {
        1 => 0,
        2 => 1,
        4 => 2,
        _ => 3,
    }
}

pub fn ldst_unsigned(
    rt: u32,
    rn: u32,
    size: u8,
    offset: i64,
    load: bool,
    signed: bool,
    reg64: bool,
) -> u32 {
    let bits = size_bits(size);
    let scale = 1u32 << bits;
    let imm12 = (offset as u32) / scale;
    0x3900_0000
        | (bits << 30)
        | (ldst_opc(load, signed, reg64) << 22)
        | ((imm12 & 0xfff) << 10)
        | ((rn & 31) << 5)
        | (rt & 31)
}

pub fn ldst_indexed(
    rt: u32,
    rn: u32,
    size: u8,
    offset: i64,
    load: bool,
    signed: bool,
    reg64: bool,
    pre: bool,
) -> u32 {
    let bits = size_bits(size);
    let imm9 = (offset as u32) & 0x1ff;
    let mode = if pre { 0b11 } else { 0b01 };
    0x3800_0000
        | (bits << 30)
        | (ldst_opc(load, signed, reg64) << 22)
        | (imm9 << 12)
        | (mode << 10)
        | ((rn & 31) << 5)
        | (rt & 31)
}

/// ADR: PC-relative address at byte granularity.
pub fn adr(rd: u32, offset: i64) -> u32 {
    pc_rel(0x1000_0000, rd, offset)
}

/// ADRP: PC-relative address at page granularity (rd gets the page base).
pub fn adrp(rd: u32, offset: i64) -> u32 {
    pc_rel(0x9000_0000, rd, offset >> 12)
}

fn pc_rel(base: u32, rd: u32, imm: i64) -> u32 {
    let imm = (imm as u32) & 0x001f_ffff;
    base | ((imm & 3) << 29) | (((imm >> 2) & 0x7ffff) << 5) | (rd & 31)
}

/// SBFM (opc 0), BFM (1) and UBFM (2); `immr`/`imms` are the raw encoding fields.
pub fn bitfield(rd: u32, rn: u32, immr: u32, imms: u32, opc: u32, is64: bool) -> u32 {
    let base = match (is64, opc) {
        (true, 0) => 0x9340_0000,
        (true, 1) => 0xB340_0000,
        (true, 2) => 0xD340_0000,
        (false, 0) => 0x1300_0000,
        (false, 1) => 0x3300_0000,
        (false, 2) => 0x5300_0000,
        _ => panic!("bad bitfield opc {opc}"),
    };
    base | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn & 31) << 5) | (rd & 31)
}

/// EXTR: `{Rn, Rm} >> lsb`.
pub fn extract(rd: u32, rn: u32, rm: u32, lsb: u32, is64: bool) -> u32 {
    let base = if is64 { 0x93C0_0000 } else { 0x1380_0000 };
    base | ((rm & 31) << 16) | ((lsb & 63) << 10) | ((rn & 31) << 5) | (rd & 31)
}

/// CCMP (add == false) and CCMN (add == true), register and immediate forms.
pub fn cond_compare(
    rn: u32,
    rm: u32,
    imm: u32,
    cond: u32,
    nzcv: u32,
    is_imm: bool,
    is64: bool,
    add: bool,
) -> u32 {
    let base = match (is64, add) {
        (false, true) => 0x3A40_0000,
        (false, false) => 0x7A40_0000,
        (true, true) => 0xBA40_0000,
        (true, false) => 0xFA40_0000,
    };
    let operand = if is_imm { imm & 0x1f } else { rm & 31 };
    base | (operand << 16)
        | ((cond & 0xf) << 12)
        | (u32::from(is_imm) << 11)
        | ((rn & 31) << 5)
        | (nzcv & 0xf)
}

/// Load/store pair. `mode`: 0 = signed offset, 1 = post-index, 2 = pre-index.
pub fn ldst_pair(rt: u32, rt2: u32, rn: u32, size: u8, offset: i64, load: bool, mode: u32) -> u32 {
    let opc = if size == 8 { 2 } else { 0 };
    let mode_bits = match mode {
        0 => 0b10,
        1 => 0b01,
        _ => 0b11,
    };
    let imm7 = ((offset / i64::from(size)) as u32) & 0x7f;
    0x2800_0000
        | (opc << 30)
        | (mode_bits << 23)
        | (u32::from(load) << 22)
        | (imm7 << 15)
        | ((rt2 & 31) << 10)
        | ((rn & 31) << 5)
        | (rt & 31)
}

/// Register-offset load/store. `option`: 0b010 UXTW, 0b011 LSL, 0b110 SXTW, 0b111 SXTX.
pub fn ldst_reg(
    rt: u32,
    rn: u32,
    rm: u32,
    size: u8,
    load: bool,
    signed: bool,
    reg64: bool,
    option: u32,
    s: bool,
) -> u32 {
    let bits = size_bits(size);
    0x3820_0000
        | (bits << 30)
        | (ldst_opc(load, signed, reg64) << 22)
        | (1 << 21)
        | ((rm & 31) << 16)
        | ((option & 7) << 13)
        | (u32::from(s) << 12)
        | (2 << 10)
        | ((rn & 31) << 5)
        | (rt & 31)
}

/// The (size field, opc field, address scale) of a SIMD&FP load/store.
fn vector_ldst_fields(size: u8, load: bool) -> (u32, u32, u32) {
    if size == 16 {
        // The Q form uses size=0 with opc=2 (store) or 3 (load) and a 16-byte address scale.
        (0, if load { 3 } else { 2 }, 4)
    } else {
        let bits = match size {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            other => panic!("bad vector access size {other}"),
        };
        (bits, if load { 1 } else { 0 }, bits)
    }
}

/// `LDR/STR B|H|S|D|Q` (SIMD&FP register), unsigned immediate offset.
pub fn ldst_vector_unsigned(rt: u32, rn: u32, size: u8, offset: i64, load: bool) -> u32 {
    let (bits, opc, scale) = vector_ldst_fields(size, load);
    let imm12 = (offset as u32) / (1u32 << scale);
    0x3D00_0000
        | (bits << 30)
        | (opc << 22)
        | ((imm12 & 0xfff) << 10)
        | ((rn & 31) << 5)
        | (rt & 31)
}

/// `LDR/STR B|H|S|D|Q` (SIMD&FP register), pre- or post-indexed.
pub fn ldst_vector_indexed(rt: u32, rn: u32, size: u8, offset: i64, load: bool, pre: bool) -> u32 {
    let (bits, opc, _) = vector_ldst_fields(size, load);
    let imm9 = (offset as u32) & 0x1ff;
    let mode = if pre { 0b11 } else { 0b01 };
    0x3800_0000
        | (bits << 30)
        | (opc << 22)
        | (1 << 26)
        | (imm9 << 12)
        | (mode << 10)
        | ((rn & 31) << 5)
        | (rt & 31)
}

/// `LDR/STR B|H|S|D|Q` (SIMD&FP register), register offset. `option`: 0b010 UXTW,
/// 0b011 LSL, 0b110 SXTW, 0b111 SXTX.
pub fn ldst_vector_reg(
    rt: u32,
    rn: u32,
    rm: u32,
    size: u8,
    load: bool,
    option: u32,
    s: bool,
) -> u32 {
    let (bits, opc, _) = vector_ldst_fields(size, load);
    0x3820_0000
        | (bits << 30)
        | (opc << 22)
        | (1 << 26)
        | ((rm & 31) << 16)
        | ((option & 7) << 13)
        | (u32::from(s) << 12)
        | (2 << 10)
        | ((rn & 31) << 5)
        | (rt & 31)
}

/// `LDP/STP` in the SIMD&FP register form. `mode`: 0 = signed offset, 1 = post-index,
/// 2 = pre-index.
pub fn ldst_vector_pair(
    rt: u32,
    rt2: u32,
    rn: u32,
    size: u8,
    offset: i64,
    load: bool,
    mode: u32,
) -> u32 {
    let opc = match size {
        4 => 0,
        8 => 1,
        16 => 2,
        other => panic!("bad vector pair size {other}"),
    };
    let mode_bits = match mode {
        0 => 0b10,
        1 => 0b01,
        _ => 0b11,
    };
    let imm7 = ((offset / i64::from(size)) as u32) & 0x7f;
    0x2800_0000
        | (opc << 30)
        | (1 << 26)
        | (mode_bits << 23)
        | (u32::from(load) << 22)
        | (imm7 << 15)
        | ((rt2 & 31) << 10)
        | ((rn & 31) << 5)
        | (rt & 31)
}

/// Load register (literal). `form`: 0 = LDR W, 1 = LDR X, 2 = LDRSW X.
pub fn ldr_literal(rt: u32, offset: i64, form: u32) -> u32 {
    let base = match form {
        0 => 0x1800_0000,
        1 => 0x5800_0000,
        _ => 0x9800_0000,
    };
    let imm19 = ((offset >> 2) as u32) & 0x7ffff;
    base | (imm19 << 5) | (rt & 31)
}

// ---------------------------------------------------------------------------
// Advanced SIMD encoders (the T2 SIMD-integer slice)
// ---------------------------------------------------------------------------

/// `ADD`, `SUB`, `AND`, `ORR` and `EOR` from the Advanced SIMD three-same group.
///
/// `u` selects the inverted form (SUB/EOR), `size` is the lane selector and `opcode` is `10000b`
/// (add/subtract) or `00011b` (logical).
pub fn simd_three_same(q: bool, u: bool, size: u32, rm: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | (0b01110 << 24)
        | ((size & 0x3) << 22)
        | (1 << 21)
        | ((rm & 0x1f) << 16)
        | ((opcode & 0x1f) << 11)
        // Bit 10 is part of the three-same opcode field; every form this helper builds (ADD,
        // SUB and the logical operations) has it set, and a clear bit 10 is the different-length
        // group (SMULL/SMLAL).
        | (1 << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// One `ADD Vd.T, Vn.T, Vm.T` for the lane size selected by `size` (0 = B, 1 = H, 2 = S, 3 = D).
pub fn vadd(q: bool, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_three_same(q, false, size, rm, 0x10, rn, rd)
}

/// One `SUB Vd.T, Vn.T, Vm.T`.
pub fn vsub(q: bool, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_three_same(q, true, size, rm, 0x10, rn, rd)
}

/// One bitwise three-same op: `size` selects AND (0), BIC (1), ORR (2), ORN (3), and `u` selects
/// the EOR/BSL/BIT/BIF family.
pub fn vlogical(q: bool, u: bool, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_three_same(q, u, size, rm, 0x03, rn, rd)
}

/// `mul Vd.T, Vn.T, Vm.T` (A64 has no `.2d` form).
pub fn vmul(q: bool, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_three_same(q, false, size, rm, 0x13, rn, rd)
}

/// One across-lane reduction: the encoding is
/// `0 Q U 01110 size 11000 opcode 11000 Rn Rd`.
pub fn simd_reduce(q: bool, u: bool, size: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | (0b01110 << 24)
        | ((size & 0x3) << 22)
        | (0b11000 << 17)
        | ((opcode & 0x1f) << 12)
        | (1 << 11)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// One by-element multiply: `0 Q 0 01111 size L M Rm opcode H 0 Rn Rd`.
///
/// `kind` is 0 for `MLA`, 4 for `MLS` and 8 for `MUL`; `index` is the element index inside
/// the source register (0..=7 at 16-bit lanes, 0..=3 at 32-bit lanes) and is encoded into the
/// `H`/`L`/`M` bits. The indexed register `rm` is only four bits wide in this encoding.
pub fn simd_mul_element(
    q: bool,
    kind: u32,
    size: u32,
    index: u32,
    rn: u32,
    rm: u32,
    rd: u32,
) -> u32 {
    let (l, m, h) = match size {
        1 => ((index >> 1) & 1, index & 1, (index >> 2) & 1),
        2 => (index & 1, 0, (index >> 1) & 1),
        _ => panic!("the by-element multiply has no {size} size"),
    };
    // MLA and MLS live in the U = 1 half of the group; MUL is in the U = 0 half.
    let u = u32::from(kind != 0x8);
    (u32::from(q) << 30)
        | (u << 29)
        | (0b01111 << 24)
        | ((size & 0x3) << 22)
        | (l << 21)
        | (m << 20)
        | ((rm & 0xf) << 16)
        | ((kind & 0xf) << 12)
        | (h << 11)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// `ld1r {Vt.T}, [Xn]`: `0 Q 0011010 1 0 00000 1100 size 0 Rn Rt`.
pub fn simd_ld1r(q: bool, size: u32, rn: u32, rt: u32) -> u32 {
    (u32::from(q) << 30)
        | (0b0011010 << 23)
        | (1 << 22)
        | (0b1100 << 12)
        | ((size & 0x3) << 10)
        | ((rn & 0x1f) << 5)
        | (rt & 0x1f)
}

/// `cmtst Vd.T, Vn.T, Vm.T`.
pub fn vcmtst(q: bool, size: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    simd_cmp_reg(q, false, size, 0x11, rn, rm, rd)
}

/// One register-form SIMD compare: `opcode` 0x11 with `u` is CMEQ, 0x06/0x07 with/without
/// `u` are the signed and unsigned greater-or-equal forms (CMGE/CMHS).
pub fn simd_cmp_reg(q: bool, u: bool, size: u32, opcode: u32, rn: u32, rm: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | (0b01110 << 24)
        | ((size & 0x3) << 22)
        | (1 << 21)
        | ((rm & 0x1f) << 16)
        | ((opcode & 0x1f) << 11)
        | (1 << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// One `FMOV` between a GPR and a scalar FP register.
pub fn fmov_gpr(to_gpr: bool, is_double: bool, rn: u32, rd: u32) -> u32 {
    let base = match (to_gpr, is_double) {
        (true, false) => 0x1E26_0000,
        (false, false) => 0x1E27_0000,
        (true, true) => 0x9E66_0000,
        (false, true) => 0x9E67_0000,
    };
    base | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

/// One widening SIMD multiply: `SMULL`/`UMULL` with `q = false`, `SMULL2`/`UMULL2` with
/// `q = true`. `size` is the source lane selector (0 = B, 1 = H, 2 = S).
pub fn simd_mull(q: bool, u: bool, size: u32, rn: u32, rm: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | (0b01110 << 24)
        | ((size & 0x3) << 22)
        | (1 << 21)
        | ((rm & 0x1f) << 16)
        | (0b1100 << 12)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// One LD1/ST1 (multiple structures) word: `opcode` 7/0xa/0x6/0x2 is one to four registers,
/// `post` is the post-index bit and `rm` 31 selects the immediate form.
pub fn ldst_struct_multiple(
    q: bool,
    load: bool,
    post: bool,
    opcode: u32,
    size: u32,
    rn: u32,
    rt: u32,
    rm: u32,
) -> u32 {
    (u32::from(q) << 30)
        | (0b001100 << 24)
        | (u32::from(post) << 23)
        | (u32::from(load) << 22)
        | ((rm & 0x1f) << 16)
        | ((opcode & 0xf) << 12)
        | ((size & 0x3) << 10)
        | ((rn & 0x1f) << 5)
        | (rt & 0x1f)
}

/// One LD1/ST1 (single structure) word. `shape` is the element-size selector and `index` is
/// the four-bit index/size field (bits 13:10).
pub fn ldst_struct_single(
    q: bool,
    load: bool,
    post: bool,
    shape: u32,
    index: u32,
    rn: u32,
    rt: u32,
    rm: u32,
) -> u32 {
    (u32::from(q) << 30)
        | (0b001101 << 24)
        | (u32::from(post) << 23)
        | (u32::from(load) << 22)
        | ((rm & 0x1f) << 16)
        | ((shape & 0x3) << 14)
        | ((index & 0xf) << 10)
        | ((rn & 0x1f) << 5)
        | (rt & 0x1f)
}

/// One `SSHLL`/`USHLL` widening shift word: `esize` is the source element width (8/16/32)
/// and `shift` must be below it.
pub fn simd_shift_long(q: bool, u: bool, esize: u32, shift: u32, rn: u32, rd: u32) -> u32 {
    let imm = esize + shift;
    let immh = imm >> 3;
    let immb = imm & 0x7;
    (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | (0b01111 << 24)
        | (immh << 19)
        | (immb << 16)
        | (0x14 << 11)
        | (1 << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// One `SHLL` widening shift word (`size` 0/1/2 selects an 8/16/32-bit source).
pub fn simd_shll(q: bool, size: u32, rn: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (1 << 29)
        | (0b01110 << 24)
        | ((size & 0x3) << 22)
        | (0b10000 << 17)
        | (0x13 << 12)
        | (0b10 << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// One `DUP (element)` word; `imm5` selects the source lane and its width.
pub fn simd_dup_element(q: bool, imm5: u32, rn: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (0b01110 << 24)
        | ((imm5 & 0x1f) << 16)
        | (1 << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// One `TBL`/`TBX` word: `count` is 1..=4 table registers starting at `rn`, `rm` holds the
/// byte indices and `rd` is the destination (and the `TBX` merge source).
pub fn simd_tbl(q: bool, extend: bool, count: u32, rn: u32, rm: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (0b001110 << 24)
        | ((rm & 0x1f) << 16)
        | (((count - 1) & 0x3) << 13)
        | (u32::from(extend) << 12)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// `MOVI`/`MVNI` with a modified immediate; `imm8` is written as `abc:defgh`.
pub fn simd_modified_imm(q: bool, op: bool, cmode: u32, imm8: u32, rd: u32) -> u32 {
    let abc = (imm8 >> 5) & 0x7;
    let defgh = imm8 & 0x1f;
    (u32::from(q) << 30)
        | (u32::from(op) << 29)
        | (0b01111 << 24)
        | (abc << 16)
        | ((cmode & 0xf) << 12)
        | (0b01 << 10)
        | (defgh << 5)
        | (rd & 0x1f)
}

/// `DUP Vd.T, Rn` (general): `imm5` is 1, 2, 4 or 8 for B, H, S and D lanes.
pub fn simd_dup_general(q: bool, imm5: u32, rn: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (0b01110 << 24)
        | ((imm5 & 0x1f) << 16)
        | (0b000011 << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// A two-register miscellaneous compare against zero: `opcode` 8/9/10 with `u` selecting
/// CMGT/CMGE, CMEQ/CMLE and CMLT.
pub fn simd_cmp_zero(q: bool, u: bool, size: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | (0b01110 << 24)
        | ((size & 0x3) << 22)
        | (0b10000 << 17)
        | ((opcode & 0x1f) << 12)
        | (0b10 << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// An Advanced SIMD FP arithmetic word the lifter must refuse, e.g. `FADD Vd.4S, Vn.4S, Vm.4S`.
pub fn simd_fp_add(q: bool, is_double: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    (u32::from(q) << 30)
        | (0b01110 << 24)
        | ((u32::from(is_double)) << 22)
        | (1 << 21)
        | ((rm & 0x1f) << 16)
        | (0b110101 << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// The `INS (general)` word `INS Vd.T[index], Rn`.
pub fn simd_ins_general(q: bool, imm5: u32, rn: u32, rd: u32) -> u32 {
    (u32::from(q) << 30) | 0x0E00_1C00 | ((imm5 & 0x1f) << 16) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

/// `UMOV`/`SMOV`: one V lane to a GPR. `imm5` is the lane encoding (1/2/4/8 selects B/H/S/D).
pub fn simd_umov_smov(q: bool, smov: bool, imm5: u32, rn: u32, rd: u32) -> u32 {
    let sel = if smov { 0x0b } else { 0x0f };
    (u32::from(q) << 30)
        | 0x0E00_0000
        | ((imm5 & 0x1f) << 16)
        | (sel << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// `INS (element)`: copy `Vn.T[src]` into `Vd.T[dst]`.
pub fn simd_ins_element(q: bool, imm5: u32, imm4: u32, rn: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | 0x2E00_0400
        | ((imm5 & 0x1f) << 16)
        | ((imm4 & 0xf) << 11)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// `EXT Vd.T, Vn.T, Vm.T, #imm`.
pub fn simd_ext(q: bool, imm: u32, rn: u32, rm: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | 0x2E00_0000
        | ((rm & 0x1f) << 16)
        | ((imm & 0xf) << 11)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// `ZIP1`/`ZIP2`/`UZP1`/`UZP2`/`TRN1`/`TRN2`: `opcode` is 1/2/3/5/6/7 and `size` 0..3 is B/H/S/D.
pub fn simd_permute(q: bool, size: u32, opcode: u32, rn: u32, rm: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | 0x0E00_0000
        | ((size & 0x3) << 22)
        | ((rm & 0x1f) << 16)
        | ((opcode & 0x7) << 12)
        | (1 << 11)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// `SHL`/`USHR`/`SSHR`/`SRI` by an immediate.
///
/// `immh`:`immb` encodes the element size and amount exactly as A64 does; use [shift_imm] to
/// build it from a lane width and shift amount. `u` and `opcode` select the operation.
pub fn simd_shift_imm(
    q: bool,
    u: bool,
    immh: u32,
    immb: u32,
    opcode: u32,
    rn: u32,
    rd: u32,
) -> u32 {
    (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | 0x0F00_0400
        | ((immh & 0xf) << 19)
        | ((immb & 0x7) << 16)
        | ((opcode & 0x1f) << 11)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// The `immh:immb` field a left shift of `amount` at `width` bits uses.
pub const fn shift_imm_left(width: u32, amount: u32) -> u32 {
    width + amount
}

/// The `immh:immb` field a right shift of `amount` at `width` bits uses.
pub const fn shift_imm_right(width: u32, amount: u32) -> u32 {
    2 * width - amount
}

/// `SHL Vd.T, Vn.T, #amount`.
pub fn vshl_imm(q: bool, width: u32, amount: u32, rn: u32, rd: u32) -> u32 {
    let imm = shift_imm_left(width, amount);
    simd_shift_imm(q, false, imm >> 3, imm & 0x7, 0x0a, rn, rd)
}

/// `USHR Vd.T, Vn.T, #amount`.
pub fn vushr_imm(q: bool, width: u32, amount: u32, rn: u32, rd: u32) -> u32 {
    let imm = shift_imm_right(width, amount);
    simd_shift_imm(q, true, imm >> 3, imm & 0x7, 0x00, rn, rd)
}

/// `SSHR Vd.T, Vn.T, #amount`.
pub fn vsshr_imm(q: bool, width: u32, amount: u32, rn: u32, rd: u32) -> u32 {
    let imm = shift_imm_right(width, amount);
    simd_shift_imm(q, false, imm >> 3, imm & 0x7, 0x00, rn, rd)
}

/// `SRI Vd.T, Vn.T, #amount`.
pub fn vsri_imm(q: bool, width: u32, amount: u32, rn: u32, rd: u32) -> u32 {
    let imm = shift_imm_right(width, amount);
    simd_shift_imm(q, true, imm >> 3, imm & 0x7, 0x08, rn, rd)
}

/// `MLA`/`MLS` at byte, halfword or word lanes (`size` 0 = B, 1 = H, 2 = S).
pub fn simd_mla(q: bool, mls: bool, size: u32, rn: u32, rm: u32, rd: u32) -> u32 {
    (u32::from(q) << 30)
        | (u32::from(mls) << 29)
        | 0x0E20_0400
        | ((size & 0x3) << 22)
        | ((rm & 0x1f) << 16)
        | (0x12 << 11)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}
/// MADD/MSUB; the sub flag selects MSUB. The shared Op has no SMADDL/UMADDL discriminator.
pub fn madd(rd: u32, rn: u32, rm: u32, ra: u32, sub: bool, is64: bool) -> u32 {
    let base = if is64 { 0x9B00_0000 } else { 0x1B00_0000 };
    base | ((rm & 31) << 16)
        | (u32::from(sub) << 15)
        | ((ra & 31) << 10)
        | ((rn & 31) << 5)
        | (rd & 31)
}

/// LSLV/LSRV/ASRV/RORV, kind 0..3.
pub fn varshift(rd: u32, rn: u32, rm: u32, kind: u32, is64: bool) -> u32 {
    let base = 0x1AC0_2000 | ((kind & 3) << 10);
    base | (u32::from(is64) << 31) | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

/// UMULH/SMULH and their 32-bit long-multiply aliases.
pub fn mul_high(rd: u32, rn: u32, rm: u32, signed: bool, is64: bool) -> u32 {
    let base = match (is64, signed) {
        (true, false) => 0x9BC0_7C00,
        (true, true) => 0x9B40_7C00,
        (false, false) => 0x1BC0_7C00,
        (false, true) => 0x1B40_7C00,
    };
    base | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

/// SDIV/UDIV, including the W forms.
pub fn divide(rd: u32, rn: u32, rm: u32, signed: bool, is64: bool) -> u32 {
    let base = if signed { 0x1AC0_0C00 } else { 0x1AC0_0800 };
    base | (u32::from(is64) << 31) | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

/// A data-processing one-source encoding (CLZ, CLS, RBIT, REV16, REV32, REV64).
///
/// `selector` is the opcode field from ARM's encoding table: 0x0000 RBIT, 0x0400 REV16,
/// 0x0800 REV32, 0x0c00 REV64 (X only), 0x1000 CLZ, 0x1400 CLS.
pub fn count_op(rd: u32, rn: u32, selector: u32, is64: bool) -> u32 {
    0x5AC0_0000 | (u32::from(is64) << 31) | (selector & 0x1c00) | ((rn & 31) << 5) | (rd & 31)
}

pub fn clz(rd: u32, rn: u32, is64: bool) -> u32 {
    count_op(rd, rn, 0x1000, is64)
}

pub fn cls(rd: u32, rn: u32, is64: bool) -> u32 {
    count_op(rd, rn, 0x1400, is64)
}

pub fn rbit(rd: u32, rn: u32, is64: bool) -> u32 {
    count_op(rd, rn, 0x0000, is64)
}

pub fn rev16(rd: u32, rn: u32, is64: bool) -> u32 {
    count_op(rd, rn, 0x0400, is64)
}

pub fn rev32(rd: u32, rn: u32, is64: bool) -> u32 {
    count_op(rd, rn, 0x0800, is64)
}

/// REV64 Xd, Xn (there is no W form).
pub fn rev64(rd: u32, rn: u32) -> u32 {
    count_op(rd, rn, 0x0c00, true)
}

/// MRS Xt, <sysreg>.
pub fn mrs(rt: u32, reg: rox_a64::SysReg) -> u32 {
    0xD530_0000
        | ((u32::from(reg.op0()) - 2) & 1) << 19
        | (u32::from(reg.op1()) & 7) << 16
        | (u32::from(reg.crn()) & 15) << 12
        | (u32::from(reg.crm()) & 15) << 8
        | (u32::from(reg.op2()) & 7) << 5
        | (rt & 31)
}

/// MRS Xt, TPIDR_EL0; the thread pointer, the one system register the IR models.
pub fn mrs_tpidr_el0(rt: u32) -> u32 {
    mrs(rt, rox_a64::SysReg::TPIDR_EL0)
}

/// DC ZVA, Xt: zero the 64-byte block at Xt.
pub fn dc_zva(rt: u32) -> u32 {
    0xD50B_7420 | (rt & 31)
}

/// IC IVAU, Xt: invalidate the instruction cache by virtual address (a no-op for this model).
pub fn ic_ivau(rt: u32) -> u32 {
    0xD50B_7520 | (rt & 31)
}

/// The `ID_AA64*` registers rox-a64 does not name, spelled out as (op0, op1, CRn, CRm, op2).
pub const ID_AA64PFR0_EL1: rox_a64::SysReg = rox_a64::SysReg::new(3, 0, 0, 4, 0);
/// `ID_AA64ISAR0_EL1`.
pub const ID_AA64ISAR0_EL1: rox_a64::SysReg = rox_a64::SysReg::new(3, 0, 0, 6, 0);
/// `ID_AA64MMFR0_EL1`.
pub const ID_AA64MMFR0_EL1: rox_a64::SysReg = rox_a64::SysReg::new(3, 0, 0, 7, 0);

/// The read-only identification/system registers T2 lifts as IR constants, with the value each one
/// must produce. The expected values are the ones rox-interp and rox-system already expose (see
/// rox_t2::lifter::system_register_constant).
pub fn identification_constants() -> Vec<(rox_a64::SysReg, u32, u64)> {
    vec![
        (rox_a64::SysReg::MIDR_EL1, 0xD538_0000, 0x410f_d0c0),
        (rox_a64::SysReg::CTR_EL0, 0xD53B_0020, 0x8444_c004),
        (rox_a64::SysReg::DCZID_EL0, 0xD53B_00E0, 0x4),
        (rox_a64::SysReg::CNTFRQ_EL0, 0xD53B_E000, 1_000_000_000),
        (ID_AA64PFR0_EL1, 0xD538_0400, 0x22),
        (ID_AA64ISAR0_EL1, 0xD538_0600, 0x1_1120),
        (ID_AA64MMFR0_EL1, 0xD538_0700, 0x1124),
    ]
}

/// MSR TPIDR_EL0, Xt (not lifted by T2, but useful for T0-only expectations).
/// LDXR/LDAXR (single register, B/H/S/X).
pub fn ldxr(rt: u32, rn: u32, size: u8, acquire: bool) -> u32 {
    assert!(matches!(size, 1 | 2 | 4 | 8));
    let size_bits = size.trailing_zeros();
    if acquire {
        0x085F_FC00 | (size_bits << 30) | (rn << 5) | rt
    } else {
        0x085F_7C00 | (size_bits << 30) | (rn << 5) | rt
    }
}

/// STXR/STLXR (single register, B/H/S/X).
pub fn stxr(rs: u32, rt: u32, rn: u32, size: u8, acquire: bool) -> u32 {
    assert!(matches!(size, 1 | 2 | 4 | 8));
    let size_bits = size.trailing_zeros();
    if acquire {
        0x0800_FC00 | (size_bits << 30) | (rs << 16) | (rn << 5) | rt
    } else {
        0x0800_7C00 | (size_bits << 30) | (rs << 16) | (rn << 5) | rt
    }
}

/// CAS/CASA/CASL/CASAL (single element, B/H/S/X).
pub fn cas(rs: u32, rt: u32, rn: u32, size: u8, acquire: bool, release: bool) -> u32 {
    assert!(matches!(size, 1 | 2 | 4 | 8));
    let size_bits = size.trailing_zeros();
    0x08A0_7C00
        | (size_bits << 30)
        | (u32::from(acquire) << 22)
        | (u32::from(release) << 15)
        | (rs << 16)
        | (rn << 5)
        | rt
}

/// CASP/CASPA/CASPL/CASPAL (a 32- or 64-bit pair).
pub fn casp(rs: u32, rt: u32, rn: u32, size: u8, acquire: bool, release: bool) -> u32 {
    assert!(matches!(size, 4 | 8));
    let size_bit = if size == 8 { 1 } else { 0 };
    0x0820_7C00
        | (size_bit << 30)
        | (u32::from(acquire) << 22)
        | (u32::from(release) << 15)
        | (rs << 16)
        | (rn << 5)
        | rt
}

/// LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN/SWP.
pub fn lse(op: u32, rs: u32, rt: u32, rn: u32, size: u8, acquire: bool, release: bool) -> u32 {
    assert!(matches!(size, 1 | 2 | 4 | 8));
    let size_bits = size.trailing_zeros();
    0x3820_0000
        | (size_bits << 30)
        | (u32::from(acquire) << 23)
        | (u32::from(release) << 22)
        | (rs << 16)
        | (op << 12)
        | (rn << 5)
        | rt
}

/// A LDADD-family operation selector.
pub const LSE_ADD: u32 = 0;
pub const LSE_CLR: u32 = 1;
pub const LSE_SET: u32 = 2;
pub const LSE_EOR: u32 = 3;
pub const LSE_SMAX: u32 = 4;
pub const LSE_SMIN: u32 = 5;
pub const LSE_UMAX: u32 = 6;
pub const LSE_UMIN: u32 = 7;
pub const LSE_SWP: u32 = 8;

pub fn msr_tpidr_el0(rt: u32) -> u32 {
    mrs(rt, rox_a64::SysReg::TPIDR_EL0) & !0x0020_0000
}

pub fn disasm(word: u32) -> String {
    let inst = rox_a64::decode(word, CODE, &Persona::BASELINE);
    let mut out = String::new();
    let _ = rox_a64::disasm::write_inst(&inst, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Deterministic state and memory
// ---------------------------------------------------------------------------

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

pub fn initial_state(seed: u64) -> CpuState {
    let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678);
    let mut state = CpuState::new();
    for value in state.x.iter_mut() {
        *value = rng.next();
    }
    state.sp = 0x9000;
    state.pc = CODE;
    state.nzcv = ((rng.next() & 0xf) as u32) << 28;
    state.fpcr = 0;
    // A nonzero thread pointer makes MRS TPIDR_EL0 observable in differential tests. The TLS
    // test overrides it with a pointer into the mapped data page.
    state.tpidr_el0 = 0x0000_0000_7000_0000 | (rng.next() & 0xffff);
    // Random 128-bit vector state makes a lifted SIMD load/store comparable on all 32 registers,
    // not just the ones a test happens to name.
    for reg in 0..32 {
        state.set_vr(reg, (u128::from(rng.next()) << 64) | u128::from(rng.next()));
    }
    for index in 0..4u64 {
        state.x[20 + index as usize] = DATA + index * 0x100;
    }
    // Keep the link register and a scratch target in mapped code space.
    state.x[30] = CODE + 0x800;
    state
}

pub fn data_memory() -> FlatMemory {
    let mut mem = FlatMemory::new(MEM_SIZE);
    let mut rng = Rng::new(0xfeed_face_dead_beef);
    for offset in 0..0x1000u64 {
        let byte = rng.next() as u8;
        mem.write_u8(DATA + offset, byte).unwrap();
    }
    mem
}

pub fn code_memory(words: &[u32]) -> FlatMemory {
    let mut mem = data_memory();
    for (index, word) in words.iter().enumerate() {
        mem.write_u32(CODE + 4 * index as u64, *word).unwrap();
    }
    mem
}

pub fn lift_words(words: &[u32]) -> LiftedRegion {
    let mem = code_memory(words);
    lift_region(&mem, CODE, Persona::BASELINE, RegionConfig::default()).unwrap()
}

/// The canonical out-of-region branch used to end a test sequence.
pub fn exit_branch() -> u32 {
    b(0x400)
}

// ---------------------------------------------------------------------------
// Test-only IR evaluator
// ---------------------------------------------------------------------------

fn mask_value(ty: Type, value: u128) -> u128 {
    match ty.int_bits() {
        Some(bits) if bits < 128 => value & ((1u128 << bits) - 1),
        _ => value,
    }
}

fn sign_extend(value: u128, bits: u16) -> i128 {
    if bits >= 128 {
        value as i128
    } else {
        let shift = 128 - bits;
        ((value << shift) as i128) >> shift
    }
}

fn lane_mask(lane: VectorLane) -> u128 {
    let bits = lane.bits();
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Reference semantics for a lane-wise vector binary operation: wrapping add/subtract/multiply
/// within every lane, the signed/unsigned minimum/maximum and absolute difference, the
/// saturating add/subtract forms and the halving/rounding-halving add/subtract forms, plus the
/// bitwise operations over the whole container. `q = false` keeps the low 64 bits and zeroes
/// the high half, which is the A64 rule for a `Q = 0` instruction.
pub fn eval_vector_bin(op: VectorBinOp, lane: VectorLane, q: bool, a: u128, b: u128) -> u128 {
    let result = match op {
        VectorBinOp::And => a & b,
        VectorBinOp::Orr => a | b,
        VectorBinOp::Eor => a ^ b,
        _ => {
            let bits = u32::from(lane.bits());
            let element = lane_mask(lane);
            let signed = |value: u128| -> i128 { sign_extend(value, lane.bits()) };
            let (low, high) = (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1);
            let clamp = |value: i128| -> u128 { value.clamp(low, high) as u128 & element };
            let mut out = 0u128;
            for index in 0..lane.lanes() {
                let shift = u32::from(index) * bits;
                let x = (a >> shift) & element;
                let y = (b >> shift) & element;
                let (sx, sy) = (signed(x), signed(y));
                let value = match op {
                    VectorBinOp::Add => x.wrapping_add(y) & element,
                    VectorBinOp::Sub => x.wrapping_sub(y) & element,
                    VectorBinOp::Mul => x.wrapping_mul(y) & element,
                    VectorBinOp::Smax => {
                        if sx >= sy {
                            x
                        } else {
                            y
                        }
                    }
                    VectorBinOp::Umax => {
                        if x >= y {
                            x
                        } else {
                            y
                        }
                    }
                    VectorBinOp::Smin => {
                        if sx <= sy {
                            x
                        } else {
                            y
                        }
                    }
                    VectorBinOp::Umin => {
                        if x <= y {
                            x
                        } else {
                            y
                        }
                    }
                    VectorBinOp::Sabd => (sx - sy).unsigned_abs() & element,
                    VectorBinOp::Uabd => x.abs_diff(y),
                    VectorBinOp::Sqadd => clamp(sx + sy),
                    VectorBinOp::Uqadd => (x + y).min(element),
                    VectorBinOp::Sqsub => clamp(sx - sy),
                    VectorBinOp::Uqsub => x.saturating_sub(y),
                    // The halving forms compute the sum or difference in one extra bit of
                    // precision and shift the exact value right by one; a negative unsigned
                    // difference is the wide two's-complement value, whose low lane bits are
                    // the same as the logical shift of the wide difference.
                    VectorBinOp::Shadd => ((sx + sy) >> 1) as u128 & element,
                    VectorBinOp::Uhadd => ((x + y) >> 1) & element,
                    VectorBinOp::Shsub => ((sx - sy) >> 1) as u128 & element,
                    VectorBinOp::Uhsub => (((x as i128) - (y as i128)) >> 1) as u128 & element,
                    VectorBinOp::Srhadd => ((sx + sy + 1) >> 1) as u128 & element,
                    VectorBinOp::Urhadd => ((x + y + 1) >> 1) & element,
                    VectorBinOp::And | VectorBinOp::Orr | VectorBinOp::Eor => {
                        unreachable!("the bitwise forms are container-wide")
                    }
                } & element;
                out |= value << shift;
            }
            out
        }
    };
    if q { result } else { result & u64::MAX as u128 }
}

/// Reference semantics for an across-lane reduction: `ADDV` wraps within the lane and the four
/// extreme forms compare the lane's signed or unsigned value. `q = false` reduces the low 64
/// bits only. The result is one lane, zero-extended.
pub fn eval_vector_reduce(op: VectorReduceOp, lane: VectorLane, q: bool, a: u128) -> u128 {
    let bits = u32::from(lane.bits());
    let element = lane_mask(lane);
    let lanes = if q { lane.lanes() } else { lane.lanes() / 2 };
    let get = |index: u16| (a >> (u32::from(index) * bits)) & element;
    let signed = |value: u128| -> i128 { sign_extend(value, lane.bits()) };
    match op {
        VectorReduceOp::Addv => {
            let mut sum = 0u128;
            for index in 0..lanes {
                sum = sum.wrapping_add(get(index)) & element;
            }
            sum
        }
        op => {
            let mut best = get(0);
            for index in 1..lanes {
                let value = get(index);
                let better = match op {
                    VectorReduceOp::Smaxv => signed(value) > signed(best),
                    VectorReduceOp::Umaxv => value > best,
                    VectorReduceOp::Sminv => signed(value) < signed(best),
                    VectorReduceOp::Uminv => value < best,
                    VectorReduceOp::Addv => unreachable!("the sum takes the first arm"),
                };
                if better {
                    best = value;
                }
            }
            best
        }
    }
}

/// Reference semantics for a pairwise (horizontal) lane operation.
///
/// The low half of the result reduces adjacent pairs of `a`, the high half adjacent pairs of
/// `b`; a `Q = 0` operation keeps the low 64 bits and zeroes the high half.
pub fn eval_vector_pairwise(
    op: VectorPairwiseOp,
    lane: VectorLane,
    q: bool,
    a: u128,
    b: u128,
) -> u128 {
    let bits = u32::from(lane.bits());
    let element = lane_mask(lane);
    let lanes: u32 = if q { 128 / bits } else { 64 / bits };
    let half = lanes / 2;
    let mut out = 0u128;
    for index in 0..lanes {
        let source = if index < half { a } else { b };
        let shift = (index % half) * 2 * bits;
        let x = (source >> shift) & element;
        let y = (source >> (shift + bits)) & element;
        let value = match op {
            VectorPairwiseOp::Add => x.wrapping_add(y) & element,
            VectorPairwiseOp::Umax => {
                if x >= y {
                    x
                } else {
                    y
                }
            }
            VectorPairwiseOp::Umin => {
                if x <= y {
                    x
                } else {
                    y
                }
            }
            VectorPairwiseOp::Smax => {
                if sign_extend(x, lane.bits()) >= sign_extend(y, lane.bits()) {
                    x
                } else {
                    y
                }
            }
            VectorPairwiseOp::Smin => {
                if sign_extend(x, lane.bits()) <= sign_extend(y, lane.bits()) {
                    x
                } else {
                    y
                }
            }
        };
        out |= (value & element) << (index * bits);
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Reference semantics for `DUP (general)`: the scalar's low lane, replicated.
fn eval_vector_dup(lane: VectorLane, q: bool, scalar: u128) -> u128 {
    let element = lane_mask(lane);
    let value = scalar & element;
    let mut out = 0u128;
    for index in 0..lane.lanes() {
        out |= value << (u32::from(index) * u32::from(lane.bits()));
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Reference semantics for `TBL`/`TBX`: byte `i` selects table byte `index` when it is below
/// `count * 16`, else zero (`TBL`) or the merge container's byte (`TBX`); `q = false` inspects
/// the low eight index bytes and zeroes the high half.
pub fn eval_vector_table(
    q: bool,
    count: u8,
    table: &[u128; 4],
    index: u128,
    merge: Option<u128>,
) -> u128 {
    let bytes = if q { 16 } else { 8 };
    let mut out = 0u128;
    for byte in 0..bytes {
        let source = (index >> (8 * byte)) & 0xff;
        let value = if source < u128::from(count) * 16 {
            let register = (source / 16) as usize;
            (table[register] >> (8 * (source % 16))) & 0xff
        } else {
            match merge {
                Some(merge) => (merge >> (8 * byte)) & 0xff,
                None => 0,
            }
        };
        out |= value << (8 * byte);
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Reference semantics for a lane extract: the lane bits, zero-extended.
fn eval_vector_lane_extract(lane: VectorLane, index: u8, a: u128) -> u128 {
    (a >> (u32::from(index) * u32::from(lane.bits()))) & lane_mask(lane)
}

/// Reference semantics for a lane insert; `q = false` zeroes the high half.
fn eval_vector_lane_insert(lane: VectorLane, index: u8, q: bool, a: u128, value: u128) -> u128 {
    let shift = u32::from(index) * u32::from(lane.bits());
    let mask = lane_mask(lane) << shift;
    let mut out = (a & !mask) | ((value & lane_mask(lane)) << shift);
    if !q {
        out &= u64::MAX as u128;
    }
    out
}

/// Reference semantics for `EXT`: `(rhs:lhs) >> (imm * 8)`.
fn eval_vector_ext(q: bool, imm: u8, lhs: u128, rhs: u128) -> u128 {
    let shift = u32::from(imm) * 8;
    if q {
        if shift == 0 {
            lhs
        } else {
            (lhs >> shift) | (rhs << (128 - shift))
        }
    } else {
        let combined = (lhs & u64::MAX as u128) | ((rhs & u64::MAX as u128) << 64);
        if shift == 0 {
            combined & u64::MAX as u128
        } else {
            (combined >> shift) & u64::MAX as u128
        }
    }
}

/// Reference semantics for a whole-container permutation, using the interpreter's element rule.
fn eval_vector_permute(op: VectorPermuteOp, lane: VectorLane, q: bool, a: u128, b: u128) -> u128 {
    let bits = u32::from(lane.bits());
    let lanes: u32 = if q { 128 / bits } else { 64 / bits };
    let mut out = 0u128;
    for index in 0..lanes {
        let (source, element) = match op {
            VectorPermuteOp::Uzp1 => {
                let even = 2 * index;
                if even < lanes {
                    (false, even)
                } else {
                    (true, even - lanes)
                }
            }
            VectorPermuteOp::Uzp2 => {
                let odd = 2 * index + 1;
                if odd < lanes {
                    (false, odd)
                } else {
                    (true, odd - lanes)
                }
            }
            VectorPermuteOp::Zip1 => (index % 2 == 1, index / 2),
            VectorPermuteOp::Zip2 => (index % 2 == 1, lanes / 2 + index / 2),
            VectorPermuteOp::Trn1 => (index % 2 == 1, index & !1),
            VectorPermuteOp::Trn2 => (index % 2 == 1, (index & !1) + 1),
        };
        let scalar = if source { b } else { a };
        let value = (scalar >> (element * bits)) & lane_mask(lane);
        out |= value << (index * bits);
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Reference semantics for one immediate vector shift.
fn eval_vector_shift_imm(
    op: VectorShiftOp,
    lane: VectorLane,
    q: bool,
    value: u128,
    insert: Option<u128>,
    amount: u8,
) -> u128 {
    let bits = u32::from(lane.bits());
    let emask = lane_mask(lane);
    let lanes: u32 = if q { 128 / bits } else { 64 / bits };
    let mut out = 0u128;
    for index in 0..lanes {
        let shift = index * bits;
        let s = (value >> shift) & emask;
        let d = insert.map(|insert| (insert >> shift) & emask).unwrap_or(0);
        let amount = u32::from(amount);
        let result = match op {
            VectorShiftOp::Shl => (s << amount) & emask,
            VectorShiftOp::Ushr => s >> amount,
            VectorShiftOp::Sshr => (sign_extend(s, lane.bits()) >> amount) as u128 & emask,
            VectorShiftOp::Sri => {
                let keep = bits - amount;
                let field = if keep == 0 {
                    0
                } else if keep >= 128 {
                    u128::MAX
                } else {
                    (1u128 << keep) - 1
                };
                (d & !field & emask) | ((s >> amount) & field)
            }
        };
        out |= (result & emask) << shift;
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Reference semantics for the widening shift left (A64 `SHLL`/`SSHLL`/`USHLL`).
pub fn eval_vector_shift_long(
    lane: VectorLane,
    high: bool,
    signed: bool,
    amount: u8,
    value: u128,
) -> u128 {
    let source_bits = u32::from(lane.bits());
    let result_bits = source_bits * 2;
    let source_mask = lane_mask(lane);
    let result_mask = (1u128 << result_bits) - 1;
    let lanes = 64 / source_bits;
    let bias = if high { 64 } else { 0 };
    let mut out = 0u128;
    for index in 0..lanes {
        let shift = index * source_bits + bias;
        let raw = (value >> shift) & source_mask;
        let extended = if signed {
            sign_extend(raw, lane.bits()) as u128
        } else {
            raw
        };
        let shifted = extended << amount;
        out |= (shifted & result_mask) << (index * result_bits);
    }
    out
}

/// Reference semantics for `SSHL`/`USHL`: the low byte of each amount lane is a signed shift
/// count; positive counts shift left, negative counts shift right with sign fill for `SSHL`.
pub fn eval_vector_shift_reg(
    lane: VectorLane,
    q: bool,
    signed: bool,
    value: u128,
    amount: u128,
) -> u128 {
    let bits = u32::from(lane.bits());
    let element = lane_mask(lane);
    let lanes: u32 = if q { 128 / bits } else { 64 / bits };
    let mut out = 0u128;
    for index in 0..lanes {
        let shift = index * bits;
        let raw = (value >> shift) & element;
        let count = ((amount >> shift) & 0xff) as u8 as i8 as i32;
        let result = if count >= 0 {
            let count = count as u32;
            if count >= bits {
                0
            } else {
                (raw << count) & element
            }
        } else {
            let count = (-count) as u32;
            if signed {
                if count >= bits {
                    if raw & (1u128 << (bits - 1)) != 0 {
                        element
                    } else {
                        0
                    }
                } else {
                    (sign_extend(raw, lane.bits()) >> count) as u128 & element
                }
            } else if count >= bits {
                0
            } else {
                raw >> count
            }
        };
        out |= (result & element) << shift;
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Reference semantics for lane-wise `MLA`/`MLS`.
fn eval_vector_mul_add(
    lane: VectorLane,
    q: bool,
    subtract: bool,
    addend: u128,
    lhs: u128,
    rhs: u128,
) -> u128 {
    let bits = u32::from(lane.bits());
    let emask = lane_mask(lane);
    let lanes: u32 = if q { 128 / bits } else { 64 / bits };
    let mut out = 0u128;
    for index in 0..lanes {
        let shift = index * bits;
        let a = (lhs >> shift) & emask;
        let b = (rhs >> shift) & emask;
        let d = (addend >> shift) & emask;
        let product = a.wrapping_mul(b) & emask;
        let value = if subtract {
            d.wrapping_sub(product)
        } else {
            d.wrapping_add(product)
        } & emask;
        out |= value << shift;
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Reference semantics for a lane-wise register compare: all-ones or all-zero lanes.
fn eval_vector_cmp(pred: CmpPred, lane: VectorLane, q: bool, a: u128, b: u128) -> u128 {
    let element = lane_mask(lane);
    let bits = lane.bits();
    let lanes: u32 = if q {
        u32::from(lane.lanes())
    } else {
        u32::from(lane.lanes()) / 2
    };
    let mut out = 0u128;
    for index in 0..lanes {
        let shift = index * u32::from(bits);
        let x = (a >> shift) & element;
        let y = (b >> shift) & element;
        let set = match pred {
            CmpPred::Eq => x == y,
            CmpPred::Ne => x != y,
            CmpPred::Slt => sign_extend(x, bits) < sign_extend(y, bits),
            CmpPred::Sle => sign_extend(x, bits) <= sign_extend(y, bits),
            CmpPred::Sgt => sign_extend(x, bits) > sign_extend(y, bits),
            CmpPred::Sge => sign_extend(x, bits) >= sign_extend(y, bits),
            CmpPred::Ult => x < y,
            CmpPred::Ule => x <= y,
            CmpPred::Ugt => x > y,
            CmpPred::Uge => x >= y,
        };
        if set {
            out |= element << shift;
        }
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Reference semantics for a widening lane-wise multiply, low or high source half.
fn eval_vector_mul_long(lane: VectorLane, high: bool, signed: bool, a: u128, b: u128) -> u128 {
    let source_bits = u32::from(lane.bits());
    let result_bits = source_bits * 2;
    let source_mask = lane_mask(lane);
    let result_mask = (1u128 << result_bits) - 1;
    let lanes = 64 / source_bits;
    let bias = if high { 64 } else { 0 };
    let mut out = 0u128;
    for index in 0..lanes {
        let shift = index * source_bits + bias;
        let x = (a >> shift) & source_mask;
        let y = (b >> shift) & source_mask;
        let product = if signed {
            (sign_extend(x, lane.bits()) * sign_extend(y, lane.bits())) as u128
        } else {
            x * y
        };
        out |= (product & result_mask) << (index * result_bits);
    }
    out
}

/// Reference semantics for a lane-wise compare against zero: all-ones or all-zero lanes.
fn eval_vector_cmp_zero(pred: CmpPred, lane: VectorLane, q: bool, a: u128) -> u128 {
    let element = lane_mask(lane);
    let bits = lane.bits();
    let signed = |value: u128| -> i128 {
        if bits >= 128 {
            value as i128
        } else {
            let shift = 128 - bits;
            ((value << shift) as i128) >> shift
        }
    };
    let mut out = 0u128;
    for index in 0..lane.lanes() {
        let shift = u32::from(index) * u32::from(bits);
        let value = (a >> shift) & element;
        let set = match pred {
            CmpPred::Eq => value == 0,
            CmpPred::Ne => value != 0,
            CmpPred::Sgt => signed(value) > 0,
            CmpPred::Sge => signed(value) >= 0,
            CmpPred::Slt => signed(value) < 0,
            CmpPred::Sle => signed(value) <= 0,
            CmpPred::Ugt => value != 0,
            CmpPred::Uge => true,
            CmpPred::Ult => false,
            CmpPred::Ule => value == 0,
        };
        if set {
            out |= element << shift;
        }
    }
    if q { out } else { out & u64::MAX as u128 }
}

fn eval_cond(cond: CondCode, flags: u128) -> bool {
    let n = flags & 8 != 0;
    let z = flags & 4 != 0;
    let c = flags & 2 != 0;
    let v = flags & 1 != 0;
    match cond {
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
        CondCode::Gt => !z && (n == v),
        CondCode::Le => z || (n != v),
        CondCode::Al | CondCode::Nv => true,
    }
}

fn eval_nzcv_bin(op: FlagBinOp, bits: u16, a: u128, b: u128, carry_in: bool) -> u128 {
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let a = a & mask;
    let b = b & mask;
    let (result, carry, overflow) = match op {
        FlagBinOp::Add => {
            let carry_value = u128::from(carry_in);
            let full = a + b + carry_value;
            let result = full & mask;
            let carry = full > mask;
            let overflow = ((!(a ^ b) & (a ^ result)) & (1u128 << (bits - 1))) != 0;
            (result, carry, overflow)
        }
        FlagBinOp::Sub => {
            let borrow = if carry_in { 0 } else { 1 };
            let result = a.wrapping_sub(b).wrapping_sub(borrow) & mask;
            let carry = if borrow == 0 { a >= b } else { a > b };
            let overflow = (((a ^ b) & (a ^ result)) & (1u128 << (bits - 1))) != 0;
            (result, carry, overflow)
        }
    };
    let negative = result & (1u128 << (bits - 1)) != 0;
    let zero = result == 0;
    (u128::from(negative) << 3)
        | (u128::from(zero) << 2)
        | (u128::from(carry) << 1)
        | u128::from(overflow)
}

fn eval_nzcv_logic(bits: u16, value: u128) -> u128 {
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let value = value & mask;
    let negative = value & (1u128 << (bits - 1)) != 0;
    (u128::from(negative) << 3) | (u128::from(value == 0) << 2)
}

/// A test-only floating-point evaluator for the IR, with AArch64's default-environment
/// semantics.
///
/// The host's own arithmetic is IEEE-754 round-to-nearest, so plain Rust operations are exact for
/// the four arithmetic forms and for the square root. Everything the architecture adds on top -
/// the default NaN of an invalid operation, NaN selection order, the min/max zero-sign rules and
/// the saturating conversions - is implemented here explicitly, which is what makes the IR
/// evaluator usable as a cross-check for both the hand-built and the lifted tests.
pub mod fp {
    use rox_ir::{FpBinaryOp, FpCmpPred, FpConvertOp, FpFmaOp, FpUnaryOp, Type};

    fn single(ty: Type) -> bool {
        ty.float_bits() == Some(32)
    }

    fn half(ty: Type) -> bool {
        ty.float_bits() == Some(16)
    }

    fn default_nan(ty: Type) -> u64 {
        match ty.float_bits() {
            Some(16) => 0x7e00,
            Some(32) => 0x7fc0_0000,
            _ => 0x7ff8_0000_0000_0000,
        }
    }

    fn quiet_bit(ty: Type) -> u64 {
        match ty.float_bits() {
            Some(16) => 0x0200,
            Some(32) => 0x0040_0000,
            _ => 0x0008_0000_0000_0000,
        }
    }

    fn sign_bit(ty: Type) -> u64 {
        match ty.float_bits() {
            Some(16) => 0x8000,
            Some(32) => 0x8000_0000,
            _ => 0x8000_0000_0000_0000,
        }
    }

    /// 0 for a non-NaN, 1 for a signalling NaN and 2 for a quiet NaN.
    fn nan_kind(bits: u64, ty: Type) -> u8 {
        let (exponent, mantissa, infinity) = match ty.float_bits() {
            Some(16) => {
                let value = bits as u16;
                (
                    u64::from(value & 0x7c00),
                    u64::from(value & 0x03ff),
                    0x7c00u64,
                )
            }
            Some(32) => {
                let value = bits as u32;
                (
                    u64::from(value & 0x7f80_0000),
                    u64::from(value & 0x007f_ffff),
                    0x7f80_0000u64,
                )
            }
            _ => (
                bits & 0x7ff0_0000_0000_0000,
                bits & 0x000f_ffff_ffff_ffff,
                0x7ff0_0000_0000_0000,
            ),
        };
        if exponent != infinity || mantissa == 0 {
            0
        } else if bits & quiet_bit(ty) != 0 {
            2
        } else {
            1
        }
    }

    fn is_nan(bits: u64, ty: Type) -> bool {
        nan_kind(bits, ty) != 0
    }

    /// The AArch64 NaN propagation for two operands: first signalling NaN, then first quiet NaN,
    /// quietened.
    fn propagate2(a: u64, b: u64, ty: Type) -> u64 {
        let choose = match (nan_kind(a, ty), nan_kind(b, ty)) {
            (1, _) => a,
            (_, 1) => b,
            (2, _) => a,
            _ => b,
        };
        choose | quiet_bit(ty)
    }

    fn propagate3(a: u64, b: u64, c: u64, ty: Type) -> u64 {
        let kinds = [nan_kind(a, ty), nan_kind(b, ty), nan_kind(c, ty)];
        let values = [a, b, c];
        for (index, kind) in kinds.iter().enumerate() {
            if *kind == 1 {
                return values[index] | quiet_bit(ty);
            }
        }
        for (index, kind) in kinds.iter().enumerate() {
            if *kind == 2 {
                return values[index] | quiet_bit(ty);
            }
        }
        default_nan(ty)
    }

    /// The value of a non-NaN binary16 encoding, exactly.
    fn half_value(bits: u64) -> f64 {
        let bits = bits as u16;
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        if exponent == 0x1f {
            // NaN callers have already branched; only an infinity reaches here.
            return sign * f64::INFINITY;
        }
        let fraction = f64::from(bits & 0x03ff);
        let magnitude = if exponent == 0 {
            fraction * 2f64.powi(-24)
        } else {
            (1024.0 + fraction) * 2f64.powi(exponent - 25)
        };
        sign * magnitude
    }

    /// Rounds a binary64 value to binary16, round to nearest ties to even.
    ///
    /// The scaling steps are exact (powers of two), so `round_ties_even` on the scaled
    /// magnitude is the only rounding: there is no double rounding through an intermediate
    /// format.
    fn f64_to_half(value: f64) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 63) as u16) << 15;
        if value.is_nan() {
            return sign | 0x7e00;
        }
        let magnitude = value.abs();
        if magnitude == 0.0 {
            return sign;
        }
        if magnitude.is_infinite() {
            return sign | 0x7c00;
        }
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        if exponent == 0 {
            // A binary64 subnormal is far below the binary16 range.
            return sign;
        }
        let e = exponent - 1023;
        if e < -25 {
            return sign;
        }
        if e < -14 {
            // The binary16 subnormal range: the unit is 2^-24.
            let scaled = (magnitude * 16_777_216.0).round_ties_even();
            if scaled < 1.0 {
                return sign;
            }
            if scaled < 1024.0 {
                return sign | scaled as u16;
            }
            return sign | 0x0400;
        }
        let scaled = magnitude / 2f64.powi(e - 10);
        let mut mantissa = scaled.round_ties_even() as u32;
        let mut e = e;
        if mantissa == 2048 {
            mantissa = 1024;
            e += 1;
        }
        let field = e + 15;
        if field >= 31 {
            return sign | 0x7c00;
        }
        sign | ((field as u16) << 10) | ((mantissa - 1024) as u16)
    }

    /// binary16 -> binary32 (exact), with the architecture's NaN payload mapping.
    fn half_to_f32(bits: u16) -> u32 {
        let sign = u32::from(bits >> 15) << 31;
        let exponent = (bits >> 10) & 0x1f;
        let fraction = u32::from(bits & 0x03ff);
        if exponent == 0x1f {
            if fraction == 0 {
                return sign | 0x7f80_0000;
            }
            let payload = (fraction & !0x0200) << 13;
            return sign | 0x7f80_0000 | 0x0040_0000 | payload;
        }
        if exponent == 0 {
            if fraction == 0 {
                return sign;
            }
            let value = f64::from(fraction) * 2f64.powi(-24);
            return sign | ((value as f32).to_bits() & 0x7fff_ffff);
        }
        let value = f64::from(1024 + fraction) * 2f64.powi(i32::from(exponent) - 25);
        sign | ((value as f32).to_bits() & 0x7fff_ffff)
    }

    /// binary32 -> binary16 (correctly rounded), with the architecture's NaN payload mapping.
    fn f32_to_half(bits: u32) -> u16 {
        let sign = ((bits >> 31) as u16) << 15;
        let exponent = (bits >> 23) & 0xff;
        let fraction = bits & 0x007f_ffff;
        if exponent == 0xff {
            if fraction == 0 {
                return sign | 0x7c00;
            }
            let payload = ((fraction & !0x0040_0000) >> 13) as u16;
            return sign | 0x7c00 | payload | 0x0200;
        }
        f64_to_half(f64::from(f32::from_bits(bits)))
    }

    pub fn unary(op: FpUnaryOp, ty: Type, bits: u64) -> u64 {
        if half(ty) {
            return u64::from(match op {
                FpUnaryOp::Abs => (bits as u16) & 0x7fff,
                FpUnaryOp::Neg => (bits as u16) ^ 0x8000,
                FpUnaryOp::Sqrt => {
                    if is_nan(bits, ty) {
                        (bits as u16) | 0x0200
                    } else if bits & 0x8000 != 0 && bits & 0x7fff != 0 {
                        0x7e00
                    } else {
                        f64_to_half(half_value(bits).sqrt())
                    }
                }
                FpUnaryOp::RoundN
                | FpUnaryOp::RoundP
                | FpUnaryOp::RoundM
                | FpUnaryOp::RoundZ
                | FpUnaryOp::RoundA
                | FpUnaryOp::RoundX
                | FpUnaryOp::RoundI => {
                    if is_nan(bits, ty) {
                        (bits as u16) | 0x0200
                    } else {
                        let value = half_value(bits);
                        let rounded = match op {
                            FpUnaryOp::RoundP => value.ceil(),
                            FpUnaryOp::RoundM => value.floor(),
                            FpUnaryOp::RoundZ => value.trunc(),
                            FpUnaryOp::RoundA => value.round(),
                            _ => value.round_ties_even(),
                        };
                        f64_to_half(rounded)
                    }
                }
                _ => panic!("only the exact binary16 unary forms are defined"),
            });
        }
        match op {
            FpUnaryOp::Abs => bits & !sign_bit(ty),
            FpUnaryOp::Neg => bits ^ sign_bit(ty),
            FpUnaryOp::Sqrt => {
                if is_nan(bits, ty) {
                    return bits | quiet_bit(ty);
                }
                if bits & sign_bit(ty) != 0 && bits & !sign_bit(ty) != 0 {
                    return default_nan(ty);
                }
                if single(ty) {
                    u64::from(f32::from_bits(bits as u32).sqrt().to_bits())
                } else {
                    f64::from_bits(bits).sqrt().to_bits()
                }
            }
            FpUnaryOp::RoundN
            | FpUnaryOp::RoundP
            | FpUnaryOp::RoundM
            | FpUnaryOp::RoundZ
            | FpUnaryOp::RoundA
            | FpUnaryOp::RoundX
            | FpUnaryOp::RoundI => {
                if is_nan(bits, ty) {
                    return bits | quiet_bit(ty);
                }
                if single(ty) {
                    let value = f32::from_bits(bits as u32);
                    let rounded = match op {
                        FpUnaryOp::RoundP => value.ceil(),
                        FpUnaryOp::RoundM => value.floor(),
                        FpUnaryOp::RoundZ => value.trunc(),
                        FpUnaryOp::RoundA => value.round(),
                        _ => value.round_ties_even(),
                    };
                    u64::from(rounded.to_bits())
                } else {
                    let value = f64::from_bits(bits);
                    let rounded = match op {
                        FpUnaryOp::RoundP => value.ceil(),
                        FpUnaryOp::RoundM => value.floor(),
                        FpUnaryOp::RoundZ => value.trunc(),
                        FpUnaryOp::RoundA => value.round(),
                        _ => value.round_ties_even(),
                    };
                    rounded.to_bits()
                }
            }
            FpUnaryOp::Recpx => {
                if is_nan(bits, ty) {
                    return bits | quiet_bit(ty);
                }
                let (exponent, exp_width, mantissa_width) = if single(ty) {
                    ((bits >> 23) & 0xff, 8u32, 23u32)
                } else {
                    ((bits >> 52) & 0x7ff, 11u32, 52u32)
                };
                let sign = bits & sign_bit(ty);
                if exponent == 0 {
                    // Zero and denormals invert to the largest normal exponent.
                    let max_exponent = (1u64 << exp_width) - 2;
                    sign | (max_exponent << mantissa_width)
                } else {
                    let inverted = (!exponent) & ((1u64 << exp_width) - 1);
                    sign | (inverted << mantissa_width)
                }
            }
            FpUnaryOp::Recpe => recip_estimate(bits, ty),
            FpUnaryOp::Rsqrte => rsqrt_estimate(bits, ty),
        }
    }

    /// The architected FRECPE estimate, transcribed from the A64 `RecipEstimate` table
    /// arithmetic: the top eight fraction bits select a 9-bit estimate.
    pub fn recip_estimate(bits: u64, ty: Type) -> u64 {
        if is_nan(bits, ty) {
            return bits | quiet_bit(ty);
        }
        let (exp_mask, frac_mask, exp_bits, frac_bits) = if single(ty) {
            (0x7f80_0000u64, 0x007f_ffffu64, 8u32, 23u32)
        } else {
            (0x7ff0_0000_0000_0000, 0x000f_ffff_ffff_ffff, 11, 52)
        };
        let sign = bits & sign_bit(ty);
        let exp = (bits >> frac_bits) & ((1u64 << exp_bits) - 1);
        let frac = bits & frac_mask;
        if exp == (1u64 << exp_bits) - 1 {
            // Infinity inverts to a signed zero.
            return sign;
        }
        if exp == 0 && frac == 0 {
            // Zero inverts to a signed infinity.
            return sign | exp_mask;
        }
        if exp == 0 && frac < (1u64 << (frac_bits - 2)) {
            // |value| is below 2^-(bias+2), so the estimate overflows to a signed infinity.
            return sign | exp_mask;
        }
        // Normalise a subnormal, then derive the unbiased exponent exactly as the pseudocode
        // does (the raw exponent field is used for normals).
        let mut fraction = frac << (52 - frac_bits);
        let mut e = exp as i32;
        if exp == 0 {
            if fraction & (1u64 << 51) == 0 {
                e = -1;
                fraction = (fraction << 2) & ((1u64 << 52) - 1);
            } else {
                fraction = (fraction << 1) & ((1u64 << 52) - 1);
            }
        }
        let scaled = 256 + (fraction >> 44);
        let estimate = recip_estimate_table(scaled as u32);
        let mut result_exp = if frac_bits == 23 { 253 - e } else { 2045 - e };
        let mut frac_out = u64::from((estimate & 0xff) as u8) << 44;
        if result_exp == 0 {
            frac_out = (1u64 << 51) | (frac_out >> 1);
        } else if result_exp == -1 {
            frac_out = (1u64 << 50) | (frac_out >> 2);
            result_exp = 0;
        }
        let frac_field = frac_out >> (52 - frac_bits);
        sign | ((result_exp as u64 & ((1u64 << exp_bits) - 1)) << frac_bits) | frac_field
    }

    /// RecipEstimate: reciprocal of a 9-bit fixed-point value in [0.5, 1.0) as 9 bits. The
    /// low eight bits are the architected table value; the top bit is always set.
    fn recip_estimate_table(scaled: u32) -> u32 {
        let a = scaled * 2 + 1;
        let b = (1u32 << 19) / a;
        b.div_ceil(2)
    }

    /// The architected FRSQRTE estimate (RecipSqrtEstimate table arithmetic).
    pub fn rsqrt_estimate(bits: u64, ty: Type) -> u64 {
        if is_nan(bits, ty) {
            return bits | quiet_bit(ty);
        }
        let (exp_mask, frac_mask, exp_bits, frac_bits) = if single(ty) {
            (0x7f80_0000u64, 0x007f_ffffu64, 8u32, 23u32)
        } else {
            (0x7ff0_0000_0000_0000, 0x000f_ffff_ffff_ffff, 11, 52)
        };
        let sign = bits & sign_bit(ty);
        let exp = (bits >> frac_bits) & ((1u64 << exp_bits) - 1);
        let frac = bits & frac_mask;
        if exp == 0 && frac == 0 {
            return sign | exp_mask;
        }
        if sign != 0 {
            return default_nan(ty);
        }
        if exp == (1u64 << exp_bits) - 1 {
            return 0;
        }
        let mut fraction = frac << (52 - frac_bits);
        let mut e = exp as i32;
        if exp == 0 {
            let mut steps = 0;
            while fraction & (1u64 << 51) == 0 && steps < 51 {
                fraction = (fraction << 1) & ((1u64 << 52) - 1);
                e -= 1;
                steps += 1;
            }
            fraction = (fraction << 1) & ((1u64 << 52) - 1);
        }
        let scaled = if e & 1 == 0 {
            256 + (fraction >> 44)
        } else {
            128 + (fraction >> 45)
        };
        let estimate = recip_sqrt_estimate_table(scaled as u32);
        let result_exp = if frac_bits == 23 {
            (380 - e).div_euclid(2)
        } else {
            (3068 - e).div_euclid(2)
        };
        let frac_field = (u64::from((estimate & 0xff) as u8) << 44) >> (52 - frac_bits);
        (result_exp as u64 & ((1u64 << exp_bits) - 1)) << frac_bits | frac_field
    }

    /// RecipSqrtEstimate table arithmetic.
    fn recip_sqrt_estimate_table(scaled: u32) -> u32 {
        let mut a = scaled;
        if a < 256 {
            a = a * 2 + 1;
        } else {
            a = (a >> 1) << 1;
            a = (a + 1) * 2;
        }
        let mut b = 512u32;
        while (a as u64) * ((b + 1) as u64) * ((b + 1) as u64) < (1u64 << 28) {
            b += 1;
        }
        b.div_ceil(2)
    }

    pub fn binary(op: FpBinaryOp, ty: Type, a: u64, b: u64) -> u64 {
        if op.is_minmax() {
            return minmax(op, ty, a, b);
        }
        if op == FpBinaryOp::MulX {
            // FMULX: an exact zero times an infinity is a signed 2.0.
            let magnitude = |v: u64| v & !sign_bit(ty);
            let zero_a = magnitude(a) == 0;
            let zero_b = magnitude(b) == 0;
            let inf_a = magnitude(a) == infinity(ty);
            let inf_b = magnitude(b) == infinity(ty);
            if (zero_a && inf_b) || (inf_a && zero_b) {
                let two = if single(ty) {
                    0x4000_0000u64
                } else {
                    0x4000_0000_0000_0000
                };
                return two | ((a ^ b) & sign_bit(ty));
            }
        }
        if is_nan(a, ty) || is_nan(b, ty) {
            return propagate2(a, b, ty);
        }
        if half(ty) {
            let (x, y) = (half_value(a), half_value(b));
            let value = match op {
                FpBinaryOp::Add => x + y,
                FpBinaryOp::Sub => x - y,
                FpBinaryOp::Mul | FpBinaryOp::MulX => x * y,
                FpBinaryOp::Div => x / y,
                _ => panic!("only the exact binary16 binary forms are defined"),
            };
            let result = u64::from(f64_to_half(value));
            return if is_nan(result, ty) {
                default_nan(ty)
            } else {
                result
            };
        }
        let result = if single(ty) {
            let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
            let value = match op {
                FpBinaryOp::Add => x + y,
                FpBinaryOp::Sub => x - y,
                FpBinaryOp::Mul | FpBinaryOp::MulX => x * y,
                FpBinaryOp::Div => x / y,
                _ => unreachable!(),
            };
            u64::from(value.to_bits())
        } else {
            let (x, y) = (f64::from_bits(a), f64::from_bits(b));
            let value = match op {
                FpBinaryOp::Add => x + y,
                FpBinaryOp::Sub => x - y,
                FpBinaryOp::Mul | FpBinaryOp::MulX => x * y,
                FpBinaryOp::Div => x / y,
                _ => unreachable!(),
            };
            value.to_bits()
        };
        if is_nan(result, ty) {
            default_nan(ty)
        } else {
            result
        }
    }

    fn minmax(op: FpBinaryOp, ty: Type, mut a: u64, mut b: u64) -> u64 {
        let is_max = matches!(op, FpBinaryOp::Max | FpBinaryOp::MaxNum);
        let numeric = matches!(op, FpBinaryOp::MinNum | FpBinaryOp::MaxNum);
        if half(ty) {
            let identity = if is_max { 0xfc00u64 } else { 0x7c00 };
            if numeric {
                let a_quiet = nan_kind(a, ty) == 2;
                let b_quiet = nan_kind(b, ty) == 2;
                if a_quiet && !b_quiet {
                    a = identity;
                } else if b_quiet && !a_quiet {
                    b = identity;
                }
            }
            if is_nan(a, ty) || is_nan(b, ty) {
                return propagate2(a, b, ty);
            }
            let magnitude_equal = (a as u16 & 0x7fff) == (b as u16 & 0x7fff);
            if magnitude_equal {
                return if is_max { a & b } else { a | b };
            }
            let ordering = half_value(a).partial_cmp(&half_value(b)).unwrap();
            let take_a = if is_max {
                ordering == core::cmp::Ordering::Greater
            } else {
                ordering == core::cmp::Ordering::Less
            };
            return if take_a { a } else { b };
        }
        if numeric {
            let identity = if is_max {
                if single(ty) {
                    0xff80_0000
                } else {
                    0xfff0_0000_0000_0000
                }
            } else if single(ty) {
                0x7f80_0000
            } else {
                0x7ff0_0000_0000_0000
            };
            let a_quiet = nan_kind(a, ty) == 2;
            let b_quiet = nan_kind(b, ty) == 2;
            if a_quiet && !b_quiet {
                a = identity;
            } else if b_quiet && !a_quiet {
                b = identity;
            }
        }
        if is_nan(a, ty) || is_nan(b, ty) {
            return propagate2(a, b, ty);
        }
        let ordering = if single(ty) {
            f32::from_bits(a as u32).total_cmp(&f32::from_bits(b as u32))
        } else {
            f64::from_bits(a).total_cmp(&f64::from_bits(b))
        };
        let magnitude_equal = if single(ty) {
            (a as u32 & 0x7fff_ffff) == (b as u32 & 0x7fff_ffff)
        } else {
            (a & 0x7fff_ffff_ffff_ffff) == (b & 0x7fff_ffff_ffff_ffff)
        };
        if magnitude_equal {
            return if is_max { a & b } else { a | b };
        }
        let take_a = if is_max {
            ordering == core::cmp::Ordering::Greater
        } else {
            ordering == core::cmp::Ordering::Less
        };
        if take_a { a } else { b }
    }

    pub fn fma(op: FpFmaOp, ty: Type, a: u64, b: u64, c: u64) -> u64 {
        let a = if op.negates_product() {
            a ^ sign_bit(ty)
        } else {
            a
        };
        let c = if op.negates_addend() {
            c ^ sign_bit(ty)
        } else {
            c
        };
        if is_nan(a, ty) || is_nan(b, ty) || is_nan(c, ty) {
            return propagate3(a, b, c, ty);
        }
        let result = if single(ty) {
            u64::from(
                f32::from_bits(a as u32)
                    .mul_add(f32::from_bits(b as u32), f32::from_bits(c as u32))
                    .to_bits(),
            )
        } else {
            f64::from_bits(a)
                .mul_add(f64::from_bits(b), f64::from_bits(c))
                .to_bits()
        };
        if is_nan(result, ty) {
            default_nan(ty)
        } else {
            result
        }
    }

    pub fn compare(pred: FpCmpPred, ty: Type, a: u64, b: u64) -> bool {
        if is_nan(a, ty) || is_nan(b, ty) {
            return pred.is_true_when_unordered();
        }
        let ordering = if half(ty) {
            half_value(a).partial_cmp(&half_value(b))
        } else if single(ty) {
            f32::from_bits(a as u32).partial_cmp(&f32::from_bits(b as u32))
        } else {
            f64::from_bits(a).partial_cmp(&f64::from_bits(b))
        };
        let ordering = ordering.unwrap_or(core::cmp::Ordering::Equal);
        match pred {
            FpCmpPred::Eq => ordering == core::cmp::Ordering::Equal,
            FpCmpPred::Ne => ordering != core::cmp::Ordering::Equal,
            FpCmpPred::Lt => ordering == core::cmp::Ordering::Less,
            FpCmpPred::Le => ordering != core::cmp::Ordering::Greater,
            FpCmpPred::Gt => ordering == core::cmp::Ordering::Greater,
            FpCmpPred::Ge => ordering != core::cmp::Ordering::Less,
            FpCmpPred::Ord => true,
            FpCmpPred::Unord => false,
        }
    }

    pub fn convert(op: FpConvertOp, from: Type, to: Type, bits: u64) -> u64 {
        match op {
            FpConvertOp::SCvtf => {
                let value = if from.int_bits() == Some(32) {
                    i64::from(bits as u32 as i32)
                } else {
                    bits as i64
                };
                if to.float_bits() == Some(16) {
                    u64::from(f64_to_half(value as f64))
                } else if to.float_bits() == Some(32) {
                    u64::from((value as f32).to_bits())
                } else {
                    (value as f64).to_bits()
                }
            }
            FpConvertOp::UCvtf => {
                let value = if from.int_bits() == Some(32) {
                    u64::from(bits as u32)
                } else {
                    bits
                };
                if to.float_bits() == Some(16) {
                    u64::from(f64_to_half(value as f64))
                } else if to.float_bits() == Some(32) {
                    u64::from((value as f32).to_bits())
                } else {
                    (value as f64).to_bits()
                }
            }
            FpConvertOp::FCvtzs => {
                let bits_out = to.int_bits().unwrap_or(32);
                let value = if from.float_bits() == Some(16) {
                    half_value(u64::from(bits as u16))
                } else if from.float_bits() == Some(32) {
                    f64::from(f32::from_bits(bits as u32))
                } else {
                    f64::from_bits(bits)
                };
                let truncated = if value.is_nan() {
                    0i128
                } else {
                    value.trunc() as i128
                };
                let (min, max) = if bits_out == 32 {
                    (i128::from(i32::MIN), i128::from(i32::MAX))
                } else {
                    (i128::from(i64::MIN), i128::from(i64::MAX))
                };
                truncated.clamp(min, max) as u64
            }
            FpConvertOp::FCvtzu => {
                let bits_out = to.int_bits().unwrap_or(32);
                let value = if from.float_bits() == Some(16) {
                    half_value(u64::from(bits as u16))
                } else if from.float_bits() == Some(32) {
                    f64::from(f32::from_bits(bits as u32))
                } else {
                    f64::from_bits(bits)
                };
                let truncated = if value.is_nan() {
                    0i128
                } else {
                    value.trunc() as i128
                };
                let max = if bits_out == 32 {
                    i128::from(u32::MAX)
                } else {
                    i128::from(u64::MAX)
                };
                truncated.clamp(0, max) as u64
            }
            FpConvertOp::Widen => f64::from(f32::from_bits(bits as u32)).to_bits(),
            FpConvertOp::Narrow => u64::from((f64::from_bits(bits) as f32).to_bits()),
            FpConvertOp::WidenHalf => u64::from(half_to_f32(bits as u16)),
            FpConvertOp::NarrowHalf => u64::from(f32_to_half(bits as u32)),
            FpConvertOp::NarrowOdd => {
                let wide = f64::from_bits(bits);
                let sign = bits & 0x8000_0000_0000_0000;
                let exponent = (bits >> 52) & 0x7ff;
                let fraction = bits & 0x000f_ffff_ffff_ffff;
                if exponent == 0x7ff {
                    let payload = (fraction >> 29) & 0x7f_ffff;
                    let magnitude = if fraction == 0 {
                        0x7f80_0000
                    } else {
                        0x7fc0_0000 | payload
                    };
                    return (sign >> 32) | magnitude;
                }
                // The host nearest value, stepped back when it rounded away from zero, and the
                // LSB forced on when the conversion is inexact.
                let nearest = wide as f32;
                let mut result = nearest.to_bits();
                let mut magnitude = result & 0x7fff_ffff;
                if f64::from(f32::from_bits(magnitude)) > wide.abs() {
                    magnitude -= 1;
                    result = (result & 0x8000_0000) | magnitude;
                }
                if f64::from(f32::from_bits(result)) != wide {
                    result |= 1;
                }
                u64::from(result)
            }
            FpConvertOp::NarrowBf16 => u64::from(f32_to_bf16(bits as u32)),
            FpConvertOp::WidenBf16 => u64::from(bf16_to_f32(bits as u16)),
        }
    }

    /// Rounds binary32 to BFloat16, round to nearest ties to even (A64 `BFCVT`).
    pub fn f32_to_bf16(bits: u32) -> u16 {
        let exponent = (bits >> 23) & 0xff;
        let fraction = bits & 0x007f_ffff;
        if exponent == 0xff && fraction != 0 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (rounded >> 16) as u16
    }

    /// Widens BFloat16 to binary32; exact for every encoding.
    pub fn bf16_to_f32(bits: u16) -> u32 {
        u32::from(bits) << 16
    }

    /// Rounds `magnitude / 2^fbits` to binary16, round to nearest ties to even, using integer
    /// arithmetic only.
    fn int_scaled_to_half(magnitude: u128, negative: bool, fbits: u32) -> u16 {
        let sign = if negative { 0x8000u16 } else { 0 };
        if magnitude == 0 {
            return sign;
        }
        let p = 127 - magnitude.leading_zeros();
        let e = p as i32 - fbits as i32;
        let shift = if e >= -14 {
            p as i32 - 10
        } else {
            fbits as i32 - 24
        };
        let mut q = if shift <= 0 {
            magnitude << (-shift as u32)
        } else {
            let shift = shift as u32;
            let q = magnitude >> shift;
            let remainder = magnitude & ((1u128 << shift) - 1);
            let halfway = 1u128 << (shift - 1);
            q + u128::from(remainder > halfway || (remainder == halfway && q & 1 == 1))
        };
        if e < -14 {
            // Subnormal range: the unit is 2^-24 and the result is the rounded significand.
            if q >= 1024 {
                return sign | 0x0400;
            }
            return sign | q as u16;
        }
        let mut e = e;
        if q >= 2048 {
            q = 1024;
            e += 1;
        }
        if e > 15 {
            return sign | 0x7C00;
        }
        sign | (((e + 15) as u16) << 10) | ((q as u16) - 1024)
    }

    /// Fixed-point conversion: the integer side is scaled by `2^-fbits` going to floating
    /// point and by `2^fbits` going back.
    pub fn fixed_convert(op: FpConvertOp, from: Type, to: Type, fbits: u8, bits: u64) -> u64 {
        let scale = 2.0f64.powi(i32::from(fbits));
        match op {
            FpConvertOp::SCvtf | FpConvertOp::UCvtf => {
                // The half destination uses the exact integer rounding rather than a binary64
                // intermediate, because the 64-bit source can carry more significand bits than
                // binary64 when fbits is large.
                if to.float_bits() == Some(16) {
                    let unsigned = op == FpConvertOp::UCvtf;
                    let (magnitude, negative) = match from.int_bits() {
                        Some(16) => {
                            if unsigned {
                                (u128::from(bits as u16), false)
                            } else {
                                let value = bits as u16 as i16;
                                (u128::from(value.unsigned_abs()), value < 0)
                            }
                        }
                        Some(32) => {
                            if unsigned {
                                (u128::from(bits as u32), false)
                            } else {
                                let value = bits as u32 as i32;
                                (u128::from(value.unsigned_abs()), value < 0)
                            }
                        }
                        _ => {
                            if unsigned {
                                (u128::from(bits), false)
                            } else {
                                let value = bits as i64;
                                (u128::from(value.unsigned_abs()), value < 0)
                            }
                        }
                    };
                    return u64::from(int_scaled_to_half(magnitude, negative, u32::from(fbits)));
                }
                let value = if op == FpConvertOp::UCvtf {
                    if from.int_bits() == Some(32) {
                        f64::from(bits as u32)
                    } else {
                        bits as f64
                    }
                } else if from.int_bits() == Some(32) {
                    f64::from(bits as u32 as i32)
                } else {
                    (bits as i64) as f64
                };
                if to.float_bits() == Some(32) {
                    u64::from(((value / scale) as f32).to_bits())
                } else {
                    (value / scale).to_bits()
                }
            }
            FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => {
                let value = if from.float_bits() == Some(16) {
                    if is_nan(bits, from) {
                        f64::NAN
                    } else {
                        half_value(u64::from(bits as u16))
                    }
                } else if from.float_bits() == Some(32) {
                    f64::from(f32::from_bits(bits as u32))
                } else {
                    f64::from_bits(bits)
                };
                let scaled = value * scale;
                let truncated = if scaled.is_nan() {
                    0i128
                } else {
                    scaled.trunc() as i128
                };
                let bits_out = to.int_bits().unwrap_or(32);
                let clamped = if op == FpConvertOp::FCvtzs {
                    let (min, max) = match bits_out {
                        16 => (i128::from(i16::MIN), i128::from(i16::MAX)),
                        32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
                        _ => (i128::from(i64::MIN), i128::from(i64::MAX)),
                    };
                    truncated.clamp(min, max)
                } else {
                    let max = match bits_out {
                        16 => i128::from(u16::MAX),
                        32 => i128::from(u32::MAX),
                        _ => i128::from(u64::MAX),
                    };
                    truncated.clamp(0, max)
                };
                clamped as u64
            }
            _ => unreachable!("not a fixed-point conversion"),
        }
    }

    fn infinity(ty: Type) -> u64 {
        match ty.float_bits() {
            Some(16) => 0x7c00,
            Some(32) => 0x7f80_0000,
            _ => 0x7ff0_0000_0000_0000,
        }
    }

    /// One lane of a 128-bit packed container, zero-extended to 64 bits.
    pub fn lane_get(value: u128, lane_bits: u16, index: u8) -> u64 {
        let shift = u32::from(index) * u32::from(lane_bits);
        ((value >> shift) & lane_mask(lane_bits)) as u64
    }

    fn lane_mask(lane_bits: u16) -> u128 {
        if lane_bits >= 128 {
            u128::MAX
        } else {
            (1u128 << lane_bits) - 1
        }
    }

    /// Writes one lane of a 128-bit packed container.
    pub fn lane_put(value: &mut u128, lane_bits: u16, index: u8, lane: u64) {
        let shift = u32::from(index) * u32::from(lane_bits);
        let mask = lane_mask(lane_bits);
        let lane = u128::from(lane) & mask;
        *value = (*value & !(mask << shift)) | (lane << shift);
    }

    /// The floating-point type of one lane of a given width.
    pub fn float_type(lane_bits: u16) -> Type {
        match lane_bits {
            16 => Type::F16,
            32 => Type::F32,
            _ => Type::F64,
        }
    }

    /// Packed unary operation: every active lane follows the scalar semantics and the lanes
    /// above them are zero.
    pub fn packed_unary(op: FpUnaryOp, lane_bits: u16, lanes: u8, value: u128) -> u128 {
        let ty = float_type(lane_bits);
        let mut out = 0u128;
        for index in 0..lanes {
            let lane = super::fp::unary(op, ty, lane_get(value, lane_bits, index));
            lane_put(&mut out, lane_bits, index, lane);
        }
        out
    }

    /// Packed binary operation over the active lanes.
    pub fn packed_binary(op: FpBinaryOp, lane_bits: u16, lanes: u8, a: u128, b: u128) -> u128 {
        let ty = float_type(lane_bits);
        let mut out = 0u128;
        for index in 0..lanes {
            let x = lane_get(a, lane_bits, index);
            let y = lane_get(b, lane_bits, index);
            lane_put(&mut out, lane_bits, index, super::fp::binary(op, ty, x, y));
        }
        out
    }

    /// Packed fused multiply-add over the active lanes.
    pub fn packed_fma(op: FpFmaOp, lane_bits: u16, lanes: u8, a: u128, b: u128, c: u128) -> u128 {
        let ty = float_type(lane_bits);
        let mut out = 0u128;
        for index in 0..lanes {
            let x = lane_get(a, lane_bits, index);
            let y = lane_get(b, lane_bits, index);
            let z = lane_get(c, lane_bits, index);
            lane_put(&mut out, lane_bits, index, super::fp::fma(op, ty, x, y, z));
        }
        out
    }

    /// FADDP (vector): each source's adjacent pairs, concatenated into the destination.
    pub fn packed_pairwise_add(lane_bits: u16, lanes: u8, a: u128, b: u128) -> u128 {
        let ty = float_type(lane_bits);
        let pairs = lanes / 2;
        let mut out = 0u128;
        for index in 0..pairs {
            let x = lane_get(a, lane_bits, index * 2);
            let y = lane_get(a, lane_bits, index * 2 + 1);
            lane_put(
                &mut out,
                lane_bits,
                index,
                super::fp::binary(FpBinaryOp::Add, ty, x, y),
            );
            let x = lane_get(b, lane_bits, index * 2);
            let y = lane_get(b, lane_bits, index * 2 + 1);
            lane_put(
                &mut out,
                lane_bits,
                index + pairs,
                super::fp::binary(FpBinaryOp::Add, ty, x, y),
            );
        }
        out
    }

    /// Packed compare: an all-ones or all-zeros mask in every active lane, zero above them.
    pub fn packed_cmp(
        pred: FpCmpPred,
        absolute: bool,
        lane_bits: u16,
        lanes: u8,
        a: u128,
        b: u128,
    ) -> u128 {
        let ty = float_type(lane_bits);
        let sign = sign_bit(ty);
        let mut out = 0u128;
        for index in 0..lanes {
            let mut x = lane_get(a, lane_bits, index);
            let mut y = lane_get(b, lane_bits, index);
            if absolute {
                x &= !sign;
                y &= !sign;
            }
            let truth = super::fp::compare(pred, ty, x, y);
            let mask = if lane_bits == 64 {
                if truth { u64::MAX } else { 0 }
            } else if truth {
                u64::from(u32::MAX)
            } else {
                0
            };
            lane_put(&mut out, lane_bits, index, mask);
        }
        out
    }

    /// Packed conversion over the active lanes; the lane widths say what the conversion does.
    pub fn packed_convert(
        op: FpConvertOp,
        src_lane_bits: u16,
        dst_lane_bits: u16,
        lanes: u8,
        value: u128,
    ) -> u128 {
        let from = match op {
            FpConvertOp::SCvtf | FpConvertOp::UCvtf => Type::int(src_lane_bits).unwrap(),
            FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => float_type(src_lane_bits),
            FpConvertOp::Widen
            | FpConvertOp::Narrow
            | FpConvertOp::NarrowOdd
            | FpConvertOp::WidenHalf
            | FpConvertOp::NarrowHalf => float_type(src_lane_bits),
            FpConvertOp::NarrowBf16 => Type::F32,
            FpConvertOp::WidenBf16 => Type::BF16,
        };
        let to = match op {
            FpConvertOp::SCvtf | FpConvertOp::UCvtf => float_type(dst_lane_bits),
            FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => Type::int(dst_lane_bits).unwrap(),
            FpConvertOp::Widen
            | FpConvertOp::Narrow
            | FpConvertOp::NarrowOdd
            | FpConvertOp::WidenHalf
            | FpConvertOp::NarrowHalf => float_type(dst_lane_bits),
            FpConvertOp::NarrowBf16 => Type::BF16,
            FpConvertOp::WidenBf16 => Type::F32,
        };
        let mut out = 0u128;
        for index in 0..lanes {
            let lane = super::fp::convert(op, from, to, lane_get(value, src_lane_bits, index));
            lane_put(&mut out, dst_lane_bits, index, lane);
        }
        out
    }

    /// Packed fixed-point conversion over the active lanes.
    pub fn packed_fixed_convert(
        op: FpConvertOp,
        src_lane_bits: u16,
        dst_lane_bits: u16,
        lanes: u8,
        fbits: u8,
        value: u128,
    ) -> u128 {
        let from = match op {
            FpConvertOp::SCvtf | FpConvertOp::UCvtf => Type::int(src_lane_bits).unwrap(),
            FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => float_type(src_lane_bits),
            _ => unreachable!("not a fixed-point conversion"),
        };
        let to = match op {
            FpConvertOp::SCvtf | FpConvertOp::UCvtf => float_type(dst_lane_bits),
            FpConvertOp::FCvtzs | FpConvertOp::FCvtzu => Type::int(dst_lane_bits).unwrap(),
            _ => unreachable!("not a fixed-point conversion"),
        };
        let mut out = 0u128;
        for index in 0..lanes {
            let lane = super::fp::fixed_convert(
                op,
                from,
                to,
                fbits,
                lane_get(value, src_lane_bits, index),
            );
            lane_put(&mut out, dst_lane_bits, index, lane);
        }
        out
    }
}
fn read_state(state: &CpuState, key: StateKey) -> Result<u128, String> {
    match key {
        StateKey::Reg(reg) if reg < 31 => Ok(u128::from(state.x[reg as usize])),
        StateKey::Sp => Ok(u128::from(state.sp)),
        StateKey::Nzcv => Ok(u128::from((state.nzcv >> 28) & 0xf)),
        StateKey::Fpcr => Ok(u128::from(state.fpcr)),
        StateKey::Fpsr => Ok(u128::from(state.fpsr)),
        StateKey::V(reg) if reg < 32 => Ok(state.v[reg as usize]),
        StateKey::TpidrEl0 => Ok(u128::from(state.tpidr_el0)),
        StateKey::Z(_) | StateKey::P(_) => Err(format!("unsupported state read {key:?}")),
        other => Err(format!("invalid state read {other:?}")),
    }
}

fn write_state(state: &mut CpuState, key: StateKey, value: u128) -> Result<(), String> {
    match key {
        StateKey::Reg(reg) if reg < 31 => {
            state.x[reg as usize] = value as u64;
            Ok(())
        }
        StateKey::Sp => {
            state.sp = value as u64;
            Ok(())
        }
        StateKey::Nzcv => {
            state.nzcv = (state.nzcv & !0xf000_0000) | (((value as u32) & 0xf) << 28);
            Ok(())
        }
        StateKey::V(reg) if reg < 32 => {
            // The architectural write is also a write of the low 128 bits of Zn, which zeroes
            // the rest of the Z storage; the evaluator therefore uses the same accessor the
            // interpreter and the backend's SetState lowering use.
            state.set_vr(reg, value);
            Ok(())
        }
        StateKey::TpidrEl0 => {
            state.tpidr_el0 = value as u64;
            Ok(())
        }
        StateKey::Fpcr => {
            state.fpcr = value as u32;
            Ok(())
        }
        StateKey::Fpsr => {
            state.fpsr = value as u32;
            Ok(())
        }
        StateKey::Z(_) | StateKey::P(_) => Err(format!("unsupported state write {key:?}")),
        other => Err(format!("invalid state write {other:?}")),
    }
}

fn load_value(
    mem: &impl Memory,
    addr: u64,
    size: u8,
    signed: bool,
    bits: u16,
) -> Result<u128, String> {
    let raw = if size == 16 {
        mem.read_u128(addr)
            .map_err(|error| format!("IR load at {addr:#x}: {error}"))?
    } else {
        u128::from(
            mem.load(addr, size as usize)
                .map_err(|error| format!("IR load at {addr:#x}: {error}"))?,
        )
    };
    if signed {
        Ok(mask_value(
            Type::int(bits).ok_or("bad type")?,
            sign_extend(raw, u16::from(size) * 8) as u128,
        ))
    } else {
        Ok(raw)
    }
}

fn eval_inst(
    function: &Function,
    kind: InstKind,
    ty: Type,
    slots: &[Option<u128>],
    state: &CpuState,
    mem: &impl Memory,
) -> Result<u128, String> {
    let get = |value: ValueId| -> Result<u128, String> {
        slots
            .get(value.index())
            .copied()
            .flatten()
            .ok_or_else(|| format!("undefined value {value}"))
    };
    match kind {
        InstKind::Constant(value) => match value {
            Constant::Int(integer) => Ok(mask_value(ty, integer)),
            Constant::Float(bits) => Ok(u128::from(bits)),
            other => Err(format!("unsupported constant {other:?}")),
        },
        InstKind::Binary { op, lhs, rhs } => {
            let a = get(lhs)?;
            let b = get(rhs)?;
            let bits = ty.int_bits().ok_or("binary on non-integer")?;
            let result = match op {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Sub => a.wrapping_sub(b),
                BinOp::Mul => a.wrapping_mul(b),
                BinOp::SDiv | BinOp::UDiv | BinOp::SRem | BinOp::URem => {
                    // The rox-ir contract: a zero divisor yields zero, and a signed minimum
                    // divided by minus one yields the minimum (with a zero remainder). Values
                    // are masked to the operation width, so signed operands are sign-extended
                    // to i128 for the division and the quotient is masked again below.
                    let signed = matches!(op, BinOp::SDiv | BinOp::SRem);
                    let remainder = matches!(op, BinOp::SRem | BinOp::URem);
                    let width_mask = if bits >= 128 {
                        u128::MAX
                    } else {
                        (1u128 << bits) - 1
                    };
                    if signed {
                        let signed_value = |value: u128| -> i128 {
                            if value & (1u128 << (bits - 1)) != 0 {
                                (value | !width_mask) as i128
                            } else {
                                value as i128
                            }
                        };
                        let lhs = signed_value(a);
                        let rhs = signed_value(b);
                        let min = -(1i128 << (bits - 1));
                        if rhs == 0 {
                            0
                        } else if lhs == min && rhs == -1 {
                            if remainder {
                                0
                            } else {
                                (lhs as u128) & width_mask
                            }
                        } else if remainder {
                            (lhs % rhs) as u128
                        } else {
                            (lhs / rhs) as u128
                        }
                    } else if b == 0 {
                        0
                    } else if remainder {
                        a % b
                    } else {
                        a / b
                    }
                }
                BinOp::SMulHigh | BinOp::UMulHigh => {
                    let signed = op == BinOp::SMulHigh;
                    let width_mask = if bits >= 128 {
                        u128::MAX
                    } else {
                        (1u128 << bits) - 1
                    };
                    let a = a & width_mask;
                    let b = b & width_mask;
                    if signed {
                        let product = sign_extend(a, bits).wrapping_mul(sign_extend(b, bits));
                        (product >> bits) as u128
                    } else {
                        a.wrapping_mul(b) >> bits
                    }
                }
                BinOp::And => a & b,
                BinOp::Or => a | b,
                BinOp::Xor => a ^ b,
            };
            Ok(mask_value(Type::int(bits).ok_or("bad type")?, result))
        }
        InstKind::Unary { op, operand } => {
            let bits = ty.int_bits().ok_or("unary on non-integer")?;
            let a = get(operand)? & mask_value(ty, u128::MAX);
            let result = match op {
                UnaryOp::Not => !a,
                UnaryOp::Neg => 0u128.wrapping_sub(a),
                UnaryOp::Clz => {
                    if a == 0 {
                        u128::from(bits)
                    } else {
                        u128::from(bits) - u128::from(128 - a.leading_zeros())
                    }
                }
                UnaryOp::Rbit => {
                    let reversed = a.reverse_bits();
                    if bits >= 128 {
                        reversed
                    } else {
                        reversed >> (128 - bits)
                    }
                }
            };
            Ok(mask_value(Type::int(bits).ok_or("bad type")?, result))
        }
        InstKind::Shift { op, value, amount } => {
            let a = get(value)?;
            let amount = get(amount)? as u32;
            let bits = ty.int_bits().ok_or("shift on non-integer")?;
            let result = if amount >= u32::from(bits) {
                match op {
                    ShiftOp::Ashr => {
                        if a & (1u128 << (bits - 1)) != 0 {
                            mask_value(ty, u128::MAX)
                        } else {
                            0
                        }
                    }
                    _ => 0,
                }
            } else {
                match op {
                    ShiftOp::Shl => a << amount,
                    ShiftOp::Lshr => a >> amount,
                    ShiftOp::Ashr => (sign_extend(a, bits) >> amount) as u128,
                }
            };
            Ok(mask_value(ty, result))
        }
        InstKind::Rotate { op, value, amount } => {
            let a = get(value)?;
            let amount = (get(amount)? as u32) % u32::from(ty.int_bits().ok_or("rotate")?);
            let bits = ty.int_bits().ok_or("rotate")?;
            let mask = if bits >= 128 {
                u128::MAX
            } else {
                (1u128 << bits) - 1
            };
            let a = a & mask;
            let result = match op {
                RotateOp::Rotl => ((a << amount) | (a >> (bits as u32 - amount))) & mask,
                RotateOp::Rotr => ((a >> amount) | (a << (bits as u32 - amount))) & mask,
            };
            Ok(result)
        }
        InstKind::Compare { pred, lhs, rhs } => {
            let a = get(lhs)?;
            let b = get(rhs)?;
            let bits = function
                .value_type(lhs)
                .and_then(Type::int_bits)
                .ok_or("compare width")?;
            let mask = if bits >= 128 {
                u128::MAX
            } else {
                (1u128 << bits) - 1
            };
            let a = a & mask;
            let b = b & mask;
            let sa = sign_extend(a, bits);
            let sb = sign_extend(b, bits);
            let result = match pred {
                CmpPred::Eq => a == b,
                CmpPred::Ne => a != b,
                CmpPred::Slt => sa < sb,
                CmpPred::Sle => sa <= sb,
                CmpPred::Sgt => sa > sb,
                CmpPred::Sge => sa >= sb,
                CmpPred::Ult => a < b,
                CmpPred::Ule => a <= b,
                CmpPred::Ugt => a > b,
                CmpPred::Uge => a >= b,
            };
            Ok(u128::from(result))
        }
        InstKind::Select {
            cond,
            then_value,
            else_value,
        } => {
            if get(cond)? & 1 != 0 {
                get(then_value)
            } else {
                get(else_value)
            }
        }
        InstKind::Cast { op, value } => {
            let a = get(value)?;
            let _dst = ty.int_bits().ok_or("cast width")?;
            let src = function
                .value_type(value)
                .and_then(Type::int_bits)
                .ok_or("cast source width")?;
            let result = match op {
                CastOp::Zext | CastOp::Trunc => a,
                CastOp::Sext => sign_extend(a, src) as u128,
            };
            Ok(mask_value(ty, result))
        }
        InstKind::Bitcast { value } => get(value),
        InstKind::ReverseBytes { value, group } => {
            let bits = ty.int_bits().ok_or("reverse-bytes result width")?;
            let raw = get(value)? & mask_value(ty, u128::MAX);
            let bytes = u32::from(group);
            let group_bits = bytes * 8;
            if bytes == 0 || u32::from(bits) % group_bits != 0 {
                return Err(format!(
                    "byte reversal of {bits} bits in {bytes}-byte groups"
                ));
            }
            let mut out = 0u128;
            let mut base = 0u32;
            while base < u32::from(bits) {
                for index in 0..bytes {
                    let shift = base + index * 8;
                    let byte = (raw >> shift) & 0xff;
                    out |= byte << (base + (bytes - 1 - index) * 8);
                }
                base += group_bits;
            }
            Ok(out)
        }
        InstKind::Load { addr, mem: attrs } => {
            let address = get(addr)? as u64;
            let bits = ty.int_bits().ok_or("load result width")?;
            load_value(mem, address, attrs.size, attrs.signed, bits)
        }
        InstKind::GetState { key } => read_state(state, key),
        InstKind::NzcvFromBin {
            op,
            lhs,
            rhs,
            carry_in,
            ..
        } => {
            let a = get(lhs)?;
            let b = get(rhs)?;
            let bits = function
                .value_type(lhs)
                .and_then(Type::int_bits)
                .ok_or("nzcv width")?;
            let carry = match carry_in {
                Some(value) => get(value)? & 1 != 0,
                None => false,
            };
            Ok(eval_nzcv_bin(op, bits, a, b, carry))
        }
        InstKind::NzcvFromLogic { value } => {
            let a = get(value)?;
            let bits = function
                .value_type(value)
                .and_then(Type::int_bits)
                .ok_or("nzcv logic width")?;
            Ok(eval_nzcv_logic(bits, a))
        }
        InstKind::NzcvTest { nzcv, field } => {
            let flags = get(nzcv)?;
            let set = match field {
                FlagField::N => flags & 8 != 0,
                FlagField::Z => flags & 4 != 0,
                FlagField::C => flags & 2 != 0,
                FlagField::V => flags & 1 != 0,
            };
            Ok(u128::from(set))
        }
        InstKind::Cond { nzcv, cond } => Ok(u128::from(eval_cond(cond, get(nzcv)?))),
        InstKind::VectorBin {
            op,
            lane,
            q,
            lhs,
            rhs,
        } => {
            let a = get(lhs)?;
            let b = get(rhs)?;
            Ok(eval_vector_bin(op, lane, q, a, b))
        }
        InstKind::VectorReduce { op, lane, q, value } => {
            Ok(eval_vector_reduce(op, lane, q, get(value)?))
        }
        InstKind::VectorPairwise {
            op,
            lane,
            q,
            lhs,
            rhs,
        } => Ok(eval_vector_pairwise(op, lane, q, get(lhs)?, get(rhs)?)),
        InstKind::VectorDup { lane, q, value } => {
            let scalar = get(value)?;
            Ok(eval_vector_dup(lane, q, scalar))
        }
        InstKind::VectorCmpZero {
            pred,
            lane,
            q,
            value,
        } => {
            let a = get(value)?;
            Ok(eval_vector_cmp_zero(pred, lane, q, a))
        }
        InstKind::VectorCmp {
            pred,
            lane,
            q,
            lhs,
            rhs,
        } => Ok(eval_vector_cmp(pred, lane, q, get(lhs)?, get(rhs)?)),
        InstKind::VectorMulLong {
            lane,
            high,
            signed,
            lhs,
            rhs,
        } => Ok(eval_vector_mul_long(
            lane,
            high,
            signed,
            get(lhs)?,
            get(rhs)?,
        )),
        InstKind::VectorTable {
            q,
            count,
            table,
            index,
            merge,
        } => {
            let mut registers = [0u128; 4];
            for (slot, entry) in table.iter().enumerate() {
                if let Some(value) = entry {
                    registers[slot] = get(*value)?;
                }
            }
            let merge = match merge {
                Some(merge) => Some(get(merge)?),
                None => None,
            };
            Ok(eval_vector_table(q, count, &registers, get(index)?, merge))
        }
        InstKind::VectorLaneExtract { lane, index, value } => {
            Ok(eval_vector_lane_extract(lane, index, get(value)?))
        }
        InstKind::VectorLaneInsert {
            lane,
            index,
            q,
            vector,
            value,
        } => Ok(eval_vector_lane_insert(
            lane,
            index,
            q,
            get(vector)?,
            get(value)?,
        )),
        InstKind::VectorExt { q, imm, lhs, rhs } => {
            Ok(eval_vector_ext(q, imm, get(lhs)?, get(rhs)?))
        }
        InstKind::VectorPermute {
            op,
            lane,
            q,
            lhs,
            rhs,
        } => Ok(eval_vector_permute(op, lane, q, get(lhs)?, get(rhs)?)),
        InstKind::VectorShiftImm {
            op,
            lane,
            q,
            value,
            insert,
            amount,
        } => {
            let insert = match insert {
                Some(insert) => Some(get(insert)?),
                None => None,
            };
            Ok(eval_vector_shift_imm(
                op,
                lane,
                q,
                get(value)?,
                insert,
                amount,
            ))
        }
        InstKind::VectorShiftLong {
            lane,
            high,
            signed,
            amount,
            value,
        } => Ok(eval_vector_shift_long(
            lane,
            high,
            signed,
            amount,
            get(value)?,
        )),
        InstKind::VectorShiftReg {
            lane,
            q,
            signed,
            value,
            amount,
        } => Ok(eval_vector_shift_reg(
            lane,
            q,
            signed,
            get(value)?,
            get(amount)?,
        )),
        InstKind::VectorMulAdd {
            lane,
            q,
            subtract,
            addend,
            lhs,
            rhs,
        } => Ok(eval_vector_mul_add(
            lane,
            q,
            subtract,
            get(addend)?,
            get(lhs)?,
            get(rhs)?,
        )),
        InstKind::FpUnary { op, value } => {
            let v = get(value)? as u64;
            Ok(u128::from(fp::unary(op, ty, v)))
        }
        InstKind::FpBinary { op, lhs, rhs } => {
            let a = get(lhs)? as u64;
            let b = get(rhs)? as u64;
            Ok(u128::from(fp::binary(op, ty, a, b)))
        }
        InstKind::FpFma { op, a, b, c } => {
            let a = get(a)? as u64;
            let b = get(b)? as u64;
            let c = get(c)? as u64;
            Ok(u128::from(fp::fma(op, ty, a, b, c)))
        }
        InstKind::FpCmp {
            pred,
            signal: _,
            lhs,
            rhs,
        } => {
            let a = get(lhs)? as u64;
            let b = get(rhs)? as u64;
            let operand_ty = function
                .value_type(lhs)
                .ok_or_else(|| format!("{lhs} has no type"))?;
            Ok(u128::from(fp::compare(pred, operand_ty, a, b)))
        }
        InstKind::FpConvert { op, value } => {
            let v = get(value)? as u64;
            let src_ty = function
                .value_type(value)
                .ok_or_else(|| format!("{value} has no type"))?;
            // Every IR value is canonical for its type, so an integer result is masked to the
            // destination width (a 32-bit conversion produces a zero-extended 32-bit value).
            Ok(mask_value(ty, u128::from(fp::convert(op, src_ty, ty, v))))
        }
        InstKind::FpVectorUnary { op, lanes, value } => {
            let lane_bits = ty
                .fp_lane_bits()
                .ok_or("packed unary result is not a floating-point vector")?;
            Ok(fp::packed_unary(op, lane_bits, lanes, get(value)?))
        }
        InstKind::FpVectorBinary {
            op,
            lanes,
            lhs,
            rhs,
        } => {
            let lane_bits = function
                .value_type(lhs)
                .and_then(Type::fp_lane_bits)
                .ok_or("packed binary operand is not a floating-point vector")?;
            Ok(fp::packed_binary(
                op,
                lane_bits,
                lanes,
                get(lhs)?,
                get(rhs)?,
            ))
        }
        InstKind::FpVectorFma { op, lanes, a, b, c } => {
            let lane_bits = function
                .value_type(a)
                .and_then(Type::fp_lane_bits)
                .ok_or("packed multiply-add operand is not a floating-point vector")?;
            Ok(fp::packed_fma(
                op,
                lane_bits,
                lanes,
                get(a)?,
                get(b)?,
                get(c)?,
            ))
        }
        InstKind::FpVectorCmp {
            pred,
            absolute,
            lanes,
            lhs,
            rhs,
        } => {
            let lane_bits = function
                .value_type(lhs)
                .and_then(Type::fp_lane_bits)
                .ok_or("packed compare operand is not a floating-point vector")?;
            Ok(fp::packed_cmp(
                pred,
                absolute,
                lane_bits,
                lanes,
                get(lhs)?,
                get(rhs)?,
            ))
        }
        InstKind::FpVectorConvert { op, lanes, value } => {
            let src_ty = function
                .value_type(value)
                .ok_or_else(|| format!("{value} has no type"))?;
            let lane_width = |value: Type| {
                value
                    .fp_lane_bits()
                    .or_else(|| value.lane().map(|lane| lane.bits()))
                    .or_else(|| value.int_bits())
            };
            let src_lane =
                lane_width(src_ty).ok_or("packed conversion source has no lane width")?;
            let dst_lane = lane_width(ty).ok_or("packed conversion result has no lane width")?;
            Ok(fp::packed_convert(
                op,
                src_lane,
                dst_lane,
                lanes,
                get(value)?,
            ))
        }
        InstKind::FpVectorFixedConvert {
            op,
            fbits,
            lanes,
            value,
        } => {
            let src_ty = function
                .value_type(value)
                .ok_or_else(|| format!("{value} has no type"))?;
            let lane_width = |value: Type| {
                value
                    .fp_lane_bits()
                    .or_else(|| value.lane().map(|lane| lane.bits()))
                    .or_else(|| value.int_bits())
            };
            let src_lane =
                lane_width(src_ty).ok_or("fixed-point conversion source has no lane width")?;
            let dst_lane =
                lane_width(ty).ok_or("fixed-point conversion result has no lane width")?;
            Ok(fp::packed_fixed_convert(
                op,
                src_lane,
                dst_lane,
                lanes,
                fbits,
                get(value)?,
            ))
        }
        InstKind::NzcvFromBits { n, z, c, v } => {
            let bit = |value: ValueId| -> Result<u128, String> { Ok(get(value)? & 1) };
            Ok((bit(n)? << 3) | (bit(z)? << 2) | (bit(c)? << 1) | bit(v)?)
        }
        InstKind::Store { .. }
        | InstKind::SetState { .. }
        | InstKind::AtomicRmw { .. }
        | InstKind::ExclusiveLoad { .. }
        | InstKind::ExclusiveStore { .. } => Err("effect instruction has no result".to_string()),
    }
}

/// Evaluates one atomic or exclusive instruction, mutating memory and the monitor.
///
/// This mirrors `rox_interp::exec_exclusive`/`exec_atomic` exactly for the single-register
/// forms; it is the reference the generated code is compared against in the backend tests.
fn eval_atomic(
    kind: InstKind,
    slots: &[Option<u128>],
    state: &mut CpuState,
    mem: &mut impl Memory,
) -> Result<u128, String> {
    let get = |value: ValueId| -> Result<u128, String> {
        slots
            .get(value.index())
            .copied()
            .flatten()
            .ok_or_else(|| format!("undefined value {value}"))
    };
    fn load(mem: &mut impl Memory, addr: u64, size: u8) -> Result<u64, String> {
        mem.load(addr, size as usize)
            .map_err(|error| format!("atomic load at {addr:#x}: {error}"))
    }
    fn store(mem: &mut impl Memory, addr: u64, size: u8, value: u64) -> Result<(), String> {
        mem.store(addr, size as usize, value)
            .map_err(|error| format!("atomic store at {addr:#x}: {error}"))
    }
    match kind {
        InstKind::AtomicRmw {
            op,
            addr,
            operand,
            operand2,
            mem: attrs,
        } => {
            let address = get(addr)? as u64;
            if op.is_pair() {
                let elem = attrs.size as u64;
                let (old0, old1) = (
                    load(mem, address, attrs.size)?,
                    load(mem, address.wrapping_add(elem), attrs.size)?,
                );
                let expected = get(operand)?;
                let replacement = get(operand2.ok_or("CASP replacement")?)?;
                let (exp0, exp1, new0, new1) = if attrs.size == 8 {
                    (
                        expected as u64,
                        (expected >> 64) as u64,
                        replacement as u64,
                        (replacement >> 64) as u64,
                    )
                } else {
                    let expected = expected as u64;
                    let replacement = replacement as u64;
                    (
                        expected & 0xffff_ffff,
                        (expected >> 32) & 0xffff_ffff,
                        replacement & 0xffff_ffff,
                        (replacement >> 32) & 0xffff_ffff,
                    )
                };
                if old0 == exp0 && old1 == exp1 {
                    store(mem, address, attrs.size, new0)?;
                    store(mem, address.wrapping_add(elem), attrs.size, new1)?;
                } else {
                    store(mem, address, attrs.size, old0)?;
                    store(mem, address.wrapping_add(elem), attrs.size, old1)?;
                }
                Ok(if attrs.size == 8 {
                    u128::from(old0) | (u128::from(old1) << 64)
                } else {
                    u128::from(old0 | (old1 << 32))
                })
            } else {
                let bits = u16::from(attrs.size) * 8;
                let mask = if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let old = load(mem, address, attrs.size)? & mask;
                let value = get(operand)? as u64 & mask;
                let new = match op {
                    AtomicRmwOp::Cas => {
                        let replacement = get(operand2.ok_or("CAS replacement")?)? as u64 & mask;
                        if old == value { replacement } else { old }
                    }
                    AtomicRmwOp::Add => old.wrapping_add(value) & mask,
                    AtomicRmwOp::Clr => old & !value & mask,
                    AtomicRmwOp::Set => old | value,
                    AtomicRmwOp::Eor => old ^ value,
                    AtomicRmwOp::Swap => value,
                    AtomicRmwOp::SMax => {
                        let a = sign_extend(u128::from(old), bits) as i64;
                        let b = sign_extend(u128::from(value), bits) as i64;
                        (a.max(b) as u64) & mask
                    }
                    AtomicRmwOp::SMin => {
                        let a = sign_extend(u128::from(old), bits) as i64;
                        let b = sign_extend(u128::from(value), bits) as i64;
                        (a.min(b) as u64) & mask
                    }
                    AtomicRmwOp::UMax => old.max(value),
                    AtomicRmwOp::UMin => old.min(value),
                    AtomicRmwOp::Casp => unreachable!(),
                };
                store(mem, address, attrs.size, new)?;
                Ok(u128::from(old))
            }
        }
        InstKind::ExclusiveLoad { addr, mem: attrs } => {
            let address = get(addr)? as u64;
            let value = load(mem, address, attrs.size)?;
            state.exclusive_addr = address;
            state.exclusive_value = value;
            state.exclusive_size = attrs.size;
            state.exclusive_valid = true;
            Ok(u128::from(value))
        }
        InstKind::ExclusiveStore {
            addr,
            value,
            mem: attrs,
        } => {
            let address = get(addr)? as u64;
            let current = load(mem, address, attrs.size)?;
            let success = state.exclusive_valid
                && state.exclusive_addr == address
                && state.exclusive_size == attrs.size
                && state.exclusive_value == current;
            if success {
                store(mem, address, attrs.size, get(value)? as u64)?;
            }
            state.exclusive_valid = false;
            Ok(u128::from(if success { 0u32 } else { 1u32 }))
        }
        other => Err(format!("not an atomic effect: {other:?}")),
    }
}

fn exec_effect(
    kind: InstKind,
    slots: &[Option<u128>],
    state: &mut CpuState,
    mem: &mut impl Memory,
) -> Result<(), String> {
    let get = |value: ValueId| -> Result<u128, String> {
        slots
            .get(value.index())
            .copied()
            .flatten()
            .ok_or_else(|| format!("undefined value {value}"))
    };
    match kind {
        InstKind::Store {
            addr,
            value,
            mem: attrs,
        } => {
            if attrs.order != MemoryOrder::Relaxed {
                return Err(format!("unsupported memory order {:?}", attrs.order));
            }
            let address = get(addr)? as u64;
            let stored = get(value)?;
            if attrs.size == 16 {
                mem.write_u128(address, stored)
                    .map_err(|error| format!("IR store at {address:#x}: {error}"))
            } else {
                mem.store(address, attrs.size as usize, stored as u64)
                    .map_err(|error| format!("IR store at {address:#x}: {error}"))
            }
        }
        InstKind::SetState { key, value } => {
            let value = get(value)?;
            write_state(state, key, value)
        }
        other => Err(format!("not an effect: {other:?}")),
    }
}

/// Writes the `Value` entries of a state map home, as the backend does at an exit.
fn apply_state_map(
    function: &Function,
    map: rox_ir::StateMapId,
    slots: &[Option<u128>],
    state: &mut CpuState,
) -> Result<(), String> {
    let entries = function
        .state_map(map)
        .ok_or("missing state map")?
        .entries()
        .to_vec();
    for entry in entries {
        if let StateLocation::Value(value) = entry.location {
            write_state(state, entry.key, slot_value(slots, value)?)?;
        }
    }
    Ok(())
}

fn slot_value(slots: &[Option<u128>], value: ValueId) -> Result<u128, String> {
    slots
        .get(value.index())
        .copied()
        .flatten()
        .ok_or_else(|| format!("undefined value {value}"))
}

fn eval_args(slots: &[Option<u128>], args: &[ValueId]) -> Result<Vec<u128>, String> {
    args.iter().map(|value| slot_value(slots, *value)).collect()
}

fn bind_params(
    function: &Function,
    target: rox_ir::BlockId,
    values: Vec<u128>,
    slots: &mut [Option<u128>],
) -> Result<(), String> {
    let params = function
        .block_params(target)
        .ok_or("missing block parameter list")?;
    if params.len() != values.len() {
        return Err(format!(
            "block {target} expects {} parameter(s), got {}",
            params.len(),
            values.len()
        ));
    }
    for (param, value) in params.iter().zip(values) {
        *slots.get_mut(param.index()).ok_or("bad parameter slot")? = Some(value);
    }
    Ok(())
}

/// How a lifted region stopped.
pub struct IrStop {
    /// The guest PC a dispatcher resumes at. For an exit with a statically known target this is
    /// the bound PC; for a BR/BLR/RET exit it is the architectural target the compiled exit
    /// computes into `state.pc`.
    pub pc: u64,
    /// The guest GPR the exit's target came from, when the region exit names one. A dispatcher
    /// continues at the register's value with no T0 step.
    pub target_reg: Option<u8>,
    /// The guest PC of a dynamic exit terminator whose target the guest state does not carry
    /// (`BLR x30`). The T2 dispatcher finishes such an exit with one T0 step at this PC.
    pub dynamic: Option<u64>,
}

/// Evaluates a lifted region and returns the guest PC at which it stopped.
pub fn run_ir(
    region: &LiftedRegion,
    state: &mut CpuState,
    mem: &mut impl Memory,
) -> Result<u64, String> {
    run_ir_stop(region, state, mem).map(|stop| stop.pc)
}

/// Runs one lifted region and applies the T2 dispatcher's exit policy.
///
/// A statically bound exit resumes at its recorded PC. A BR/BLR/RET exit reports the
/// architectural register that holds its target, and the compiled exit writes that value to
/// `state.pc`, so the dispatcher continues there with no T0 step. The one genuinely dynamic
/// exit (`BLR x30`) is finished the way the CLI dispatcher does it: one T0 step at the
/// terminator's own guest PC, which reproduces the same link value and jump.
pub fn run_region_dispatch(
    region: &LiftedRegion,
    state: &mut CpuState,
    mem: &mut impl Memory,
) -> Result<u64, String> {
    let stop = run_ir_stop(region, state, mem)?;
    if stop.target_reg.is_some() {
        // The compiled exit computed the target from the guest state; continue there.
        state.pc = stop.pc;
        return Ok(stop.pc);
    }
    let Some(source) = stop.dynamic else {
        // A bound exit: the compiled code writes state.pc itself, so mirror it here.
        state.pc = stop.pc;
        return Ok(stop.pc);
    };
    state.pc = source;
    rox_interp::step(state, mem)
        .map_err(|trap| format!("T0 fallback at {source:#x} failed: {trap:?}"))?;
    Ok(state.pc)
}

/// Evaluates a lifted region and reports the guest PC at which it stopped.
pub fn run_ir_stop(
    region: &LiftedRegion,
    state: &mut CpuState,
    mem: &mut impl Memory,
) -> Result<IrStop, String> {
    let function = &region.function;
    let mut slots: Vec<Option<u128>> = vec![None; function.value_count()];
    let count = function.block_count();
    let mut pcs: Vec<Option<u64>> = vec![None; count];
    let mut fallback: Vec<Option<u64>> = vec![None; count];
    pcs[function.entry().index()] = Some(region.entry_pc);
    fallback[function.entry().index()] = Some(region.entry_pc);
    for block in &region.blocks {
        pcs[block.block.index()] = Some(block.pc);
        fallback[block.block.index()] = Some(block.pc.wrapping_add(block.guest_bytes));
    }
    for exit in &region.exits {
        if let (Some(block), Some(pc)) = (exit.block, exit.pc) {
            pcs[block.index()] = Some(pc);
            fallback[block.index()] = Some(pc);
        }
    }
    let mut current = function.entry();
    let mut pc = region.entry_pc;
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > 1_000_000 {
            return Err("IR evaluation did not terminate".to_string());
        }
        let insts = function
            .insts(current)
            .ok_or("missing block instructions")?
            .to_vec();
        for inst_id in insts {
            let inst = function.inst(inst_id).ok_or("missing instruction")?;
            let kind = inst.kind();
            match inst.result() {
                Some(result) => {
                    let ty = function.value_type(result).ok_or("missing result type")?;
                    let value = if kind.is_atomic() {
                        mask_value(ty, eval_atomic(kind, &slots, state, mem)?)
                    } else {
                        eval_inst(function, kind, ty, &slots, state, mem)?
                    };
                    *slots.get_mut(result.index()).ok_or("bad slot")? = Some(value);
                }
                None => exec_effect(kind, &slots, state, mem)?,
            }
        }
        match function.terminator(current).ok_or("missing terminator")? {
            Terminator::Br { target, args, .. } => {
                let values = eval_args(&slots, args)?;
                bind_params(function, *target, values, &mut slots)?;
                current = *target;
                pc = pcs[target.index()].unwrap_or(pc);
            }
            Terminator::CondBr {
                cond,
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                let condition = slot_value(&slots, *cond)?;
                let (target, args) = if condition & 1 != 0 {
                    (*then_block, then_args)
                } else {
                    (*else_block, else_args)
                };
                let values = eval_args(&slots, args)?;
                bind_params(function, target, values, &mut slots)?;
                current = target;
                pc = pcs[target.index()].unwrap_or(pc);
            }
            Terminator::Call {
                target: CallTarget::Helper { id },
                args,
                next,
                state: map,
                ..
            } if *id == rox_t2::NATIVE_SVE_HELPER_ID => {
                apply_state_map(function, *map, &slots, state)?;
                // The native SVE step is part of the lifted region (the same Call { Helper }
                // shape as the interpreter helper), so evaluate it here rather than stopping.
                let desc = slot_value(&slots, args[0])? as u64;
                // The immediate logical forms re-expand their modified immediate from the raw
                // word, which is the call's second argument.
                let word = slot_value(&slots, args[1])? as u32;
                if !rox_t2::native_sve_step(state, desc, word) {
                    return Err(format!("native SVE step {desc:#x} was not handled"));
                }
                current = *next;
            }
            Terminator::Call {
                target, state: map, ..
            } => {
                apply_state_map(function, *map, &slots, state)?;
                return match target {
                    CallTarget::Direct { pc: callee } => Ok(IrStop {
                        pc: *callee,
                        target_reg: None,
                        dynamic: None,
                    }),
                    CallTarget::Indirect(value) => Ok(IrStop {
                        pc: slot_value(&slots, *value)? as u64,
                        target_reg: None,
                        dynamic: None,
                    }),
                    CallTarget::Helper { id } => Err(format!("helper call {id}")),
                };
            }
            Terminator::Unreachable { state: map } => {
                // Lazily committed keys are written home by the exit's state map.
                apply_state_map(function, *map, &slots, state)?;
                if let Some(exit) = region
                    .exits
                    .iter()
                    .find(|exit| exit.from == current && exit.block.is_none())
                {
                    if let Some(reg) = exit.target_reg {
                        // The compiled exit writes the architectural register to state.pc.
                        return Ok(IrStop {
                            pc: state.xr(reg),
                            target_reg: Some(reg),
                            dynamic: None,
                        });
                    }
                    if let Some(target) = exit.pc {
                        return Ok(IrStop {
                            pc: target,
                            target_reg: None,
                            dynamic: None,
                        });
                    }
                    let block = region
                        .blocks
                        .iter()
                        .find(|block| block.block == current)
                        .ok_or("dynamic exit from a block with no guest code")?;
                    let source = block.pc.wrapping_add(block.guest_bytes.saturating_sub(4));
                    return Ok(IrStop {
                        pc: fallback[current.index()].unwrap_or(source),
                        target_reg: None,
                        dynamic: Some(source),
                    });
                }
                return Ok(IrStop {
                    pc: pcs[current.index()]
                        .or(fallback[current.index()])
                        .unwrap_or(pc),
                    target_reg: None,
                    dynamic: None,
                });
            }
            Terminator::Ret { .. } => {
                return Ok(IrStop {
                    pc: fallback[current.index()].unwrap_or(pc),
                    target_reg: None,
                    dynamic: None,
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// rox-interp driver and comparisons
// ---------------------------------------------------------------------------

pub fn run_interp(state: &mut CpuState, mem: &mut FlatMemory, steps: usize) -> Result<(), String> {
    for step in 0..steps {
        rox_interp::step(state, mem)
            .map_err(|trap| format!("interp trap at step {step} (pc={:#x}): {trap:?}", state.pc))?;
    }
    Ok(())
}

pub fn assert_same_state(
    expected: &CpuState,
    actual: &CpuState,
    expected_pc: u64,
    actual_pc: u64,
    context: &str,
) {
    compare_state(expected, actual, expected_pc, actual_pc, context, true)
}

/// Like [assert_same_state], but does not compare FPSR.
///
/// The T2 lowerings leave FPSR untouched: the packed floating-point operations do not translate
/// MXCSR flags, and the saturating integer forms do not accumulate the architectural QC bit.
/// rox-interp models both, so a differential test that executes those instructions has to leave
/// FPSR out of the comparison; the FPSR policy itself is pinned by its own tests.
pub fn assert_same_state_ignoring_fpsr(
    expected: &CpuState,
    actual: &CpuState,
    expected_pc: u64,
    actual_pc: u64,
    context: &str,
) {
    compare_state(expected, actual, expected_pc, actual_pc, context, false)
}

fn compare_state(
    expected: &CpuState,
    actual: &CpuState,
    expected_pc: u64,
    actual_pc: u64,
    context: &str,
    compare_fpsr: bool,
) {
    for reg in 0..31 {
        assert_eq!(
            expected.x[reg], actual.x[reg],
            "{context}: x{reg} differs (expected {:#x}, got {:#x})",
            expected.x[reg], actual.x[reg]
        );
    }
    assert_eq!(expected.sp, actual.sp, "{context}: sp differs");
    for reg in 0..32 {
        assert_eq!(
            expected.v[reg], actual.v[reg],
            "{context}: v{reg} differs (expected {:#x}, got {:#x})",
            expected.v[reg], actual.v[reg]
        );
        assert_eq!(
            expected.z[reg].to_bytes(),
            actual.z[reg].to_bytes(),
            "{context}: z{reg} differs"
        );
    }
    assert_eq!(
        expected.nzcv & 0xf000_0000,
        actual.nzcv & 0xf000_0000,
        "{context}: nzcv differs (expected {:#x}, got {:#x})",
        expected.nzcv,
        actual.nzcv
    );
    assert_eq!(
        expected.tpidr_el0, actual.tpidr_el0,
        "{context}: tpidr_el0 differs (expected {:#x}, got {:#x})",
        expected.tpidr_el0, actual.tpidr_el0
    );
    // The exclusive monitor is guest state shared with T0, so an exclusive load/store
    // differential has to see the same address/value/size/valid fields.
    assert_eq!(
        expected.exclusive_addr, actual.exclusive_addr,
        "{context}: exclusive_addr differs"
    );
    assert_eq!(
        expected.exclusive_value, actual.exclusive_value,
        "{context}: exclusive_value differs"
    );
    assert_eq!(
        expected.exclusive_size, actual.exclusive_size,
        "{context}: exclusive_size differs"
    );
    assert_eq!(
        expected.exclusive_valid, actual.exclusive_valid,
        "{context}: exclusive_valid differs"
    );
    assert_eq!(
        expected.fpcr, actual.fpcr,
        "{context}: fpcr differs (expected {:#x}, got {:#x})",
        expected.fpcr, actual.fpcr
    );
    if compare_fpsr {
        assert_eq!(
            expected.fpsr, actual.fpsr,
            "{context}: fpsr differs (expected {:#x}, got {:#x})",
            expected.fpsr, actual.fpsr
        );
    }
    assert_eq!(expected_pc, actual_pc, "{context}: pc differs");
}

pub fn assert_same_memory(expected: &FlatMemory, actual: &FlatMemory, context: &str) {
    let start = DATA as usize;
    let end = start + 0x1000;
    assert_eq!(
        &expected.bytes[start..end],
        &actual.bytes[start..end],
        "{context}: data page differs"
    );
}

/// Runs the same words on rox-interp and on the lifted IR and compares the architectural state.
pub fn differential(words: &[u32], seed: u64, steps: usize) -> Result<(), String> {
    let mut interp_mem = code_memory(words);
    let mut ir_mem = interp_mem.clone();
    let mut interp_state = initial_state(seed);
    let mut ir_state = interp_state;
    let block = lift_region(&ir_mem, CODE, Persona::BASELINE, RegionConfig::default())
        .map_err(|error| format!("lift failed: {error}"))?;
    let ir_pc = run_ir(&block, &mut ir_state, &mut ir_mem)
        .map_err(|error| format!("words {words:08x?} seed {seed}: {error}"))?;
    run_interp(&mut interp_state, &mut interp_mem, steps)?;
    let context = format!("seed {seed} words {words:08x?}");
    assert_same_state(&interp_state, &ir_state, interp_state.pc, ir_pc, &context);
    assert_same_memory(&interp_mem, &ir_mem, &context);
    Ok(())
}

/// Runs the region to its first exit on both engines and compares the architectural state.
///
/// Unlike [differential], this does not assume that the sequence is straight-line: the reference
/// interpreter runs until it reaches the PC at which the IR region stopped, so loops and forward
/// branches are covered.
pub fn differential_region(words: &[u32], seed: u64, max_steps: usize) -> Result<(), String> {
    let mut interp_mem = code_memory(words);
    let mut ir_mem = interp_mem.clone();
    let mut interp_state = initial_state(seed);
    let mut ir_state = interp_state;
    let region = lift_region(&ir_mem, CODE, Persona::BASELINE, RegionConfig::default())
        .map_err(|error| format!("lift failed: {error}"))?;
    let ir_pc = run_ir(&region, &mut ir_state, &mut ir_mem)
        .map_err(|error| format!("words {words:08x?} seed {seed}: {error}"))?;
    let mut steps = 0usize;
    while interp_state.pc != ir_pc {
        if steps >= max_steps {
            return Err(format!(
                "interp did not reach IR exit {ir_pc:#x} in {max_steps} steps (pc {:#x})",
                interp_state.pc
            ));
        }
        rox_interp::step(&mut interp_state, &mut interp_mem).map_err(|trap| {
            format!(
                "interp trap at step {steps} (pc={:#x}): {trap:?}",
                interp_state.pc
            )
        })?;
        steps += 1;
    }
    let context = format!("seed {seed} words {words:08x?}");
    assert_same_state(&interp_state, &ir_state, interp_state.pc, ir_pc, &context);
    assert_same_memory(&interp_mem, &ir_mem, &context);
    Ok(())
}

/// Like [differential_region], but from a caller-provided initial state.
///
/// The random initial state makes the generic differential tests broad but rarely lands on a
/// lane's signed or unsigned extreme; a test that needs those boundary values sets them here.
pub fn differential_region_from(
    words: &[u32],
    ir_state: CpuState,
    max_steps: usize,
) -> Result<(), String> {
    differential_region_from_with(words, ir_state, max_steps, true)
}

/// Like [differential_region_from], but leaves FPSR out of the comparison.
///
/// The saturating integer forms set the architectural cumulative-saturation bit (FPSR.QC) under
/// T0 while the T2 lowering computes only the lane values, exactly like the packed floating-point
/// slice; a differential test of those operations therefore compares everything except FPSR.
pub fn differential_region_from_ignoring_fpsr(
    words: &[u32],
    ir_state: CpuState,
    max_steps: usize,
) -> Result<(), String> {
    differential_region_from_with(words, ir_state, max_steps, false)
}

fn differential_region_from_with(
    words: &[u32],
    mut ir_state: CpuState,
    max_steps: usize,
    compare_fpsr: bool,
) -> Result<(), String> {
    let mut interp_mem = code_memory(words);
    let mut ir_mem = interp_mem.clone();
    let mut interp_state = ir_state;
    let region = lift_region(&ir_mem, CODE, Persona::BASELINE, RegionConfig::default())
        .map_err(|error| format!("lift failed: {error}"))?;
    let ir_pc = run_ir(&region, &mut ir_state, &mut ir_mem)
        .map_err(|error| format!("words {words:08x?}: {error}"))?;
    let mut steps = 0usize;
    while interp_state.pc != ir_pc {
        if steps >= max_steps {
            return Err(format!(
                "interp did not reach IR exit {ir_pc:#x} in {max_steps} steps (pc {:#x})",
                interp_state.pc
            ));
        }
        rox_interp::step(&mut interp_state, &mut interp_mem).map_err(|trap| {
            format!(
                "interp trap at step {steps} (pc={:#x}): {trap:?}",
                interp_state.pc
            )
        })?;
        steps += 1;
    }
    let context = format!("boundary words {words:08x?}");
    if compare_fpsr {
        assert_same_state(&interp_state, &ir_state, interp_state.pc, ir_pc, &context);
    } else {
        assert_same_state_ignoring_fpsr(&interp_state, &ir_state, interp_state.pc, ir_pc, &context);
    }
    assert_same_memory(&interp_mem, &ir_mem, &context);
    Ok(())
}

/// Runs the same words under the T2 dispatcher (lift + run + exit policy) until the guest
/// reaches `until_pc`, and compares the architectural state and data page with the interpreter
/// run to the same PC.
///
/// This models the CLI dispatcher exactly: a region is lifted at the current PC, run, and its
/// exit is applied (a bound PC resumes there, a dynamic exit is finished with one T0 step).
/// Calls, nested calls, BLR and RET are therefore covered end to end.
pub fn differential_dispatch(
    words: &[u32],
    seed: u64,
    until_pc: u64,
    max_dispatches: usize,
) -> Result<(), String> {
    let mut ir_mem = code_memory(words);
    let mut ir_state = initial_state(seed);
    let mut dispatches = 0usize;
    while ir_state.pc != until_pc {
        if dispatches >= max_dispatches {
            return Err(format!(
                "IR dispatcher did not reach {until_pc:#x} in {max_dispatches} regions (pc {:#x})",
                ir_state.pc
            ));
        }
        let region = lift_region(
            &ir_mem,
            ir_state.pc,
            Persona::BASELINE,
            RegionConfig::default(),
        )
        .map_err(|error| format!("lift at {:#x} failed: {error}", ir_state.pc))?;
        run_region_dispatch(&region, &mut ir_state, &mut ir_mem)?;
        dispatches += 1;
    }
    let mut interp_mem = code_memory(words);
    let mut interp_state = initial_state(seed);
    let mut steps = 0usize;
    while interp_state.pc != until_pc {
        if steps >= max_dispatches * 256 {
            return Err(format!(
                "interp did not reach {until_pc:#x} in {} steps (pc {:#x})",
                max_dispatches * 256,
                interp_state.pc
            ));
        }
        rox_interp::step(&mut interp_state, &mut interp_mem).map_err(|trap| {
            format!(
                "interp trap at step {steps} (pc={:#x}): {trap:?}",
                interp_state.pc
            )
        })?;
        steps += 1;
    }
    let context = format!("seed {seed} words {words:08x?}");
    assert_same_state(&interp_state, &ir_state, until_pc, until_pc, &context);
    assert_same_memory(&interp_mem, &ir_mem, &context);
    Ok(())
}

/// Checks that every state map at every terminator covers live_out exactly once.
pub fn check_state_maps(block: &LiftedRegion) {
    let live = *block.function.live_out();
    for ir_block in block.function.blocks() {
        let Some(term) = block.function.terminator(ir_block.id()) else {
            continue;
        };
        let map = block
            .function
            .state_map(term.state_map())
            .expect("terminator names a state map");
        assert_eq!(
            map.entries().len(),
            live.len(),
            "state map at {} has the wrong length",
            ir_block.id()
        );
        for key in live.iter() {
            assert!(
                map.contains(key),
                "state map at {} does not name {key:?}",
                ir_block.id()
            );
        }
        for entry in map.entries() {
            assert!(live.contains(entry.key), "state map names non-live key");
        }
    }
}

/// Checks the pruned region ABI: no preheader parameters, no exit-pad parameters, canonical
/// parameter order, and a parameter-list length that matches the reported per-block key list.
pub fn check_pruned_params(region: &LiftedRegion) {
    let preheader = region.function.block_params(region.preheader).unwrap();
    assert!(
        preheader.is_empty(),
        "the preheader must not take parameters"
    );
    let live = *region.function.live_out();
    for ir_block in region.function.blocks() {
        let params = ir_block.params();
        assert!(
            params.len() <= live.len(),
            "block {} carries {} parameters for {} live keys",
            ir_block.id(),
            params.len(),
            live.len()
        );
        let guest = region
            .blocks
            .iter()
            .find(|block| block.block == ir_block.id());
        match guest {
            Some(block) => {
                assert_eq!(params.len(), block.param_count);
                assert_eq!(params.len(), block.param_keys.len());
                let mut previous = None;
                for key in &block.param_keys {
                    assert!(live.contains(*key), "non-live parameter key {key:?}");
                    // Param order follows LiveSet iteration: x0..x30, sp, v0..v31, then
                    // z/p/nzcv/fpcr/tpidr.
                    let index = match key {
                        StateKey::Reg(reg) => usize::from(*reg),
                        StateKey::Sp => 31,
                        StateKey::V(reg) => 32 + usize::from(*reg),
                        StateKey::Nzcv => 96,
                        other => panic!("invalid parameter key {other:?}"),
                    };
                    assert!(
                        previous.is_none_or(|previous| previous < index),
                        "block at {:#x} has unordered parameters {:?}",
                        block.pc,
                        block.param_keys
                    );
                    previous = Some(index);
                }
            }
            None => assert!(
                params.is_empty(),
                "the no-guest-code block {} carries parameters",
                ir_block.id()
            ),
        }
    }
}

/// Checks that every recovery map covers live_out and names the right guest PC.
pub fn check_recovery_maps(block: &LiftedRegion, expected_pcs: &[u64]) {
    let live = *block.function.live_out();
    let mut seen = Vec::new();
    for ir_block in block.function.blocks() {
        for inst_id in ir_block.insts() {
            let inst = block.function.inst(*inst_id).expect("live instruction");
            if let Some(attrs) = inst.kind().memory_attrs() {
                let map = block
                    .function
                    .recovery_map(attrs.recovery)
                    .expect("memory op names a recovery map");
                assert!(
                    expected_pcs.contains(&map.guest_pc),
                    "unexpected recovery pc {:#x}",
                    map.guest_pc
                );
                seen.push(map.guest_pc);
                assert_eq!(map.entries().len(), live.len());
                for key in live.iter() {
                    assert!(
                        map.entries().iter().any(|entry| entry.key == key),
                        "recovery map misses {key:?}"
                    );
                }
                for entry in map.entries() {
                    assert!(live.contains(entry.key));
                    if let StateLocation::Value(value) = entry.location {
                        assert!(
                            block.function.value(value).is_some(),
                            "recovery map names a dead value"
                        );
                    }
                }
            }
        }
    }
    for pc in expected_pcs {
        assert!(
            seen.contains(pc),
            "no recovery map for the memory op at {pc:#x}"
        );
    }
}
