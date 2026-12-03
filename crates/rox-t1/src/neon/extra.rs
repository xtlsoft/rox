//! The second wave of native NEON templates: the families compiled loops and the glibc string
//! routines are made of beyond the first set in the parent module.
//!
//! * vector MLA/MLS (three same);
//! * the modified-immediate group: MOVI, MVNI, ORR/BIC (immediate) and the vector FMOV
//!   immediate, expanded at translation time (`AdvSIMDExpandImm`);
//! * the three-different long and wide forms: SADDL/UADDL, SSUBL/USUBL, SADDW/UADDW,
//!   SSUBW/USUBW, SMULL/UMULL and SMLAL/UMLAL/SMLSL/UMLSL with their `2` upper-half variants;
//! * the permutes ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2;
//! * the pairwise ADDP/SMAXP/UMAXP/SMINP/UMINP;
//! * the remaining integer compares: CMHI, CMHS, CMGE, CMTST and the compare-with-zero forms;
//! * the logical BIC/ORN/BSL/BIT/BIF;
//! * XTN/XTN2 and SHRN/SHRN2;
//! * DUP (element and general), INS (element and general), UMOV, EXT, CNT and the
//!   single-register TBL;
//! * the scalar FMOV between a general register and an FP register.
//! * USRA/SSRA at every element size (bytes shift as words and mask) and the scalar
//!   FABS/FNEG.
//!
//! Every template follows the parent module's contract: it reads its sources from
//! `CpuState::v`, computes in `xmm0`..`xmm7` (and `rax`/`rcx`/`rdx`), and writes the
//! destination with the parent's `store_guest` (or, for the element writes, the exact bytes).
//! A general-register source is handed over in `rax` by the compiler ([Extra::gpr_in]) and a
//! general-register result is left in `rax`, zero-extended to 64 bits ([Extra::gpr_out]).
//! Every template is exact for every operand: none needs a fallback.

use rox_a64::{Op, Reg};
use rox_asm::{Mem, Reg as HReg, Size};

use super::{
    Emit, P0, P66, X0, X1, X2, X3, X4, X5, X6, X7, clear, const_block, copy, dst_xmm, finish_xmm,
    load_const, load_guest, load_v64, load_v128, minmax_enc, movq_xmm_gpr, pand, pandn, pcmpeqb,
    por, pshufb, pxor, src_xmm, sse_group_imm, sse_rr, sse_rr_imm, store_guest, v_mem, vbroadcast,
    vex_shift, vex3, vmovq_zero,
};
use crate::T1Error;
use crate::abi::STATE;

/// The long/wide three-different operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LongOp {
    /// `SADDL/UADDL`: both sources widened, added.
    AddL,
    /// `SSUBL/USUBL`.
    SubL,
    /// `SADDW/UADDW`: Vn is already wide, Vm is widened.
    AddW,
    /// `SSUBW/USUBW`.
    SubW,
    /// `SMULL/UMULL`.
    MulL,
    /// `SMLAL/UMLAL`: Vd plus the widened product.
    MlaL,
    /// `SMLSL/UMLSL`: Vd minus the widened product.
    MlsL,
}

/// The permutes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PermOp {
    Zip1,
    Zip2,
    Uzp1,
    Uzp2,
    Trn1,
    Trn2,
}

/// The pairwise reductions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PairOp {
    Add,
    SMax,
    UMax,
    SMin,
    UMin,
}

/// The compares this module adds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CmpOp {
    /// `CMHI` (unsigned >).
    Hi,
    /// `CMHS` (unsigned >=).
    Hs,
    /// `CMGE` (signed >=).
    Ge,
    /// `CMTST` (`(a & b) != 0`).
    Tst,
    /// `CMEQ #0`.
    Eq0,
    /// `CMGT #0`.
    Gt0,
    /// `CMGE #0`.
    Ge0,
    /// `CMLE #0`.
    Le0,
    /// `CMLT #0`.
    Lt0,
}

/// The bitwise three-same forms the parent does not claim.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LogicOp {
    /// `n & !m`.
    Bic,
    /// `n | !m`.
    Orn,
    /// `d = (d & n) | (!d & m)`.
    Bsl,
    /// `d = (n & m) | (d & !m)`.
    Bit,
    /// `d = (d & m) | (n & !m)`.
    Bif,
}

/// The modified-immediate operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ImmOp {
    /// MOVI, MVNI (with the inverted immediate) and FMOV (vector, immediate).
    Mov,
    /// ORR (vector, immediate).
    Orr,
    /// BIC (vector, immediate), stored with the immediate already inverted: `d & imm`.
    And,
}

/// One template of this module.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Extra {
    /// `MLA/MLS Vd.T, Vn.T, Vm.T`.
    Mla {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        size: u8,
        sub: bool,
    },
    /// The modified-immediate group, with the 64-bit pattern of each half already expanded.
    Imm {
        vd: Reg,
        q: bool,
        op: ImmOp,
        imm: u64,
    },
    /// The three-different long/wide forms. `size` is the narrow source element width.
    Long {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        upper: bool,
        size: u8,
        signed: bool,
        op: LongOp,
    },
    /// ZIP/UZP/TRN.
    Permute {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        size: u8,
        op: PermOp,
    },
    /// ADDP and the pairwise min/max.
    Pairwise {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        size: u8,
        op: PairOp,
    },
    /// CMHI/CMHS/CMGE/CMTST (`vm` is used) and the compares with zero (`vm` ignored).
    Compare {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        size: u8,
        op: CmpOp,
    },
    /// BIC/ORN/BSL/BIT/BIF.
    Logic {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        op: LogicOp,
    },
    /// USRA/SSRA: `Vd += Vn >> amount` per element (8/16/32-bit, and the unsigned 64-bit
    /// form).
    ShiftAcc {
        vd: Reg,
        vn: Reg,
        q: bool,
        size: u8,
        amount: u8,
        signed: bool,
    },
    /// Scalar FABS/FNEG: the low lane with its sign cleared or flipped, the rest zero. Pure
    /// bit operations: no exception, no NaN processing and no FPCR dependence.
    FpSign {
        vd: Reg,
        vn: Reg,
        double: bool,
        abs: bool,
    },
    /// Vector FABS/FNEG (`size` 16/32/64): every lane's sign cleared or flipped. Pure bit
    /// operations: no exception, no NaN processing and no FPCR dependence.
    VecFpSign {
        vd: Reg,
        vn: Reg,
        q: bool,
        size: u8,
        abs: bool,
    },
    /// SSHLL/USHLL (2) by `shift` (SXTL/UXTL when it is zero): widen the low (high) half of
    /// Vn, sign- or zero-extending, and shift left.
    Shll2 {
        vd: Reg,
        vn: Reg,
        upper: bool,
        size: u8,
        signed: bool,
        shift: u8,
    },
    /// `ADDP Dd, Vn.2D`: the sum of the two 64-bit lanes.
    AddpScalar { vd: Reg, vn: Reg },
    /// SSHL/USHL at 32-bit lanes: per-lane variable shifts with AVX2 `vpsllvd`/`vpsrlvd`/
    /// `vpsravd` (the signed low byte of each Vm lane is the count; out-of-range counts give
    /// zero or the sign fill, exactly the architecture's result).
    ShiftVar32 {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        signed: bool,
    },
    /// CLZ at 32-bit lanes.
    Clz32 { vd: Reg, vn: Reg, q: bool },
    /// `FMOV Vd.D[1], Xn` (`to_gpr` false) / `FMOV Xd, Vn.D[1]`.
    FmovHigh { vreg: Reg, xreg: Reg, to_gpr: bool },
    /// SHLL/SHLL2: widen the low (high) half of Vn and shift each element left by `size`.
    Shll {
        vd: Reg,
        vn: Reg,
        upper: bool,
        size: u8,
    },
    /// XTN/XTN2 (`shift == 0`) and SHRN/SHRN2. `size` is the narrow destination width.
    Narrow {
        vd: Reg,
        vn: Reg,
        upper: bool,
        size: u8,
        shift: u8,
    },
    /// `DUP Vd.T, Vn.Ts[index]`.
    DupElem {
        vd: Reg,
        vn: Reg,
        q: bool,
        size: u8,
        index: u8,
    },
    /// `DUP Vd.T, Rn` (the source is in `rax`).
    DupGen { vd: Reg, rn: Reg, q: bool, size: u8 },
    /// `INS Vd.Ts[index], Rn` (the source is in `rax`).
    InsGen {
        vd: Reg,
        rn: Reg,
        size: u8,
        index: u8,
    },
    /// `INS Vd.Ts[dst], Vn.Ts[src]`.
    InsElem {
        vd: Reg,
        vn: Reg,
        size: u8,
        dst: u8,
        src: u8,
    },
    /// `DUP Vd, Vn.Ts[index]` (scalar, the `MOV Bd/Hd/Sd/Dd` alias): the element, zero-extended
    /// into the whole register.
    DupScalar {
        vd: Reg,
        vn: Reg,
        size: u8,
        index: u8,
    },
    /// `UMOV Rd, Vn.Ts[index]`, or `SMOV` when `sx` is the destination width (32 for Wd, 64
    /// for Xd; 0 means UMOV's zero extension). The result is left in `rax`.
    Umov {
        rd: Reg,
        vn: Reg,
        size: u8,
        index: u8,
        sx: u8,
    },
    /// `EXT Vd.T, Vn.T, Vm.T, #imm`.
    Ext {
        vd: Reg,
        vn: Reg,
        vm: Reg,
        q: bool,
        imm: u8,
    },
    /// `CNT Vd.T, Vn.T`.
    Cnt { vd: Reg, vn: Reg, q: bool },
    /// `TBL Vd.T, {Vn.16B}, Vm.T`.
    Tbl1 { vd: Reg, vn: Reg, vm: Reg, q: bool },
    /// `FMOV` between a general register and `Sn`/`Dn`.
    FmovGpr {
        rd: Reg,
        rn: Reg,
        to_gpr: bool,
        is_64: bool,
    },
}

impl Extra {
    /// The guest vector register the template writes, if any.
    pub(crate) const fn dest(self) -> Option<Reg> {
        match self {
            Extra::Mla { vd, .. }
            | Extra::Imm { vd, .. }
            | Extra::Long { vd, .. }
            | Extra::Permute { vd, .. }
            | Extra::Pairwise { vd, .. }
            | Extra::Compare { vd, .. }
            | Extra::Logic { vd, .. }
            | Extra::Narrow { vd, .. }
            | Extra::ShiftVar32 { vd, .. }
            | Extra::Clz32 { vd, .. }
            | Extra::Shll2 { vd, .. }
            | Extra::AddpScalar { vd, .. }
            | Extra::ShiftAcc { vd, .. }
            | Extra::Shll { vd, .. }
            | Extra::DupElem { vd, .. }
            | Extra::DupGen { vd, .. }
            | Extra::InsGen { vd, .. }
            | Extra::InsElem { vd, .. }
            | Extra::DupScalar { vd, .. }
            | Extra::FpSign { vd, .. }
            | Extra::VecFpSign { vd, .. }
            | Extra::Ext { vd, .. }
            | Extra::Cnt { vd, .. }
            | Extra::Tbl1 { vd, .. } => Some(vd),
            Extra::FmovGpr {
                rd, to_gpr: false, ..
            } => Some(rd),
            Extra::FmovHigh {
                vreg,
                to_gpr: false,
                ..
            } => Some(vreg),
            Extra::Umov { .. } | Extra::FmovGpr { .. } | Extra::FmovHigh { .. } => None,
        }
    }

    /// Every guest vector register the template may read or write (an over-approximation).
    pub(crate) const fn vregs(self) -> ([Reg; 3], usize) {
        match self {
            Extra::Mla { vd, vn, vm, .. }
            | Extra::Long { vd, vn, vm, .. }
            | Extra::Permute { vd, vn, vm, .. }
            | Extra::Pairwise { vd, vn, vm, .. }
            | Extra::Compare { vd, vn, vm, .. }
            | Extra::Logic { vd, vn, vm, .. }
            | Extra::Ext { vd, vn, vm, .. }
            | Extra::ShiftVar32 { vd, vn, vm, .. }
            | Extra::Tbl1 { vd, vn, vm, .. } => ([vd, vn, vm], 3),
            Extra::Clz32 { vd, vn, .. } => ([vd, vn, 0], 2),
            Extra::FmovHigh { vreg, .. } => ([vreg, 0, 0], 1),
            Extra::ShiftAcc { vd, vn, .. }
            | Extra::Shll2 { vd, vn, .. }
            | Extra::AddpScalar { vd, vn } => ([vd, vn, 0], 2),
            Extra::Narrow { vd, vn, .. }
            | Extra::Shll { vd, vn, .. }
            | Extra::DupElem { vd, vn, .. }
            | Extra::InsElem { vd, vn, .. }
            | Extra::DupScalar { vd, vn, .. }
            | Extra::FpSign { vd, vn, .. }
            | Extra::VecFpSign { vd, vn, .. }
            | Extra::Cnt { vd, vn, .. } => ([vd, vn, 0], 2),
            Extra::Imm { vd, .. } | Extra::DupGen { vd, .. } | Extra::InsGen { vd, .. } => {
                ([vd, 0, 0], 1)
            }
            Extra::Umov { vn, .. } => ([vn, 0, 0], 1),
            Extra::FmovGpr { rd, rn, to_gpr, .. } => ([if to_gpr { rn } else { rd }, 0, 0], 1),
        }
    }

    /// The guest general register the compiler must load into `rax` first.
    pub(crate) const fn gpr_in(self) -> Option<Reg> {
        match self {
            Extra::DupGen { rn, .. } | Extra::InsGen { rn, .. } => Some(rn),
            Extra::FmovHigh {
                xreg,
                to_gpr: false,
                ..
            } => Some(xreg),
            Extra::FmovGpr {
                rn, to_gpr: false, ..
            } => Some(rn),
            _ => None,
        }
    }

    /// The guest general register the compiler writes from `rax` afterwards.
    pub(crate) const fn gpr_out(self) -> Option<Reg> {
        match self {
            Extra::Umov { rd, .. } => Some(rd),
            Extra::FmovHigh {
                xreg, to_gpr: true, ..
            } => Some(xreg),
            Extra::FmovGpr {
                rd, to_gpr: true, ..
            } => Some(rd),
            _ => None,
        }
    }
}

// ------------------------------------------------------------------- decode

fn rd(word: u32) -> Reg {
    (word & 0x1f) as Reg
}

fn rn(word: u32) -> Reg {
    ((word >> 5) & 0x1f) as Reg
}

fn rm(word: u32) -> Reg {
    ((word >> 16) & 0x1f) as Reg
}

/// Select a template of this module for `op`.
pub(crate) fn plan(op: &Op) -> Option<Extra> {
    match *op {
        Op::FpMovGpr {
            rd,
            rn,
            to_gpr,
            is_64,
            is_double,
        } if is_64 == is_double => Some(Extra::FmovGpr {
            rd,
            rn,
            to_gpr,
            is_64,
        }),
        // Scalar FMOV (immediate): the VFPExpandImm pattern in the low lane, the rest zero.
        Op::FpMovImm {
            rd,
            imm8,
            is_double,
        } => {
            let bits = expand_imm(is_double, 0xF, u64::from(imm8))?;
            Some(Extra::Imm {
                vd: rd,
                q: false,
                op: ImmOp::Mov,
                imm: if is_double { bits } else { bits & 0xFFFF_FFFF },
            })
        }
        // FMOV between FP registers: the low element, zero-extended.
        Op::FpMov { rd, rn, is_double } => Some(Extra::DupScalar {
            vd: rd,
            vn: rn,
            size: if is_double { 64 } else { 32 },
            index: 0,
        }),
        Op::FpUnary {
            rd,
            rn,
            op: op @ (rox_a64::FpUnaryOp::Abs | rox_a64::FpUnaryOp::Neg),
            is_double,
        } => Some(Extra::FpSign {
            vd: rd,
            vn: rn,
            double: is_double,
            abs: matches!(op, rox_a64::FpUnaryOp::Abs),
        }),
        Op::Simd { word } => three_same_more(word)
            .or_else(|| modified_immediate(word))
            .or_else(|| three_different(word))
            .or_else(|| permute(word))
            .or_else(|| compare_zero(word))
            .or_else(|| narrow(word))
            .or_else(|| shll(word))
            .or_else(|| shift_accumulate(word))
            .or_else(|| shift_left_long(word))
            .or_else(|| addp_scalar(word))
            .or_else(|| shift_var32(word))
            .or_else(|| clz32(word))
            .or_else(|| copy_group(word))
            .or_else(|| ext(word))
            .or_else(|| cnt(word))
            .or_else(|| tbl1(word))
            .or_else(|| vec_fp_sign(word)),
        _ => None,
    }
}

/// MLA/MLS, the pairwise group, CMHI/CMHS/CMGE/CMTST and the logical forms, all in the
/// vector integer three-same class `0 Q U 01110 size 1 Rm opcode 1 Rn Rd`.
fn three_same_more(word: u32) -> Option<Extra> {
    if word & 0x9F20_0400 != 0x0E20_0400 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size_field = (word >> 22) & 3;
    let size = 8u8 << size_field;
    let opcode = (word >> 11) & 0x1f;
    let (vd, vn, vm) = (rd(word), rn(word), rm(word));
    match (u, opcode) {
        (_, 0x12) if size_field != 3 => Some(Extra::Mla {
            vd,
            vn,
            vm,
            q,
            size,
            sub: u,
        }),
        (false, 0x17) if size_field != 3 || q => Some(Extra::Pairwise {
            vd,
            vn,
            vm,
            q,
            size,
            op: PairOp::Add,
        }),
        (_, 0x14 | 0x15) if size_field != 3 => {
            let op = match (u, opcode) {
                (false, 0x14) => PairOp::SMax,
                (true, 0x14) => PairOp::UMax,
                (false, _) => PairOp::SMin,
                (true, _) => PairOp::UMin,
            };
            Some(Extra::Pairwise {
                vd,
                vn,
                vm,
                q,
                size,
                op,
            })
        }
        (true, 0x06) | (true, 0x07) | (false, 0x07) | (false, 0x11) if size_field != 3 || q => {
            let op = match (u, opcode) {
                (true, 0x06) => CmpOp::Hi,
                (true, 0x07) => CmpOp::Hs,
                (false, 0x07) => CmpOp::Ge,
                _ => CmpOp::Tst,
            };
            Some(Extra::Compare {
                vd,
                vn,
                vm,
                q,
                size,
                op,
            })
        }
        (_, 0x03) => {
            let op = match (u, size_field) {
                (false, 1) => LogicOp::Bic,
                (false, 3) => LogicOp::Orn,
                (true, 1) => LogicOp::Bsl,
                (true, 2) => LogicOp::Bit,
                (true, 3) => LogicOp::Bif,
                _ => return None,
            };
            Some(Extra::Logic { vd, vn, vm, q, op })
        }
        _ => None,
    }
}

/// `AdvSIMDExpandImm(op, cmode, imm8)`: the 64-bit pattern each half of the vector holds.
fn expand_imm(op: bool, cmode: u32, imm8: u64) -> Option<u64> {
    let rep32 = |v: u64| v | (v << 32);
    let rep16 = |v: u64| v | (v << 16) | (v << 32) | (v << 48);
    Some(match cmode >> 1 {
        0 => rep32(imm8),
        1 => rep32(imm8 << 8),
        2 => rep32(imm8 << 16),
        3 => rep32(imm8 << 24),
        4 => rep16(imm8),
        5 => rep16(imm8 << 8),
        6 => {
            if cmode & 1 == 0 {
                rep32((imm8 << 8) | 0xFF)
            } else {
                rep32((imm8 << 16) | 0xFFFF)
            }
        }
        _ => match (cmode & 1, op) {
            (0, false) => imm8 * 0x0101_0101_0101_0101,
            (0, true) => {
                let mut v = 0u64;
                for bit in 0..8 {
                    if imm8 & (1 << bit) != 0 {
                        v |= 0xFF << (8 * bit);
                    }
                }
                v
            }
            (_, false) => {
                // imm32 = a:NOT(b):bbbbb:c:d:e:f:g:h:Zeros(19).
                let a = (imm8 >> 7) & 1;
                let b = (imm8 >> 6) & 1;
                let low = imm8 & 0x3F;
                let bits = (a << 31)
                    | ((b ^ 1) << 30)
                    | (if b == 1 { 0x1F << 25 } else { 0 })
                    | (low << 19);
                rep32(bits)
            }
            (_, true) => {
                // imm64 = a:NOT(b):bbbbbbbb:c:d:e:f:g:h:Zeros(48).
                let a = (imm8 >> 7) & 1;
                let b = (imm8 >> 6) & 1;
                let low = imm8 & 0x3F;
                (a << 63) | ((b ^ 1) << 62) | (if b == 1 { 0xFF << 54 } else { 0 }) | (low << 48)
            }
        },
    })
}

/// The modified-immediate class `0 Q op 0111100000 abc cmode o2 1 defgh Rd`.
fn modified_immediate(word: u32) -> Option<Extra> {
    if word & 0x9FF8_0400 != 0x0F00_0400 {
        return None;
    }
    // o2 = 1 is the binary16 FMOV (FEAT_FP16); not claimed.
    if word & (1 << 11) != 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let op = word & (1 << 29) != 0;
    let cmode = (word >> 12) & 0xF;
    let imm8 = u64::from(((word >> 11) & 0xE0) | ((word >> 5) & 0x1F));
    // FMOV Vd.2D needs Q = 1; op = 1, cmode = 1111, Q = 0 is unallocated.
    if cmode == 0xF && op && !q {
        return None;
    }
    let imm = expand_imm(op, cmode, imm8)?;
    let orr_bic = cmode < 0xC && cmode & 1 == 1;
    let (kind, imm) = if orr_bic {
        if op {
            (ImmOp::And, !imm)
        } else {
            (ImmOp::Orr, imm)
        }
    } else {
        // MVNI is op = 1 in the 32-bit shifted, 16-bit shifted and shifting-ones forms.
        let mvni = op && cmode < 0xE;
        (ImmOp::Mov, if mvni { !imm } else { imm })
    };
    Some(Extra::Imm {
        vd: rd(word),
        q,
        op: kind,
        imm,
    })
}

/// The three-different class `0 Q U 01110 size 1 Rm opcode 00 Rn Rd`.
fn three_different(word: u32) -> Option<Extra> {
    if word & 0x9F20_0C00 != 0x0E20_0000 {
        return None;
    }
    let size_field = (word >> 22) & 3;
    if size_field == 3 {
        return None;
    }
    let op = match (word >> 12) & 0xF {
        0x0 => LongOp::AddL,
        0x1 => LongOp::AddW,
        0x2 => LongOp::SubL,
        0x3 => LongOp::SubW,
        0x8 => LongOp::MlaL,
        0xA => LongOp::MlsL,
        0xC => LongOp::MulL,
        _ => return None,
    };
    Some(Extra::Long {
        vd: rd(word),
        vn: rn(word),
        vm: rm(word),
        upper: word & (1 << 30) != 0,
        size: 8u8 << size_field,
        signed: word & (1 << 29) == 0,
        op,
    })
}

/// The permute class `0 Q 001110 size 0 Rm 0 opcode 10 Rn Rd`.
fn permute(word: u32) -> Option<Extra> {
    if word & 0xBF20_8C00 != 0x0E00_0800 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let size_field = (word >> 22) & 3;
    if size_field == 3 && !q {
        return None;
    }
    let op = match (word >> 12) & 7 {
        1 => PermOp::Uzp1,
        2 => PermOp::Trn1,
        3 => PermOp::Zip1,
        5 => PermOp::Uzp2,
        6 => PermOp::Trn2,
        7 => PermOp::Zip2,
        _ => return None,
    };
    Some(Extra::Permute {
        vd: rd(word),
        vn: rn(word),
        vm: rm(word),
        q,
        size: 8u8 << size_field,
        op,
    })
}

/// The compare-with-zero forms of the vector two-register miscellaneous class.
fn compare_zero(word: u32) -> Option<Extra> {
    if word & 0x9F3E_0C00 != 0x0E20_0800 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size_field = (word >> 22) & 3;
    if size_field == 3 && !q {
        return None;
    }
    let op = match ((word >> 12) & 0x1f, u) {
        (0x08, false) => CmpOp::Gt0,
        (0x08, true) => CmpOp::Ge0,
        (0x09, false) => CmpOp::Eq0,
        (0x09, true) => CmpOp::Le0,
        (0x0A, false) => CmpOp::Lt0,
        _ => return None,
    };
    Some(Extra::Compare {
        vd: rd(word),
        vn: rn(word),
        vm: 0,
        q,
        size: 8u8 << size_field,
        op,
    })
}

/// XTN/XTN2 (two-register miscellaneous, opcode 10010) and SHRN/SHRN2 (shift by immediate,
/// opcode 10000).
fn narrow(word: u32) -> Option<Extra> {
    let upper = word & (1 << 30) != 0;
    if word & 0xBF3F_FC00 == 0x0E21_2800 {
        let size_field = (word >> 22) & 3;
        if size_field == 3 {
            return None;
        }
        return Some(Extra::Narrow {
            vd: rd(word),
            vn: rn(word),
            upper,
            size: 8u8 << size_field,
            shift: 0,
        });
    }
    if word & 0xBF80_FC00 == 0x0F00_8400 {
        let immh = (word >> 19) & 0xF;
        let imm = (word >> 16) & 0x7F;
        let size: u32 = if immh >= 8 {
            return None;
        } else if immh >= 4 {
            32
        } else if immh >= 2 {
            16
        } else if immh == 1 {
            8
        } else {
            return None;
        };
        let shift = 2 * size - imm;
        return Some(Extra::Narrow {
            vd: rd(word),
            vn: rn(word),
            upper,
            size: size as u8,
            shift: shift as u8,
        });
    }
    None
}

/// USRA/SSRA (shift by immediate, opcode 00010): `0 Q U 011110 immh immb 00010 1 Rn Rd`.
fn shift_accumulate(word: u32) -> Option<Extra> {
    if word & 0x9F80_FC00 != 0x0F00_1400 || word & 0x0078_0000 == 0 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let signed = word & (1 << 29) == 0;
    let immh = (word >> 19) & 0xF;
    let imm = (word >> 16) & 0x7F;
    let size: u32 = match immh {
        8..=15 => 64,
        4..=7 => 32,
        2..=3 => 16,
        // Bytes have no host shift: the template shifts words and masks (see the emitter).
        _ => 8,
    };
    if (size == 64 && (!q || signed)) || imm < size {
        return None;
    }
    Some(Extra::ShiftAcc {
        vd: rd(word),
        vn: rn(word),
        q,
        size: size as u8,
        amount: (2 * size - imm) as u8,
        signed,
    })
}

/// `FMOV Vd.D[1], Xn` / `FMOV Xd, Vn.D[1]` (`1001 1110 1010 111x 0000 00 Rn Rd`), which
/// rox-a64 does not decode into [Op::FpMovGpr].
pub(crate) fn fmov_high(word: u32) -> Option<Extra> {
    if word & 0xFFFE_FC00 != 0x9EAE_0000 {
        return None;
    }
    let to_gpr = word & (1 << 16) == 0;
    Some(Extra::FmovHigh {
        vreg: if to_gpr { rn(word) } else { rd(word) },
        xreg: if to_gpr { rd(word) } else { rn(word) },
        to_gpr,
    })
}

/// SSHL/USHL `.4S/.2S`: integer three-same, opcode 01000, size 10.
fn shift_var32(word: u32) -> Option<Extra> {
    if word & 0x9FE0_FC00 != 0x0EA0_4400 {
        return None;
    }
    Some(Extra::ShiftVar32 {
        vd: rd(word),
        vn: rn(word),
        vm: rm(word),
        q: word & (1 << 30) != 0,
        signed: word & (1 << 29) == 0,
    })
}

/// CLZ `.4S/.2S`: two-register miscellaneous, U = 1, opcode 00100, size 10.
fn clz32(word: u32) -> Option<Extra> {
    if word & 0xBFFF_FC00 != 0x2EA0_4800 {
        return None;
    }
    Some(Extra::Clz32 {
        vd: rd(word),
        vn: rn(word),
        q: word & (1 << 30) != 0,
    })
}

/// SSHLL/USHLL (shift by immediate, opcode 10100): `0 Q U 011110 immh immb 10100 1 Rn Rd`.
fn shift_left_long(word: u32) -> Option<Extra> {
    if word & 0x9F80_FC00 != 0x0F00_A400 {
        return None;
    }
    let immh = (word >> 19) & 0xF;
    let imm = (word >> 16) & 0x7F;
    let size: u32 = match immh {
        1 => 8,
        2..=3 => 16,
        4..=7 => 32,
        _ => return None,
    };
    Some(Extra::Shll2 {
        vd: rd(word),
        vn: rn(word),
        upper: word & (1 << 30) != 0,
        size: size as u8,
        signed: word & (1 << 29) == 0,
        shift: (imm - size) as u8,
    })
}

/// `ADDP Dd, Vn.2D` (scalar pairwise): `0101 1110 1111 0001 1011 10 Rn Rd`.
fn addp_scalar(word: u32) -> Option<Extra> {
    if word & 0xFFFF_FC00 != 0x5EF1_B800 {
        return None;
    }
    Some(Extra::AddpScalar {
        vd: rd(word),
        vn: rn(word),
    })
}

/// SHLL/SHLL2 (two-register miscellaneous, U = 1, opcode 10011).
fn shll(word: u32) -> Option<Extra> {
    if word & 0xBF3F_FC00 != 0x2E21_3800 {
        return None;
    }
    let size_field = (word >> 22) & 3;
    if size_field == 3 {
        return None;
    }
    Some(Extra::Shll {
        vd: rd(word),
        vn: rn(word),
        upper: word & (1 << 30) != 0,
        size: 8u8 << size_field,
    })
}

/// The AdvSIMD copy class `0 Q op 01110000 imm5 0 imm4 1 Rn Rd`: DUP (element and general),
/// INS (general and element) and UMOV.
fn copy_group(word: u32) -> Option<Extra> {
    // DUP (element, scalar): 01 0 11110000 imm5 0 0000 1 Rn Rd.
    if word & 0xFFE0_FC00 == 0x5E00_0400 {
        let imm5 = (word >> 16) & 0x1F;
        if imm5 & 0xF == 0 {
            return None;
        }
        let log = imm5.trailing_zeros();
        return Some(Extra::DupScalar {
            vd: rd(word),
            vn: rn(word),
            size: 8u8 << log,
            index: (imm5 >> (log + 1)) as u8,
        });
    }
    if word & 0x9FE0_8400 != 0x0E00_0400 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let op = word & (1 << 29) != 0;
    let imm5 = (word >> 16) & 0x1F;
    let imm4 = (word >> 11) & 0xF;
    if imm5 & 0xF == 0 {
        return None;
    }
    let log = imm5.trailing_zeros();
    let size = 8u8 << log;
    let index = (imm5 >> (log + 1)) as u8;
    if op {
        // INS (element): only Q = 1.
        if !q {
            return None;
        }
        let src = (imm4 >> log) as u8;
        return Some(Extra::InsElem {
            vd: rd(word),
            vn: rn(word),
            size,
            dst: index,
            src,
        });
    }
    match imm4 {
        0x0 => {
            if size == 64 && !q {
                return None;
            }
            Some(Extra::DupElem {
                vd: rd(word),
                vn: rn(word),
                q,
                size,
                index,
            })
        }
        0x1 => {
            if size == 64 && !q {
                return None;
            }
            Some(Extra::DupGen {
                vd: rd(word),
                rn: rn(word),
                q,
                size,
            })
        }
        0x3 if q => Some(Extra::InsGen {
            vd: rd(word),
            rn: rn(word),
            size,
            index,
        }),
        // UMOV: Q = 1 exactly for the 64-bit element.
        0x7 if q == (size == 64) => Some(Extra::Umov {
            rd: rd(word),
            vn: rn(word),
            size,
            index,
            sx: 0,
        }),
        // SMOV: Wd for B/H (Q = 0), Xd for B/H/S (Q = 1).
        0x5 if size < 32 || (size == 32 && q) => Some(Extra::Umov {
            rd: rd(word),
            vn: rn(word),
            size,
            index,
            sx: if q { 64 } else { 32 },
        }),
        _ => None,
    }
}

/// `EXT Vd.T, Vn.T, Vm.T, #imm`: `0 Q 101110 00 0 Rm 0 imm4 0 Rn Rd`.
fn ext(word: u32) -> Option<Extra> {
    if word & 0xBFE0_8400 != 0x2E00_0000 {
        return None;
    }
    let q = word & (1 << 30) != 0;
    let imm = ((word >> 11) & 0xF) as u8;
    if !q && imm >= 8 {
        return None;
    }
    Some(Extra::Ext {
        vd: rd(word),
        vn: rn(word),
        vm: rm(word),
        q,
        imm,
    })
}

/// `CNT Vd.8B/16B, Vn`.
fn cnt(word: u32) -> Option<Extra> {
    if word & 0xBFFF_FC00 != 0x0E20_5800 {
        return None;
    }
    Some(Extra::Cnt {
        vd: rd(word),
        vn: rn(word),
        q: word & (1 << 30) != 0,
    })
}

/// The single-register `TBL Vd.T, {Vn.16B}, Vm.T`.
fn tbl1(word: u32) -> Option<Extra> {
    if word & 0xBFE0_FC00 != 0x0E00_0000 {
        return None;
    }
    Some(Extra::Tbl1 {
        vd: rd(word),
        vn: rn(word),
        vm: rm(word),
        q: word & (1 << 30) != 0,
    })
}

// ------------------------------------------------------------------- emit

/// `66 0F opcode` for one of the element-width families (8, 16, 32, 64).
/// USRA/SSRA at byte elements: `Vd += Vn >> amount` with `amount` in 1..=8.
///
/// There is no host byte shift, so the source is shifted as 16-bit lanes and masked with
/// `0xFF >> amount` per byte, which drops the bits the upper byte leaked into the lower one.
/// The signed form then sign-extends the `8 - amount` surviving bits with the usual
/// `(t ^ s) - s` identity (`s` = the shifted sign bit). All constants are built in registers.
fn emit_shift_acc_bytes(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    q: bool,
    amount: u8,
    signed: bool,
) -> Result<(), T1Error> {
    debug_assert!((1..=8).contains(&amount));
    let src = src_xmm(asm, X0, vn)?;
    let acc = src_xmm(asm, X1, vd)?;
    let dst = dst_xmm(asm, X2, vd)?;
    if signed && amount == 8 {
        // Every bit is the sign: 0 > x per byte.
        clear(asm, X3)?;
        vex3(asm, &[0x0F, 0x64], X3, X3, src)?;
    } else {
        vex_shift(asm, 0x71, 2, X3, src, amount)?;
        // X4 = 0xFF >> amount in every byte: all ones as words, shifted down, then packed.
        pcmpeqb(asm, X4, X4)?;
        sse_group_imm(asm, 0x71, 2, X4, 8 + amount)?;
        sse_rr(asm, P66, &[0x0F, 0x67], X4, X4)?;
        pand(asm, X3, X4)?;
        if signed {
            // X5 = the sign position after the shift: (0xFF >> amount) ^ (0xFF >> (amount + 1)).
            pcmpeqb(asm, X5, X5)?;
            sse_group_imm(asm, 0x71, 2, X5, 9 + amount)?;
            sse_rr(asm, P66, &[0x0F, 0x67], X5, X5)?;
            pxor(asm, X5, X4)?;
            pxor(asm, X3, X5)?;
            sse_rr(asm, P66, &[0x0F, 0xF8], X3, X5)?;
        }
    }
    vex3(asm, &[0x0F, 0xFC], dst, acc, X3)?;
    if !q {
        vmovq_zero(asm, dst, dst)?;
    }
    finish_xmm(asm, vd, dst)
}

/// Vector FABS/FNEG: `0 Q U 01110 1 sz 10000 01111 10 Rn Rd` (single/double) and the FP16
/// form `0 Q U 01110 1 1111000 01111 10 Rn Rd`; U selects FNEG.
fn vec_fp_sign(word: u32) -> Option<Extra> {
    let q = word & (1 << 30) != 0;
    let abs = word & (1 << 29) == 0;
    let size = if word & 0x9FBF_FC00 == 0x0EA0_F800 {
        if word & (1 << 22) != 0 {
            if !q {
                return None;
            }
            64
        } else {
            32
        }
    } else if word & 0x9FFF_FC00 == 0x0EF8_F800 {
        16
    } else {
        return None;
    };
    Some(Extra::VecFpSign {
        vd: rd(word),
        vn: rn(word),
        q,
        size,
        abs,
    })
}

/// Vector FABS/FNEG (see [Extra::VecFpSign]).
fn emit_vec_fp_sign(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    q: bool,
    size: u8,
    abs: bool,
) -> Result<(), T1Error> {
    let src = src_xmm(asm, X0, vn)?;
    let dst = dst_xmm(asm, X2, vd)?;
    let opcode = match size {
        16 => 0x71,
        32 => 0x72,
        _ => 0x73,
    };
    pcmpeqb(asm, X3, X3)?;
    if abs {
        // psrl{w,d,q} by 1: every lane's magnitude mask; vpand clears the signs.
        sse_group_imm(asm, opcode, 2, X3, 1)?;
        vex3(asm, &[0x0F, 0xDB], dst, src, X3)?;
    } else {
        // psll{w,d,q} by size-1: every lane's sign bit; vpxor flips them.
        sse_group_imm(asm, opcode, 6, X3, size - 1)?;
        vex3(asm, &[0x0F, 0xEF], dst, src, X3)?;
    }
    if !q {
        vmovq_zero(asm, dst, dst)?;
    }
    finish_xmm(asm, vd, dst)
}

/// Scalar FABS/FNEG (see [Extra::FpSign]).
fn emit_fp_sign(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    double: bool,
    abs: bool,
) -> Result<(), T1Error> {
    let src = src_xmm(asm, X0, vn)?;
    let dst = dst_xmm(asm, X2, vd)?;
    let (lane_shift, drop_bytes, sign_shift) = if double {
        (0x73, 8, 63)
    } else {
        (0x72, 12, 31)
    };
    pcmpeqb(asm, X3, X3)?;
    if abs {
        // The low lane's magnitude mask, zero elsewhere: one AND clears the sign and the
        // rest of the register.
        sse_group_imm(asm, lane_shift, 2, X3, 1)?;
        sse_group_imm(asm, 0x73, 3, X3, drop_bytes)?;
        vex3(asm, &[0x0F, 0xDB], dst, src, X3)?;
    } else {
        // Keep the low lane, then flip its sign bit.
        sse_group_imm(asm, 0x73, 3, X3, drop_bytes)?;
        vex3(asm, &[0x0F, 0xDB], dst, src, X3)?;
        sse_group_imm(asm, lane_shift, 6, X3, sign_shift)?;
        vex3(asm, &[0x0F, 0xEF], dst, dst, X3)?;
    }
    finish_xmm(asm, vd, dst)
}

fn add_op(size: u8) -> u8 {
    match size {
        8 => 0xFC,
        16 => 0xFD,
        32 => 0xFE,
        _ => 0xD4,
    }
}

fn sub_op(size: u8) -> u8 {
    match size {
        8 => 0xF8,
        16 => 0xF9,
        32 => 0xFA,
        _ => 0xFB,
    }
}

fn padd(asm: &mut Emit<'_>, size: u8, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, add_op(size)], dst, src)
}

fn psub(asm: &mut Emit<'_>, size: u8, dst: u8, src: u8) -> Result<(), T1Error> {
    sse_rr(asm, P66, &[0x0F, sub_op(size)], dst, src)
}

/// `pcmpeq{b,w,d,q}`.
fn pcmpeq(asm: &mut Emit<'_>, size: u8, dst: u8, src: u8) -> Result<(), T1Error> {
    match size {
        8 => sse_rr(asm, P66, &[0x0F, 0x74], dst, src),
        16 => sse_rr(asm, P66, &[0x0F, 0x75], dst, src),
        32 => sse_rr(asm, P66, &[0x0F, 0x76], dst, src),
        _ => sse_rr(asm, P66, &[0x0F, 0x38, 0x29], dst, src),
    }
}

/// `pcmpgt{b,w,d,q}` (signed).
fn pcmpgt(asm: &mut Emit<'_>, size: u8, dst: u8, src: u8) -> Result<(), T1Error> {
    match size {
        8 => sse_rr(asm, P66, &[0x0F, 0x64], dst, src),
        16 => sse_rr(asm, P66, &[0x0F, 0x65], dst, src),
        32 => sse_rr(asm, P66, &[0x0F, 0x66], dst, src),
        _ => sse_rr(asm, P66, &[0x0F, 0x38, 0x37], dst, src),
    }
}

/// `punpckl{bw,wd,dq,qdq}` (`high` selects `punpckh*`).
fn punpck(asm: &mut Emit<'_>, size: u8, high: bool, dst: u8, src: u8) -> Result<(), T1Error> {
    let op = match (size, high) {
        (8, false) => 0x60,
        (16, false) => 0x61,
        (32, false) => 0x62,
        (_, false) => 0x6C,
        (8, true) => 0x68,
        (16, true) => 0x69,
        (32, true) => 0x6A,
        (_, true) => 0x6D,
    };
    sse_rr(asm, P66, &[0x0F, op], dst, src)
}

/// `psrldq xmm, imm` (byte shift right of the whole register).
fn psrldq(asm: &mut Emit<'_>, xmm: u8, bytes: u8) -> Result<(), T1Error> {
    sse_group_imm(asm, 0x73, 3, xmm, bytes)
}

/// `pmovsx/pmovzx` from `size` to `2 * size`.
fn pmovx(asm: &mut Emit<'_>, size: u8, signed: bool, dst: u8, src: u8) -> Result<(), T1Error> {
    let op = match (size, signed) {
        (8, true) => 0x20,
        (16, true) => 0x23,
        (32, true) => 0x25,
        (8, false) => 0x30,
        (16, false) => 0x33,
        _ => 0x35,
    };
    sse_rr(asm, P66, &[0x0F, 0x38, op], dst, src)
}

/// All ones in `xmm`.
fn ones(asm: &mut Emit<'_>, xmm: u8) -> Result<(), T1Error> {
    pcmpeqb(asm, xmm, xmm)
}

/// `dst = !dst` using `tmp` as scratch.
fn not(asm: &mut Emit<'_>, dst: u8, tmp: u8) -> Result<(), T1Error> {
    ones(asm, tmp)?;
    pxor(asm, dst, tmp)
}

/// Multiply the lanes of `X0` by `X1` (low half of the product) at 8/16/32 bits, into `X0`.
/// Clobbers `X2`..`X6`.
fn mul_lanes(asm: &mut Emit<'_>, size: u8) -> Result<(), T1Error> {
    match size {
        16 => sse_rr(asm, P66, &[0x0F, 0xD5], X0, X1),
        32 => sse_rr(asm, P66, &[0x0F, 0x38, 0x40], X0, X1),
        _ => {
            // Bytes: widen each half to words against zero, multiply, keep the low bytes.
            let constants = [super::broadcast16(0x00FF)];
            let positions = const_block(asm, &constants)?;
            clear(asm, X4)?;
            copy(asm, X2, X0)?;
            punpck(asm, 8, false, X2, X4)?;
            copy(asm, X3, X0)?;
            punpck(asm, 8, true, X3, X4)?;
            copy(asm, X5, X1)?;
            punpck(asm, 8, false, X5, X4)?;
            copy(asm, X6, X1)?;
            punpck(asm, 8, true, X6, X4)?;
            sse_rr(asm, P66, &[0x0F, 0xD5], X2, X5)?;
            sse_rr(asm, P66, &[0x0F, 0xD5], X3, X6)?;
            load_const(asm, X5, positions[0])?;
            pand(asm, X2, X5)?;
            pand(asm, X3, X5)?;
            // packuswb: the masked words are all <= 0xFF, so the pack is exact.
            sse_rr(asm, P66, &[0x0F, 0x67], X2, X3)?;
            copy(asm, X0, X2)
        }
    }
}

/// Emit one template of this module.
pub(crate) fn emit(asm: &mut Emit<'_>, extra: Extra) -> Result<(), T1Error> {
    match extra {
        Extra::Mla {
            vd,
            vn,
            vm,
            q,
            size,
            sub,
        } => {
            load_guest(asm, X0, v_mem(vn), q)?;
            load_guest(asm, X1, v_mem(vm), q)?;
            mul_lanes(asm, size)?;
            load_guest(asm, X1, v_mem(vd), q)?;
            if sub {
                psub(asm, size, X1, X0)?;
            } else {
                padd(asm, size, X1, X0)?;
            }
            store_guest(asm, v_mem(vd), X1, q)
        }
        Extra::Imm { vd, q, op, imm } => emit_imm(asm, vd, q, op, imm),
        Extra::Long {
            vd,
            vn,
            vm,
            upper,
            size,
            signed,
            op,
        } => emit_long(asm, vd, vn, vm, upper, size, signed, op),
        Extra::Permute {
            vd,
            vn,
            vm,
            q,
            size,
            op,
        } => emit_permute(asm, vd, vn, vm, q, size, op),
        Extra::Pairwise {
            vd,
            vn,
            vm,
            q,
            size,
            op,
        } => emit_pairwise(asm, vd, vn, vm, q, size, op),
        Extra::Compare {
            vd,
            vn,
            vm,
            q,
            size,
            op,
        } => emit_compare(asm, vd, vn, vm, q, size, op),
        Extra::Logic { vd, vn, vm, q, op } => emit_logic(asm, vd, vn, vm, q, op),
        Extra::Narrow {
            vd,
            vn,
            upper,
            size,
            shift,
        } => emit_narrow(asm, vd, vn, upper, size, shift),
        Extra::FpSign {
            vd,
            vn,
            double,
            abs,
        } => emit_fp_sign(asm, vd, vn, double, abs),
        Extra::VecFpSign {
            vd,
            vn,
            q,
            size,
            abs,
        } => emit_vec_fp_sign(asm, vd, vn, q, size, abs),
        Extra::ShiftAcc {
            vd,
            vn,
            q,
            size,
            amount,
            signed,
        } => {
            if size == 8 {
                return emit_shift_acc_bytes(asm, vd, vn, q, amount, signed);
            }
            // psrlw/psrld/psrlq (group 2) or psraw/psrad (group 4); a count of the full width
            // gives zero or the sign fill, exactly the architecture's result.
            let opcode = match size {
                16 => 0x71,
                32 => 0x72,
                _ => 0x73,
            };
            // Three-operand VEX forms straight from the cached registers: shift into a
            // scratch, add into the destination, and clear the upper half once for Q = 0 (the
            // lanes above 64 bits are discarded, whatever the sources held there).
            let src = src_xmm(asm, X0, vn)?;
            let acc = src_xmm(asm, X1, vd)?;
            let dst = dst_xmm(asm, X2, vd)?;
            vex_shift(asm, opcode, if signed { 4 } else { 2 }, X3, src, amount)?;
            vex3(asm, &[0x0F, add_op(size)], dst, acc, X3)?;
            if !q {
                vmovq_zero(asm, dst, dst)?;
            }
            finish_xmm(asm, vd, dst)
        }
        Extra::Shll2 {
            vd,
            vn,
            upper,
            size,
            signed,
            shift,
        } => {
            widen(asm, X0, vn, upper, size, signed)?;
            if shift != 0 {
                let opcode = match size {
                    8 => 0x71,
                    16 => 0x72,
                    _ => 0x73,
                };
                sse_group_imm(asm, opcode, 6, X0, shift)?;
            }
            store_guest(asm, v_mem(vd), X0, true)
        }
        Extra::ShiftVar32 {
            vd,
            vn,
            vm,
            q,
            signed,
        } => {
            use rox_asm::Xmm;
            load_guest(asm, X0, v_mem(vn), q)?;
            load_guest(asm, X1, v_mem(vm), q)?;
            // c = the signed low byte of every lane.
            sse_group_imm(asm, 0x72, 6, X1, 24)?; // pslld 24
            sse_group_imm(asm, 0x72, 4, X1, 24)?; // psrad 24
            clear(asm, X2)?;
            copy(asm, X3, X2)?;
            sse_rr(asm, P66, &[0x0F, 0xFA], X3, X1)?; // -c
            sse_rr(asm, P66, &[0x0F, 0x38, 0x3D], X3, X2)?; // pmaxsd: right count
            copy(asm, X4, X1)?;
            sse_rr(asm, P66, &[0x0F, 0x38, 0x3D], X4, X2)?; // left count
            asm.vpsllvd(Xmm::X5, Xmm::X0, Xmm::X4)?;
            if signed {
                asm.vpsravd(Xmm::X6, Xmm::X0, Xmm::X3)?;
            } else {
                asm.vpsrlvd(Xmm::X6, Xmm::X0, Xmm::X3)?;
            }
            // c < 0 selects the right shift.
            pcmpgt(asm, 32, X2, X1)?;
            sse_rr(asm, P66, &[0x0F, 0xDB], X6, X2)?; // pand
            pandn(asm, X2, X5)?;
            por(asm, X2, X6)?;
            store_guest(asm, v_mem(vd), X2, q)
        }
        Extra::Clz32 { vd, vn, q } => {
            load_guest(asm, X0, v_mem(vn), q)?;
            // v = x & !(x >> 1) keeps the top set bit and clears the one below it, so the
            // conversion to float cannot round up to the next power of two.
            copy(asm, X1, X0)?;
            sse_group_imm(asm, 0x72, 2, X1, 1)?; // psrld 1
            pandn(asm, X1, X0)?;
            sse_rr(asm, P0, &[0x0F, 0x5B], X2, X1)?; // cvtdq2ps
            sse_group_imm(asm, 0x72, 2, X2, 23)?; // biased exponent (sign at bit 8)
            // clz = 158 - e for positive lanes; 0 for lanes with the top bit set; 32 for 0.
            let splat = |asm: &mut Emit<'_>, xmm: u8, value: i64| -> Result<(), T1Error> {
                asm.mov_ri(HReg::EAX, value)?;
                super::movd_xmm_gpr(asm, xmm, HReg::EAX)?;
                super::pshufd(asm, xmm, xmm, 0)
            };
            splat(asm, X4, 158)?;
            psub(asm, 32, X4, X2)?; // 158 - e
            copy(asm, X5, X0)?;
            sse_group_imm(asm, 0x72, 4, X5, 31)?; // psrad 31: negative lanes
            pandn(asm, X5, X4)?; // clear them
            clear(asm, X3)?;
            pcmpeq(asm, 32, X3, X0)?; // zero lanes
            copy(asm, X6, X3)?;
            pandn(asm, X6, X5)?;
            splat(asm, X7, 32)?;
            pand(asm, X7, X3)?;
            por(asm, X6, X7)?;
            store_guest(asm, v_mem(vd), X6, q)
        }
        Extra::FmovHigh { vreg, to_gpr, .. } => {
            if to_gpr {
                if let Some(host) = asm.resident(v_mem(vreg)) {
                    return super::extract_lane_rax(asm, host, 64, 1);
                }
                asm.vflush_reg(vreg)?;
                asm.mov_rm(HReg::RAX, &Mem::base(STATE).disp(v_mem(vreg) + 8))?;
                Ok(())
            } else {
                load_v128(asm, X0, v_mem(vreg))?;
                pinsr(asm, X0, HReg::RAX, 64, 1)?;
                store_guest(asm, v_mem(vreg), X0, true)
            }
        }
        Extra::AddpScalar { vd, vn } => {
            load_v128(asm, X0, v_mem(vn))?;
            super::pshufd(asm, X1, X0, 0xEE)?;
            padd(asm, 64, X0, X1)?;
            store_guest(asm, v_mem(vd), X0, false)
        }
        Extra::Shll {
            vd,
            vn,
            upper,
            size,
        } => {
            widen(asm, X0, vn, upper, size, false)?;
            // psllw/pslld/psllq by the source width, on the widened elements.
            let opcode = match size {
                8 => 0x71,
                16 => 0x72,
                _ => 0x73,
            };
            sse_group_imm(asm, opcode, 6, X0, size)?;
            store_guest(asm, v_mem(vd), X0, true)
        }
        Extra::DupElem {
            vd,
            vn,
            q,
            size,
            index,
        } => {
            let bytes = usize::from(size / 8);
            let mut pattern = [0u8; 16];
            for (i, slot) in pattern.iter_mut().enumerate() {
                *slot = (usize::from(index) * bytes + i % bytes) as u8;
            }
            let positions = const_block(asm, &[pattern])?;
            load_v128(asm, X0, v_mem(vn))?;
            load_const(asm, X1, positions[0])?;
            pshufb(asm, X0, X1)?;
            store_guest(asm, v_mem(vd), X0, q)
        }
        Extra::DupGen { vd, q, size, .. } if q => {
            movq_xmm_gpr(asm, X0, HReg::RAX)?;
            let d = dst_xmm(asm, X1, vd)?;
            vbroadcast(asm, size, d, X0)?;
            finish_xmm(asm, vd, d)
        }
        Extra::DupGen { vd, q, size, .. } => {
            let bytes = usize::from(size / 8);
            let mut pattern = [0u8; 16];
            for (i, slot) in pattern.iter_mut().enumerate() {
                *slot = (i % bytes) as u8;
            }
            let positions = const_block(asm, &[pattern])?;
            movq_xmm_gpr(asm, X0, HReg::RAX)?;
            load_const(asm, X1, positions[0])?;
            pshufb(asm, X0, X1)?;
            store_guest(asm, v_mem(vd), X0, q)
        }
        Extra::InsGen {
            vd, size, index, ..
        } => {
            load_v128(asm, X0, v_mem(vd))?;
            pinsr(asm, X0, HReg::RAX, size, index)?;
            store_guest(asm, v_mem(vd), X0, true)
        }
        Extra::InsElem {
            vd,
            vn,
            size,
            dst,
            src,
        } => {
            let bytes = i32::from(size / 8);
            let from = Mem::base(STATE).disp(v_mem(vn) + i32::from(src) * bytes);
            asm.vflush_reg(vn)?;
            load_gpr(asm, &from, size)?;
            load_v128(asm, X0, v_mem(vd))?;
            pinsr(asm, X0, HReg::RAX, size, dst)?;
            store_guest(asm, v_mem(vd), X0, true)
        }
        Extra::DupScalar {
            vd,
            vn,
            size,
            index,
        } => {
            let disp = v_mem(vn) + i32::from(index) * i32::from(size / 8);
            asm.vflush_reg(vn)?;
            load_gpr(asm, &Mem::base(STATE).disp(disp), size)?;
            movq_xmm_gpr(asm, X0, HReg::RAX)?;
            store_guest(asm, v_mem(vd), X0, true)
        }
        Extra::Umov {
            vn,
            size,
            index,
            sx,
            ..
        } => {
            let disp = v_mem(vn) + i32::from(index) * i32::from(size / 8);
            if let Some(host) = asm.resident(v_mem(vn)) {
                super::extract_lane_rax(asm, host, size, index)?;
            } else {
                asm.vflush_reg(vn)?;
                load_gpr(asm, &Mem::base(STATE).disp(disp), size)?;
            }
            sign_extend_rax(asm, size, sx)
        }
        Extra::Ext { vd, vn, vm, q, imm } => {
            if q {
                // palignr dst=m, src=n: (m:n) >> imm bytes.
                load_v128(asm, X0, v_mem(vm))?;
                load_v128(asm, X1, v_mem(vn))?;
                sse_rr_imm(asm, P66, &[0x0F, 0x3A, 0x0F], X0, X1, imm)?;
            } else {
                load_v64(asm, X0, v_mem(vn))?;
                load_v64(asm, X1, v_mem(vm))?;
                punpck(asm, 64, false, X0, X1)?;
                if imm != 0 {
                    psrldq(asm, X0, imm)?;
                }
            }
            store_guest(asm, v_mem(vd), X0, q)
        }
        Extra::Cnt { vd, vn, q } => {
            let mut lut = [0u8; 16];
            for (i, slot) in lut.iter_mut().enumerate() {
                *slot = (i as u8).count_ones() as u8;
            }
            let positions = const_block(asm, &[lut, [0x0F; 16]])?;
            load_guest(asm, X0, v_mem(vn), q)?;
            load_const(asm, X3, positions[1])?;
            copy(asm, X1, X0)?;
            // The high nibbles: a word shift by 4, then the nibble mask.
            sse_group_imm(asm, 0x71, 2, X1, 4)?;
            pand(asm, X0, X3)?;
            pand(asm, X1, X3)?;
            load_const(asm, X2, positions[0])?;
            copy(asm, X4, X2)?;
            pshufb(asm, X2, X0)?;
            pshufb(asm, X4, X1)?;
            padd(asm, 8, X2, X4)?;
            store_guest(asm, v_mem(vd), X2, q)
        }
        Extra::Tbl1 { vd, vn, vm, q } => {
            let positions = const_block(asm, &[[0x0F; 16]])?;
            load_v128(asm, X0, v_mem(vn))?;
            load_guest(asm, X1, v_mem(vm), q)?;
            // An index of 16..127 must produce zero: force bit 7 on for those (pshufb already
            // zeroes every index with bit 7 set, which covers 128..255).
            copy(asm, X2, X1)?;
            load_const(asm, X3, positions[0])?;
            pcmpgt(asm, 8, X2, X3)?;
            por(asm, X1, X2)?;
            pshufb(asm, X0, X1)?;
            store_guest(asm, v_mem(vd), X0, q)
        }
        Extra::FmovGpr {
            rd,
            rn,
            to_gpr,
            is_64,
        } => {
            if to_gpr {
                let size = if is_64 { 64 } else { 32 };
                if let Some(host) = asm.resident(v_mem(rn)) {
                    return super::extract_lane_rax(asm, host, size, 0);
                }
                asm.vflush_reg(rn)?;
                load_gpr(asm, &Mem::base(STATE).disp(v_mem(rn)), size)
            } else {
                if is_64 {
                    movq_xmm_gpr(asm, X0, HReg::RAX)?;
                } else {
                    super::movd_xmm_gpr(asm, X0, HReg::RAX)?;
                }
                store_guest(asm, v_mem(rd), X0, true)
            }
        }
    }
}

/// `pinsr{b,w,d,q} xmm, gpr, index`: replace one element of `xmm` with the low bits of `gpr`.
fn pinsr(asm: &mut Emit<'_>, xmm: u8, gpr: HReg, size: u8, index: u8) -> Result<(), T1Error> {
    debug_assert!(xmm < 8 && gpr.num() < 8);
    let modrm = 0xC0 | ((xmm & 7) << 3) | (gpr.num() & 7);
    match size {
        8 => asm.raw(&[0x66, 0x0F, 0x3A, 0x20, modrm, index])?,
        16 => asm.raw(&[0x66, 0x0F, 0xC4, modrm, index])?,
        32 => asm.raw(&[0x66, 0x0F, 0x3A, 0x22, modrm, index])?,
        _ => asm.raw(&[0x66, 0x48, 0x0F, 0x3A, 0x22, modrm, index])?,
    }
    Ok(())
}

/// [pinsr] for the parent module's single-lane load.
pub(crate) fn pinsr_lane(
    asm: &mut Emit<'_>,
    xmm: u8,
    gpr: HReg,
    size: u8,
    index: u8,
) -> Result<(), T1Error> {
    pinsr(asm, xmm, gpr, size, index)
}

/// Load one element into `rax`, zero-extended to 64 bits.
/// SMOV: sign-extend the zero-extended `size`-bit lane in `rax` to `sx` bits (32 leaves the
/// upper half zero, as a W write does); `sx == 0` (UMOV) emits nothing.
fn sign_extend_rax(asm: &mut Emit<'_>, size: u8, sx: u8) -> Result<(), T1Error> {
    let dst = if sx == 64 {
        HReg::RAX
    } else {
        HReg::RAX.with_size(Size::D32)
    };
    match (sx, size) {
        (0, _) => {}
        (_, 8) => asm.movsx_rr(dst, HReg::RAX.with_size(Size::B8))?,
        (_, 16) => asm.movsx_rr(dst, HReg::RAX.with_size(Size::W16))?,
        (64, 32) => asm.movsxd_rr(HReg::RAX, HReg::RAX.with_size(Size::D32))?,
        _ => {}
    }
    Ok(())
}

fn load_gpr(asm: &mut Emit<'_>, mem: &Mem, size: u8) -> Result<(), T1Error> {
    match size {
        8 => asm.movzx_rm(HReg::RAX.with_size(Size::D32), mem, Size::B8)?,
        16 => asm.movzx_rm(HReg::RAX.with_size(Size::D32), mem, Size::W16)?,
        32 => asm.mov_rm(HReg::RAX.with_size(Size::D32), mem)?,
        _ => asm.mov_rm(HReg::RAX, mem)?,
    }
    Ok(())
}

fn emit_imm(asm: &mut Emit<'_>, vd: Reg, q: bool, op: ImmOp, imm: u64) -> Result<(), T1Error> {
    if q && op == ImmOp::Mov {
        // Straight into the destination's cache register (or its store scratch).
        let d = dst_xmm(asm, X1, vd)?;
        if imm == 0 {
            vex3(asm, &[0x0F, 0xEF], d, d, d)?;
        } else {
            asm.mov_ri(HReg::RAX, imm as i64)?;
            movq_xmm_gpr(asm, X0, HReg::RAX)?;
            vbroadcast(asm, 64, d, X0)?;
        }
        return finish_xmm(asm, vd, d);
    }
    // Build the pattern in xmm0 so the destination is written with one 16-byte store.
    asm.mov_ri(HReg::RAX, imm as i64)?;
    movq_xmm_gpr(asm, X0, HReg::RAX)?;
    punpck(asm, 64, false, X0, X0)?;
    match op {
        ImmOp::Mov => {}
        ImmOp::Orr => {
            load_v128(asm, X1, v_mem(vd))?;
            por(asm, X0, X1)?;
        }
        ImmOp::And => {
            load_v128(asm, X1, v_mem(vd))?;
            pand(asm, X0, X1)?;
        }
    }
    store_guest(asm, v_mem(vd), X0, q)
}

/// The narrow source half of a long operation, widened into `dst`: the low 64 bits of the
/// register (or the high 64 bits for an upper `2` form) sign- or zero-extended.
fn widen(
    asm: &mut Emit<'_>,
    dst: u8,
    reg: Reg,
    upper: bool,
    size: u8,
    signed: bool,
) -> Result<(), T1Error> {
    let disp = v_mem(reg) + if upper { 8 } else { 0 };
    load_v64(asm, dst, disp)?;
    pmovx(asm, size, signed, dst, dst)
}

#[allow(clippy::too_many_arguments)]
fn emit_long(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    upper: bool,
    size: u8,
    signed: bool,
    op: LongOp,
) -> Result<(), T1Error> {
    let wide = size * 2;
    let multiply = matches!(op, LongOp::MulL | LongOp::MlaL | LongOp::MlsL);
    if multiply && size == 16 {
        // pmullw/pmulh(u)w give the low and high halves of all eight 16x16 products; the
        // interleave of the selected half is the four exact 32-bit products (5-cycle multiplies
        // instead of a widening plus pmulld's 10).
        load_v128(asm, X0, v_mem(vn))?;
        load_v128(asm, X1, v_mem(vm))?;
        copy(asm, X2, X0)?;
        sse_rr(asm, P66, &[0x0F, 0xD5], X2, X1)?; // pmullw
        sse_rr(asm, P66, &[0x0F, if signed { 0xE5 } else { 0xE4 }], X0, X1)?; // pmulh(u)w
        punpck(asm, 16, upper, X2, X0)?;
        copy(asm, X0, X2)?;
    } else if multiply && size == 32 {
        // pmuldq/pmuludq read the low dword of each qword: spread the selected half there.
        let spread = if upper { 0xFA } else { 0x50 };
        let src = asm.operand(X0, v_mem(vn))?;
        super::pshufd(asm, X0, src, spread)?;
        let src = asm.operand(X1, v_mem(vm))?;
        super::pshufd(asm, X1, src, spread)?;
    } else {
        widen(asm, X1, vm, upper, size, signed)?;
        match op {
            LongOp::AddW | LongOp::SubW => load_v128(asm, X0, v_mem(vn))?,
            _ => widen(asm, X0, vn, upper, size, signed)?,
        }
    }
    match op {
        LongOp::AddL | LongOp::AddW => padd(asm, wide, X0, X1)?,
        LongOp::SubL | LongOp::SubW => psub(asm, wide, X0, X1)?,
        LongOp::MulL | LongOp::MlaL | LongOp::MlsL => {
            match size {
                8 => sse_rr(asm, P66, &[0x0F, 0xD5], X0, X1)?,
                16 => {} // already the products

                // pmuldq/pmuludq multiply the low dword of each qword, which holds the
                // extended 32-bit source.
                _ if signed => sse_rr(asm, P66, &[0x0F, 0x38, 0x28], X0, X1)?,
                _ => sse_rr(asm, P66, &[0x0F, 0xF4], X0, X1)?,
            }
            if op != LongOp::MulL
                && let Some(acc) = asm.accumulator(vd)?
            {
                if op == LongOp::MlaL {
                    padd(asm, wide, acc, X0)?;
                } else {
                    psub(asm, wide, acc, X0)?;
                }
                return Ok(());
            }
            if op != LongOp::MulL {
                load_v128(asm, X2, v_mem(vd))?;
                if op == LongOp::MlaL {
                    padd(asm, wide, X2, X0)?;
                } else {
                    psub(asm, wide, X2, X0)?;
                }
                copy(asm, X0, X2)?;
            }
        }
    }
    store_guest(asm, v_mem(vd), X0, true)
}

/// A `pshufb` control that gathers element `start + step * k` of a 16-byte source (for
/// `k = 0..count`) into the low bytes, and zeroes the rest.
fn gather_pattern(size: u8, start: usize, step: usize, count: usize) -> [u8; 16] {
    let bytes = usize::from(size / 8);
    let mut pattern = [0x80u8; 16];
    for k in 0..count {
        for b in 0..bytes {
            pattern[k * bytes + b] = ((start + step * k) * bytes + b) as u8;
        }
    }
    pattern
}

#[allow(clippy::too_many_arguments)]
fn emit_permute(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    op: PermOp,
) -> Result<(), T1Error> {
    match op {
        PermOp::Zip1 | PermOp::Zip2 => {
            load_guest(asm, X0, v_mem(vn), q)?;
            load_guest(asm, X1, v_mem(vm), q)?;
            if q {
                punpck(asm, size, op == PermOp::Zip2, X0, X1)?;
            } else {
                // The 64-bit forms interleave the low halves; ZIP2 keeps the upper result half.
                punpck(asm, size, false, X0, X1)?;
                if op == PermOp::Zip2 {
                    psrldq(asm, X0, 8)?;
                }
            }
        }
        PermOp::Uzp1 | PermOp::Uzp2 => {
            let odd = usize::from(op == PermOp::Uzp2);
            let lanes = if q { 128 } else { 64 } / usize::from(size);
            if q {
                // Gather the even (odd) elements of each source into its low half, then join.
                let pattern = gather_pattern(size, odd, 2, lanes / 2);
                let positions = const_block(asm, &[pattern])?;
                load_v128(asm, X0, v_mem(vn))?;
                load_v128(asm, X1, v_mem(vm))?;
                load_const(asm, X2, positions[0])?;
                pshufb(asm, X0, X2)?;
                pshufb(asm, X1, X2)?;
                punpck(asm, 64, false, X0, X1)?;
            } else {
                // Join the two 64-bit sources first, then gather every other element.
                let pattern = gather_pattern(size, odd, 2, lanes);
                let positions = const_block(asm, &[pattern])?;
                load_v64(asm, X0, v_mem(vn))?;
                load_v64(asm, X1, v_mem(vm))?;
                punpck(asm, 64, false, X0, X1)?;
                load_const(asm, X2, positions[0])?;
                pshufb(asm, X0, X2)?;
            }
        }
        PermOp::Trn1 | PermOp::Trn2 => {
            // TRN1 = Vn even elements in the even slots and Vm even elements in the odd slots;
            // TRN2 the same with the odd elements. Build each half with a byte shuffle and
            // merge them with a select mask.
            let bytes = usize::from(size / 8);
            let odd = usize::from(op == PermOp::Trn2);
            let mut from_n = [0x80u8; 16];
            let mut from_m = [0x80u8; 16];
            let total = if q { 16 } else { 8 };
            for i in 0..total {
                let element = i / bytes;
                let within = i % bytes;
                let pair = element / 2;
                let source = (2 * pair + odd) * bytes + within;
                if element % 2 == 0 {
                    from_n[i] = source as u8;
                } else {
                    from_m[i] = source as u8;
                }
            }
            let positions = const_block(asm, &[from_n, from_m])?;
            load_guest(asm, X0, v_mem(vn), q)?;
            load_guest(asm, X1, v_mem(vm), q)?;
            load_const(asm, X2, positions[0])?;
            load_const(asm, X3, positions[1])?;
            pshufb(asm, X0, X2)?;
            pshufb(asm, X1, X3)?;
            por(asm, X0, X1)?;
        }
    }
    store_guest(asm, v_mem(vd), X0, q)
}

#[allow(clippy::too_many_arguments)]
fn emit_pairwise(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    op: PairOp,
) -> Result<(), T1Error> {
    if q && size <= 16 && (vn != vm || op == PairOp::UMin) {
        // Combine each register with itself shifted down one lane (the pair's result lands in
        // the even lane), then pack the even lanes of both operands: `packus` narrows lanes
        // that already fit, so the pack is exact. UMIN needs no mask because the shifted-in
        // odd lane is `min(x, 0) = 0`; the others clear the odd lane first.
        let (shift_opcode, pack): (u8, &[u8]) = if size == 8 {
            (0x71, &[0x0F, 0x67])
        } else {
            (0x72, &[0x0F, 0x38, 0x2B])
        };
        let encoding: &[u8] = match op {
            PairOp::Add => {
                if size == 8 {
                    &[0x0F, 0xFC]
                } else {
                    &[0x0F, 0xFD]
                }
            }
            _ => {
                let max = matches!(op, PairOp::SMax | PairOp::UMax);
                let signed = matches!(op, PairOp::SMax | PairOp::SMin);
                minmax_enc(size, max, signed).1
            }
        };
        let masked = op != PairOp::UMin;
        let n = src_xmm(asm, X0, vn)?;
        let m = if vn == vm { n } else { src_xmm(asm, X1, vm)? };
        if masked {
            vex3(asm, &[0x0F, 0x76], X5, X5, X5)?;
            vex_shift(asm, shift_opcode, 2, X5, X5, size)?;
        }
        let pair = |asm: &mut Emit<'_>, src: u8, tmp: u8| -> Result<(), T1Error> {
            vex_shift(asm, shift_opcode, 2, tmp, src, size)?;
            vex3(asm, encoding, tmp, src, tmp)?;
            if masked {
                vex3(asm, &[0x0F, 0xDB], tmp, tmp, X5)?;
            }
            Ok(())
        };
        pair(asm, n, X2)?;
        let m_tmp = if vn == vm {
            X2
        } else {
            pair(asm, m, X3)?;
            X3
        };
        let d = dst_xmm(asm, X4, vd)?;
        vex3(asm, pack, d, X2, m_tmp)?;
        return finish_xmm(asm, vd, d);
    }
    if q && vn == vm && size != 64 {
        // `OP Vd, Vn, Vn`: each pair's result lands in the even lane after combining the
        // register with itself shifted down one lane; one shuffle gathers the even lanes into
        // both halves (the second half repeats the first, as Vm == Vn).
        let a = src_xmm(asm, X0, vn)?;
        let shift_opcode = match size {
            8 => 0x71,
            16 => 0x72,
            _ => 0x73,
        };
        super::vex_shift(asm, shift_opcode, 2, X1, a, size)?;
        let encoding: &[u8] = match op {
            PairOp::Add => match size {
                8 => &[0x0F, 0xFC],
                16 => &[0x0F, 0xFD],
                _ => &[0x0F, 0xFE],
            },
            _ => {
                let max = matches!(op, PairOp::SMax | PairOp::UMax);
                let signed = matches!(op, PairOp::SMax | PairOp::SMin);
                minmax_enc(size, max, signed).1
            }
        };
        vex3(asm, encoding, X1, a, X1)?;
        let bytes = usize::from(size / 8);
        let mut pattern = [0u8; 16];
        for (i, slot) in pattern.iter_mut().enumerate() {
            let j = i % 8;
            *slot = (2 * (j / bytes) * bytes + j % bytes) as u8;
        }
        let positions = const_block(asm, &[pattern])?;
        load_const(asm, X2, positions[0])?;
        let d = dst_xmm(asm, X0, vd)?;
        vex3(asm, &[0x0F, 0x38, 0x00], d, X1, X2)?;
        return finish_xmm(asm, vd, d);
    }
    // Even elements in X0, odd elements in X1, both laid out as [Vn pairs | Vm pairs].
    if size == 64 {
        load_v128(asm, X0, v_mem(vn))?;
        load_v128(asm, X2, v_mem(vm))?;
        copy(asm, X1, X0)?;
        punpck(asm, 64, false, X0, X2)?;
        punpck(asm, 64, true, X1, X2)?;
    } else if q {
        let lanes = 128 / usize::from(size);
        let even = gather_pattern(size, 0, 2, lanes / 2);
        let odd = gather_pattern(size, 1, 2, lanes / 2);
        let positions = const_block(asm, &[even, odd])?;
        load_v128(asm, X0, v_mem(vn))?;
        load_v128(asm, X2, v_mem(vm))?;
        copy(asm, X1, X0)?;
        copy(asm, X3, X2)?;
        load_const(asm, X4, positions[0])?;
        pshufb(asm, X0, X4)?;
        pshufb(asm, X2, X4)?;
        load_const(asm, X4, positions[1])?;
        pshufb(asm, X1, X4)?;
        pshufb(asm, X3, X4)?;
        punpck(asm, 64, false, X0, X2)?;
        punpck(asm, 64, false, X1, X3)?;
    } else {
        let lanes = 128 / usize::from(size);
        let even = gather_pattern(size, 0, 2, lanes / 2);
        let odd = gather_pattern(size, 1, 2, lanes / 2);
        let positions = const_block(asm, &[even, odd])?;
        load_v64(asm, X0, v_mem(vn))?;
        load_v64(asm, X2, v_mem(vm))?;
        punpck(asm, 64, false, X0, X2)?;
        copy(asm, X1, X0)?;
        load_const(asm, X4, positions[0])?;
        pshufb(asm, X0, X4)?;
        load_const(asm, X4, positions[1])?;
        pshufb(asm, X1, X4)?;
    }
    match op {
        PairOp::Add => padd(asm, size, X0, X1)?,
        PairOp::SMax | PairOp::UMax | PairOp::SMin | PairOp::UMin => {
            let max = matches!(op, PairOp::SMax | PairOp::UMax);
            let signed = matches!(op, PairOp::SMax | PairOp::SMin);
            let (prefix, encoding) = minmax_enc(size, max, signed);
            sse_rr(asm, prefix, encoding, X0, X1)?;
        }
    }
    store_guest(asm, v_mem(vd), X0, q)
}

#[allow(clippy::too_many_arguments)]
fn emit_compare(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    size: u8,
    op: CmpOp,
) -> Result<(), T1Error> {
    {
        let eq: &[u8] = match size {
            8 => &[0x0F, 0x74],
            16 => &[0x0F, 0x75],
            32 => &[0x0F, 0x76],
            _ => &[0x0F, 0x38, 0x29],
        };
        // The 64-bit form computes on all lanes and keeps the low half (`vmovq`).
        let result = |asm: &mut Emit<'_>, d: u8, src: u8| -> Result<(), T1Error> {
            if q {
                debug_assert!(d == src);
                Ok(())
            } else {
                vmovq_zero(asm, d, src)
            }
        };
        match op {
            CmpOp::Eq0 => {
                let a = src_xmm(asm, X0, vn)?;
                vex3(asm, &[0x0F, 0xEF], X1, X1, X1)?;
                let d = dst_xmm(asm, X2, vd)?;
                if q {
                    vex3(asm, eq, d, a, X1)?;
                } else {
                    vex3(asm, eq, X3, a, X1)?;
                    result(asm, d, X3)?;
                }
                return finish_xmm(asm, vd, d);
            }
            CmpOp::Hs if size != 64 => {
                // a >= b  <=>  max(a, b) == a
                let a = src_xmm(asm, X0, vn)?;
                let b = src_xmm(asm, X1, vm)?;
                vex3(asm, minmax_enc(size, true, false).1, X2, a, b)?;
                let d = dst_xmm(asm, X4, vd)?;
                if q {
                    vex3(asm, eq, d, a, X2)?;
                } else {
                    vex3(asm, eq, X3, a, X2)?;
                    result(asm, d, X3)?;
                }
                return finish_xmm(asm, vd, d);
            }
            CmpOp::Hi if size != 64 => {
                // a > b  <=>  !(max(b, a) == b)
                let a = src_xmm(asm, X0, vn)?;
                let b = src_xmm(asm, X1, vm)?;
                vex3(asm, minmax_enc(size, true, false).1, X2, b, a)?;
                vex3(asm, eq, X2, X2, b)?;
                vex3(asm, &[0x0F, 0x76], X3, X3, X3)?;
                let d = dst_xmm(asm, X4, vd)?;
                if q {
                    vex3(asm, &[0x0F, 0xEF], d, X2, X3)?;
                } else {
                    vex3(asm, &[0x0F, 0xEF], X3, X2, X3)?;
                    result(asm, d, X3)?;
                }
                return finish_xmm(asm, vd, d);
            }
            _ => {}
        }
    }
    load_guest(asm, X0, v_mem(vn), q)?;
    match op {
        CmpOp::Hi | CmpOp::Hs => {
            load_guest(asm, X1, v_mem(vm), q)?;
            if size == 64 {
                // Flip the sign bits and compare signed.
                let mut sign = [0u8; 16];
                sign[7] = 0x80;
                sign[15] = 0x80;
                let positions = const_block(asm, &[sign])?;
                load_const(asm, X2, positions[0])?;
                pxor(asm, X0, X2)?;
                pxor(asm, X1, X2)?;
                if op == CmpOp::Hi {
                    pcmpgt(asm, 64, X0, X1)?;
                } else {
                    // a >= b  <=>  !(b > a)
                    pcmpgt(asm, 64, X1, X0)?;
                    not(asm, X1, X2)?;
                    copy(asm, X0, X1)?;
                }
            } else {
                let (prefix, max) = minmax_enc(size, true, false);
                if op == CmpOp::Hs {
                    // a >= b  <=>  max(a, b) == a
                    copy(asm, X2, X0)?;
                    sse_rr(asm, prefix, max, X2, X1)?;
                    pcmpeq(asm, size, X0, X2)?;
                } else {
                    // a > b  <=>  !(max(b, a) == b)
                    copy(asm, X2, X1)?;
                    sse_rr(asm, prefix, max, X2, X0)?;
                    pcmpeq(asm, size, X2, X1)?;
                    not(asm, X2, X3)?;
                    copy(asm, X0, X2)?;
                }
            }
        }
        CmpOp::Ge => {
            // a >= b  <=>  !(b > a)
            load_guest(asm, X1, v_mem(vm), q)?;
            pcmpgt(asm, size, X1, X0)?;
            not(asm, X1, X2)?;
            copy(asm, X0, X1)?;
        }
        CmpOp::Tst => {
            load_guest(asm, X1, v_mem(vm), q)?;
            pand(asm, X0, X1)?;
            clear(asm, X2)?;
            pcmpeq(asm, size, X0, X2)?;
            not(asm, X0, X2)?;
        }
        CmpOp::Eq0 => {
            clear(asm, X1)?;
            pcmpeq(asm, size, X0, X1)?;
        }
        CmpOp::Gt0 => {
            clear(asm, X1)?;
            pcmpgt(asm, size, X0, X1)?;
        }
        CmpOp::Le0 => {
            clear(asm, X1)?;
            pcmpgt(asm, size, X0, X1)?;
            not(asm, X0, X1)?;
        }
        CmpOp::Lt0 => {
            clear(asm, X1)?;
            pcmpgt(asm, size, X1, X0)?;
            copy(asm, X0, X1)?;
        }
        CmpOp::Ge0 => {
            clear(asm, X1)?;
            pcmpgt(asm, size, X1, X0)?;
            not(asm, X1, X2)?;
            copy(asm, X0, X1)?;
        }
    }
    store_guest(asm, v_mem(vd), X0, q)
}

fn emit_logic(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    vm: Reg,
    q: bool,
    op: LogicOp,
) -> Result<(), T1Error> {
    if q {
        const PXOR: &[u8] = &[0x0F, 0xEF];
        const PAND: &[u8] = &[0x0F, 0xDB];
        const POR: &[u8] = &[0x0F, 0xEB];
        const PANDN: &[u8] = &[0x0F, 0xDF];
        let n = src_xmm(asm, X0, vn)?;
        let m = src_xmm(asm, X1, vm)?;
        let d = match op {
            LogicOp::Bic => {
                // n & !m
                let d = dst_xmm(asm, X2, vd)?;
                vex3(asm, PANDN, d, m, n)?;
                d
            }
            LogicOp::Orn => {
                vex3(asm, &[0x0F, 0x76], X2, X2, X2)?;
                vex3(asm, PXOR, X2, m, X2)?;
                let d = dst_xmm(asm, X3, vd)?;
                vex3(asm, POR, d, n, X2)?;
                d
            }
            LogicOp::Bsl | LogicOp::Bit | LogicOp::Bif => {
                let old = src_xmm(asm, X2, vd)?;
                match op {
                    LogicOp::Bsl => {
                        // d = m ^ ((m ^ n) & d)
                        vex3(asm, PXOR, X3, m, n)?;
                        vex3(asm, PAND, X3, X3, old)?;
                        let d = dst_xmm(asm, X4, vd)?;
                        vex3(asm, PXOR, d, X3, m)?;
                        d
                    }
                    LogicOp::Bit => {
                        // d = d ^ ((d ^ n) & m)
                        vex3(asm, PXOR, X3, old, n)?;
                        vex3(asm, PAND, X3, X3, m)?;
                        let d = dst_xmm(asm, X4, vd)?;
                        vex3(asm, PXOR, d, X3, old)?;
                        d
                    }
                    _ => {
                        // d = d ^ ((d ^ n) & !m)
                        vex3(asm, PXOR, X3, old, n)?;
                        vex3(asm, PANDN, X3, m, X3)?;
                        let d = dst_xmm(asm, X4, vd)?;
                        vex3(asm, PXOR, d, X3, old)?;
                        d
                    }
                }
            }
        };
        return finish_xmm(asm, vd, d);
    }
    load_guest(asm, X0, v_mem(vn), q)?;
    load_guest(asm, X1, v_mem(vm), q)?;
    match op {
        LogicOp::Bic => {
            // pandn: dst = !dst & src.
            pandn(asm, X1, X0)?;
            copy(asm, X0, X1)?;
        }
        LogicOp::Orn => {
            not(asm, X1, X2)?;
            por(asm, X0, X1)?;
        }
        LogicOp::Bsl | LogicOp::Bit | LogicOp::Bif => {
            load_guest(asm, X2, v_mem(vd), q)?;
            match op {
                LogicOp::Bsl => {
                    // d = m ^ ((m ^ n) & d)
                    pxor(asm, X0, X1)?;
                    pand(asm, X0, X2)?;
                    pxor(asm, X0, X1)?;
                }
                LogicOp::Bit => {
                    // d = d ^ ((d ^ n) & m)
                    pxor(asm, X0, X2)?;
                    pand(asm, X0, X1)?;
                    pxor(asm, X0, X2)?;
                }
                _ => {
                    // d = d ^ ((d ^ n) & !m)
                    pxor(asm, X0, X2)?;
                    pandn(asm, X1, X0)?;
                    pxor(asm, X1, X2)?;
                    copy(asm, X0, X1)?;
                }
            }
        }
    }
    store_guest(asm, v_mem(vd), X0, q)
}

fn emit_narrow(
    asm: &mut Emit<'_>,
    vd: Reg,
    vn: Reg,
    upper: bool,
    size: u8,
    shift: u8,
) -> Result<(), T1Error> {
    if size == 8 && !upper && shift <= 8 {
        // Byte `i` is `(word >> shift) & 0xFF`: shifting left by `8 - shift` and logically
        // right by 8 isolates those bits in a word that already fits a byte, so a pack
        // against zero narrows exactly and clears the upper half. No constant, no shuffle.
        let a = src_xmm(asm, X0, vn)?;
        let mut from = a;
        if shift != 8 {
            vex_shift(asm, 0x71, 6, X1, from, 8 - shift)?;
            from = X1;
        }
        vex_shift(asm, 0x71, 2, X1, from, 8)?;
        vex3(asm, &[0x0F, 0xEF], X2, X2, X2)?;
        let d = dst_xmm(asm, X3, vd)?;
        vex3(asm, &[0x0F, 0x67], d, X1, X2)?; // vpackuswb
        return finish_xmm(asm, vd, d);
    }
    let pattern = gather_pattern(size, 0, 2, 64 / usize::from(size));
    let positions = const_block(asm, &[pattern])?;
    load_v128(asm, X0, v_mem(vn))?;
    if shift != 0 {
        // psrlw/psrld/psrlq by the source element width.
        let opcode = match size {
            8 => 0x71,
            16 => 0x72,
            _ => 0x73,
        };
        sse_group_imm(asm, opcode, 2, X0, shift)?;
    }
    load_const(asm, X1, positions[0])?;
    pshufb(asm, X0, X1)?;
    if upper {
        // The `2` form writes the upper half and keeps the lower half of Vd.
        load_v64(asm, X1, v_mem(vd))?;
        punpck(asm, 64, false, X1, X0)?;
        store_guest(asm, v_mem(vd), X1, true)
    } else {
        store_guest(asm, v_mem(vd), X0, false)
    }
}
