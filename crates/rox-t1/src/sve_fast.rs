//! AVX2 fast paths for the hot SVE instructions at the default 256-bit vector length.
//!
//! The templates in [crate::sve] (and the helper call for everything they do not cover) serve
//! every architectural vector length with element loops that re-derive the VL on each
//! instruction. A compiled vectorised loop at the default VL (ZCR_EL1.LEN = 1, not streaming)
//! is one host `ymm` register per Z register, so each instruction here is a handful of AVX2
//! operations on `CpuState::z` behind a two-compare VL guard. Any other VL, and any runtime
//! case the fast path does not reproduce exactly, branches to the generic code (the native
//! template or the helper call), which the compiler places out of line.
//!
//! The results are T0's bit for bit:
//!
//! * every write follows the interpreter's whole-register rule: a destination T0 rebuilds from
//!   `ZReg::ZERO` (loads, unpredicated operations) gets its storage above the 32-byte VL
//!   cleared, a merging destination keeps it, and the unpredicated MOVPRFX copies all 256
//!   bytes;
//! * predicates keep one bit per byte lane, so an element's governing bit is the bit of its
//!   first byte, and a written predicate has every other bit of its 256-bit storage clear;
//! * the FP forms take the fast path only in the default FP environment with FPSR.IXC already
//!   set, and only when every active result lane is a finite normal number above the smallest
//!   normal (or an exact zero from an add/subtract): exactly the cases where the host's single
//!   rounding raises nothing but the IXC the guest has already recorded (the same rule as the
//!   NEON templates);
//! * masked loads and stores use `vpmaskmov`, which suppresses faults on inactive lanes as the
//!   architecture does; the byte/halfword and widening/narrowing forms run only when every
//!   lane is active. A fault on an active lane is then a host fault at the same access the
//!   scalar templates would make, like every other T1 load and store.
//!
//! Registers: `ymm0`-`ymm7` and `rax`, `rcx`, `rdx`, `r10`, `r11` (never the load/store base,
//! which may be `r11` only when it is the borrowed stack pointer). Each fast path ends with
//! `vzeroupper`, so the legacy-SSE templates that follow pay no transition penalty.

use alloc::vec::Vec;
use core::mem::offset_of;

use rox_a64::{
    Op, Reg, Sve2IntOp, Sve2ShiftKind, SveAddr, SveCmpKind, SveFpBinaryOp, SveFpFmaOp,
    SveLogicalImmOp, SveLogicalOp, SvePredOp, SveSize,
};
use rox_asm::{
    AluOp, Assembler, Cond as X86Cond, Label, Mem, Reg as HReg, ShiftCount, Size, VexOp, VexRm,
};
use rox_state::{CpuState, SVCR_SM, SVCR_ZA, ZA_ROW_BYTES};

use crate::T1Error;
use crate::abi::STATE;

const Z_OFF: i32 = offset_of!(CpuState, z) as i32;
const V_OFF: i32 = offset_of!(CpuState, v) as i32;
const Z_STALE_OFF: i32 = offset_of!(CpuState, z_stale) as i32;
const FFR_OFF: i32 = offset_of!(CpuState, ffr) as i32;
const ZREG_STRIDE: i32 = 256;
const P_OFF: i32 = offset_of!(CpuState, p) as i32;
const PREG_STRIDE: i32 = 32;
const ZCR_OFF: i32 = offset_of!(CpuState, zcr_el1) as i32;
const SVCR_OFF: i32 = offset_of!(CpuState, svcr) as i32;
const SVL_OFF: i32 = offset_of!(CpuState, svl_bits) as i32;
const FPCR_OFF: i32 = offset_of!(CpuState, fpcr) as i32;
const FPSR_OFF: i32 = offset_of!(CpuState, fpsr) as i32;
const NZCV_OFF: i32 = offset_of!(CpuState, nzcv) as i32;
const ZA_OFF: i32 = offset_of!(CpuState, za) as i32;
const ZA_ROW: i32 = ZA_ROW_BYTES as i32;

/// A block's 32-byte constants, placed after its code and reached RIP-relatively.
#[derive(Default)]
pub(crate) struct ConstPool {
    items: Vec<(Label, [u8; 32])>,
}

impl ConstPool {
    fn get(&mut self, asm: &mut Assembler, bytes: [u8; 32]) -> Label {
        if let Some((label, _)) = self.items.iter().find(|(_, b)| *b == bytes) {
            return *label;
        }
        let label = asm.label();
        self.items.push((label, bytes));
        label
    }

    fn splat64(&mut self, asm: &mut Assembler, value: u64) -> Label {
        let mut bytes = [0u8; 32];
        for i in 0..4 {
            bytes[i * 8..i * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        self.get(asm, bytes)
    }

    /// Emit the constants (32-byte aligned) and forget them.
    pub(crate) fn emit(&mut self, asm: &mut Assembler) -> Result<(), T1Error> {
        if self.items.is_empty() {
            return Ok(());
        }
        while !asm.len().is_multiple_of(32) {
            asm.raw(&[0xCC])?;
        }
        for (label, bytes) in core::mem::take(&mut self.items) {
            asm.bind(label)?;
            asm.raw(&bytes)?;
        }
        Ok(())
    }
}

/// The scalar-plus-scalar offset of a load or store, or the MUL VL immediate.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Offset {
    /// `[Xn, Xm, LSL #msize]`; Xm arrives in `rdx`.
    Reg,
    /// `[Xn, #imm, MUL VL]`: the signed multiplier, scaled at the specialised VL.
    Imm(i32),
}

/// The second operand of an integer compare.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CmpRhs {
    Reg(Reg),
    Imm(i8),
}

/// The second operand of an FP binary operation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FpRhs {
    Reg(Reg),
    /// The constant of the immediate forms, as element bits.
    Imm(u64),
}

/// The integer element operations of the predicated binary group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntOp {
    Add,
    Sub,
    And,
    Orr,
    Eor,
    Bic,
    Smax,
    Smin,
    Umax,
    Umin,
    Mul,
}

/// The first-fault register operations.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FfrOp {
    /// `SETFFR`.
    Set,
    /// `WRFFR Pn.B`.
    Write { pn: Reg },
    /// `RDFFR Pd.B`, `RDFFR Pd.B, Pg/Z` and `RDFFRS` (which also writes NZCV).
    Read {
        pd: Reg,
        pg: Option<Reg>,
        flags: bool,
    },
}

/// One instruction with an AVX2 fast path.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Fast {
    /// WHILELO/WHILELT/WHILELS/WHILELE; Xn in `rax`, Xm in `rdx`.
    While {
        pd: Reg,
        size: SveSize,
        unsigned: bool,
        or_equal: bool,
        is_64: bool,
    },
    /// Predicated integer binary, merging into Zdn.
    PredInt {
        zdn: Reg,
        pg: Reg,
        zm: Reg,
        size: SveSize,
        op: IntOp,
    },
    /// Unpredicated integer binary (ADD/SUB, AND/ORR/EOR/BIC).
    Unpred {
        zd: Reg,
        zn: Reg,
        zm: Reg,
        size: SveSize,
        op: IntOp,
    },
    /// AND/ORR/EOR with a replicated 64-bit immediate.
    LogicalImm { zdn: Reg, imm: u64, op: IntOp },
    /// MLA/MLS (`zdn += / -= zn * zm`) or MAD (`zdn = za + zdn * zm`), merging.
    MulAcc {
        zdn: Reg,
        pg: Reg,
        a: Reg,
        b: Reg,
        size: SveSize,
        mad: bool,
        sub: bool,
    },
    /// LSL/LSR/ASR by an immediate, unpredicated.
    ShiftImm {
        zd: Reg,
        zn: Reg,
        size: SveSize,
        shift: u8,
        kind: Sve2ShiftKind,
    },
    /// Unpredicated MOVPRFX: the whole 256-byte storage.
    Movprfx { zd: Reg, zm: Reg },
    /// CMPxx into a predicate, with PredTest flags.
    Cmp {
        pd: Reg,
        pg: Reg,
        zn: Reg,
        rhs: CmpRhs,
        size: SveSize,
        kind: SveCmpKind,
    },
    /// Contiguous LD1/ST1 (`Xn` is the base register).
    LdSt {
        zt: Reg,
        pg: Reg,
        rn: Reg,
        rm: Reg,
        msize: SveSize,
        esize: SveSize,
        offset: Offset,
        store: bool,
        signed: bool,
        /// `LDFF1*`: a first-fault load. The fast path only runs when the whole vector lies
        /// in one page, where no element after the first can fault on its own.
        first_fault: bool,
    },
    /// SETFFR, WRFFR and RDFFR/RDFFRS: the first-fault register as a predicate.
    Ffr(FfrOp),
    /// Predicated FADD/FSUB/FMUL/FDIV (register or constant operand), merging.
    FpBin {
        zdn: Reg,
        pg: Reg,
        rhs: FpRhs,
        size: SveSize,
        op: SveFpBinaryOp,
        reversed: bool,
    },
    /// Predicated FMLA/FMLS/FMAD/FMSB, merging.
    FpFma {
        zdn: Reg,
        pg: Reg,
        zm: Reg,
        za: Reg,
        size: SveSize,
        op: SveFpFmaOp,
    },
    /// SMOPA/SMOPS `ZAda.D, Pn/M, Pm/M, Zn.H, Zm.H` (signed 16-bit sources, 64-bit tile),
    /// over T0's fixed 64-byte streaming square.
    Mopa {
        zad: u8,
        zn: Reg,
        zm: Reg,
        pn: Reg,
        pm: Reg,
        sub: bool,
    },
    /// SEL (and MOV Zd.T, Pg/M, Zm.T via `zn == zdn`).
    Sel {
        zd: Reg,
        pg: Reg,
        zn: Reg,
        zm: Reg,
        size: SveSize,
        /// `MOV Zd.T, Pg/M, Zm.T`: Zd is the inactive source and keeps its storage tail.
        merge: bool,
    },
}

/// The fast path for `op`, if it has one.
pub(crate) fn plan(op: &Op) -> Option<Fast> {
    Some(match *op {
        Op::SveWhile {
            pd,
            size,
            unsigned,
            or_equal,
            less: true,
            is_64,
            ..
        } => Fast::While {
            pd,
            size,
            unsigned,
            or_equal,
            is_64,
        },
        Op::SvePredicate {
            zdn,
            pg,
            zm,
            size,
            op,
        } => Fast::PredInt {
            zdn,
            pg,
            zm,
            size,
            op: match op {
                SvePredOp::Add => IntOp::Add,
                SvePredOp::Sub => IntOp::Sub,
                SvePredOp::And => IntOp::And,
                SvePredOp::Orr => IntOp::Orr,
                SvePredOp::Eor => IntOp::Eor,
            },
        },
        Op::Sve2PredBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let op = match op {
                Sve2IntOp::Smax => IntOp::Smax,
                Sve2IntOp::Smin => IntOp::Smin,
                Sve2IntOp::Umax => IntOp::Umax,
                Sve2IntOp::Umin => IntOp::Umin,
                Sve2IntOp::Mul => IntOp::Mul,
                _ => return None,
            };
            // AVX2 has no 64-bit minimum/maximum or multiply, and no byte multiply.
            if size == SveSize::D || (op == IntOp::Mul && size == SveSize::B) {
                return None;
            }
            Fast::PredInt {
                zdn,
                pg,
                zm,
                size,
                op,
            }
        }
        Op::SveArith {
            zd,
            zn,
            zm,
            size,
            sub,
        } => Fast::Unpred {
            zd,
            zn,
            zm,
            size,
            op: if sub { IntOp::Sub } else { IntOp::Add },
        },
        Op::SveLogical { zd, zn, zm, op } => Fast::Unpred {
            zd,
            zn,
            zm,
            size: SveSize::D,
            op: match op {
                SveLogicalOp::And => IntOp::And,
                SveLogicalOp::Orr => IntOp::Orr,
                SveLogicalOp::Eor => IntOp::Eor,
                SveLogicalOp::Bic => IntOp::Bic,
            },
        },
        Op::SveLogicalImm { zdn, imm, op, .. } => Fast::LogicalImm {
            zdn,
            imm,
            op: match op {
                SveLogicalImmOp::And => IntOp::And,
                SveLogicalImmOp::Orr => IntOp::Orr,
                SveLogicalImmOp::Eor => IntOp::Eor,
            },
        },
        Op::Sve2Mla {
            zdn,
            pg,
            zn,
            zm,
            size,
            sub,
        } if matches!(size, SveSize::H | SveSize::S) => Fast::MulAcc {
            zdn,
            pg,
            a: zn,
            b: zm,
            size,
            mad: false,
            sub,
        },
        Op::Sve2Mad {
            zdn,
            pg,
            zm,
            za,
            size,
        } if matches!(size, SveSize::H | SveSize::S) => Fast::MulAcc {
            zdn,
            pg,
            a: za,
            b: zm,
            size,
            mad: true,
            sub: false,
        },
        Op::Sve2ShiftImm {
            zd,
            zn,
            size,
            shift,
            kind,
        } if size != SveSize::B && !(size == SveSize::D && kind == Sve2ShiftKind::Asr) => {
            Fast::ShiftImm {
                zd,
                zn,
                size,
                shift,
                kind,
            }
        }
        Op::SveMovprfx { zdn, zm } => Fast::Movprfx { zd: zdn, zm },
        Op::SveCmp {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        } if matches!(kind, SveCmpKind::Eq | SveCmpKind::Gt | SveCmpKind::Ge) => Fast::Cmp {
            pd,
            pg,
            zn,
            rhs: CmpRhs::Reg(zm),
            size,
            kind,
        },
        Op::SveCmpImm {
            pd,
            pg,
            zn,
            imm,
            size,
            kind,
        } => Fast::Cmp {
            pd,
            pg,
            zn,
            rhs: CmpRhs::Imm(imm),
            size,
            kind,
        },
        Op::SveLdSt {
            zt,
            pg,
            rn,
            msize,
            esize,
            addr,
            store,
            signed,
        } => {
            if msize.bytes() > esize.bytes() || (store && signed) {
                return None;
            }
            let narrow = esize.log2_bytes() - msize.log2_bytes();
            // Widening loads and narrowing stores: one halving step, or bytes to words.
            if store && narrow > 1 {
                return None;
            }
            let (rm, offset) = match addr {
                SveAddr::Scalar { rm } => (rm, Offset::Reg),
                SveAddr::MulVl(imm) => (31, Offset::Imm(i32::from(imm))),
            };
            Fast::LdSt {
                zt,
                pg,
                rn,
                rm,
                msize,
                esize,
                offset,
                store,
                signed,
                first_fault: false,
            }
        }
        // LDFF1B/H/W/D at the element's own width (the string routines' form).
        Op::SveLdFf {
            zt,
            pg,
            rn,
            rm,
            msize,
            esize,
            first_fault: true,
            ..
        } if msize == esize => Fast::LdSt {
            zt,
            pg,
            rn,
            rm,
            msize,
            esize,
            offset: Offset::Reg,
            store: false,
            signed: false,
            first_fault: true,
        },
        Op::SveSetffr => Fast::Ffr(FfrOp::Set),
        Op::SveWrffr { pn } => Fast::Ffr(FfrOp::Write { pn }),
        Op::SveRdffr { pd } => Fast::Ffr(FfrOp::Read {
            pd,
            pg: None,
            flags: false,
        }),
        Op::SveRdffrPred { pd, pg } => Fast::Ffr(FfrOp::Read {
            pd,
            pg: Some(pg),
            flags: false,
        }),
        Op::SveRdffrs { pd, pg } => Fast::Ffr(FfrOp::Read {
            pd,
            pg: Some(pg),
            flags: true,
        }),
        Op::SveFpBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } if fp_size(size)
            && matches!(
                op,
                SveFpBinaryOp::Add | SveFpBinaryOp::Sub | SveFpBinaryOp::Mul | SveFpBinaryOp::Div
            ) =>
        {
            Fast::FpBin {
                zdn,
                pg,
                rhs: FpRhs::Reg(zm),
                size,
                op,
                reversed: false,
            }
        }
        Op::SveFpArithImm {
            zdn,
            pg,
            size,
            op,
            reversed,
            one,
        } if fp_size(size)
            && matches!(
                op,
                SveFpBinaryOp::Add | SveFpBinaryOp::Sub | SveFpBinaryOp::Mul
            ) =>
        {
            let value = op.imm_constant(one);
            let bits = if size == SveSize::D {
                value.to_bits()
            } else {
                u64::from((value as f32).to_bits())
            };
            Fast::FpBin {
                zdn,
                pg,
                rhs: FpRhs::Imm(bits),
                size,
                op,
                reversed,
            }
        }
        Op::SveFpFma {
            zdn,
            pg,
            zm,
            za,
            size,
            op,
        } if fp_size(size)
            && matches!(
                op,
                SveFpFmaOp::Mla | SveFpFmaOp::Mls | SveFpFmaOp::Mad | SveFpFmaOp::Msb
            ) =>
        {
            Fast::FpFma {
                zdn,
                pg,
                zm,
                za,
                size,
                op,
            }
        }
        Op::SveSel {
            zdn,
            pg,
            zn,
            zm,
            size,
        } => Fast::Sel {
            zd: zdn,
            pg,
            zn,
            zm,
            size,
            merge: false,
        },
        Op::SveMovPred { zdn, pg, zm, size } => Fast::Sel {
            zd: zdn,
            pg,
            zn: zm,
            zm: zdn,
            size,
            merge: true,
        },
        Op::SmeOuterInt {
            size: SveSize::H,
            zad,
            zn,
            zm,
            pn,
            pm,
            unsigned_n: false,
            unsigned_m: false,
            sub,
        } => Fast::Mopa {
            zad,
            zn,
            zm,
            pn,
            pm,
            sub,
        },
        _ => return None,
    })
}

const fn fp_size(size: SveSize) -> bool {
    matches!(size, SveSize::S | SveSize::D)
}

impl Fast {
    /// The guest register whose host copy the template needs as a memory base.
    pub(crate) const fn base_register(self) -> Option<Reg> {
        match self {
            Fast::LdSt { rn, .. } => Some(rn),
            _ => None,
        }
    }

    /// General-register inputs the compiler loads first: (host register, guest register,
    /// 64-bit).
    pub(crate) fn gpr_inputs(self, op: &Op) -> [(HReg, Reg, bool); 2] {
        const NONE: (HReg, Reg, bool) = (HReg::RAX, 255, false);
        match (self, *op) {
            (Fast::While { is_64, .. }, Op::SveWhile { rn, rm, .. }) => {
                [(HReg::RAX, rn, is_64), (HReg::RDX, rm, is_64)]
            }
            (
                Fast::LdSt {
                    rm,
                    offset: Offset::Reg,
                    ..
                },
                _,
            ) => [(HReg::RDX, rm, true), NONE],
            _ => [NONE, NONE],
        }
    }

    /// The Z register the instruction writes.
    pub(crate) const fn writes_z(self) -> Option<Reg> {
        match self {
            Fast::PredInt { zdn, .. }
            | Fast::LogicalImm { zdn, .. }
            | Fast::MulAcc { zdn, .. }
            | Fast::FpBin { zdn, .. }
            | Fast::FpFma { zdn, .. } => Some(zdn),
            Fast::Unpred { zd, .. }
            | Fast::ShiftImm { zd, .. }
            | Fast::Movprfx { zd, .. }
            | Fast::Sel { zd, .. } => Some(zd),
            Fast::LdSt {
                zt, store: false, ..
            } => Some(zt),
            _ => None,
        }
    }

    /// The Z registers (bit n = Zn) whose stored value the fast path reads, a merging or
    /// otherwise partially written destination included: they must be current in
    /// `CpuState::z` before it runs.
    pub(crate) const fn z_reads(self) -> u32 {
        const fn bit(reg: Reg) -> u32 {
            1 << reg
        }
        match self {
            Fast::While { .. } | Fast::Ffr(_) => 0,
            Fast::PredInt { zdn, zm, .. } => bit(zdn) | bit(zm),
            Fast::Unpred { zd, zn, zm, .. } => bit(zd) | bit(zn) | bit(zm),
            Fast::LogicalImm { zdn, .. } => bit(zdn),
            Fast::MulAcc { zdn, a, b, .. } => bit(zdn) | bit(a) | bit(b),
            Fast::ShiftImm { zd, zn, .. } => bit(zd) | bit(zn),
            Fast::Movprfx { zd, zm } => bit(zd) | bit(zm),
            Fast::Cmp { zn, rhs, .. } => {
                bit(zn)
                    | match rhs {
                        CmpRhs::Reg(zm) => bit(zm),
                        CmpRhs::Imm(_) => 0,
                    }
            }
            Fast::LdSt { zt, store, .. } => {
                if store {
                    bit(zt)
                } else {
                    0
                }
            }
            Fast::FpBin { zdn, rhs, .. } => {
                bit(zdn)
                    | match rhs {
                        FpRhs::Reg(zm) => bit(zm),
                        FpRhs::Imm(_) => 0,
                    }
            }
            Fast::FpFma { zdn, zm, za, .. } => bit(zdn) | bit(zm) | bit(za),
            Fast::Mopa { zn, zm, .. } => bit(zn) | bit(zm),
            Fast::Sel { zd, zn, zm, .. } => bit(zd) | bit(zn) | bit(zm),
        }
    }

    /// The Z register a load rewrites whole (every active lane, zeros elsewhere and above the
    /// VL) without reading it: its lazy-alias mark is simply cleared.
    pub(crate) const fn z_loaded(self) -> Option<Reg> {
        match self {
            Fast::LdSt {
                zt, store: false, ..
            } => Some(zt),
            _ => None,
        }
    }

    /// The fast path does not depend on the vector length (the SME outer product works on
    /// T0's fixed square).
    pub(crate) const fn vl_independent(self) -> bool {
        matches!(self, Fast::Mopa { .. })
    }

    /// The instruction writes PSTATE.NZCV (into `CpuState::nzcv`, on both paths).
    pub(crate) const fn writes_nzcv(self) -> bool {
        matches!(
            self,
            Fast::While { .. } | Fast::Cmp { .. } | Fast::Ffr(FfrOp::Read { flags: true, .. })
        )
    }

    /// The generic path is a memory helper when there is no native template.
    pub(crate) const fn touches_memory(self) -> bool {
        matches!(self, Fast::LdSt { .. })
    }
}

// ---------------------------------------------------------------- encoding

/// One VEX operation (the width comes from the [W] it is emitted for).
#[derive(Clone, Copy)]
struct V {
    pp: u8,
    map: u8,
    w: bool,
    op: u8,
}

const fn v(pp: u8, map: u8, op: u8) -> V {
    V {
        pp,
        map,
        w: false,
        op,
    }
}

const fn vw(pp: u8, map: u8, op: u8) -> V {
    V {
        pp,
        map,
        w: true,
        op,
    }
}

impl V {
    fn op(self, l: bool) -> VexOp {
        VexOp {
            pp: self.pp,
            map: self.map,
            w: self.w,
            l,
            opcode: self.op,
        }
    }
}

const VMOVDQU_LOAD: V = v(2, 1, 0x6F);
const VMOVDQU_STORE: V = v(2, 1, 0x7F);
const VPAND: V = v(1, 1, 0xDB);
const VPANDN: V = v(1, 1, 0xDF);
const VPOR: V = v(1, 1, 0xEB);
const VPXOR: V = v(1, 1, 0xEF);
const VPSHUFB: V = v(1, 2, 0x00);
const VPCMPEQB: V = v(1, 1, 0x74);
const VPBROADCASTD: V = v(1, 2, 0x58);
const VPBLENDVB: V = v(1, 3, 0x4C);
const VPMOVMSKB: V = v(1, 1, 0xD7);
const VPTEST: V = v(1, 2, 0x17);
const VPERMQ: V = vw(1, 3, 0x00);
const VMOVQ_FROM_GPR: V = vw(1, 1, 0x6E);
const VMOVQ_STORE: V = v(1, 1, 0xD6);

/// The vector length a fast path is specialised for: one `xmm` (16 bytes), one `ymm` (32) or
/// two `ymm` chunks (64), in streaming mode or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FastVl {
    bytes: i32,
    streaming: bool,
}

impl FastVl {
    /// The specialisation for the effective vector length of `state`, if it has one.
    pub(crate) fn of(state: &CpuState) -> Option<FastVl> {
        let bytes = state.vl_bytes() as i32;
        matches!(bytes, 16 | 32 | 64).then_some(FastVl {
            bytes,
            streaming: state.svcr & SVCR_SM != 0,
        })
    }
}

/// The width one chunk is emitted at, and the chunk count.
#[derive(Clone, Copy)]
struct W {
    l: bool,
    chunks: i32,
    vl: i32,
    /// The 128-bit form over the V register file (see [narrow]): a Z register is read from
    /// `CpuState::v`, written to `CpuState::v` and the low 128 bits of `CpuState::z`, and a
    /// write that clears the storage above the VL marks `CpuState::z_stale` instead.
    narrow: bool,
}

/// Whether `fast` at vector length `vl` can run over the V register file under the lazy V/Z
/// alias, with no `CpuState::z_stale` check in front of it.
///
/// At 128 bits a Z register's live part is exactly its V register, which translated NEON code
/// keeps current in `CpuState::v` (and only there). So the fast path reads V, a merging write
/// stores V and the low half of Z (a pending stale mark stays pending, an unmarked register
/// stays consistent), and a whole-register write additionally marks the register stale, which
/// is the lazy form of clearing the 240 bytes above the VL. The two paths that walk the Z
/// storage directly keep the check.
pub(crate) fn narrow(fast: Fast, vl: Option<FastVl>) -> bool {
    matches!(vl, Some(FastVl { bytes: 16, .. }))
        && !matches!(fast, Fast::Movprfx { .. } | Fast::Mopa { .. })
}

impl W {
    fn of(vl: FastVl, narrow: bool) -> W {
        W {
            l: vl.bytes >= 32,
            chunks: (vl.bytes / 32).max(1),
            vl: vl.bytes,
            narrow,
        }
    }

    /// Bytes per chunk.
    const fn cb(self) -> i32 {
        if self.l { 32 } else { 16 }
    }

    /// `op dst, src1, src2` at the chunk width.
    fn y(
        self,
        asm: &mut Assembler,
        op: V,
        dst: u8,
        src1: u8,
        src2: VexRm<'_>,
    ) -> Result<(), T1Error> {
        asm.vex(op.op(self.l), dst, src1, src2, None)?;
        Ok(())
    }

    fn yi(
        self,
        asm: &mut Assembler,
        op: V,
        reg: u8,
        vvvv: u8,
        rm: VexRm<'_>,
        imm: u8,
    ) -> Result<(), T1Error> {
        asm.vex(op.op(self.l), reg, vvvv, rm, Some(imm))?;
        Ok(())
    }

    /// Chunk `k` of Z register `z`.
    fn zmem(self, z: Reg, k: i32) -> Mem {
        if self.narrow {
            debug_assert_eq!(k, 0);
            return Mem::base_disp(STATE, V_OFF + i32::from(z) * 16);
        }
        Mem::base_disp(STATE, Z_OFF + i32::from(z) * ZREG_STRIDE + k * self.cb())
    }

    fn load_z(self, asm: &mut Assembler, dst: u8, z: Reg, k: i32) -> Result<(), T1Error> {
        self.y(asm, VMOVDQU_LOAD, dst, 0, VexRm::Mem(&self.zmem(z, k)))
    }

    fn store_z(self, asm: &mut Assembler, z: Reg, k: i32, src: u8) -> Result<(), T1Error> {
        if self.narrow {
            let low = Mem::base_disp(STATE, Z_OFF + i32::from(z) * ZREG_STRIDE);
            self.y(asm, VMOVDQU_STORE, src, 0, VexRm::Mem(&low))?;
        }
        self.y(asm, VMOVDQU_STORE, src, 0, VexRm::Mem(&self.zmem(z, k)))
    }

    /// Clear the Z storage above the VL (uses ymm7).
    fn zero_tail(self, asm: &mut Assembler, z: Reg) -> Result<(), T1Error> {
        if self.narrow {
            asm.mov_mi(
                &Mem::base_disp(STATE, Z_STALE_OFF + i32::from(z)),
                1,
                Size::B8,
            )?;
            return Ok(());
        }
        asm.vex(VPXOR.op(true), 7, 7, VexRm::Reg(7), None)?;
        let mut pos = self.vl;
        while pos < ZREG_STRIDE {
            let mem = Mem::base_disp(STATE, Z_OFF + i32::from(z) * ZREG_STRIDE + pos);
            let l = pos % 32 == 0;
            asm.vex(VMOVDQU_STORE.op(l), 7, 0, VexRm::Mem(&mem), None)?;
            pos += if l { 32 } else { 16 };
        }
        Ok(())
    }

    /// The predicate bits of the live VL that govern elements of `size`.
    fn pattern(self, size: SveSize) -> u64 {
        let pattern = match size {
            SveSize::B => u64::MAX,
            SveSize::H => 0x5555_5555_5555_5555,
            SveSize::S => 0x1111_1111_1111_1111,
            SveSize::D => 0x0101_0101_0101_0101,
        };
        if self.vl >= 64 {
            pattern
        } else {
            pattern & ((1u64 << self.vl) - 1)
        }
    }

    /// Expand chunk `k` of predicate `pg` into a lane mask in register `dst`.
    fn pred_mask(
        self,
        asm: &mut Assembler,
        pool: &mut ConstPool,
        pg: Reg,
        size: SveSize,
        k: i32,
        dst: u8,
    ) -> Result<(), T1Error> {
        let esize = size.bytes() as usize;
        let mut ctl = [0u8; 32];
        let mut bits = [0u8; 32];
        for b in 0..32 {
            let first = b / esize * esize;
            ctl[b] = (first / 8) as u8;
            bits[b] = 1 << (first % 8);
        }
        let ctl = pool.get(asm, ctl);
        let bits = pool.get(asm, bits);
        // The chunk's predicate bits: 32 per ymm chunk (one dword), 16 for the xmm form.
        let mem = Mem::base_disp(STATE, P_OFF + i32::from(pg) * PREG_STRIDE + k * 4);
        self.y(asm, VPBROADCASTD, dst, 0, VexRm::Mem(&mem))?;
        self.y(asm, VPSHUFB, dst, dst, VexRm::Label(ctl))?;
        self.y(asm, VPAND, dst, dst, VexRm::Label(bits))?;
        self.y(asm, VPCMPEQB, dst, dst, VexRm::Label(bits))
    }

    /// Jump to `generic` unless every element of `size` in the VL is active in `pg`.
    fn all_active(
        self,
        asm: &mut Assembler,
        pg: Reg,
        size: SveSize,
        generic: Label,
    ) -> Result<(), T1Error> {
        // r10, not r11: r11 may be the load/store base (a guest register without a home).
        asm.mov_ri(HReg::R10, self.pattern(size) as i64)?;
        asm.mov_rm(HReg::RAX, &pmem(pg))?;
        asm.alu_rr(AluOp::And, HReg::RAX, HReg::R10)?;
        asm.cmp_rr(HReg::RAX, HReg::R10)?;
        asm.jcc(X86Cond::Ne, generic)?;
        Ok(())
    }

    /// `dst = mask ? new : old` (vpblendvb).
    fn blend(
        self,
        asm: &mut Assembler,
        dst: u8,
        old: u8,
        new: u8,
        mask: u8,
    ) -> Result<(), T1Error> {
        self.yi(asm, VPBLENDVB, dst, old, VexRm::Reg(new), mask << 4)
    }

    /// `dst = a op b` with `a` in a register and `b` in memory/register.
    fn apply(
        self,
        asm: &mut Assembler,
        op: IntOp,
        size: SveSize,
        dst: u8,
        a: u8,
        b: VexRm<'_>,
    ) -> Result<(), T1Error> {
        let (inst, swap) = int_op(op, size);
        if swap {
            // vpandn computes !src1 & src2: put b in a register first.
            match b {
                VexRm::Reg(r) => self.y(asm, inst, dst, r, VexRm::Reg(a)),
                other => {
                    self.y(asm, VMOVDQU_LOAD, 6, 0, other)?;
                    self.y(asm, inst, dst, 6, VexRm::Reg(a))
                }
            }
        } else {
            self.y(asm, inst, dst, a, b)
        }
    }
}

fn pmem(p: Reg) -> Mem {
    Mem::base_disp(STATE, P_OFF + i32::from(p) * PREG_STRIDE)
}

/// Jump to `generic` unless the effective vector length is the one `vl` was taken from.
fn guard(asm: &mut Assembler, vl: FastVl, generic: Label) -> Result<(), T1Error> {
    asm.test_mi(
        &Mem::base_disp(STATE, SVCR_OFF),
        i64::from(SVCR_SM),
        Size::D32,
    )?;
    if vl.streaming {
        asm.jcc(X86Cond::E, generic)?;
        asm.alu_mi(
            AluOp::Cmp,
            &Mem::base_disp(STATE, SVL_OFF),
            i64::from(vl.bytes * 8),
            Size::D32,
        )?;
    } else {
        asm.jcc(X86Cond::Ne, generic)?;
        asm.alu_mi(
            AluOp::Cmp,
            &Mem::base_disp(STATE, ZCR_OFF),
            i64::from(vl.bytes / 16 - 1),
            Size::D32,
        )?;
    }
    asm.jcc(X86Cond::Ne, generic)?;
    Ok(())
}

/// Store a predicate held in `rax` (bits 0..63) and clear the rest of its storage.
fn store_pred(asm: &mut Assembler, pd: Reg) -> Result<(), T1Error> {
    store_pred_at(asm, P_OFF + i32::from(pd) * PREG_STRIDE)
}

/// [store_pred] for the 32 bytes of predicate storage at `CpuState` offset `disp`.
fn store_pred_at(asm: &mut Assembler, disp: i32) -> Result<(), T1Error> {
    // vmovq xmm0, rax clears the rest of ymm0.
    asm.vex(VMOVQ_FROM_GPR.op(false), 0, 0, VexRm::Reg(0), None)?;
    asm.vex(
        VMOVDQU_STORE.op(true),
        0,
        0,
        VexRm::Mem(&Mem::base_disp(STATE, disp)),
        None,
    )?;
    Ok(())
}

/// `rax` = the predicate bits of the live VL at `CpuState` offset `disp` (the rest zero).
fn load_pred_bits(asm: &mut Assembler, w: W, disp: i32) -> Result<(), T1Error> {
    let mem = Mem::base_disp(STATE, disp);
    match w.vl {
        16 => asm.movzx_rm(HReg::EAX, &mem, Size::W16)?,
        32 => asm.mov_rm(HReg::EAX, &mem)?,
        _ => asm.mov_rm(HReg::RAX, &mem)?,
    }
    Ok(())
}

/// `rax` = FFR through the live VL.
fn load_ffr(asm: &mut Assembler, w: W) -> Result<(), T1Error> {
    load_pred_bits(asm, w, FFR_OFF)
}

/// SETFFR, WRFFR and RDFFR/RDFFRS. Predicates keep one bit per byte lane and a written one
/// has every bit above the live VL clear, which is what T0's accessors do.
fn emit_ffr(asm: &mut Assembler, w: W, op: FfrOp) -> Result<(), T1Error> {
    match op {
        FfrOp::Set => {
            asm.mov_ri(HReg::RAX, w.pattern(SveSize::B) as i64)?;
            store_pred_at(asm, FFR_OFF)
        }
        FfrOp::Write { pn } => {
            load_pred_bits(asm, w, P_OFF + i32::from(pn) * PREG_STRIDE)?;
            store_pred_at(asm, FFR_OFF)
        }
        FfrOp::Read { pd, pg, flags } => {
            let Some(pg) = pg else {
                load_ffr(asm, w)?;
                return store_pred(asm, pd);
            };
            // rcx = the governing bits, rax = the result.
            load_pred_bits(asm, w, P_OFF + i32::from(pg) * PREG_STRIDE)?;
            asm.mov_rr(HReg::RCX, HReg::RAX)?;
            load_ffr(asm, w)?;
            asm.alu_rr(AluOp::And, HReg::RAX, HReg::RCX)?;
            if flags {
                pred_test_and_store(asm, pd)
            } else {
                store_pred(asm, pd)
            }
        }
    }
}

/// The integer operation of `op` at `size`, as (instruction, swap operands).
fn int_op(op: IntOp, size: SveSize) -> (V, bool) {
    let s = size as usize;
    let pick = |ops: [V; 4]| ops[s];
    match op {
        IntOp::Add => (
            pick([v(1, 1, 0xFC), v(1, 1, 0xFD), v(1, 1, 0xFE), v(1, 1, 0xD4)]),
            false,
        ),
        IntOp::Sub => (
            pick([v(1, 1, 0xF8), v(1, 1, 0xF9), v(1, 1, 0xFA), v(1, 1, 0xFB)]),
            false,
        ),
        IntOp::And => (VPAND, false),
        IntOp::Orr => (VPOR, false),
        IntOp::Eor => (VPXOR, false),
        // a & !b is vpandn(b, a).
        IntOp::Bic => (VPANDN, true),
        IntOp::Smax => (
            pick([v(1, 2, 0x3C), v(1, 1, 0xEE), v(1, 2, 0x3D), v(1, 2, 0x3D)]),
            false,
        ),
        IntOp::Smin => (
            pick([v(1, 2, 0x38), v(1, 1, 0xEA), v(1, 2, 0x39), v(1, 2, 0x39)]),
            false,
        ),
        IntOp::Umax => (
            pick([v(1, 1, 0xDE), v(1, 2, 0x3E), v(1, 2, 0x3F), v(1, 2, 0x3F)]),
            false,
        ),
        IntOp::Umin => (
            pick([v(1, 1, 0xDA), v(1, 2, 0x3A), v(1, 2, 0x3B), v(1, 2, 0x3B)]),
            false,
        ),
        IntOp::Mul => (
            pick([v(1, 1, 0xD5), v(1, 1, 0xD5), v(1, 2, 0x40), v(1, 2, 0x40)]),
            false,
        ),
    }
}

/// Store the ARM-form NZCV image in `r11d` (N bit 31, Z 30, C 29, V 28) to `CpuState::nzcv`.
///
/// The only place the fast paths write the flags: a change of the generated code's NZCV
/// representation is confined to this function. While generated code runs T1 keeps
/// `CpuState::nzcv` in host form ([`crate::abi::nzcv_to_host`]), so the image is converted here
/// exactly as [`crate::compiler::emit_nzcv_store_arm_as_host`] does, but in `r11d` (which is
/// dead afterwards) so the callers' `rax` (predicate bits, counts) survives.
fn store_nzcv(asm: &mut Assembler) -> Result<(), T1Error> {
    let r11 = HReg::R11.with_size(Size::D32);
    asm.shift_r(rox_asm::ShiftOp::Shr, r11, ShiftCount::Imm(28))?;
    asm.imul_rri(r11, r11, i64::from(crate::abi::HOST_SPREAD))?;
    asm.and_ri(r11, i64::from(crate::abi::HOST_BITS))?;
    asm.xor_ri(r11, i64::from(crate::abi::HOST_CARRY))?;
    asm.mov_mr(&Mem::base_disp(STATE, NZCV_OFF), r11)?;
    Ok(())
}

fn vzeroupper(asm: &mut Assembler) -> Result<(), T1Error> {
    asm.vzeroupper()?;
    Ok(())
}

// ---------------------------------------------------------------- templates

/// Emit the fast path for the vector length `vl` (`None`: only the VL-independent SME outer
/// product has one). It falls through on success and jumps to `generic` otherwise.
pub(crate) fn emit(
    asm: &mut Assembler,
    pool: &mut ConstPool,
    fast: Fast,
    vl: Option<FastVl>,
    generic: Label,
    base: HReg,
    narrow: bool,
) -> Result<(), T1Error> {
    if let Fast::Mopa {
        zad,
        zn,
        zm,
        pn,
        pm,
        sub,
    } = fast
    {
        emit_mopa(asm, pool, zad, zn, zm, pn, pm, sub, generic)?;
        return vzeroupper(asm);
    }
    let Some(vl) = vl else {
        asm.jmp(generic)?;
        return Ok(());
    };
    guard(asm, vl, generic)?;
    let w = W::of(vl, narrow);
    match fast {
        Fast::While {
            pd,
            size,
            unsigned,
            or_equal,
            is_64,
        } => emit_while(asm, w, pd, size, unsigned, or_equal, is_64)?,
        Fast::PredInt {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            for k in 0..w.chunks {
                w.pred_mask(asm, pool, pg, size, k, 0)?;
                w.load_z(asm, 1, zdn, k)?;
                w.apply(asm, op, size, 2, 1, VexRm::Mem(&w.zmem(zm, k)))?;
                w.blend(asm, 1, 1, 2, 0)?;
                w.store_z(asm, zdn, k, 1)?;
            }
        }
        Fast::Unpred {
            zd,
            zn,
            zm,
            size,
            op,
        } => {
            for k in 0..w.chunks {
                w.load_z(asm, 1, zn, k)?;
                w.apply(asm, op, size, 1, 1, VexRm::Mem(&w.zmem(zm, k)))?;
                w.store_z(asm, zd, k, 1)?;
            }
            w.zero_tail(asm, zd)?;
        }
        Fast::LogicalImm { zdn, imm, op } => {
            let konst = pool.splat64(asm, imm);
            for k in 0..w.chunks {
                w.load_z(asm, 1, zdn, k)?;
                w.apply(asm, op, SveSize::D, 1, 1, VexRm::Label(konst))?;
                w.store_z(asm, zdn, k, 1)?;
            }
            w.zero_tail(asm, zdn)?;
        }
        Fast::MulAcc {
            zdn,
            pg,
            a,
            b,
            size,
            mad,
            sub,
        } => {
            for k in 0..w.chunks {
                w.pred_mask(asm, pool, pg, size, k, 0)?;
                w.load_z(asm, 1, zdn, k)?;
                if mad {
                    // zdn = za + zdn * zm
                    w.apply(asm, IntOp::Mul, size, 2, 1, VexRm::Mem(&w.zmem(b, k)))?;
                    w.apply(asm, IntOp::Add, size, 2, 2, VexRm::Mem(&w.zmem(a, k)))?;
                } else {
                    // zdn = zdn +/- zn * zm
                    w.load_z(asm, 3, a, k)?;
                    w.apply(asm, IntOp::Mul, size, 3, 3, VexRm::Mem(&w.zmem(b, k)))?;
                    let acc = if sub { IntOp::Sub } else { IntOp::Add };
                    w.apply(asm, acc, size, 2, 1, VexRm::Reg(3))?;
                }
                w.blend(asm, 1, 1, 2, 0)?;
                w.store_z(asm, zdn, k, 1)?;
            }
        }
        Fast::ShiftImm {
            zd,
            zn,
            size,
            shift,
            kind,
        } => {
            let opcode = match size {
                SveSize::H => 0x71,
                SveSize::S => 0x72,
                _ => 0x73,
            };
            let ext = match kind {
                Sve2ShiftKind::Lsl => 6,
                Sve2ShiftKind::Lsr => 2,
                Sve2ShiftKind::Asr => 4,
            };
            for k in 0..w.chunks {
                w.load_z(asm, 1, zn, k)?;
                w.yi(asm, v(1, 1, opcode), ext, 1, VexRm::Reg(1), shift)?;
                w.store_z(asm, zd, k, 1)?;
            }
            w.zero_tail(asm, zd)?;
        }
        Fast::Movprfx { zd, zm } => {
            if zd != zm {
                for k in 0..(ZREG_STRIDE / 32) {
                    let src = Mem::base_disp(STATE, Z_OFF + i32::from(zm) * ZREG_STRIDE + k * 32);
                    let dst = Mem::base_disp(STATE, Z_OFF + i32::from(zd) * ZREG_STRIDE + k * 32);
                    asm.vex(VMOVDQU_LOAD.op(true), 1, 0, VexRm::Mem(&src), None)?;
                    asm.vex(VMOVDQU_STORE.op(true), 1, 0, VexRm::Mem(&dst), None)?;
                }
            }
        }
        Fast::Cmp {
            pd,
            pg,
            zn,
            rhs,
            size,
            kind,
        } => emit_cmp(asm, w, pool, pd, pg, zn, rhs, size, kind)?,
        Fast::LdSt {
            zt,
            pg,
            msize,
            esize,
            offset,
            store,
            signed,
            first_fault,
            ..
        } => {
            if first_fault {
                // Only when the whole vector lies in one page: then the load behaves exactly
                // like LD1 (every element faults or none does, and a host fault re-runs the
                // instruction in T0), and FFR keeps its bits. A vector that crosses a page
                // boundary may stop at the boundary, which is the interpreter's business.
                let first = match offset {
                    Offset::Reg => Mem::base(base).index(HReg::RDX, msize.bytes() as u8)?,
                    Offset::Imm(per_vl) => Mem::base_disp(base, per_vl * w.vl),
                };
                asm.lea(HReg::RCX, &first)?;
                asm.alu_ri(AluOp::And, HReg::RCX.with_size(Size::D32), 0xFFF)?;
                asm.alu_ri(
                    AluOp::Cmp,
                    HReg::RCX.with_size(Size::D32),
                    i64::from(0x1000 - w.vl),
                )?;
                asm.jcc(X86Cond::A, generic)?;
            }
            emit_ldst(
                asm, w, pool, zt, pg, msize, esize, offset, store, signed, base, generic,
            )?;
            if first_fault {
                // T0 writes FFR back through the live vector length: the bits above it clear.
                load_ffr(asm, w)?;
                store_pred_at(asm, FFR_OFF)?;
            }
        }
        Fast::Ffr(op) => emit_ffr(asm, w, op)?,
        Fast::FpBin {
            zdn,
            pg,
            rhs,
            size,
            op,
            reversed,
        } => emit_fp(
            asm,
            w,
            pool,
            zdn,
            pg,
            size,
            FpKind::Bin(op, rhs, reversed),
            generic,
        )?,
        Fast::FpFma {
            zdn,
            pg,
            zm,
            za,
            size,
            op,
        } => emit_fp(
            asm,
            w,
            pool,
            zdn,
            pg,
            size,
            FpKind::Fma(op, zm, za),
            generic,
        )?,
        Fast::Mopa { .. } => unreachable!("handled above"),
        Fast::Sel {
            zd,
            pg,
            zn,
            zm,
            size,
            merge,
        } => {
            for k in 0..w.chunks {
                w.pred_mask(asm, pool, pg, size, k, 0)?;
                w.load_z(asm, 1, zm, k)?;
                w.load_z(asm, 2, zn, k)?;
                w.blend(asm, 1, 1, 2, 0)?;
                w.store_z(asm, zd, k, 1)?;
            }
            if !merge {
                w.zero_tail(asm, zd)?;
            }
        }
    }
    vzeroupper(asm)
}

/// WHILELO/WHILELT/WHILELS/WHILELE: Xn in rax, Xm in rdx (as loaded, W forms
/// zero-extended).
fn emit_while(
    asm: &mut Assembler,
    w: W,
    pd: Reg,
    size: SveSize,
    unsigned: bool,
    or_equal: bool,
    is_64: bool,
) -> Result<(), T1Error> {
    let elements = i64::from(w.vl) / i64::from(size.bytes());
    if !is_64 && !unsigned {
        asm.movsxd_rr(HReg::RAX, HReg::EAX)?;
        asm.movsxd_rr(HReg::RDX, HReg::EDX)?;
    }
    let zero = asm.label();
    let all = asm.label();
    let count_done = asm.label();
    // ecx = the number of leading true elements.
    asm.cmp_rr(HReg::RAX, HReg::RDX)?;
    let fail = match (unsigned, or_equal) {
        (true, false) => X86Cond::Ae,
        (true, true) => X86Cond::A,
        (false, false) => X86Cond::Ge,
        (false, true) => X86Cond::G,
    };
    asm.jcc(fail, zero)?;
    if or_equal {
        // Rm at the maximum: the condition holds for every element (the operand wraps).
        let max: i64 = match (is_64, unsigned) {
            (true, true) => -1,
            (true, false) => i64::MAX,
            (false, true) => 0xFFFF_FFFF,
            (false, false) => 0x7FFF_FFFF,
        };
        asm.mov_ri(HReg::RCX, max)?;
        asm.cmp_rr(HReg::RDX, HReg::RCX)?;
        asm.jcc(X86Cond::E, all)?;
    }
    asm.sub_rr(HReg::RDX, HReg::RAX)?;
    if or_equal {
        asm.add_ri(HReg::RDX, 1)?;
    }
    asm.alu_ri(AluOp::Cmp, HReg::RDX, elements)?;
    asm.jcc(X86Cond::Ae, all)?;
    asm.mov_rr(HReg::ECX, HReg::EDX)?;
    asm.jmp(count_done)?;
    asm.bind(all)?;
    asm.mov_ri(HReg::ECX, elements)?;
    asm.jmp(count_done)?;
    asm.bind(zero)?;
    asm.xor_rr(HReg::ECX, HReg::ECX)?;
    asm.bind(count_done)?;
    // NZCV: N = count > 0, Z = count == 0, C = count != elements, V = 0.
    let r11 = HReg::R11.with_size(Size::D32);
    let r10 = HReg::R10.with_size(Size::D32);
    asm.xor_rr(r11, r11)?;
    asm.test_rr(HReg::ECX, HReg::ECX)?;
    asm.setcc(X86Cond::E, HReg::R11.with_size(Size::B8))?; // Z
    asm.xor_rr(r10, r10)?;
    asm.alu_ri(AluOp::Cmp, HReg::ECX, elements)?;
    asm.setcc(X86Cond::Ne, HReg::R10.with_size(Size::B8))?; // C
    asm.shl_r(r11, ShiftCount::Imm(30))?;
    asm.shl_r(r10, ShiftCount::Imm(29))?;
    asm.alu_rr(AluOp::Or, r11, r10)?;
    asm.xor_rr(r10, r10)?;
    asm.test_rr(HReg::ECX, HReg::ECX)?;
    asm.setcc(X86Cond::Ne, HReg::R10.with_size(Size::B8))?; // N
    asm.shl_r(r10, ShiftCount::Imm(31))?;
    asm.alu_rr(AluOp::Or, r11, r10)?;
    store_nzcv(asm)?;
    // Predicate: the low count * esize bits of the element pattern (up to all 64).
    let full = asm.label();
    let masked = asm.label();
    asm.shl_r(HReg::ECX, ShiftCount::Imm(size.log2_bytes() as u8))?;
    asm.alu_ri(AluOp::Cmp, HReg::ECX, 64)?;
    asm.jcc(X86Cond::Ae, full)?;
    asm.mov_ri(HReg::EAX, 1)?;
    asm.shl_r(HReg::RAX, ShiftCount::Cl)?;
    asm.sub_ri(HReg::RAX, 1)?;
    asm.jmp(masked)?;
    asm.bind(full)?;
    asm.mov_ri(HReg::RAX, -1)?;
    asm.bind(masked)?;
    asm.mov_ri(HReg::R11, w.pattern(size) as i64)?;
    asm.alu_rr(AluOp::And, HReg::RAX, HReg::R11)?;
    store_pred(asm, pd)
}

/// Predicate-writing compares with PredTest flags.
#[allow(clippy::too_many_arguments)]
fn emit_cmp(
    asm: &mut Assembler,
    w: W,
    pool: &mut ConstPool,
    pd: Reg,
    pg: Reg,
    zn: Reg,
    rhs: CmpRhs,
    size: SveSize,
    kind: SveCmpKind,
) -> Result<(), T1Error> {
    let s = size as usize;
    let eq = [v(1, 1, 0x74), v(1, 1, 0x75), v(1, 1, 0x76), v(1, 2, 0x29)][s];
    let gt = [v(1, 1, 0x64), v(1, 1, 0x65), v(1, 1, 0x66), v(1, 2, 0x37)][s];
    let imm_label = match rhs {
        CmpRhs::Reg(_) => None,
        CmpRhs::Imm(imm) => {
            let bits = size.bits();
            let lane = (imm as i64 as u64)
                & if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
            let mut value = 0u64;
            let mut k = 0;
            while k < 64 {
                value |= lane << k;
                k += bits;
            }
            Some(pool.splat64(asm, value))
        }
    };
    // r10 = the result bits of every chunk.
    asm.xor_rr(
        HReg::R10.with_size(Size::D32),
        HReg::R10.with_size(Size::D32),
    )?;
    for k in 0..w.chunks {
        w.load_z(asm, 1, zn, k)?;
        match (rhs, imm_label) {
            (CmpRhs::Reg(zm), _) => w.load_z(asm, 2, zm, k)?,
            (_, Some(label)) => w.y(asm, VMOVDQU_LOAD, 2, 0, VexRm::Label(label))?,
            _ => unreachable!("an immediate compare has its constant"),
        }
        // ymm3 = result lanes (all ones where the comparison holds).
        let invert = match kind {
            SveCmpKind::Eq => {
                w.y(asm, eq, 3, 1, VexRm::Reg(2))?;
                false
            }
            SveCmpKind::Ne => {
                w.y(asm, eq, 3, 1, VexRm::Reg(2))?;
                true
            }
            SveCmpKind::Gt => {
                w.y(asm, gt, 3, 1, VexRm::Reg(2))?;
                false
            }
            SveCmpKind::Le => {
                w.y(asm, gt, 3, 1, VexRm::Reg(2))?;
                true
            }
            SveCmpKind::Lt => {
                w.y(asm, gt, 3, 2, VexRm::Reg(1))?;
                false
            }
            SveCmpKind::Ge => {
                w.y(asm, gt, 3, 2, VexRm::Reg(1))?;
                true
            }
        };
        asm.vex(VPMOVMSKB.op(w.l), 0, 0, VexRm::Reg(3), None)?; // eax = byte msbs
        if invert {
            asm.alu_ri(AluOp::Xor, HReg::EAX, -1)?;
        }
        if k != 0 {
            asm.shl_r(HReg::RAX, ShiftCount::Imm((32 * k) as u8))?;
        }
        asm.alu_rr(AluOp::Or, HReg::R10, HReg::RAX)?;
    }
    // rcx = the governing elements, rax = the result.
    asm.mov_ri(HReg::R11, w.pattern(size) as i64)?;
    asm.mov_rm(HReg::RCX, &pmem(pg))?;
    asm.alu_rr(AluOp::And, HReg::RCX, HReg::R11)?;
    asm.mov_rr(HReg::RAX, HReg::R10)?;
    asm.alu_rr(AluOp::And, HReg::RAX, HReg::RCX)?;
    pred_test_and_store(asm, pd)
}

/// `PredTest()` for the governing bits in `rcx` and the result bits in `rax` (both already
/// reduced to the element positions of the live VL): write NZCV, then store the result as
/// predicate `pd`. Clobbers `rdx`, `r10` and `r11`.
fn pred_test_and_store(asm: &mut Assembler, pd: Reg) -> Result<(), T1Error> {
    // N: the result bit of the first governing element.
    let r11 = HReg::R11.with_size(Size::D32);
    let r10 = HReg::R10.with_size(Size::D32);
    asm.mov_rr(HReg::RDX, HReg::RCX)?;
    asm.neg_r(HReg::RDX)?;
    asm.alu_rr(AluOp::And, HReg::RDX, HReg::RCX)?;
    asm.xor_rr(r11, r11)?;
    asm.test_rr(HReg::RAX, HReg::RDX)?;
    asm.setcc(X86Cond::Ne, HReg::R11.with_size(Size::B8))?;
    asm.shl_r(r11, ShiftCount::Imm(31))?;
    // Z: no result bit.
    asm.xor_rr(r10, r10)?;
    asm.test_rr(HReg::RAX, HReg::RAX)?;
    asm.setcc(X86Cond::E, HReg::R10.with_size(Size::B8))?;
    asm.shl_r(r10, ShiftCount::Imm(30))?;
    asm.alu_rr(AluOp::Or, r11, r10)?;
    // C: NOT the result bit of the last governing element (set when none governs).
    let c_done = asm.label();
    asm.mov_ri(r10, 1 << 29)?;
    asm.raw(&[0x48, 0x0F, 0xBD, 0xD1])?; // bsr rdx, rcx
    asm.jcc(X86Cond::E, c_done)?;
    asm.raw(&[0x48, 0x0F, 0xA3, 0xD0])?; // bt rax, rdx
    asm.jcc(X86Cond::Ae, c_done)?;
    asm.xor_rr(r10, r10)?;
    asm.bind(c_done)?;
    asm.alu_rr(AluOp::Or, r11, r10)?;
    store_nzcv(asm)?;
    store_pred(asm, pd)
}

/// An r/m operand that owns its memory description.
enum OwnedRm {
    Mem(Mem),
    Label(Label),
}

impl OwnedRm {
    fn rm(&self) -> VexRm<'_> {
        match self {
            OwnedRm::Mem(m) => VexRm::Mem(m),
            OwnedRm::Label(l) => VexRm::Label(*l),
        }
    }
}

/// Contiguous LD1/ST1.
#[allow(clippy::too_many_arguments)]
fn emit_ldst(
    asm: &mut Assembler,
    w: W,
    pool: &mut ConstPool,
    zt: Reg,
    pg: Reg,
    msize: SveSize,
    esize: SveSize,
    offset: Offset,
    store: bool,
    signed: bool,
    base: HReg,
    generic: Label,
) -> Result<(), T1Error> {
    let narrow = esize.log2_bytes() - msize.log2_bytes();
    // The memory operand of chunk `k`, which covers cb >> narrow bytes.
    let mem = |k: i32| -> Result<Mem, T1Error> {
        let chunk = k * (w.cb() >> narrow);
        Ok(match offset {
            Offset::Reg => Mem::base(base)
                .index(HReg::RDX, msize.bytes() as u8)?
                .disp(chunk),
            Offset::Imm(per_vl) => Mem::base_disp(base, per_vl * (w.vl >> narrow) + chunk),
        })
    };
    let masked = narrow == 0 && matches!(esize, SveSize::S | SveSize::D);
    if masked {
        let maskmov = if esize == SveSize::D {
            vw(1, 2, if store { 0x8E } else { 0x8C })
        } else {
            v(1, 2, if store { 0x8E } else { 0x8C })
        };
        for k in 0..w.chunks {
            w.pred_mask(asm, pool, pg, esize, k, 0)?;
            if store {
                w.load_z(asm, 1, zt, k)?;
                asm.mark()?;
                w.y(asm, maskmov, 1, 0, VexRm::Mem(&mem(k)?))?;
            } else {
                asm.mark()?;
                w.y(asm, maskmov, 1, 0, VexRm::Mem(&mem(k)?))?;
                w.store_z(asm, zt, k, 1)?;
            }
        }
        if !store {
            w.zero_tail(asm, zt)?;
        }
        return Ok(());
    }
    if narrow == 0 {
        // Byte and halfword elements. Every lane active is one plain move per chunk; a partial
        // predicate (the WHILELO tail of a memcpy/memset/string routine) takes the paths below
        // rather than the generic element loop.
        let partial = asm.label();
        let end = asm.label();
        w.all_active(asm, pg, esize, partial)?;
        for k in 0..w.chunks {
            if store {
                w.load_z(asm, 1, zt, k)?;
                asm.mark()?;
                w.y(asm, VMOVDQU_STORE, 1, 0, VexRm::Mem(&mem(k)?))?;
            } else {
                asm.mark()?;
                w.y(asm, VMOVDQU_LOAD, 1, 0, VexRm::Mem(&mem(k)?))?;
                w.store_z(asm, zt, k, 1)?;
            }
        }
        if !store {
            w.zero_tail(asm, zt)?;
        }
        asm.jmp(end)?;
        asm.bind(partial)?;
        // rax = the governing predicate bits of the VL (from `all_active`).
        if store {
            emit_partial_store(asm, w, zt, esize, &mem(0)?, generic, end)?;
        } else {
            // A whole-VL load that stays inside one page touches no page an active lane does
            // not: if that page is unmapped the host fault re-runs the instruction in T0,
            // which faults (or not) exactly as the architecture says. A window that crosses a
            // page boundary could fault on a page only inactive lanes reach, so it keeps the
            // element loop.
            asm.lea(HReg::RCX, &mem(0)?)?;
            asm.alu_ri(AluOp::And, HReg::RCX.with_size(Size::D32), 0xFFF)?;
            asm.alu_ri(
                AluOp::Cmp,
                HReg::RCX.with_size(Size::D32),
                i64::from(0x1000 - w.vl),
            )?;
            asm.jcc(X86Cond::A, generic)?;
            for k in 0..w.chunks {
                w.pred_mask(asm, pool, pg, esize, k, 0)?;
                asm.mark()?;
                w.y(asm, VMOVDQU_LOAD, 1, 0, VexRm::Mem(&mem(k)?))?;
                w.y(asm, VPAND, 1, 1, VexRm::Reg(0))?;
                w.store_z(asm, zt, k, 1)?;
            }
            w.zero_tail(asm, zt)?;
        }
        asm.bind(end)?;
        return Ok(());
    }
    w.all_active(asm, pg, esize, generic)?;
    if store {
        // One halving step: gather the low half of every element into the low 8 bytes of each
        // 128-bit lane, then join the two lanes' low quadwords.
        debug_assert_eq!(narrow, 1);
        let m = msize.bytes() as usize;
        let e = esize.bytes() as usize;
        let mut ctl = [0x80u8; 32];
        for lane in 0..2 {
            for k in 0..(16 / e) {
                for b in 0..m {
                    ctl[lane * 16 + k * m + b] = (k * e + b) as u8;
                }
            }
        }
        let ctl = pool.get(asm, ctl);
        for k in 0..w.chunks {
            w.load_z(asm, 1, zt, k)?;
            w.y(asm, VPSHUFB, 1, 1, VexRm::Label(ctl))?;
            if w.l {
                w.yi(asm, VPERMQ, 1, 0, VexRm::Reg(1), 0x08)?;
                asm.mark()?;
                asm.vex(VMOVDQU_STORE.op(false), 1, 0, VexRm::Mem(&mem(k)?), None)?;
            } else {
                asm.mark()?;
                asm.vex(VMOVQ_STORE.op(false), 1, 0, VexRm::Mem(&mem(k)?), None)?;
            }
        }
        return Ok(());
    }
    // Widening loads: vpmovzx/vpmovsx from the cb >> narrow bytes of each chunk.
    let opcode = match (msize, esize) {
        (SveSize::B, SveSize::H) => 0x20,
        (SveSize::B, SveSize::S) => 0x21,
        (SveSize::B, SveSize::D) => 0x22,
        (SveSize::H, SveSize::S) => 0x23,
        (SveSize::H, SveSize::D) => 0x24,
        _ => 0x25, // S -> D
    } + if signed { 0 } else { 0x10 };
    for k in 0..w.chunks {
        asm.mark()?;
        w.y(asm, v(1, 2, opcode), 1, 0, VexRm::Mem(&mem(k)?))?;
        w.store_z(asm, zt, k, 1)?;
    }
    w.zero_tail(asm, zt)
}

/// ST1B with a partial predicate that is a prefix of the vector (what WHILELO produces): store
/// exactly the first `k` bytes of `zt` with at most two overlapping moves, never touching a
/// byte an inactive lane owns. Any other predicate shape, and any other element size, takes the
/// generic code.
///
/// On entry `rax` holds the governing predicate bits of the VL and `dst` is the memory operand
/// of the first byte; a zero count jumps to `end`. A host fault on either move re-runs the
/// instruction in T0, which stores the bytes up to the faulting one again and raises the
/// precise fault.
fn emit_partial_store(
    asm: &mut Assembler,
    w: W,
    zt: Reg,
    esize: SveSize,
    dst: &Mem,
    generic: Label,
    end: Label,
) -> Result<(), T1Error> {
    if esize != SveSize::B {
        asm.jmp(generic)?;
        return Ok(());
    }
    // A prefix is 2^k - 1: adding one clears every bit.
    asm.lea(HReg::RCX, &Mem::base_disp(HReg::RAX, 1))?;
    asm.test_rr(HReg::RCX, HReg::RAX)?;
    asm.jcc(X86Cond::Ne, generic)?;
    asm.raw(&[0xF3, 0x48, 0x0F, 0xB8, 0xC8])?; // popcnt rcx, rax
    asm.jcc(X86Cond::E, end)?;
    // The base and index registers are consumed here; nothing below reaches `generic`.
    asm.lea(HReg::RAX, dst)?;
    let z = if w.narrow {
        V_OFF + i32::from(zt) * 16
    } else {
        Z_OFF + i32::from(zt) * ZREG_STRIDE
    };
    let head_src = Mem::base_disp(STATE, z);
    let head_dst = Mem::base(HReg::RAX);
    for size in [32i32, 16, 8, 4, 2] {
        if size >= w.vl {
            continue;
        }
        let next = asm.label();
        asm.alu_ri(AluOp::Cmp, HReg::RCX.with_size(Size::D32), i64::from(size))?;
        asm.jcc(X86Cond::B, next)?;
        let tail_src = Mem::base(STATE).index(HReg::RCX, 1)?.disp(z - size);
        let tail_dst = Mem::base(HReg::RAX).index(HReg::RCX, 1)?.disp(-size);
        if size >= 16 {
            let l = size == 32;
            asm.vex(VMOVDQU_LOAD.op(l), 1, 0, VexRm::Mem(&head_src), None)?;
            asm.vex(VMOVDQU_LOAD.op(l), 2, 0, VexRm::Mem(&tail_src), None)?;
            asm.mark()?;
            asm.vex(VMOVDQU_STORE.op(l), 1, 0, VexRm::Mem(&head_dst), None)?;
            asm.mark()?;
            asm.vex(VMOVDQU_STORE.op(l), 2, 0, VexRm::Mem(&tail_dst), None)?;
        } else {
            let width = match size {
                8 => Size::Q64,
                4 => Size::D32,
                _ => Size::W16,
            };
            let (r10, r11) = (HReg::R10.with_size(width), HReg::R11.with_size(width));
            asm.mov_rm(r10, &head_src)?;
            asm.mov_rm(r11, &tail_src)?;
            asm.mark()?;
            asm.mov_mr(&head_dst, r10)?;
            asm.mark()?;
            asm.mov_mr(&tail_dst, r11)?;
        }
        asm.jmp(end)?;
        asm.bind(next)?;
    }
    // One byte.
    asm.movzx_rm(HReg::R10.with_size(Size::D32), &head_src, Size::B8)?;
    asm.mark()?;
    asm.mov_mr(&head_dst, HReg::R10.with_size(Size::B8))?;
    Ok(())
}

/// The FP operation of a fast path.
#[derive(Clone, Copy)]
enum FpKind {
    Bin(SveFpBinaryOp, FpRhs, bool),
    Fma(SveFpFmaOp, Reg, Reg),
}

/// Predicated FP operations. With several chunks every chunk is checked before any is written,
/// so the generic code never sees a half-updated destination.
#[allow(clippy::too_many_arguments)]
fn emit_fp(
    asm: &mut Assembler,
    w: W,
    pool: &mut ConstPool,
    zdn: Reg,
    pg: Reg,
    size: SveSize,
    kind: FpKind,
    generic: Label,
) -> Result<(), T1Error> {
    // The default FP environment, with IXC already recorded.
    asm.alu_mi(AluOp::Cmp, &Mem::base_disp(STATE, FPCR_OFF), 0, Size::D32)?;
    asm.jcc(X86Cond::Ne, generic)?;
    asm.test_mi(&Mem::base_disp(STATE, FPSR_OFF), 0x10, Size::D32)?;
    asm.jcc(X86Cond::E, generic)?;
    if w.chunks == 1 {
        return fp_chunk(asm, w, pool, zdn, pg, size, kind, 0, true, generic);
    }
    for k in 0..w.chunks {
        fp_chunk(asm, w, pool, zdn, pg, size, kind, k, false, generic)?;
    }
    for k in 0..w.chunks {
        fp_chunk(asm, w, pool, zdn, pg, size, kind, k, true, generic)?;
    }
    Ok(())
}

/// One chunk of [emit_fp]: compute into ymm2, check the active lanes (jumping to `generic` on
/// a lane the host rounding cannot reproduce exactly), and with `write` merge and store.
#[allow(clippy::too_many_arguments)]
fn fp_chunk(
    asm: &mut Assembler,
    w: W,
    pool: &mut ConstPool,
    zdn: Reg,
    pg: Reg,
    size: SveSize,
    kind: FpKind,
    k: i32,
    write: bool,
    generic: Label,
) -> Result<(), T1Error> {
    let double = size == SveSize::D;
    let pp = if double { 1 } else { 0 };
    w.load_z(asm, 1, zdn, k)?; // the old destination
    let zero_ok = match kind {
        FpKind::Bin(op, rhs, reversed) => {
            let opcode = match op {
                SveFpBinaryOp::Add => 0x58,
                SveFpBinaryOp::Sub => 0x5C,
                SveFpBinaryOp::Mul => 0x59,
                _ => 0x5E,
            };
            let b = match rhs {
                FpRhs::Reg(zm) => OwnedRm::Mem(w.zmem(zm, k)),
                FpRhs::Imm(bits) => {
                    let value = if double {
                        bits
                    } else {
                        (bits & 0xFFFF_FFFF) | (bits << 32)
                    };
                    OwnedRm::Label(pool.splat64(asm, value))
                }
            };
            if reversed {
                w.y(asm, VMOVDQU_LOAD, 3, 0, b.rm())?;
                w.y(asm, v(pp, 1, opcode), 2, 3, VexRm::Reg(1))?;
            } else {
                w.y(asm, v(pp, 1, opcode), 2, 1, b.rm())?;
            }
            matches!(op, SveFpBinaryOp::Add | SveFpBinaryOp::Sub)
        }
        FpKind::Fma(op, zm, za) => {
            let fma = |opcode: u8| {
                if double {
                    vw(1, 2, opcode)
                } else {
                    v(1, 2, opcode)
                }
            };
            w.load_z(asm, 2, zdn, k)?;
            match op {
                // zdn + za * zm / zdn - za * zm: vf(n)madd231 dst=zdn, src2=za, src3=zm.
                SveFpFmaOp::Mla | SveFpFmaOp::Mls => {
                    w.load_z(asm, 3, za, k)?;
                    let opcode = if op == SveFpFmaOp::Mla { 0xB8 } else { 0xBC };
                    w.y(asm, fma(opcode), 2, 3, VexRm::Mem(&w.zmem(zm, k)))?;
                }
                // za + zdn * zm / za - zdn * zm: vf(n)madd213 dst=zdn, src2=zm, src3=za.
                _ => {
                    w.load_z(asm, 3, zm, k)?;
                    let opcode = if op == SveFpFmaOp::Mad { 0xA8 } else { 0xAC };
                    w.y(asm, fma(opcode), 2, 3, VexRm::Mem(&w.zmem(za, k)))?;
                }
            }
            false
        }
    };
    // Every active lane of ymm2 must be finite, normal and above the smallest normal (or an
    // exact zero from an add/subtract).
    let (abs, min_normal, max_finite) = if double {
        (
            0x7FFF_FFFF_FFFF_FFFFu64,
            0x0010_0000_0000_0000u64,
            0x7FEF_FFFF_FFFF_FFFFu64,
        )
    } else {
        (
            0x7FFF_FFFF_7FFF_FFFFu64,
            0x0080_0000_0080_0000u64,
            0x7F7F_FFFF_7F7F_FFFFu64,
        )
    };
    let abs = pool.splat64(asm, abs);
    let min_normal = pool.splat64(asm, min_normal);
    let max_finite = pool.splat64(asm, max_finite);
    let gt = if double { v(1, 2, 0x37) } else { v(1, 1, 0x66) };
    let eq = if double { v(1, 2, 0x29) } else { v(1, 1, 0x76) };
    w.y(asm, VPAND, 3, 2, VexRm::Label(abs))?; // |r|
    w.y(asm, gt, 4, 3, VexRm::Label(max_finite))?; // inf or NaN
    w.y(asm, gt, 5, 3, VexRm::Label(min_normal))?; // big enough
    if zero_ok {
        w.y(asm, VPXOR, 6, 6, VexRm::Reg(6))?;
        w.y(asm, eq, 6, 3, VexRm::Reg(6))?;
        w.y(asm, VPOR, 5, 5, VexRm::Reg(6))?;
    }
    w.y(asm, VPANDN, 4, 4, VexRm::Reg(5))?; // good = !special & (big | zero)
    w.pred_mask(asm, pool, pg, size, k, 0)?;
    // vptest(good, active) sets CF when active & !good == 0.
    w.y(asm, VPTEST, 4, 0, VexRm::Reg(0))?;
    asm.jcc(X86Cond::Ae, generic)?; // CF clear: some active lane is not good
    if write {
        w.blend(asm, 1, 1, 2, 0)?;
        w.store_z(asm, zdn, k, 1)?;
    }
    Ok(())
}

/// SMOPA/SMOPS `ZAda.D, Pn/M, Pm/M, Zn.H, Zm.H` over the fixed 64-byte square.
///
/// Fast only with PSTATE.SM and PSTATE.ZA set, both predicates all-true over the 32 halfword
/// elements, and no Zn element equal to -32768: then every `vpmaddwd` pair sum is below 2^31
/// in magnitude and the exact 64-bit sum of the four products is the sign-extended sum of the
/// two pair sums. Row `r` of the tile is ZA row `zad + 8 r`, two `ymm` halves of four columns.
#[allow(clippy::too_many_arguments)]
fn emit_mopa(
    asm: &mut Assembler,
    pool: &mut ConstPool,
    zad: u8,
    zn: Reg,
    zm: Reg,
    pn: Reg,
    pm: Reg,
    sub: bool,
    generic: Label,
) -> Result<(), T1Error> {
    let w = W {
        l: true,
        chunks: 2,
        vl: 64,
        narrow: false,
    };
    asm.mov_rm(
        HReg::EAX.with_size(Size::D32),
        &Mem::base_disp(STATE, SVCR_OFF),
    )?;
    asm.and_ri(HReg::EAX, i64::from(SVCR_SM | SVCR_ZA))?;
    asm.alu_ri(AluOp::Cmp, HReg::EAX, i64::from(SVCR_SM | SVCR_ZA))?;
    asm.jcc(X86Cond::Ne, generic)?;
    asm.mov_ri(HReg::R11, 0x5555_5555_5555_5555)?;
    for p in [pn, pm] {
        asm.mov_rm(HReg::RAX, &pmem(p))?;
        asm.alu_rr(AluOp::And, HReg::RAX, HReg::R11)?;
        asm.cmp_rr(HReg::RAX, HReg::R11)?;
        asm.jcc(X86Cond::Ne, generic)?;
    }
    // No -32768 in Zn.
    let min = pool.get(asm, [0x00, 0x80].repeat(16).try_into().expect("32 bytes"));
    w.load_z(asm, 0, zn, 0)?;
    w.load_z(asm, 1, zn, 1)?;
    w.y(asm, v(1, 1, 0x75), 0, 0, VexRm::Label(min))?;
    w.y(asm, v(1, 1, 0x75), 1, 1, VexRm::Label(min))?;
    w.y(asm, VPOR, 0, 0, VexRm::Reg(1))?;
    w.y(asm, VPTEST, 0, 0, VexRm::Reg(0))?;
    asm.jcc(X86Cond::Ne, generic)?;
    w.load_z(asm, 4, zm, 0)?;
    w.load_z(asm, 5, zm, 1)?;
    const VPMADDWD: V = v(1, 1, 0xF5);
    const VPBROADCASTQ: V = v(1, 2, 0x59);
    const VPBLENDD: V = v(1, 3, 0x02);
    for r in 0..8i32 {
        let row = Mem::base_disp(STATE, Z_OFF + i32::from(zn) * ZREG_STRIDE + r * 8);
        w.y(asm, VPBROADCASTQ, 0, 0, VexRm::Mem(&row))?;
        w.y(asm, VPMADDWD, 1, 0, VexRm::Reg(4))?;
        w.y(asm, VPMADDWD, 2, 0, VexRm::Reg(5))?;
        for acc in [1u8, 2u8] {
            // (d_e, d_o) dword pairs -> sext(d_e) + sext(d_o) per quadword.
            w.yi(asm, v(1, 1, 0x72), 4, 3, VexRm::Reg(acc), 31)?; // vpsrad ymm3, acc, 31
            w.yi(asm, v(1, 1, 0x73), 6, 0, VexRm::Reg(3), 32)?; // vpsllq ymm0, ymm3, 32
            w.yi(asm, VPBLENDD, 0, acc, VexRm::Reg(0), 0xAA)?; // (d_e, s_e)
            w.yi(asm, v(1, 1, 0x73), 2, acc, VexRm::Reg(acc), 32)?; // vpsrlq acc, acc, 32
            w.yi(asm, VPBLENDD, acc, acc, VexRm::Reg(3), 0xAA)?; // (d_o, s_o)
            w.y(asm, v(1, 1, 0xD4), acc, acc, VexRm::Reg(0))?; // vpaddq
        }
        let za_row = ZA_OFF + (i32::from(zad) + 8 * r) * ZA_ROW;
        for (k, acc) in [(0i32, 1u8), (1, 2)] {
            let mem = Mem::base_disp(STATE, za_row + k * 32);
            if sub {
                w.y(asm, VMOVDQU_LOAD, 3, 0, VexRm::Mem(&mem))?;
                w.y(asm, v(1, 1, 0xFB), acc, 3, VexRm::Reg(acc))?; // za - sum
            } else {
                w.y(asm, v(1, 1, 0xD4), acc, acc, VexRm::Mem(&mem))?;
            }
            w.y(asm, VMOVDQU_STORE, acc, 0, VexRm::Mem(&mem))?;
        }
    }
    Ok(())
}
