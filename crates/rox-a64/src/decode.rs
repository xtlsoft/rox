//! A64 instruction decoder.
//!
//! The decoder is a hand-written decision tree over the 32-bit word, grouped by the
//! architectural encoding families. It is deliberately independent of the generator that will
//! later be produced from AARCHMRS: the generated tables can replace the family functions
//! without changing the public contract.
//!
//! Invariants:
//! - decode never panics and never indexes unknown arrays; every reserved encoding becomes
//!   Op::Unallocated.
//! - All branch and PC-relative targets in the output are absolute guest addresses.
//! - Register 31 is left as 31 and the Op variant documents whether it means XZR or SP.

use crate::{
    AddSubOp, AesOp, Atomic128Op, AtomicOp, BarrierDomain, BitfieldOp, CacheOp, Cond, CondSelectOp,
    CountOp, Extend, ExtendType, FpBinaryOp, FpConvertOp, FpTernaryOp, FpToIntOp, FpUnaryOp, Inst,
    IntToFpOp, LogicalOp, MemAddr, MoveWideOp, Op, Persona, PmullSize, Reg, Sha1Op, Sha256Op,
    Shift, ShiftType, SmeOuter4FpKind, SmeOuterFpKind, Sve2AddhnOp, Sve2IndexedIntOp, Sve2IntOp,
    Sve2MatMulOp, Sve2MinMaxOp, Sve2NarrowOp, Sve2RevSubOp, Sve2SatShiftImmOp, Sve2ShiftKind,
    Sve2ShiftRegOp, Sve2UnaryOp, Sve2WideIndexedOp, Sve2WideMlaOp, Sve2WideOp, Sve2XtnOp, SveAddr,
    SveAesOp, SveBitwiseOp, SveCmpKind, SveCvtnOp, SveCvtnShiftOp, SveDotKind, SveFmmlaKind,
    SveFp8DownKind, SveFp8UpKind, SveFpBinaryOp, SveFpCmpKind, SveFpDotKind, SveFpFmaOp,
    SveFpPairOp, SveFpQuadReduceOp, SveFpReduceOp, SveFpUnaryOp, SveIndexOperand, SveLogicalImmOp,
    SveLogicalOp, SvePairOp, SvePattern, SvePermuteKind, SvePredLogicOp, SvePredOp,
    SveQuadPermuteKind, SveReduceOp, SveSize, SysOp, SysReg,
};
use crate::{
    Sme2ClampOp, Sme2CvtOp, Sme2DotOp, Sme2PermuteOp, Sme2RshrOp, Sme2VecOp, Sme2WidenMacOp,
    Sme2ZaForm, Sme2ZaMlaOp, Sme2ZaOp,
};

#[inline]
pub(crate) fn bits(word: u32, hi: u32, lo: u32) -> u32 {
    (word >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}

#[inline]
fn sign_extend(value: u64, width: u32) -> i64 {
    let shift = 64 - width;
    ((value << shift) as i64) >> shift
}

#[inline]
fn sx(value: u32, width: u32) -> i64 {
    sign_extend(value as u64, width)
}

#[inline]
fn rd(word: u32) -> Reg {
    (word & 31) as Reg
}

#[inline]
fn rn(word: u32) -> Reg {
    ((word >> 5) & 31) as Reg
}

#[inline]
fn rm(word: u32) -> Reg {
    ((word >> 16) & 31) as Reg
}

#[inline]
fn ra(word: u32) -> Reg {
    ((word >> 10) & 31) as Reg
}

fn unallocated(word: u32, addr: u64) -> Inst {
    Inst {
        addr,
        word,
        op: Op::Unallocated,
    }
}

pub(crate) fn make(word: u32, addr: u64, op: Op) -> Inst {
    Inst { addr, word, op }
}

/// Decode one A64 instruction word located at addr.
pub fn decode(word: u32, addr: u64, _persona: &Persona) -> Inst {
    // The Armv8.1-9.4 scalar extensions (CSSC, MOPS, RCPC2/3, PAuth, FlagM, ...) have exact
    // keys that the older family decoders would otherwise misread.
    if let Some(op) = crate::decode_ext::decode_ext(word, addr) {
        return make(word, addr, op);
    }
    // Branches and PC-relative instructions first: their encoding spaces are small and
    // unambiguous.
    if let Some(inst) = decode_branch(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_system(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_add_sub(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_logical(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_move_wide(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_bitfield(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_cond_select(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_dp_two_source(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_dp_one_source(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_madd(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_load_store(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_fp(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_crypto(word, addr) {
        return inst;
    }
    if is_simd_vector(word) {
        return make(word, addr, Op::Simd { word });
    }
    if let Some(inst) = decode_sve(word, addr) {
        return inst;
    }
    if let Some(inst) = decode_sme(word, addr) {
        return inst;
    }
    unallocated(word, addr)
}

// ---------------------------------------------------------------------------
// Branches, PC-relative, exceptions and hints
// ---------------------------------------------------------------------------

fn decode_branch(word: u32, addr: u64) -> Option<Inst> {
    // B / BL: 000101 imm26 (B) or 100101 imm26 (BL).
    if (word & 0x7C00_0000) == 0x1400_0000 {
        let imm = sx(bits(word, 25, 0), 26) << 2;
        let target = addr.wrapping_add(imm as u64);
        let op = if word & 0x8000_0000 != 0 {
            Op::BranchLink { target }
        } else {
            Op::Branch { target }
        };
        return Some(make(word, addr, op));
    }

    // B.cond: 0101010 0 imm19 0 cond.
    if (word & 0xFF00_0010) == 0x5400_0000 {
        let imm = sx(bits(word, 23, 5), 19) << 2;
        let target = addr.wrapping_add(imm as u64);
        let cond = Cond::from_bits(bits(word, 3, 0) as u8);
        return Some(make(word, addr, Op::CondBranch { cond, target }));
    }

    // CBZ / CBNZ: sf 011010 0/1 imm19 Rt.
    if (word & 0x7E00_0000) == 0x3400_0000 {
        let is_64 = word & 0x8000_0000 != 0;
        let nonzero = word & 0x0100_0000 != 0;
        let imm = sx(bits(word, 23, 5), 19) << 2;
        let target = addr.wrapping_add(imm as u64);
        return Some(make(
            word,
            addr,
            Op::CompareBranch {
                rt: rd(word),
                target,
                nonzero,
                is_64,
            },
        ));
    }

    // TBZ / TBNZ: b5 011011 0/1 b40 imm14 Rt.
    if (word & 0x7E00_0000) == 0x3600_0000 {
        let b5 = (word >> 31) & 1;
        let b40 = bits(word, 23, 19);
        let bit = ((b5 << 5) | b40) as u8;
        let nonzero = word & 0x0100_0000 != 0;
        let imm = sx(bits(word, 18, 5), 14) << 2;
        let target = addr.wrapping_add(imm as u64);
        return Some(make(
            word,
            addr,
            Op::TestBranch {
                rt: rd(word),
                bit,
                target,
                nonzero,
            },
        ));
    }

    // BR / BLR / RET: fixed masks, Rn in bits 9:5.
    let br = word & 0xFFFF_FC1F;
    if br == 0xD61F_0000 || br == 0xD63F_0000 || br == 0xD65F_0000 {
        let r = rn(word);
        let op = match br {
            0xD61F_0000 => Op::BranchReg { rn: r },
            0xD63F_0000 => Op::BranchLinkReg { rn: r },
            _ => Op::Ret { rn: r },
        };
        return Some(make(word, addr, op));
    }

    // ADR / ADRP: op 10000 immlo immhi Rd.
    if (word & 0x1F00_0000) == 0x1000_0000 {
        let page = word & 0x8000_0000 != 0;
        let immlo = bits(word, 30, 29);
        let immhi = bits(word, 23, 5);
        let imm = sx((immhi << 2) | immlo, 21);
        let target = if page {
            (addr & !0xfff).wrapping_add((imm as u64) << 12)
        } else {
            addr.wrapping_add(imm as u64)
        };
        return Some(make(
            word,
            addr,
            Op::PcRel {
                rd: rd(word),
                target,
                page,
            },
        ));
    }

    None
}

fn decode_system(word: u32, addr: u64) -> Option<Inst> {
    // SVC / HVC / SMC / BRK / HLT.
    if (word & 0xFFE0_001C) == 0xD400_0000 {
        let op = match word & 3 {
            1 => SysOp::Svc(bits(word, 20, 5) as u16),
            2 => SysOp::Hvc(bits(word, 20, 5) as u16),
            3 => SysOp::Smc(bits(word, 20, 5) as u16),
            _ => SysOp::Svc(bits(word, 20, 5) as u16),
        };
        return Some(make(word, addr, Op::System { op }));
    }
    if (word & 0xFFE0_001F) == 0xD420_0000 {
        return Some(make(
            word,
            addr,
            Op::System {
                op: SysOp::Brk(bits(word, 20, 5) as u16),
            },
        ));
    }
    if (word & 0xFFE0_001F) == 0xD440_0000 {
        return Some(make(
            word,
            addr,
            Op::System {
                op: SysOp::Hlt(bits(word, 20, 5) as u16),
            },
        ));
    }

    // MRS / MSR (register): L bit 21.
    if (word & 0xFFF0_0000) == 0xD530_0000 {
        let reg = SysReg::new(
            (2 + ((word >> 19) & 1)) as u8,
            ((word >> 16) & 7) as u8,
            ((word >> 12) & 15) as u8,
            ((word >> 8) & 15) as u8,
            ((word >> 5) & 7) as u8,
        );
        return Some(make(
            word,
            addr,
            Op::System {
                op: SysOp::Mrs { rt: rd(word), reg },
            },
        ));
    }
    if (word & 0xFFF0_0000) == 0xD510_0000 {
        let reg = SysReg::new(
            (2 + ((word >> 19) & 1)) as u8,
            ((word >> 16) & 7) as u8,
            ((word >> 12) & 15) as u8,
            ((word >> 8) & 15) as u8,
            ((word >> 5) & 7) as u8,
        );
        return Some(make(
            word,
            addr,
            Op::System {
                op: SysOp::Msr { rt: rd(word), reg },
            },
        ));
    }

    // Hints: 1101 0101 0000 0011 0010 CRm 11111. NOP, YIELD, WFE, WFI, SEV, SEVL.
    if (word & 0xFFFF_F01F) == 0xD503_201F {
        // The hint immediate is the full 7-bit CRm:op2 field, not just op2. BTI is hint 34
        // and must not be mistaken for WFE/WFI (hints 2/3).
        let hint = ((word >> 5) & 0x7f) as u8;
        let op = match hint {
            0 => SysOp::Nop,
            1 => SysOp::Yield,
            2 => SysOp::Wfe,
            3 => SysOp::Wfi,
            4 => SysOp::Sev,
            5 => SysOp::Sevl,
            other => SysOp::Hint(other),
        };
        return Some(make(word, addr, Op::System { op }));
    }

    // Barriers and CLREX.
    if word == 0xD5033FDF {
        return Some(make(word, addr, Op::System { op: SysOp::Isb }));
    }
    if word == 0xD5033F5F {
        return Some(make(word, addr, Op::System { op: SysOp::Clrex }));
    }
    if (word & 0xFFFF_F0FF) == 0xD503_30BF {
        let domain = barrier_domain(((word >> 8) & 0xf) as u8);
        return Some(make(
            word,
            addr,
            Op::System {
                op: SysOp::Dmb(domain),
            },
        ));
    }
    if (word & 0xFFFF_F0FF) == 0xD503_309F {
        let domain = barrier_domain(((word >> 8) & 0xf) as u8);
        return Some(make(
            word,
            addr,
            Op::System {
                op: SysOp::Dsb(domain),
            },
        ));
    }

    // Cache maintenance: DC ZVA / IC IVAU.
    if (word & 0xFFFF_FFE0) == 0xD50B_7420 {
        return Some(make(
            word,
            addr,
            Op::System {
                op: SysOp::Cache {
                    rt: rd(word),
                    op: CacheOp::DcZva,
                },
            },
        ));
    }
    if (word & 0xFFFF_FFE0) == 0xD50B_7520 {
        return Some(make(
            word,
            addr,
            Op::System {
                op: SysOp::Cache {
                    rt: rd(word),
                    op: CacheOp::IcIvau,
                },
            },
        ));
    }
    for (encoding, op) in [
        (0xD50B_7620, CacheOp::DcIvac),
        (0xD50B_7640, CacheOp::DcIsw),
        (0xD50B_7A20, CacheOp::DcCvac),
        (0xD50B_7A40, CacheOp::DcCsw),
        (0xD50B_7B20, CacheOp::DcCvau),
        (0xD50B_7E20, CacheOp::DcCivac),
        (0xD50B_7E40, CacheOp::DcCisw),
    ] {
        if (word & 0xFFFF_FFE0) == encoding {
            return Some(make(
                word,
                addr,
                Op::System {
                    op: SysOp::Cache { rt: rd(word), op },
                },
            ));
        }
    }

    None
}

fn barrier_domain(option: u8) -> BarrierDomain {
    match option {
        0b0010 => BarrierDomain::OshLd,
        0b0011 => BarrierDomain::Osh,
        0b0110 => BarrierDomain::NshLd,
        0b0111 => BarrierDomain::Nsh,
        0b1010 => BarrierDomain::IshLd,
        0b1011 => BarrierDomain::Ish,
        0b1110 => BarrierDomain::Syt,
        _ => BarrierDomain::Ish,
    }
}

// ---------------------------------------------------------------------------
// Integer data processing
// ---------------------------------------------------------------------------

fn decode_add_sub(word: u32, addr: u64) -> Option<Inst> {
    let is_64 = word & 0x8000_0000 != 0;

    // Add/subtract immediate: sf op S 10001 0 sh imm12 Rn Rd. Bit 23 set is the FEAT_MTE
    // ADDG/SUBG and FEAT_CSSC min/max immediate space, never ADD/SUB.
    if (word & 0x1F80_0000) == 0x1100_0000 {
        let sub = word & 0x4000_0000 != 0;
        let set_flags = word & 0x2000_0000 != 0;
        let shift12 = word & 0x0040_0000 != 0;
        let imm = bits(word, 21, 10);
        let op = AddSubOp::from_bits(sub, set_flags);
        return Some(make(
            word,
            addr,
            Op::AddSubImm {
                rd: rd(word),
                rn: rn(word),
                imm,
                shift12,
                op,
                is_64,
            },
        ));
    }

    // Add/subtract with carry: sf 0 0 11010000 Rm 000000 Rn Rd, S in bit 29 and sub in bit 30.
    // Encoding family: sf op S 11010000 Rm 000000 Rn Rd.
    if (word & 0x1FE0_FC00) == 0x1A00_0000 {
        let sub = word & 0x4000_0000 != 0;
        let set_flags = word & 0x2000_0000 != 0;
        let op = AddSubOp::from_bits(sub, set_flags);
        return Some(make(
            word,
            addr,
            Op::AddSubCarry {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                op,
                is_64,
            },
        ));
    }

    // Add/subtract shifted register: sf op S 01011 shift 0 Rm imm6 Rn Rd.
    if (word & 0x1F20_0000) == 0x0B00_0000 {
        let sub = word & 0x4000_0000 != 0;
        let set_flags = word & 0x2000_0000 != 0;
        let shift = Shift::new(shift_type(bits(word, 23, 22)), bits(word, 15, 10) as u8);
        if !is_64 && shift.amount >= 32 {
            return Some(unallocated(word, addr));
        }
        let op = AddSubOp::from_bits(sub, set_flags);
        return Some(make(
            word,
            addr,
            Op::AddSubReg {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                shift,
                op,
                is_64,
            },
        ));
    }

    // Add/subtract extended register: sf op S 01011 00 1 Rm option imm3 Rn Rd.
    if (word & 0x1F20_0000) == 0x0B20_0000 {
        let sub = word & 0x4000_0000 != 0;
        let set_flags = word & 0x2000_0000 != 0;
        let extend = Extend {
            kind: ExtendType::from_bits(bits(word, 15, 13) as u8),
            amount: bits(word, 12, 10) as u8,
        };
        let op = AddSubOp::from_bits(sub, set_flags);
        return Some(make(
            word,
            addr,
            Op::AddSubExtended {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                extend,
                op,
                is_64,
            },
        ));
    }

    None
}

impl AddSubOp {
    fn from_bits(sub: bool, set_flags: bool) -> Self {
        match (sub, set_flags) {
            (false, false) => AddSubOp::Add,
            (false, true) => AddSubOp::Adds,
            (true, false) => AddSubOp::Sub,
            (true, true) => AddSubOp::Subs,
        }
    }
}

fn shift_type(bits: u32) -> ShiftType {
    match bits & 3 {
        0 => ShiftType::Lsl,
        1 => ShiftType::Lsr,
        2 => ShiftType::Asr,
        _ => ShiftType::Ror,
    }
}

fn decode_logical(word: u32, addr: u64) -> Option<Inst> {
    let is_64 = word & 0x8000_0000 != 0;

    // Logical immediate: sf opc 100100 N immr imms Rn Rd.
    if (word & 0x1F80_0000) == 0x1200_0000 {
        let opc = bits(word, 30, 29);
        let n = (word >> 22) & 1;
        let immr = bits(word, 21, 16);
        let imms = bits(word, 15, 10);
        let datasize = if is_64 { 64 } else { 32 };
        let Some(imm) = decode_bit_masks(n, imms, immr, datasize) else {
            return Some(unallocated(word, addr));
        };
        let op = match opc {
            0 => LogicalOp::And,
            1 => LogicalOp::Orr,
            2 => LogicalOp::Eor,
            _ => LogicalOp::AndS,
        };
        return Some(make(
            word,
            addr,
            Op::LogicalImm {
                rd: rd(word),
                rn: rn(word),
                imm,
                op,
                is_64,
            },
        ));
    }

    // Logical shifted register: sf opc 01010 shift N Rm imm6 Rn Rd.
    if (word & 0x1F00_0000) == 0x0A00_0000 {
        let opc = bits(word, 30, 29);
        let invert = word & 0x0020_0000 != 0;
        let op = match (opc, invert) {
            (0, false) => LogicalOp::And,
            (0, true) => LogicalOp::Bic,
            (1, false) => LogicalOp::Orr,
            (1, true) => LogicalOp::Orn,
            (2, false) => LogicalOp::Eor,
            (2, true) => LogicalOp::Eon,
            (3, false) => LogicalOp::AndS,
            _ => LogicalOp::Bics,
        };
        let shift = Shift::new(shift_type(bits(word, 23, 22)), bits(word, 15, 10) as u8);
        if !is_64 && shift.amount >= 32 {
            return Some(unallocated(word, addr));
        }
        return Some(make(
            word,
            addr,
            Op::LogicalReg {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                shift,
                op,
                is_64,
            },
        ));
    }

    None
}

/// AArch64 DecodeBitMasks for logical immediates, returning the wmask.
fn decode_bit_masks(n: u32, imms: u32, immr: u32, datasize: u32) -> Option<u64> {
    let combined = (n << 6) | ((!imms) & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 || datasize < (1 << len) {
        return None;
    }
    let levels = (1u32 << len) - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let esize = 1u32 << len;
    let welem = (1u64 << (s + 1)) - 1;
    let rotated = rotate_right_within(welem, r, esize);
    Some(replicate(rotated, esize, datasize))
}

fn rotate_right_within(value: u64, amount: u32, width: u32) -> u64 {
    let mask = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let amount = amount % width;
    if amount == 0 {
        value & mask
    } else {
        ((value >> amount) | (value << (width - amount))) & mask
    }
}

/// Expand the 13-bit SVE logical immediate field `N:immr:imms` to a 64-bit pattern.
///
/// `imm8<5:0>` is `imms`, `imm8<7:6>` is `immr` and `N` is the top bit, which is exactly the
/// AArch64 `DecodeBitMasks` field layout at 64 bits. The returned size is the print width of the
/// pattern, clamped to the four architectural element sizes: a two- or four-bit repeat (which
/// `DecodeBitMasks` also produces) is printed at byte granularity, so `AND ... #0x55` is a
/// `.B` pattern even though its repeat is narrower than a byte.
///
/// `None` means the field is an architecturally UNDEFINED immediate (an empty mask, or `imms`
/// all ones in the selected element width), so the caller leaves the word unallocated.
pub fn sve_logical_imm(n: u32, immr: u32, imms: u32) -> Option<(u64, SveSize)> {
    let value = decode_bit_masks(n, imms, immr, 64)?;
    let combined = (n << 6) | ((!imms) & 0x3f);
    // decode_bit_masks rejected the zero mask, so combined has at least one set bit.
    let len = 31 - combined.leading_zeros();
    let size = match len {
        0..=3 => SveSize::B,
        4 => SveSize::H,
        5 => SveSize::S,
        _ => SveSize::D,
    };
    Some((value, size))
}

/// Decode the modified immediate of an unpredicated SVE logical `#imm` word.
///
/// The field is `N` in bit 17, `immr` in 16:11 and `imms` in 10:5. Shared with the T2 native
/// step, which re-expands the immediate from the raw instruction word instead of carrying a
/// 64-bit constant in its descriptor.
pub fn sve_logical_imm_from_word(word: u32) -> Option<(u64, SveSize)> {
    sve_logical_imm((word >> 17) & 1, (word >> 11) & 0x3f, (word >> 5) & 0x3f)
}

fn replicate(elem: u64, esize: u32, datasize: u32) -> u64 {
    let mut out = 0u64;
    let mut pos = 0;
    let elem_mask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    while pos < datasize {
        out |= (elem & elem_mask) << pos;
        pos += esize;
    }
    out
}

fn decode_move_wide(word: u32, addr: u64) -> Option<Inst> {
    if (word & 0x1F80_0000) != 0x1280_0000 {
        return None;
    }
    let is_64 = word & 0x8000_0000 != 0;
    let op = match bits(word, 30, 29) {
        0 => MoveWideOp::MovN,
        2 => MoveWideOp::MovZ,
        3 => MoveWideOp::MovK,
        _ => return Some(unallocated(word, addr)),
    };
    let shift = (bits(word, 22, 21) * 16) as u8;
    if !is_64 && shift >= 32 {
        return Some(unallocated(word, addr));
    }
    Some(make(
        word,
        addr,
        Op::MoveWide {
            rd: rd(word),
            imm16: bits(word, 20, 5) as u16,
            shift,
            op,
            is_64,
        },
    ))
}

fn decode_bitfield(word: u32, addr: u64) -> Option<Inst> {
    // EXTR (and the ROR alias): sf 00 100111 N 0 Rm imms Rn Rd.
    if (word & 0x1F80_0000) == 0x1380_0000 {
        let is_64 = word & 0x8000_0000 != 0;
        let n = word & 0x0040_0000 != 0;
        if n != is_64 {
            return Some(unallocated(word, addr));
        }
        return Some(make(
            word,
            addr,
            Op::Extract {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                lsb: bits(word, 15, 10) as u8,
                is_64,
            },
        ));
    }
    if (word & 0x1F80_0000) != 0x1300_0000 {
        return None;
    }
    let is_64 = word & 0x8000_0000 != 0;
    let op = match bits(word, 30, 29) {
        0 => BitfieldOp::Sbfm,
        1 => BitfieldOp::Bfm,
        2 => BitfieldOp::Ubfm,
        _ => return Some(unallocated(word, addr)),
    };
    let lsb = bits(word, 21, 16) as u8;
    let width = (bits(word, 15, 10) + 1) as u8;
    Some(make(
        word,
        addr,
        Op::Bitfield {
            rd: rd(word),
            rn: rn(word),
            lsb,
            width,
            op,
            is_64,
        },
    ))
}

fn decode_cond_select(word: u32, addr: u64) -> Option<Inst> {
    // Conditional select: sf op 11010100 Rm cond op2 Rn Rd.
    if (word & 0x1FE0_0000) == 0x1A80_0000 {
        let is_64 = word & 0x8000_0000 != 0;
        let invert = word & 0x4000_0000 != 0;
        let inc = word & 0x0000_0400 != 0;
        let op = match (invert, inc) {
            (false, false) => CondSelectOp::Csel,
            (false, true) => CondSelectOp::Csinc,
            (true, false) => CondSelectOp::Csinv,
            (true, true) => CondSelectOp::Csneg,
        };
        return Some(make(
            word,
            addr,
            Op::CondSelect {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                cond: Cond::from_bits(bits(word, 15, 12) as u8),
                op,
                is_64,
            },
        ));
    }

    // Conditional compare: sf op S 11010010 Rm/imm5 cond 0 Rn nzcv.
    if (word & 0x1FE0_0000) == 0x1A40_0000 {
        let is_64 = word & 0x8000_0000 != 0;
        let is_imm = word & 0x0000_0800 != 0;
        return Some(make(
            word,
            addr,
            Op::CondCompare {
                rn: rn(word),
                rm: rm(word),
                imm: bits(word, 20, 16) as u8,
                cond: Cond::from_bits(bits(word, 15, 12) as u8),
                nzcv: bits(word, 3, 0) as u8,
                is_imm,
                is_64,
            },
        ));
    }

    None
}

fn decode_dp_two_source(word: u32, addr: u64) -> Option<Inst> {
    let is_64 = word & 0x8000_0000 != 0;
    let key = word & 0xFFE0_FC00;
    match key {
        0x1AC0_0800 | 0x9AC0_0800 => Some(make(
            word,
            addr,
            Op::Div {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                signed: false,
                is_64,
            },
        )),
        0x1AC0_0C00 | 0x9AC0_0C00 => Some(make(
            word,
            addr,
            Op::Div {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                signed: true,
                is_64,
            },
        )),
        0x1AC0_2000 | 0x9AC0_2000 => Some(make(
            word,
            addr,
            Op::VarShift {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                kind: ShiftType::Lsl,
                is_64,
            },
        )),
        0x1AC0_2400 | 0x9AC0_2400 => Some(make(
            word,
            addr,
            Op::VarShift {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                kind: ShiftType::Lsr,
                is_64,
            },
        )),
        0x1AC0_2800 | 0x9AC0_2800 => Some(make(
            word,
            addr,
            Op::VarShift {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                kind: ShiftType::Asr,
                is_64,
            },
        )),
        0x1AC0_2C00 | 0x9AC0_2C00 => Some(make(
            word,
            addr,
            Op::VarShift {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                kind: ShiftType::Ror,
                is_64,
            },
        )),
        0x1AC0_4000 | 0x9AC0_4000 => Some(make(
            word,
            addr,
            Op::Crc32 {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                size: 1,
                crc32c: false,
                is_64,
            },
        )),
        0x1AC0_4400 | 0x9AC0_4400 => Some(make(
            word,
            addr,
            Op::Crc32 {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                size: 2,
                crc32c: false,
                is_64,
            },
        )),
        0x1AC0_4800 | 0x9AC0_4800 => Some(make(
            word,
            addr,
            Op::Crc32 {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                size: 4,
                crc32c: false,
                is_64,
            },
        )),
        0x9AC0_4C00 => Some(make(
            word,
            addr,
            Op::Crc32 {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                size: 8,
                crc32c: false,
                is_64,
            },
        )),
        0x1AC0_5000 | 0x9AC0_5000 => Some(make(
            word,
            addr,
            Op::Crc32 {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                size: 1,
                crc32c: true,
                is_64,
            },
        )),
        0x1AC0_5400 | 0x9AC0_5400 => Some(make(
            word,
            addr,
            Op::Crc32 {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                size: 2,
                crc32c: true,
                is_64,
            },
        )),
        0x1AC0_5800 | 0x9AC0_5800 => Some(make(
            word,
            addr,
            Op::Crc32 {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                size: 4,
                crc32c: true,
                is_64,
            },
        )),
        0x9AC0_5C00 => Some(make(
            word,
            addr,
            Op::Crc32 {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                size: 8,
                crc32c: true,
                is_64,
            },
        )),
        _ => None,
    }
}

fn decode_dp_one_source(word: u32, addr: u64) -> Option<Inst> {
    let is_64 = word & 0x8000_0000 != 0;
    // opcode2 (bits 20:16) must be zero: 00001 is the FEAT_PAuth PACIA/AUTIA/XPACI group,
    // which decode_ext owns.
    let key = word & 0xFFFF_FC00;
    let op = match key {
        0x5AC0_0000 | 0xDAC0_0000 => CountOp::Rbit,
        0x5AC0_0400 | 0xDAC0_0400 => CountOp::Rev16,
        0x5AC0_0800 | 0xDAC0_0800 => CountOp::Rev32,
        0xDAC0_0C00 => CountOp::Rev64,
        0x5AC0_1000 | 0xDAC0_1000 => CountOp::Clz,
        0x5AC0_1400 | 0xDAC0_1400 => CountOp::Cls,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Count {
            rd: rd(word),
            rn: rn(word),
            op,
            is_64,
        },
    ))
}

fn decode_madd(word: u32, addr: u64) -> Option<Inst> {
    // Data-processing (3 source), multiply-add group:
    //   sf op54 11011 op31 Rm o0 Ra Rn Rd
    // op54 must be 00 for the multiply-add encodings; only op31 = 000 (MADD/MSUB),
    // 001/101 (the 32x32-to-64-bit long forms) and 010/110 (the high-half forms) are
    // allocated. Treating the long forms as plain MADD silently loses the sign extension
    // of negative W operands, which is what broke musl's __secs_to_tm.
    if (word & 0x1F00_0000) != 0x1B00_0000 || (word & 0x6000_0000) != 0 {
        return None;
    }
    let is_64 = word & 0x8000_0000 != 0;
    let op31 = (word >> 21) & 7;
    let o0 = word & 0x0000_8000 != 0;
    let rd = rd(word);
    let rn = rn(word);
    let rm = rm(word);
    let ra = ra(word);
    match op31 {
        0 => Some(make(
            word,
            addr,
            Op::Madd {
                rd,
                rn,
                rm,
                ra,
                sub: o0,
                is_64,
            },
        )),
        // SMADDL/SMSUBL and UMADDL/UMSUBL. The SMULL/UMULL aliases use Ra = 31.
        1 | 5 => {
            if !is_64 {
                return None;
            }
            Some(make(
                word,
                addr,
                Op::MulLong {
                    rd,
                    rn,
                    rm,
                    ra,
                    sub: o0,
                    signed: op31 == 1,
                },
            ))
        }
        // SMULH/UMULH require sf = 1, Ra = 31 and o0 = 0.
        2 | 6 => {
            if !is_64 || ra != 31 || o0 {
                return None;
            }
            Some(make(
                word,
                addr,
                Op::MulHigh {
                    rd,
                    rn,
                    rm,
                    signed: op31 == 2,
                    is_64: true,
                },
            ))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Loads and stores
// ---------------------------------------------------------------------------

fn decode_atomic(word: u32, addr: u64) -> Option<Inst> {
    let size = |bits: u32| -> u8 { 1u8 << (bits & 3) };
    let rt = rd(word);
    let rn = rn(word);
    let rs = ((word >> 16) & 31) as Reg;
    let rt2 = ((word >> 10) & 31) as Reg;

    // LDAR / STLR.
    match word & 0xFFFF_FC00 {
        0xC8DF_FC00 | 0x88DF_FC00 | 0x08DF_FC00 | 0x48DF_FC00 => {
            let sz = size((word >> 30) & 3);
            return Some(make(
                word,
                addr,
                Op::LoadStore {
                    rt,
                    addr: MemAddr::Offset { rn, imm: 0 },
                    size: sz,
                    signed: false,
                    load: true,
                    reg64: sz == 8,
                    vector: false,
                },
            ));
        }
        0xC89F_FC00 | 0x889F_FC00 | 0x089F_FC00 | 0x489F_FC00 => {
            let sz = size((word >> 30) & 3);
            return Some(make(
                word,
                addr,
                Op::LoadStore {
                    rt,
                    addr: MemAddr::Offset { rn, imm: 0 },
                    size: sz,
                    signed: false,
                    load: false,
                    reg64: sz == 8,
                    vector: false,
                },
            ));
        }
        _ => {}
    }

    // Load/store exclusive, acquire/release and pair forms.
    // The single-register forms fix Rt2 = 11111 (bits 14:10); the pair forms carry Rt2 there,
    // so their key keeps only o0 (bit 15).
    let ex_key = if word & 0x0020_0000 != 0 {
        word & 0xFFE0_8000
    } else {
        word & 0xFFE0_FC00
    };
    let info = match ex_key {
        0xC840_7C00 | 0x8840_7C00 | 0x0840_7C00 | 0x4840_7C00 => Some((true, false, false, false)),
        0xC840_FC00 | 0x8840_FC00 | 0x0840_FC00 | 0x4840_FC00 => Some((true, true, false, false)),
        0xC800_7C00 | 0x8800_7C00 | 0x0800_7C00 | 0x4800_7C00 => Some((false, false, false, false)),
        0xC800_FC00 | 0x8800_FC00 | 0x0800_FC00 | 0x4800_FC00 => Some((false, false, true, false)),
        // LDXP/LDAXP/STXP/STLXP exist only with sz = 1x (32- and 64-bit registers).
        0xC860_0000 | 0x8860_0000 => Some((true, false, false, true)),
        0xC860_8000 | 0x8860_8000 => Some((true, true, false, true)),
        0xC820_0000 | 0x8820_0000 => Some((false, false, false, true)),
        0xC820_8000 | 0x8820_8000 => Some((false, false, true, true)),
        _ => None,
    };
    if let Some((load, acquire, release, pair)) = info {
        return Some(make(
            word,
            addr,
            Op::LoadStoreExclusive {
                rt,
                rt2,
                rs: if load { 31 } else { rs },
                rn,
                size: size((word >> 30) & 3),
                load,
                pair,
                acquire,
                release,
                vector: false,
            },
        ));
    }

    // LSE atomic read-modify-write.
    if (word & 0x3F20_0C00) == 0x3820_0000 {
        let op = match (word >> 12) & 0xf {
            0x0 => AtomicOp::Add,
            0x1 => AtomicOp::Clr,
            // opc = 010 is LDEOR and 011 is LDSET (they were swapped before 2026-11-26).
            0x2 => AtomicOp::Eor,
            0x3 => AtomicOp::Set,
            0x4 => AtomicOp::SMax,
            0x5 => AtomicOp::SMin,
            0x6 => AtomicOp::UMax,
            0x7 => AtomicOp::UMin,
            0x8 => AtomicOp::Swp,
            _ => return None,
        };
        let acquire = word & (1 << 23) != 0;
        let release = word & (1 << 22) != 0;
        return Some(make(
            word,
            addr,
            Op::Atomic {
                rs,
                rt,
                rn,
                size: size((word >> 30) & 3),
                op,
                acquire,
                release,
            },
        ));
    }

    // FEAT_LSE128 128-bit atomic read-modify-write: LDCLRP/LDSETP/SWPP and their
    // acquire/release variants. The encoding fixes size to 0b00, opc to 0b00 and bit 21 to 1;
    // bits 15:12 select the operation, Rs (bits 20:16) is the second register of the pair and
    // bits 11:10 are zero. Rt is the first (low) register and Rs the second (high) one.
    if (word & 0xFF20_0C00) == 0x1920_0000 {
        let op = match (word >> 12) & 0xf {
            0x1 => Atomic128Op::Clr,
            0x3 => Atomic128Op::Set,
            0x8 => Atomic128Op::Swp,
            // The other opcode values are reserved.
            _ => return Some(unallocated(word, addr)),
        };
        let rt = rd(word);
        let rt2 = ((word >> 16) & 31) as Reg;
        // The architectural pair must name two distinct registers, neither of them XZR.
        if rt == 31 || rt2 == 31 || rt == rt2 {
            return Some(unallocated(word, addr));
        }
        let acquire = word & (1 << 23) != 0;
        let release = word & (1 << 22) != 0;
        return Some(make(
            word,
            addr,
            Op::Atomic128 {
                rt,
                rt2,
                rn: ((word >> 5) & 31) as Reg,
                op,
                acquire,
                release,
            },
        ));
    }

    // CASP / CASPA / CASPL / CASPAL: `0 sz 001000 0 L 1 Rs o0 11111 Rn Rt` with sz = 0 (two
    // 32-bit registers) or 1 (two 64-bit registers). Rs and Rt name even-numbered pairs;
    // an odd register is CONSTRAINED UNPREDICTABLE and decodes as unallocated.
    match word & 0xFFA0_7C00 {
        0x0820_7C00 | 0x4820_7C00 => {
            if rs & 1 != 0 || rt & 1 != 0 {
                return Some(unallocated(word, addr));
            }
            return Some(make(
                word,
                addr,
                Op::Atomic {
                    rs,
                    rt,
                    rn,
                    size: if word & (1 << 30) != 0 { 8 } else { 4 },
                    op: AtomicOp::Casp,
                    acquire: word & 0x0040_0000 != 0,
                    release: word & 0x0000_8000 != 0,
                },
            ));
        }
        _ => {}
    }

    // CAS / CASA / CASL / CASAL in byte, half, word and doubleword widths.
    match word & 0xFFE0_FC00 {
        0x08A0_7C00 | 0x48A0_7C00 | 0x88A0_7C00 | 0xC8A0_7C00 | 0x08E0_7C00 | 0x48E0_7C00
        | 0x88E0_7C00 | 0xC8E0_7C00 | 0x08A0_FC00 | 0x48A0_FC00 | 0x88A0_FC00 | 0xC8A0_FC00
        | 0x08E0_FC00 | 0x48E0_FC00 | 0x88E0_FC00 | 0xC8E0_FC00 => {
            let acquire = word & 0x0040_0000 != 0;
            let release = word & 0x0000_8000 != 0;
            return Some(make(
                word,
                addr,
                Op::Atomic {
                    rs,
                    rt,
                    rn,
                    size: size((word >> 30) & 3),
                    op: AtomicOp::Cas,
                    acquire,
                    release,
                },
            ));
        }
        _ => {}
    }
    None
}

fn decode_load_store(word: u32, addr: u64) -> Option<Inst> {
    if let Some(inst) = decode_atomic(word, addr) {
        return Some(inst);
    }

    // PRFM/PRFUM are prefetch hints: they update no architectural state, so this model
    // decodes them to NOP. Matching them before the generic register-offset form also keeps
    // the reserved `option` bits (which the LSFE atomic floating-point stores reuse) from
    // being read as an addressing mode.
    if (word & 0xFFC0_0000) == 0xF980_0000      // PRFM (immediate)
        || (word & 0xFFE0_0C00) == 0xF8A0_0800  // PRFM (register)
        || (word & 0xFFE0_0C00) == 0xF880_0000
    // PRFUM (unscaled)
    {
        return Some(make(word, addr, Op::Nop));
    }

    // Load register (literal).
    if (word & 0x3B00_0000) == 0x1800_0000 {
        let opc = bits(word, 31, 30);
        let vector = word & 0x0400_0000 != 0;
        let imm = sx(bits(word, 23, 5), 19) << 2;
        if opc == 3 && !vector {
            return Some(make(word, addr, Op::Nop)); // PRFM
        }
        let (size, signed, reg64) = match (vector, opc) {
            (false, 0) => (4, false, false),
            (false, 1) => (8, false, true),
            (false, 2) => (4, true, true),
            (true, _) => (16, false, true),
            _ => return Some(unallocated(word, addr)),
        };
        return Some(make(
            word,
            addr,
            Op::LoadStore {
                rt: rd(word),
                addr: MemAddr::Literal { imm },
                size,
                signed,
                load: true,
                reg64,
                vector,
            },
        ));
    }

    // Load/store pair: opc 101 V mode imm7 Rt2 Rn Rt.
    if (word & 0x3A00_0000) == 0x2800_0000 {
        let opc = bits(word, 31, 30);
        let vector = word & 0x0400_0000 != 0;
        let mode = bits(word, 24, 23);
        let imm = sx(bits(word, 21, 15), 7);
        let rt = rd(word);
        let rt2 = ra(word);
        let r = rn(word);
        let (size, load, signed): (u8, bool, bool) = if vector {
            let size = match opc {
                0 => 4,
                1 => 8,
                2 => 16,
                _ => return Some(unallocated(word, addr)),
            };
            (size, mode != 0, false)
        } else {
            match opc {
                0 => (4, mode != 0, false),
                1 => (4, true, true), // LDPSW
                2 => (8, true, false),
                _ => return Some(unallocated(word, addr)),
            }
        };
        let scaled = imm << size.trailing_zeros();
        let mem = match mode {
            0b01 => MemAddr::PostIndex { rn: r, imm: scaled },
            0b11 => MemAddr::PreIndex { rn: r, imm: scaled },
            _ => MemAddr::Offset { rn: r, imm: scaled },
        };
        // Bit 22 is L: it distinguishes LDP/LDPSW from STP/STNP for both integer and SIMD.
        let is_load = word & 0x0040_0000 != 0;
        let _ = load;
        return Some(make(
            word,
            addr,
            Op::LoadStorePair {
                rt,
                rt2,
                addr: mem,
                size,
                load: is_load,
                signed: signed && is_load,
                vector,
            },
        ));
    }

    // Load/store register, unsigned immediate: size 111 V 01 opc imm12 Rn Rt.
    if (word & 0x3B00_0000) == 0x3900_0000 {
        let size_bits = bits(word, 31, 30);
        let vector = word & 0x0400_0000 != 0;
        let opc = bits(word, 23, 22);
        let imm12 = bits(word, 21, 10);
        let (size, signed, load, reg64, scale) = decode_ldst_fields(size_bits, opc, vector)?;
        let offset = (imm12 << scale) as i64;
        return Some(make(
            word,
            addr,
            Op::LoadStore {
                rt: rd(word),
                addr: MemAddr::Offset {
                    rn: rn(word),
                    imm: offset,
                },
                size,
                signed,
                load,
                reg64,
                vector,
            },
        ));
    }

    // Load/store register, unscaled / pre / post / register offset:
    // size 111 V 00 opc [imm9 | Rm option S] op2 Rn Rt.
    if (word & 0x3B00_0000) == 0x3800_0000 {
        let size_bits = bits(word, 31, 30);
        let vector = word & 0x0400_0000 != 0;
        let opc = bits(word, 23, 22);
        let (size, signed, load, reg64, scale) = decode_ldst_fields(size_bits, opc, vector)?;

        if word & 0x0020_0000 != 0 {
            // Register offset: bits 11:10 must be 10. The other values are the LSE atomics
            // (handled above), FEAT_LRCPC LDAPR (00, handled by decode_ext) and FEAT_PAuth
            // LDRAA/LDRAB (x1), which are never plain loads.
            if bits(word, 11, 10) != 0b10 {
                return Some(unallocated(word, addr));
            }
            let option = bits(word, 15, 13);
            // Only UXTW, LSL, SXTW and SXTX are allocated. The remaining three values are
            // reserved by the load/store encoding and are reused by FEAT_LSFE's atomic
            // floating-point stores (e.g. STFADD uses option 0b100), so they must not be
            // decoded as an ordinary load or store.
            if !matches!(option, 0b010 | 0b011 | 0b110 | 0b111) {
                return Some(unallocated(word, addr));
            }
            let s = word & 0x0000_1000 != 0;
            let shift = if s { scale } else { 0 };
            let extend = match option {
                0b010 => Some(ExtendType::Uxtw),
                0b110 => Some(ExtendType::Sxtw),
                0b111 => Some(ExtendType::Sxtx),
                _ => None,
            };
            return Some(make(
                word,
                addr,
                Op::LoadStore {
                    rt: rd(word),
                    addr: MemAddr::Register {
                        rn: rn(word),
                        rm: rm(word),
                        extend: extend.map(|kind| Extend { kind, amount: 0 }),
                        shift: shift as u8,
                    },
                    size,
                    signed,
                    load,
                    reg64,
                    vector,
                },
            ));
        }

        let imm9 = sx(bits(word, 20, 12), 9);
        let mode = bits(word, 11, 10);
        let mem = match mode {
            0b01 => MemAddr::PostIndex {
                rn: rn(word),
                imm: imm9,
            },
            0b11 => MemAddr::PreIndex {
                rn: rn(word),
                imm: imm9,
            },
            _ => MemAddr::Offset {
                rn: rn(word),
                imm: imm9,
            },
        };
        return Some(make(
            word,
            addr,
            Op::LoadStore {
                rt: rd(word),
                addr: mem,
                size,
                signed,
                load,
                reg64,
                vector,
            },
        ));
    }

    None
}

/// Map (size bits, opc, vector) to (access bytes, signed, load, reg64, address scale).
fn decode_ldst_fields(
    size_bits: u32,
    opc: u32,
    vector: bool,
) -> Option<(u8, bool, bool, bool, u32)> {
    if vector {
        // SIMD/FP register accesses: size selects B/H/S/D; the Q form uses size=0 with
        // opc=2 (store) or opc=3 (load).
        let (bytes, load) = match (size_bits, opc) {
            (0, 0) => (1, false),
            (0, 1) => (1, true),
            (0, 2) => (16, false),
            (0, 3) => (16, true),
            (1, 0) => (2, false),
            (1, 1) => (2, true),
            (2, 0) => (4, false),
            (2, 1) => (4, true),
            (3, 0) => (8, false),
            (3, 1) => (8, true),
            _ => return None,
        };
        return Some((bytes, false, load, true, bytes.trailing_zeros()));
    }
    let (size, scale) = match size_bits {
        0 => (1u8, 0u32),
        1 => (2, 1),
        2 => (4, 2),
        3 => (8, 3),
        _ => return None,
    };
    match opc {
        0 => Some((size, false, false, size == 8, scale)),
        1 => Some((size, false, true, size == 8, scale)),
        2 => {
            if size_bits == 3 {
                None
            } else {
                Some((size, true, true, true, scale))
            }
        }
        3 => {
            if size_bits == 3 {
                None
            } else {
                Some((size, true, true, false, scale))
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Floating point (scalar subset)
// ---------------------------------------------------------------------------

fn decode_fp(word: u32, addr: u64) -> Option<Inst> {
    // The scalar FP type field (bits 23:22) is 00 = binary32, 01 = binary64, 11 = binary16.
    // The binary16 forms are executed from the raw word by the interpreter's SIMD path, so
    // they are rejected here rather than decoded as their binary64 lookalikes.
    let fp_type = (word >> 22) & 3;
    if fp_type == 3 {
        return None;
    }
    // The binary16 two-register miscellaneous conversions and compares-against-zero use a
    // distinct opcode layout (bits 22:19 = 1111) whose type field reads like binary64.
    if (word & 0x5F7E_0000) == 0x5E78_0000 {
        return None;
    }
    let is_double = fp_type == 1;
    let opcode = word & 0xFFFF_FC00;

    // FMOV (scalar, immediate): 0 0 0 11110 type 1 0000 000 imm8 10000 Rd.
    if (word & 0xFFA0_1FE0) == 0x1E20_1000 {
        return Some(make(
            word,
            addr,
            Op::FpMovImm {
                rd: rd(word),
                imm8: bits(word, 20, 13) as u8,
                is_double,
            },
        ));
    }

    // FMOV between GPR and scalar FP registers, and FP register moves.
    match opcode {
        0x1E26_0000 => {
            return Some(make(
                word,
                addr,
                Op::FpMovGpr {
                    rd: rd(word),
                    rn: rn(word),
                    to_gpr: true,
                    is_64: false,
                    is_double: false,
                },
            ));
        }
        0x1E27_0000 => {
            return Some(make(
                word,
                addr,
                Op::FpMovGpr {
                    rd: rd(word),
                    rn: rn(word),
                    to_gpr: false,
                    is_64: false,
                    is_double: false,
                },
            ));
        }
        0x9E66_0000 => {
            return Some(make(
                word,
                addr,
                Op::FpMovGpr {
                    rd: rd(word),
                    rn: rn(word),
                    to_gpr: true,
                    is_64: true,
                    is_double: true,
                },
            ));
        }
        0x9E67_0000 => {
            return Some(make(
                word,
                addr,
                Op::FpMovGpr {
                    rd: rd(word),
                    rn: rn(word),
                    to_gpr: false,
                    is_64: true,
                    is_double: true,
                },
            ));
        }
        0x1E20_4000 => {
            return Some(make(
                word,
                addr,
                Op::FpMov {
                    rd: rd(word),
                    rn: rn(word),
                    is_double: false,
                },
            ));
        }
        0x1E60_4000 => {
            return Some(make(
                word,
                addr,
                Op::FpMov {
                    rd: rd(word),
                    rn: rn(word),
                    is_double: true,
                },
            ));
        }
        _ => {}
    }

    // FCSEL.
    let fcsel_key = word & 0xFFE0_0C00;
    if fcsel_key == 0x1E20_0C00 || fcsel_key == 0x1E60_0C00 {
        return Some(make(
            word,
            addr,
            Op::FpCondSelect {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                cond: Cond::from_bits(bits(word, 15, 12) as u8),
                is_double: fcsel_key == 0x1E60_0C00,
            },
        ));
    }

    // FCVT between single and double has only one source and one destination register.
    match opcode {
        0x1E62_4000 => {
            return Some(make(
                word,
                addr,
                Op::FpConvert {
                    rd: rd(word),
                    rn: rn(word),
                    op: FpConvertOp::Fp,
                    from: 8,
                    to: 4,
                },
            ));
        }
        0x1E22_C000 => {
            return Some(make(
                word,
                addr,
                Op::FpConvert {
                    rd: rd(word),
                    rn: rn(word),
                    op: FpConvertOp::Fp,
                    from: 4,
                    to: 8,
                },
            ));
        }
        _ => {}
    }

    // SCVTF / UCVTF.
    let is_64 = word & 0x8000_0000 != 0;
    match opcode {
        0x1E22_0000 | 0x9E22_0000 | 0x1E62_0000 | 0x9E62_0000 => {
            return Some(make(
                word,
                addr,
                Op::IntToFp {
                    rd: rd(word),
                    rn: rn(word),
                    unsigned: false,
                    is_64,
                    op: IntToFpOp::S,
                    is_double,
                },
            ));
        }
        0x1E23_0000 | 0x9E23_0000 | 0x1E63_0000 | 0x9E63_0000 => {
            return Some(make(
                word,
                addr,
                Op::IntToFp {
                    rd: rd(word),
                    rn: rn(word),
                    unsigned: true,
                    is_64,
                    op: IntToFpOp::U,
                    is_double,
                },
            ));
        }
        _ => {}
    }

    // FP-to-integer conversions. Bit 31 selects a 64-bit destination; the opcode lives in
    // bits 20:16 and its low bit selects the unsigned form.
    let conv_key = word & 0x7FFF_FC00;
    let conv_op = match conv_key {
        0x1E78_0000 | 0x1E38_0000 => Some(FpToIntOp::Z),
        0x1E79_0000 | 0x1E39_0000 => Some(FpToIntOp::Z),
        0x1E60_0000 | 0x1E20_0000 => Some(FpToIntOp::N),
        0x1E61_0000 | 0x1E21_0000 => Some(FpToIntOp::N),
        0x1E64_0000 | 0x1E24_0000 => Some(FpToIntOp::A),
        0x1E65_0000 | 0x1E25_0000 => Some(FpToIntOp::A),
        0x1E68_0000 | 0x1E28_0000 => Some(FpToIntOp::P),
        0x1E69_0000 | 0x1E29_0000 => Some(FpToIntOp::P),
        0x1E70_0000 | 0x1E30_0000 => Some(FpToIntOp::M),
        0x1E71_0000 | 0x1E31_0000 => Some(FpToIntOp::M),
        _ => None,
    };
    if let Some(op) = conv_op {
        let unsigned = matches!(
            conv_key,
            0x1E79_0000
                | 0x1E39_0000
                | 0x1E61_0000
                | 0x1E21_0000
                | 0x1E65_0000
                | 0x1E25_0000
                | 0x1E69_0000
                | 0x1E29_0000
                | 0x1E71_0000
                | 0x1E31_0000
        );
        return Some(make(
            word,
            addr,
            Op::FpToInt {
                rd: rd(word),
                rn: rn(word),
                unsigned,
                is_64,
                op,
                is_double,
            },
        ));
    }

    // Scalar unary operations (FABS/FNEG/FSQRT/FRINT*).
    let unary_key = (word & 0xFFFF_FC00) & !0x0040_0000;
    let unary_op = match unary_key {
        0x1E20_C000 => Some(FpUnaryOp::Abs),
        0x1E21_4000 => Some(FpUnaryOp::Neg),
        0x1E21_C000 => Some(FpUnaryOp::Sqrt),
        0x1E24_4000 => Some(FpUnaryOp::RoundN),
        0x1E24_C000 => Some(FpUnaryOp::RoundP),
        0x1E25_4000 => Some(FpUnaryOp::RoundM),
        0x1E25_C000 => Some(FpUnaryOp::RoundZ),
        0x1E26_4000 => Some(FpUnaryOp::RoundA),
        0x1E27_4000 => Some(FpUnaryOp::RoundX),
        0x1E27_C000 => Some(FpUnaryOp::RoundI),
        _ => None,
    };
    if let Some(op) = unary_op {
        return Some(make(
            word,
            addr,
            Op::FpUnary {
                rd: rd(word),
                rn: rn(word),
                op,
                is_double,
            },
        ));
    }

    // FCMP / FCMPE.
    if (word & 0x5F20_3C00) == 0x1E20_2000 {
        return Some(make(
            word,
            addr,
            Op::FpCompare {
                rn: rn(word),
                rm: rm(word),
                signal: word & 0x0000_0010 != 0,
                zero: word & 0x0000_0008 != 0,
            },
        ));
    }

    // Two-source arithmetic: 0 0 0 11110 type 1 Rm opcode 10 Rn Rd.
    if (word & 0x5F20_0000) == 0x1E20_0000 && (word & 0x0000_0C00) == 0x0000_0800 {
        let op = match bits(word, 15, 12) {
            0x0 => FpBinaryOp::Mul,
            0x1 => FpBinaryOp::Div,
            0x2 => FpBinaryOp::Add,
            0x3 => FpBinaryOp::Sub,
            0x4 => FpBinaryOp::Max,
            0x5 => FpBinaryOp::Min,
            0x6 => FpBinaryOp::MaxNm,
            0x7 => FpBinaryOp::MinNm,
            0x8 => FpBinaryOp::Nmul,
            0x9 => FpBinaryOp::Recps,
            0xB => FpBinaryOp::Rsqrts,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::FpBinary {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                op,
                is_double,
            },
        ));
    }

    // Fused multiply-add family: 000 11111 type 0/1 Rm 0/1 Ra Rn Rd.
    if (word & 0x5F00_0000) == 0x1F00_0000 {
        let negate = word & 0x0020_0000 != 0;
        let sub = word & 0x0000_8000 != 0;
        let op = match (negate, sub) {
            (false, false) => FpTernaryOp::Madd,
            (false, true) => FpTernaryOp::Msub,
            (true, false) => FpTernaryOp::Nmadd,
            (true, true) => FpTernaryOp::Nmsub,
        };
        return Some(make(
            word,
            addr,
            Op::FpTernary {
                rd: rd(word),
                rn: rn(word),
                rm: rm(word),
                ra: ra(word),
                op,
                is_double,
            },
        ));
    }

    None
}

// ---------------------------------------------------------------------------
// SVE (implemented VL = 256 bits)
// ---------------------------------------------------------------------------

/// Decode the implemented SVE integer subset.
///
/// SVE occupies reserved holes in the A64 encoding space. This runs after the NEON/FP families,
/// so it cannot steal an existing Advanced SIMD encoding, and it returns `None` for anything it
/// does not implement; the caller then reports `Op::Unallocated` rather than a wrong operation.
fn decode_sve(word: u32, addr: u64) -> Option<Inst> {
    // SVE/SME vector-length reads: `RDVL Xd, #imm` and `RDSVL Xd, #imm`. Both put a signed
    // 6-bit immediate in bits 10:5, the destination in bits 4:0 and bit 11 selects the
    // streaming form. This key is exact, so it cannot capture anything else in the space.
    match word & 0xFFFF_F800 {
        0x04BF_5000 | 0x04BF_5800 => {
            return Some(make(
                word,
                addr,
                Op::SveRdVl {
                    rd: rd(word),
                    imm: sx(bits(word, 10, 5), 6) as i8,
                    streaming: word & 0x0000_0800 != 0,
                },
            ));
        }
        _ => {}
    }

    // The unpredicated bitwise logical group is matched first: its register form sets bit 21
    // inside the reduction class, which the reduction masks have to exclude (they used to claim
    // `AND/ORR/EOR/BIC` as SADDV/UADDV and the SVE2.1 quadword reductions).
    if let Some(inst) = decode_sve_unpredicated_logical(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve_pairwise(word, addr) {
        return Some(inst);
    }
    // The floating-point families live in their own opcode groups (`0x04`, `0x05`, `0x25`,
    // `0x64` and `0x65`) and do not overlap the integer SVE/SVE2 groups, so they are matched
    // first and the integer decoders below are unchanged.
    decode_sve_fp(word, addr)
        .or_else(|| decode_sve_fp8(word, addr))
        .or_else(|| decode_sve_fp_mla_long(word, addr))
        .or_else(|| decode_sve_fp_matrix(word, addr))
        .or_else(|| decode_sve_permute(word, addr))
        .or_else(|| decode_sve_prefetch(word, addr))
        .or_else(|| decode_sve2p1_qelement(word, addr))
        .or_else(|| decode_sve_mem2(word, addr))
        .or_else(|| decode_sve_nontemporal(word, addr))
        .or_else(|| decode_sve_predicated(word, addr))
        .or_else(|| decode_sve_vector(word, addr))
        .or_else(|| decode_sve_reduce(word, addr))
        .or_else(|| decode_sve_predicate(word, addr))
        .or_else(|| decode_sve_ldst(word, addr))
        .or_else(|| decode_sve_aes(word, addr))
        .or_else(|| decode_sve2(word, addr))
        .or_else(|| decode_sve2p1_quad(word, addr))
        .or_else(|| decode_sve2p1_misc(word, addr))
        .or_else(|| decode_sve2p2(word, addr))
        .or_else(|| decode_sve2p3(word, addr))
        .or_else(|| decode_sve_imm_moves(word, addr))
        .or_else(|| crate::decode_sve_gap::decode_sve_gap(word, addr))
}

/// `DUP (immediate)`, `CPY (immediate)`, `DUP (indexed)` and the predicated FP arithmetic with
/// an immediate constant: FEAT_SVE encodings that compilers emit in nearly every vectorised
/// loop. Matched last, so they cannot shadow an earlier class.
fn decode_sve_imm_moves(word: u32, addr: u64) -> Option<Inst> {
    let size = SveSize::from_bits(bits(word, 23, 22));
    let zd = (word & 0x1f) as Reg;
    let shifted_imm = |word: u32| -> Option<i16> {
        let imm = (word >> 5) as u8 as i8 as i16;
        if word & 0x2000 == 0 {
            Some(imm)
        } else if size == SveSize::B {
            None
        } else {
            Some(imm << 8)
        }
    };
    // MUL Zdn.T, Zdn.T, #imm: 00100101 size 110 000 110 imm8 Zdn.
    if (word & 0xFF3F_E000) == 0x2530_C000 {
        return Some(make(
            word,
            addr,
            Op::SveMulImm {
                zdn: zd,
                imm: (word >> 5) as u8 as i8,
                size,
            },
        ));
    }
    // ADDVL/ADDPL (bit 11 clear) and ADDSVL/ADDSPL (bit 11 set): 00000100 0p1 Rn 0101s imm6 Rd.
    if (word & 0xFFA0_F000) == 0x0420_5000 {
        return Some(make(
            word,
            addr,
            Op::SveAddVl {
                rd: (word & 0x1f) as Reg,
                rn: bits(word, 20, 16) as Reg,
                imm: sx(bits(word, 10, 5), 6) as i8,
                pred: word & 0x0040_0000 != 0,
                streaming: word & 0x800 != 0,
            },
        ));
    }
    // LDR/STR Zt|Pt, [Xn|SP{, #imm, MUL VL}]: 1x000101 10 imm9h 0p0 imm9l Rn Rt (p = 1 for Z;
    // the predicate forms also fix bit 4 to zero).
    let ldr_str = match word & 0xFFC0_E000 {
        0x8580_4000 => Some((false, false)),
        0xE580_4000 => Some((false, true)),
        0x8580_0000 if word & 0x10 == 0 => Some((true, false)),
        0xE580_0000 if word & 0x10 == 0 => Some((true, true)),
        _ => None,
    };
    if let Some((pred, store)) = ldr_str {
        let imm9 = (bits(word, 21, 16) << 3) | bits(word, 12, 10);
        return Some(make(
            word,
            addr,
            Op::SveLdrStr {
                rt: (word & 0x1f) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                imm: sx(imm9, 9) as i16,
                pred,
                store,
            },
        ));
    }
    // DUP Zd.T, #imm{, LSL #8}: 00100101 size 111 000 11 sh imm8 Zd.
    if (word & 0xFF3F_C000) == 0x2538_C000 {
        let imm = shifted_imm(word)?;
        return Some(make(word, addr, Op::SveDupImm { zd, imm, size }));
    }
    // CPY Zd.T, Pg/<ZM>, #imm{, LSL #8}: 00000101 size 01 Pg 0 M sh imm8 Zd.
    if (word & 0xFF30_8000) == 0x0510_0000 {
        let imm = shifted_imm(word)?;
        return Some(make(
            word,
            addr,
            Op::SveCpyImm {
                zd,
                pg: bits(word, 19, 16) as Reg,
                imm,
                size,
                merging: word & 0x4000 != 0,
            },
        ));
    }
    // DUP Zd.T, Zn.T[imm]: 00000101 imm2 1 tsz 001000 Zn Zd; the lowest set bit of tsz
    // selects the element size and the bits above it (with imm2) the index.
    if (word & 0xFF20_FC00) == 0x0520_2000 {
        let imm = (bits(word, 23, 22) << 5) | bits(word, 20, 16);
        let tsz = bits(word, 20, 16);
        if tsz == 0 {
            return None;
        }
        let esize_log2 = tsz.trailing_zeros() as u8;
        return Some(make(
            word,
            addr,
            Op::SveDupIndexed {
                zd,
                zn: ((word >> 5) & 0x1f) as Reg,
                esize_log2,
                index: (imm >> (esize_log2 + 1)) as u8,
            },
        ));
    }
    // FADD/FSUB/FMUL/FSUBR/FMAXNM/FMINNM/FMAX/FMIN Zdn.T, Pg/M, Zdn.T, #const:
    // 01100101 size 011 opc 100 Pg 0000 i1 Zdn.
    if (word & 0xFF38_E3C0) == 0x6518_8000 && size != SveSize::B {
        let (op, reversed) = match bits(word, 18, 16) {
            0 => (SveFpBinaryOp::Add, false),
            1 => (SveFpBinaryOp::Sub, false),
            2 => (SveFpBinaryOp::Mul, false),
            3 => (SveFpBinaryOp::Sub, true),
            4 => (SveFpBinaryOp::MaxNm, false),
            5 => (SveFpBinaryOp::MinNm, false),
            6 => (SveFpBinaryOp::Max, false),
            _ => (SveFpBinaryOp::Min, false),
        };
        return Some(make(
            word,
            addr,
            Op::SveFpArithImm {
                zdn: zd,
                pg: bits(word, 12, 10) as Reg,
                size,
                op,
                reversed,
                one: word & 0x20 != 0,
            },
        ));
    }
    None
}

/// `AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D` and `AND/ORR/EOR Zdn.T, Zdn.T, #imm` (unpredicated).
///
/// Both classes are FEAT_SVE. The register form fixes bit 21 and bits 15:10 to `001100` and puts
/// the operation in bits 23:22 (`00` AND, `01` ORR, `10` EOR, `11` BIC); there is no element
/// size, the operation is whole-register bitwise. The immediate form fixes bits 21:18 to zero and
/// puts AND/ORR/EOR in the same two bits (`11` is MOV (immediate), a different instruction),
/// with the 13-bit `N:immr:imms` modified immediate at 17:5 and the destructive destination in
/// 4:0. The assembler's `ORN`/`EON` spellings are ORR/EOR with the inverted immediate.
fn decode_sve_unpredicated_logical(word: u32, addr: u64) -> Option<Inst> {
    let zd = (word & 0x1f) as Reg;

    // Register form: AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D.
    if (word & 0xFF20_FC00) == 0x0420_3000 {
        let zn = ((word >> 5) & 0x1f) as Reg;
        let zm = ((word >> 16) & 0x1f) as Reg;
        let op = match bits(word, 23, 22) {
            0 => SveLogicalOp::And,
            1 => SveLogicalOp::Orr,
            2 => SveLogicalOp::Eor,
            _ => SveLogicalOp::Bic,
        };
        return Some(make(word, addr, Op::SveLogical { zd, zn, zm, op }));
    }

    // Immediate form: AND/ORR/EOR Zdn.T, Zdn.T, #imm.
    if (word & 0x003C_0000) != 0 {
        return None;
    }
    let op = match word & 0xFFC0_0000 {
        0x0500_0000 => SveLogicalImmOp::Orr,
        0x0540_0000 => SveLogicalImmOp::Eor,
        0x0580_0000 => SveLogicalImmOp::And,
        _ => return None,
    };
    let (imm, size) = sve_logical_imm_from_word(word)?;
    Some(make(
        word,
        addr,
        Op::SveLogicalImm {
            zdn: zd,
            imm,
            size,
            op,
        },
    ))
}

/// Decode the FEAT_SVE2p1 quadword-permute group: `DUPQ`, `EXTQ` and
/// `ZIPQ1/ZIPQ2/UZPQ1/UZPQ2`.
///
/// This runs after every previously implemented SVE family so it cannot change an existing
/// decode. The encodings were produced with LLVM 18.1.3 (`-march=armv9.4-a+sve2p1`) and
/// cross-checked against the Arm ARM 2025-12 encoding diagrams; binutils 2.42 has no
/// FEAT_SVE2p1 extension and rejects every one of these mnemonics.
fn decode_sve2p1_quad(word: u32, addr: u64) -> Option<Inst> {
    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;

    // DUPQ: 0000 0101 001 i1:tsz 0010 0100 1nnn ndddd. The element size is the lowest set bit
    // of the four-bit tsz field and the in-segment element index occupies the bits above it,
    // so the five-bit i1:tsz field encodes both (tsz == 0000 is UNDEFINED).
    if (word & 0xFFE0_FC00) == 0x0520_2400 {
        let tsz = (word >> 16) & 0xf;
        if tsz == 0 {
            return None;
        }
        let lsb = tsz.trailing_zeros();
        let index = ((word >> 16) & 0x1f) >> (lsb + 1);
        return Some(make(
            word,
            addr,
            Op::SveDupQ {
                zd,
                zn,
                size: SveSize::from_bits(lsb),
                index: index as u8,
            },
        ));
    }

    // EXTQ: 0000 0101 0110 imm4 0010 0100 1mmm mddd. The .B suffix is the only one the
    // architecture defines, so the byte element size is implicit in the fixed opcode.
    if (word & 0xFFF0_FC00) == 0x0560_2400 {
        return Some(make(
            word,
            addr,
            Op::SveExtQ {
                zdn: zd,
                // EXTQ is destructive: the second source is in bits 9:5 and the first
                // source (also the destination) in 4:0.
                zm: ((word >> 5) & 0x1f) as Reg,
                imm: ((word >> 16) & 0xf) as u8,
            },
        ));
    }

    // FEAT_SVE2p1 quadword reductions: the same 0x0400_2000 key as the SVE reductions to
    // scalar, but with operation codes those decoders reject. Bits 15:13 = 001, size in
    // 23:22, Pg in 12:10, Zn in 9:5 and the 128-bit SIMD&FP destination Vd in 4:0.
    // Bit 21 is part of the decoded class: the unpredicated `AND/ORR/EOR/BIC` group sets it,
    // and the operation codes below all leave it clear. Without the bit the mask claims that
    // whole logical group as quadword reductions.
    if (word & 0xFF20_E000) == 0x0400_2000 {
        let op = match bits(word, 20, 16) {
            0x05 => SveReduceOp::SAdd,
            0x0C => SveReduceOp::SMax,
            0x0D => SveReduceOp::UMax,
            0x0E => SveReduceOp::SMin,
            0x0F => SveReduceOp::UMin,
            0x1C => SveReduceOp::Orr,
            0x1D => SveReduceOp::Eor,
            0x1E => SveReduceOp::And,
            _ => return None,
        };
        // ADDQV is the only form that implements the signed/unsigned-shaped reducer with
        // wrapping addition, so it reuses SAdd (its sum is identical to UAdd modulo esize).
        return Some(make(
            word,
            addr,
            Op::SveQuadReduce {
                vd: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                op,
            },
        ));
    }

    // FEAT_SVE2p1 floating-point quadword reductions: 0x6400_A000 with bits 21:16 selecting
    // the operation and the usual H/S/D sizes (size 00 is unallocated for floating point).
    if (word & 0xFF00_E000) == 0x6400_A000 {
        let size = SveSize::from_bits(bits(word, 23, 22));
        if size == SveSize::B {
            return None;
        }
        // Bit 21 set is the BFMLSLB/BFMLSLT family.
        let op = match bits(word, 21, 16) {
            0x10 => SveFpQuadReduceOp::Add,
            0x14 => SveFpQuadReduceOp::MaxNm,
            0x15 => SveFpQuadReduceOp::MinNm,
            0x16 => SveFpQuadReduceOp::Max,
            0x17 => SveFpQuadReduceOp::Min,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::SveFpQuadReduce {
                vd: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                size,
                op,
            },
        ));
    }

    // ZIPQ1/ZIPQ2/UZPQ1/UZPQ2: 0100 0100 size 0 Zzzzz 1110 kk Znnnn Zdddd. Bit 11 selects
    // UZP and bit 10 the upper half; all four element sizes are allocated.
    if (word & 0xFF20_F000) == 0x4400_E000 {
        let kind = match (word >> 10) & 3 {
            0 => SveQuadPermuteKind::Zip1,
            1 => SveQuadPermuteKind::Zip2,
            2 => SveQuadPermuteKind::Uzp1,
            _ => SveQuadPermuteKind::Uzp2,
        };
        return Some(make(
            word,
            addr,
            Op::SveQuadPermute {
                zd,
                zn,
                zm,
                size: SveSize::from_bits(bits(word, 23, 22)),
                kind,
            },
        ));
    }

    None
}

/// Decode the FEAT_SVE2p1 scalar/permute group that is not part of the quadword
/// permute decoder: `SCLAMP/UCLAMP`, `FCLAMP`, `REVD`, the register-pair
/// `SQCVTN/UQCVTN/SQCVTUN` converts, `TBLQ/TBXQ`, `PSEL` and `BFMLSLB/T`.
///
/// These encodings were assembled with LLVM 18.1.3 (`-march=armv9.4-a+sve2p1`)
/// except `REVD` and `PSEL`, which LLVM 18 rejects; those two are taken from
/// the Arm ARM 2025-12 encoding diagrams and the qemu decode tables. qemu
/// 8.2.2 raises SIGILL for every form here, so semantics are pinned by the Arm
/// pseudocode and the multi-VL unit tests rather than a differential guest.
fn decode_sve2p1_misc(word: u32, addr: u64) -> Option<Inst> {
    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;

    // SCLAMP/UCLAMP Zdn.T, Zn.T, Zm.T: 0100 0100 size 0 Zm 11000 U Rn Rd, where bit
    // 10 selects the unsigned form and the destination is also the first source.
    if (word & 0xFF20_F800) == 0x4400_C000 {
        return Some(make(
            word,
            addr,
            Op::SveClamp {
                zdn: zd,
                zn,
                zm,
                size: SveSize::from_bits(bits(word, 23, 22)),
                unsigned: word & 0x400 != 0,
            },
        ));
    }

    // FCLAMP Zdn.T, Zn.T, Zm.T: 0110 0100 size 1 Zm 001001 Rn Rd.
    // Size 00 is BFCLAMP (FEAT_SVE_B16B16), which is not implemented.
    if (word & 0xFF20_FC00) == 0x6420_2400 && bits(word, 23, 22) != 0 {
        return Some(make(
            word,
            addr,
            Op::SveFpClamp {
                zdn: zd,
                zn,
                zm,
                size: SveSize::from_bits(bits(word, 23, 22)),
            },
        ));
    }

    // REVD Zd.Q, Pg/M|Z, Zn.Q: 0000 0101 00 101110 10 M Pg Rn Rd, where M (bit 13)
    // selects merging (FEAT_SVE2p1) or zeroing (FEAT_SVE2p2). The .Q suffix is implicit in
    // the fixed size field (00) and the 128-bit lane width.
    if (word & 0xFFFF_C000) == 0x052E_8000 {
        return Some(make(
            word,
            addr,
            Op::SveRevD {
                zd,
                pg: ((word >> 10) & 7) as Reg,
                zn,
                merging: word & 0x2000 == 0,
            },
        ));
    }

    // SQRSHRN/UQRSHRN/SQRSHRUN Zd.H, {Zn.S, Zn+1.S}, #shift (FEAT_SVE2p1). The
    // five-bit immediate is 32 - shift, so 0 encodes a shift of 32.
    if (word & 0xFFE0_FC20) == 0x45A0_2800
        || (word & 0xFFE0_FC20) == 0x45A0_3800
        || (word & 0xFFE0_FC20) == 0x45A0_0800
    {
        let op = match (bits(word, 13, 13), bits(word, 12, 10)) {
            (1, 0b010) => SveCvtnShiftOp::Sqshrn,
            (1, 0b110) => SveCvtnShiftOp::Uqshrn,
            (0, 0b010) => SveCvtnShiftOp::Sqshrun,
            _ => return None,
        };
        let encoded = bits(word, 20, 16) as u8;
        return Some(make(
            word,
            addr,
            Op::Sve2CvtnShift {
                zd: (word & 0x1f) as Reg,
                zn: (((word >> 6) & 0xf) * 2) as Reg,
                op,
                shift: if encoded == 0 { 32 } else { 32 - encoded },
            },
        ));
    }

    // SQCVTN/UQCVTN/SQCVTUN Zd.T, {Zn.T2, Zn+1.T2}: 0100 0101 00 1 10001 010 op 0000 0 Rn Rd.
    // The destination is half as wide as the two interleaved sources and the encoded
    // register field is the even first source.
    if (word & 0xFFFF_E020) == 0x4531_4000 {
        let op = match bits(word, 12, 10) {
            0b000 => SveCvtnOp::Sqcvtn,
            0b010 => SveCvtnOp::Uqcvtn,
            0b100 => SveCvtnOp::Sqcvtun,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2Cvtn {
                zd,
                zn: (((word >> 6) & 0xf) * 2) as Reg,
                size: SveSize::H,
                op,
            },
        ));
    }

    // TBLQ Zd.T, Zn.T, Zm.T: 0100 0100 size 0 Zm 111110 Rn Rd.
    if (word & 0xFF20_FC00) == 0x4400_F800 {
        return Some(make(
            word,
            addr,
            Op::SveTblQ {
                zd,
                zn,
                zm,
                size: SveSize::from_bits(bits(word, 23, 22)),
                merge: false,
            },
        ));
    }
    // TBXQ Zd.T, Zn.T, Zm.T: 0000 0101 size 1 Zm 001101 Rn Rd.
    if (word & 0xFF20_FC00) == 0x0520_3400 {
        return Some(make(
            word,
            addr,
            Op::SveTblQ {
                zd,
                zn,
                zm,
                size: SveSize::from_bits(bits(word, 23, 22)),
                merge: true,
            },
        ));
    }

    // PTRUE Pn.T: the canonical all-true predicate-as-counter value.
    if (word & 0xFF3F_FFF8) == 0x2520_7810 {
        return Some(make(
            word,
            addr,
            Op::SvePtrueCounter {
                pd: 8 + (word & 7) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
            },
        ));
    }

    // CNTP Xd, PNn.T, vlx2/vlx4.
    if (word & 0xFF3F_FA00) == 0x2520_8200 {
        return Some(make(
            word,
            addr,
            Op::SveCntpCounter {
                rd: (word & 0x1f) as Reg,
                pn: ((word >> 5) & 0xf) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                width_log2: 1 + ((word >> 10) & 1) as u8,
            },
        ));
    }

    // WHILE<cc> {Pd, Pd+1}, Xn, Xm.
    if (word & 0xFF20_F010) == 0x2520_5010 {
        let lt = word & 0x400 != 0;
        let eq = word & 1 != 0;
        return Some(make(
            word,
            addr,
            Op::SveWhilePair {
                pd: (((word >> 1) & 7) * 2) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                rm: ((word >> 16) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                unsigned: word & 0x800 != 0,
                or_equal: if lt { eq } else { !eq },
                less: lt,
            },
        ));
    }

    // WHILE<cc> PNd.T, Xn, Xm, vlx2/vlx4.
    if (word & 0xFF20_F010) == 0x2520_4010 || (word & 0xFF20_F010) == 0x2520_6010 {
        let lt = word & 0x400 != 0;
        let eq = word & 8 != 0;
        let width_log2 = if (word & 0xF000) == 0x4000 { 1 } else { 2 };
        return Some(make(
            word,
            addr,
            Op::SveWhileCounter {
                pd: 8 + (word & 7) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                rm: ((word >> 16) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                unsigned: word & 0x800 != 0,
                or_equal: if lt { eq } else { !eq },
                less: lt,
                width_log2,
            },
        ));
    }

    // SDOT/UDOT (2-way, FEAT_SVE2p1): halfword sources accumulated into 32-bit elements.
    // The vector form has bits 23:21 = 000; the indexed form 100 and a two-bit group index.
    if (word & 0xFFE0_FC00) == 0x4400_C800 || (word & 0xFFE0_FC00) == 0x4400_CC00 {
        return Some(make(
            word,
            addr,
            Op::Sve2p1Dot {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                kind: if word & 0x400 != 0 {
                    SveDotKind::Unsigned
                } else {
                    SveDotKind::Signed
                },
                index: None,
            },
        ));
    }
    if (word & 0xFFE0_FC00) == 0x4480_C800 || (word & 0xFFE0_FC00) == 0x4480_CC00 {
        return Some(make(
            word,
            addr,
            Op::Sve2p1Dot {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 7) as Reg,
                kind: if word & 0x400 != 0 {
                    SveDotKind::Unsigned
                } else {
                    SveDotKind::Signed
                },
                index: Some(bits(word, 20, 19) as u8),
            },
        ));
    }

    // LD1B/H/W/D and ST1B/H/W/D with two or four consecutive registers. The
    // predicate-as-counter is PN8-PN15 in 12:10 and bit 15 selects the four-register form.
    // The low bit of the Zt field is the N (non-temporal) bit, so the destination group
    // starts at an even or four-aligned register and `word & 0x1f` is not the register.
    if (word & 0xFF80_0000) == 0xA000_0000 {
        let store = word & 0x0020_0000 != 0;
        let immediate = word & 0x0040_0000 != 0;
        let nregs = if word & 0x8000 != 0 { 4 } else { 2 };
        let addressing = if immediate {
            SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8)
        } else {
            SveAddr::Scalar {
                rm: ((word >> 16) & 0x1f) as Reg,
            }
        };
        let zt = if nregs == 4 {
            (word & 0x1c) as Reg
        } else {
            (word & 0x1e) as Reg
        };
        return Some(make(
            word,
            addr,
            Op::SveLdStConsecutive {
                zt,
                pn: 8 + ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                msize: SveSize::from_bits(bits(word, 14, 13)),
                nregs,
                stride: 1,
                nontemporal: word & 1 != 0,
                addr: addressing,
                store,
            },
        ));
    }

    // FEAT_SME2 strided register groups: the same contiguous memory access and
    // predicate-as-counter, but the destination registers are strided by eight (two
    // registers) or four (four registers) and the encoded register is T:Zt. Bit 3 is the
    // N (non-temporal) bit.
    if (word & 0xFF00_0000) == 0xA100_0000 && word & 0x0080_0000 == 0 {
        let store = word & 0x0020_0000 != 0;
        let immediate = word & 0x0040_0000 != 0;
        let nregs = if word & 0x8000 != 0 { 4 } else { 2 };
        let (stride, base_mask) = if nregs == 4 {
            (4u8, 0x3u32)
        } else {
            (8u8, 0x7u32)
        };
        let zt = (((word >> 4) & 1) * 16 + (word & base_mask)) as Reg;
        let addressing = if immediate {
            SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8)
        } else {
            SveAddr::Scalar {
                rm: ((word >> 16) & 0x1f) as Reg,
            }
        };
        return Some(make(
            word,
            addr,
            Op::SveLdStConsecutive {
                zt,
                pn: 8 + ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                msize: SveSize::from_bits(bits(word, 14, 13)),
                nregs,
                stride,
                nontemporal: word & 8 != 0,
                addr: addressing,
                store,
            },
        ));
    }

    // LD2Q/LD3Q/LD4Q and ST2Q/ST3Q/ST4Q. The 128-bit element size is implicit; the
    // register count occupies the size field and the Q-specific marker bits keep the
    // normal LD1/LD2/LD3/LD4 structure forms out of this decoder.
    if bits(word, 31, 25) == 0b1010010 {
        let nreg_field = bits(word, 24, 23);
        if nreg_field != 0 {
            let nregs = (nreg_field + 1) as u8;
            let scalar = bits(word, 22, 21) == 0b01 && bits(word, 15, 13) == 0b100;
            let immediate =
                bits(word, 22, 21) == 0 && word & 0x0010_0000 != 0 && bits(word, 15, 13) == 0b111;
            if scalar || immediate {
                let addressing = if scalar {
                    SveAddr::Scalar {
                        rm: ((word >> 16) & 0x1f) as Reg,
                    }
                } else {
                    SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8)
                };
                return Some(make(
                    word,
                    addr,
                    Op::SveLdStQuad {
                        zt: (word & 0x1f) as Reg,
                        pg: ((word >> 10) & 7) as Reg,
                        rn: ((word >> 5) & 0x1f) as Reg,
                        nregs,
                        addr: addressing,
                        store: false,
                    },
                ));
            }
        }
    }
    if bits(word, 31, 24) == 0xE4 && bits(word, 15, 13) == 0 {
        let nreg_field = bits(word, 23, 22);
        if nreg_field != 0 {
            let nregs = (nreg_field + 1) as u8;
            let scalar = word & 0x0020_0000 != 0;
            let addressing = if scalar {
                SveAddr::Scalar {
                    rm: ((word >> 16) & 0x1f) as Reg,
                }
            } else {
                SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8)
            };
            return Some(make(
                word,
                addr,
                Op::SveLdStQuad {
                    zt: (word & 0x1f) as Reg,
                    pg: ((word >> 10) & 7) as Reg,
                    rn: ((word >> 5) & 0x1f) as Reg,
                    nregs,
                    addr: addressing,
                    store: true,
                },
            ));
        }
    }

    // PMOV Zd.T, Pn.T and PMOV Pd.T, Zn.T: bit-plane moves between the predicate
    // element bits and bit `imm` of every vector element. The vector form is the
    // predicate form with bit 16 set.
    let pmov = if (word & 0xFFFF_FC00) == 0x052A_3800 {
        Some((SveSize::B, 0, false))
    } else if (word & 0xFFFD_FC00) == 0x052C_3800 {
        Some((SveSize::H, bits(word, 17, 17) as u8, false))
    } else if (word & 0xFFF9_FC00) == 0x0568_3800 {
        Some((SveSize::S, bits(word, 18, 17) as u8, false))
    } else if (word & 0xFFB9_FC00) == 0x05A8_3800 {
        Some((
            SveSize::D,
            ((bits(word, 22, 22) << 2) | bits(word, 18, 17)) as u8,
            false,
        ))
    } else if (word & 0xFFFF_FC00) == 0x052B_3800 {
        Some((SveSize::B, 0, true))
    } else if (word & 0xFFFD_FC00) == 0x052D_3800 {
        Some((SveSize::H, bits(word, 17, 17) as u8, true))
    } else if (word & 0xFFF9_FC00) == 0x0569_3800 {
        Some((SveSize::S, bits(word, 18, 17) as u8, true))
    } else if (word & 0xFFB9_FC00) == 0x05A9_3800 {
        Some((
            SveSize::D,
            ((bits(word, 22, 22) << 2) | bits(word, 18, 17)) as u8,
            true,
        ))
    } else {
        None
    };
    if let Some((size, index, to_vector)) = pmov {
        return Some(make(
            word,
            addr,
            if to_vector {
                Op::SvePMovToVec {
                    zd: (word & 0x1f) as Reg,
                    pn: ((word >> 5) & 0xf) as Reg,
                    size,
                    index,
                }
            } else {
                Op::SvePMovToPred {
                    pd: (word & 0xf) as Reg,
                    zn: ((word >> 5) & 0x1f) as Reg,
                    size,
                    index,
                }
            },
        ));
    }

    // PEXT Pd.T, PNn.T[imm] (one destination) and the two-destination form.
    if (word & 0xFF3F_FC10) == 0x2520_7010 {
        return Some(make(
            word,
            addr,
            Op::SvePext {
                pd: (word & 0xf) as Reg,
                pn: 8 + ((word >> 5) & 7) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                imm: bits(word, 9, 8) as u8,
                count: 1,
            },
        ));
    }
    if (word & 0xFF3F_FE10) == 0x2520_7410 {
        return Some(make(
            word,
            addr,
            Op::SvePext {
                pd: (word & 0xf) as Reg,
                pn: 8 + ((word >> 5) & 7) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                imm: bits(word, 8, 8) as u8,
                count: 2,
            },
        ));
    }

    // PSEL Pd.T, Pn.T, Pm.T[Wv, #imm]: 0010 0101 i1 tszh 1 tszl Rv 0 1 Pn 0 Pm 0 Pd.
    // The one-hot tszh:tszl encoding also carries the element index.
    if (word & 0xFF20_C210) == 0x2520_4000 {
        let i1 = (word >> 23) & 1;
        let tszh = (word >> 22) & 1;
        let tszl = (word >> 18) & 7;
        let (size, imm) = if tszl & 1 != 0 {
            (SveSize::B, (i1 << 3) | (tszh << 2) | (tszl >> 1))
        } else if tszl & 2 != 0 {
            (SveSize::H, (i1 << 2) | (tszh << 1) | (tszl >> 2))
        } else if tszl & 4 != 0 {
            (SveSize::S, (i1 << 1) | tszh)
        } else if tszh != 0 {
            (SveSize::D, i1)
        } else {
            return None;
        };
        return Some(make(
            word,
            addr,
            Op::SvePsel {
                pd: (word & 0xf) as Reg,
                pn: ((word >> 10) & 0xf) as Reg,
                pm: ((word >> 5) & 0xf) as Reg,
                size,
                rv: ((word >> 16) & 3) as u8,
                imm: imm as u8,
            },
        ));
    }

    // BFMLALB/T (vectors): 0110 0100 11 1 Zm 1000 0 T Rn Rd.
    if (word & 0xFFE0_F800) == 0x64E0_8000 {
        return Some(make(
            word,
            addr,
            Op::SveBfMla {
                zda: zd,
                zn,
                zm,
                top: word & 0x400 != 0,
                index: None,
            },
        ));
    }
    // BFMLALB/T (indexed): 0110 0100 111 Zm 0100 T' 0 Rn Rd.
    if (word & 0xFFE0_F000) == 0x64E0_4000 {
        return Some(make(
            word,
            addr,
            Op::SveBfMla {
                zda: zd,
                zn,
                zm: ((word >> 16) & 7) as Reg,
                top: word & 0x400 != 0,
                index: Some(((bits(word, 20, 19) << 1) | bits(word, 11, 11)) as u8),
            },
        ));
    }
    // BFMLSLB/T (vectors): 0110 0100 11 1 Zm 1010 0 T Rn Rd.
    if (word & 0xFFE0_F800) == 0x64E0_A000 {
        return Some(make(
            word,
            addr,
            Op::SveBfMlsl {
                zda: zd,
                zn,
                zm,
                top: word & 0x400 != 0,
                index: None,
            },
        ));
    }
    // BFMLSLB/T (indexed): 0110 0100 11 1 Zm 0110 T' 0 Rn Rd with the two-bit
    // segment index in 20:19 and its low bit in 11.
    if (word & 0xFFE0_F000) == 0x64E0_6000 {
        return Some(make(
            word,
            addr,
            Op::SveBfMlsl {
                zda: zd,
                zn,
                zm: ((word >> 16) & 7) as Reg,
                top: word & 0x400 != 0,
                index: Some(((bits(word, 20, 19) << 1) | bits(word, 11, 11)) as u8),
            },
        ));
    }

    None
}

/// Decode the FEAT_SVE2p2 forms that have no SVE1/SVE2 encoding of their own:
/// FRINT32Z/FRINT32X/FRINT64Z/FRINT64X (merging and zeroing), FIRSTP and LASTP.
///
/// COMPACT .B/.H and the zeroing REVD .Q are handled by the decoders that already own
/// their SVE1/SVE2.1 encodings. The tables are the Arm ARM 2025-12 encoding diagrams; LLVM
/// 18.1.3 and 19.1.1 know the sve2p2 feature name but reject every one of these Z-register
/// forms, and binutils 2.42 has no FEAT_SVE2p2 at all.
fn decode_sve2p2(word: u32, addr: u64) -> Option<Inst> {
    if let Some(inst) = decode_sve2p2_unary_zeroing(word, addr) {
        return Some(inst);
    }

    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let pg = ((word >> 10) & 7) as Reg;

    // FIRSTP/LASTP Xd, Pg, Pn.T: 0010 0101 size 100 opc 10 Pg 0 Pn Rd, where opc is 001
    // for FIRSTP and 010 for LASTP. The source predicate is the full five-bit Pn; bit 10
    // is fixed zero.
    if let Some(last) = match word & 0xFF3F_C400 {
        0x2521_8000 => Some(false),
        0x2522_8000 => Some(true),
        _ => None,
    } {
        return Some(make(
            word,
            addr,
            Op::SveFindP {
                rd: (word & 0x1f) as Reg,
                pg: ((word >> 11) & 7) as Reg,
                pn: ((word >> 5) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                last,
            },
        ));
    }

    // EXPAND: 0000 0101 size 11000110 0 Pg Zn Zd. It copies consecutive source elements to
    // the active destination elements and zeroes the rest.
    if (word & 0xFF3F_E000) == 0x0531_8000 {
        return Some(make(
            word,
            addr,
            Op::SveExpand {
                zd,
                pg,
                zn,
                size: SveSize::from_bits(bits(word, 23, 22)),
            },
        ));
    }

    // FRINT32Z/FRINT32X/FRINT64Z/FRINT64X, merging: 0110 0101 00 01 int64 sz U 101 Pg
    // Zn Zd. int64 is bit 18, sz bit 17 and U (use FPCR.RMode) bit 16.
    if (word & 0xFFF8_E000) == 0x6510_A000 {
        return Some(make(
            word,
            addr,
            Op::SveFpRoundInt {
                zd,
                pg,
                zn,
                size: if word & 0x0002_0000 != 0 {
                    SveSize::D
                } else {
                    SveSize::S
                },
                intsize: if word & 0x0004_0000 != 0 { 64 } else { 32 },
                fpcr_rounding: word & 0x0001_0000 != 0,
                merging: true,
            },
        ));
    }
    // The zeroing class moves the fields: 0110 0100 00 01110 int64 1 sz U Pg Zn Zd. int64
    // is bit 16, sz bit 14 and U bit 13.
    if (word & 0xFFFE_8000) == 0x641C_8000 {
        return Some(make(
            word,
            addr,
            Op::SveFpRoundInt {
                zd,
                pg,
                zn,
                size: if word & 0x0000_4000 != 0 {
                    SveSize::D
                } else {
                    SveSize::S
                },
                intsize: if word & 0x0001_0000 != 0 { 64 } else { 32 },
                fpcr_rounding: word & 0x0000_2000 != 0,
                merging: false,
            },
        ));
    }

    None
}

/// Decode the FEAT_SVE2p3 `LUTI6` table lookups.
///
/// LUTI6 has no assembler (LLVM 18/19 do not know `sve2p3`), so the words come from the Arm
/// ARM 2025-12 diagrams. The 8-bit form needs VL >= 256 and the 16-bit form VL >= 512; that
/// condition is checked at execution because decode does not see the live vector length.
fn decode_sve2p3(word: u32, addr: u64) -> Option<Inst> {
    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;
    // LUTI6 <Zd>.B, {<Zn1>.B, <Zn2>.B}, <Zm>: 0100 0101 001 Zm 101011 Zn Zd.
    if (word & 0xFFE0_FC00) == 0x4520_AC00 {
        return Some(make(
            word,
            addr,
            Op::SveLuti6 {
                zd,
                zn,
                zm,
                size: SveSize::B,
                index: None,
            },
        ));
    }
    // LUTI6 <Zd>.H, {<Zn1>.H, <Zn2>.H}, <Zm>[index]: bit 23 is the two-segment index.
    if (word & 0xFF60_FC00) == 0x4560_AC00 {
        return Some(make(
            word,
            addr,
            Op::SveLuti6 {
                zd,
                zn,
                zm,
                size: SveSize::H,
                index: Some(bits(word, 23, 23) as u8),
            },
        ));
    }
    None
}

/// Decode the FEAT_SVE2p2 zeroing forms of the predicated integer unary group.
///
/// The merging encodings of `ABS/NEG/CLS/CLZ/CNOT/NOT` already sit in the
/// `0000 0100 size 0110 1x0 101` group; the zeroing class clears bit 20 of that opcode
/// (`0000 0100 size 0110 0x0 101`). `SQABS/SQNEG/URECPE/URSQRTE` are FEAT_SVE2 forms whose
/// zeroing class sets bit 17 instead (`0100 0100 size 0110 1x1 101`). `CNT`, `REVB/H/W`
/// and `RBIT` keep their own groups and are decoded next to their merging forms.
fn decode_sve2p2_unary_zeroing(word: u32, addr: u64) -> Option<Inst> {
    let op = match word & 0xFF3F_E000 {
        0x0406_A000 => Sve2UnaryOp::Abs,
        0x0407_A000 => Sve2UnaryOp::Neg,
        0x0408_A000 => Sve2UnaryOp::Cls,
        0x0409_A000 => Sve2UnaryOp::Clz,
        0x040B_A000 => Sve2UnaryOp::Cnot,
        0x040E_A000 => Sve2UnaryOp::Not,
        0x440A_A000 => Sve2UnaryOp::Sqabs,
        0x440B_A000 => Sve2UnaryOp::Sqneg,
        0x4402_A000 => Sve2UnaryOp::Urecpe,
        0x4403_A000 => Sve2UnaryOp::Ursqrte,
        _ => return None,
    };
    let size = SveSize::from_bits(bits(word, 23, 22));
    if matches!(op, Sve2UnaryOp::Urecpe | Sve2UnaryOp::Ursqrte) && size != SveSize::S {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::Sve2PredUnary {
            zdn: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            size,
            op,
            merging: false,
        },
    ))
}

/// Decode the FEAT_SVE_AES and FEAT_SVE_AES2 single-round operations.
///
/// The vector forms (AESE/AESD Zdn.B, Zdn.B, Zm.B) are the destructive binary group in
/// bits 20:18 = 000. AES2 adds the indexed two- and four-register groups, selected by
/// bits 18:17 = 01 and 11, with a two-bit round-key index in 20:19 and the key in a 128-bit
/// segment of Zm. LLVM 18/19 assemble the vector forms with +sve2-aes but reject the
/// multi-vector spellings; the encodings here are the Arm ARM 2025-12 bit tables.
fn decode_sve_aes(word: u32, addr: u64) -> Option<Inst> {
    // PMULL/PMLAL {Zd.Q-Zd+1.Q}, Zn.D, Zm.D: 0100 0101 00 1 Zm 1111 1 A Zn Zd 0,
    // where A (bit 10) selects the accumulating form and bits 4:1 already hold the
    // even-numbered base register.
    if (word & 0xFFE0_F801) == 0x4520_F800 {
        return Some(make(
            word,
            addr,
            Op::SveAesPmull {
                zd: (word & 0x1e) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                accumulate: word & 0x400 != 0,
            },
        ));
    }
    // AESE/AESD Zdn.B, Zdn.B, Zm.B.
    if (word & 0xFF3F_F800) == 0x4522_E000 {
        return Some(make(
            word,
            addr,
            Op::SveAes {
                zdn: (word & 0x1f) as Reg,
                zm: ((word >> 5) & 0x1f) as Reg,
                op: if word & 0x400 != 0 {
                    SveAesOp::Dse
                } else {
                    SveAesOp::Ese
                },
            },
        ));
    }
    // Multi-vector AES: bits 18:17 select two (01) or four (11) registers, the operation
    // is o2:op, and the group base is the encoded field times the register count.
    let nreg = if (word & 0xFFE6_E801) == 0x4522_E800 {
        2u8
    } else if (word & 0xFFE6_E803) == 0x4526_E800 {
        4u8
    } else {
        return None;
    };
    let op = match ((word >> 16) & 1, (word >> 10) & 1) {
        (0, 0) => SveAesOp::Ese,
        (0, 1) => SveAesOp::Dse,
        (1, 0) => SveAesOp::Emc,
        _ => SveAesOp::Dmc,
    };
    let field = (word >> (if nreg == 2 { 1 } else { 2 })) & if nreg == 2 { 0xf } else { 7 };
    Some(make(
        word,
        addr,
        Op::SveAes2 {
            zdn: (field * u32::from(nreg)) as Reg,
            zm: ((word >> 5) & 0x1f) as Reg,
            op,
            index: ((word >> 19) & 3) as u8,
            nreg,
        },
    ))
}
/// Decode the FEAT_FP8 SVE conversions and 8-bit multiply-adds. FPMR is writable (MSR/MRS
/// FPMR), so F8S1/F8S2/F8D, LSCALE/LSCALE2, NSCALE, OSC and OSM are live at execution time;
/// the decode itself does not depend on FPMR.
fn decode_sve_fp8(word: u32, addr: u64) -> Option<Inst> {
    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    // F1CVT/F2CVT/BF1CVT/BF2CVT Zd.H, Zn.B: 0110 0101 0000 1000 0011 kk 0nnnnn ddddd.
    // Bits 11:10 select the four variants.
    if (word & 0xFFFF_F000) == 0x6508_3000 {
        let kind = match (word >> 10) & 3 {
            0 => SveFp8UpKind::F1,
            1 => SveFp8UpKind::F2,
            2 => SveFp8UpKind::Bf1,
            _ => SveFp8UpKind::Bf2,
        };
        return Some(make(word, addr, Op::SveFp8Up { zd, zn, kind }));
    }
    // FDOT Zda.H, Zn.B, Zm.B (2-way): 0110 0100 001 Zm 100001 Zn Zda, and the indexed
    // form 0110 0100 001 i3h Zm 0100 i3l 1 Zn Zda with the pair index split over 20:19
    // and 11.
    if (word & 0xFFE0_FC00) == 0x6420_8400 {
        return Some(make(
            word,
            addr,
            Op::SveFp8Dot {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                index: None,
            },
        ));
    }
    if (word & 0xFFE0_F400) == 0x6420_4400 {
        return Some(make(
            word,
            addr,
            Op::SveFp8Dot {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 7) as Reg,
                index: Some(((bits(word, 20, 19) << 1) | bits(word, 11, 11)) as u8),
            },
        ));
    }
    // FDOT Zda.S, Zn.B, Zm.B (4-way, FEAT_FP8DOT4): 0110 0100 011 Zm 100001 Zn Zda, with
    // the indexed form carrying a two-bit 32-bit-group index in 20:19 and Zm in 18:16.
    if (word & 0xFFE0_FC00) == 0x6460_8400 {
        return Some(make(
            word,
            addr,
            Op::SveFp8DotF32 {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                index: None,
            },
        ));
    }
    if (word & 0xFFE0_FC00) == 0x6460_4400 {
        return Some(make(
            word,
            addr,
            Op::SveFp8DotF32 {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 7) as Reg,
                index: Some(bits(word, 20, 19) as u8),
            },
        ));
    }
    // FMLALB/FMLALT (FP8, FEAT_FP8FMA): one E5M2 product into a binary16 addend. The
    // vector forms consume byte 0/1 of each destination halfword; the indexed forms
    // select one byte of every 128-bit segment (four-bit index split over 20:19 and 11:10).
    if (word & 0xFFE0_FC00) == 0x64A0_8800 || (word & 0xFFE0_FC00) == 0x64A0_9800 {
        return Some(make(
            word,
            addr,
            Op::SveFp8Mla {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                size: SveSize::H,
                offset: u8::from(word & 0x1000 != 0),
                index: None,
            },
        ));
    }
    if (word & 0xFFE0_F000) == 0x6420_5000 || (word & 0xFFE0_F000) == 0x64A0_5000 {
        return Some(make(
            word,
            addr,
            Op::SveFp8Mla {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 7) as Reg,
                size: SveSize::H,
                offset: u8::from(word & 0x0080_0000 != 0),
                index: Some(((bits(word, 20, 19) << 2) | bits(word, 11, 10)) as u8),
            },
        ));
    }
    // FMLALLBB/BT/TB/TT (FP8, FEAT_FP8FMA): one E5M2 product into a binary32 addend,
    // with bits 23:22 selecting which byte of the 4-byte group is consumed.
    if (word & 0xFFE0_FC00) == 0x6420_8800
        || (word & 0xFFE0_FC00) == 0x6420_9800
        || (word & 0xFFE0_FC00) == 0x6420_A800
        || (word & 0xFFE0_FC00) == 0x6420_B800
    {
        return Some(make(
            word,
            addr,
            Op::SveFp8Mla {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                size: SveSize::S,
                offset: (bits(word, 15, 12) - 8) as u8,
                index: None,
            },
        ));
    }
    if (word & 0xFFE0_F000) == 0x6420_C000
        || (word & 0xFFE0_F000) == 0x6460_C000
        || (word & 0xFFE0_F000) == 0x64A0_C000
        || (word & 0xFFE0_F000) == 0x64E0_C000
    {
        return Some(make(
            word,
            addr,
            Op::SveFp8Mla {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 7) as Reg,
                size: SveSize::S,
                offset: bits(word, 23, 22) as u8,
                index: Some(((bits(word, 20, 19) << 2) | bits(word, 11, 10)) as u8),
            },
        ));
    }

    // FCVTN/BFCVTN/FCVTNT Zd.B, {Zn.T-Zn+1.T}: the same key, with bits 11:10 selecting
    // the narrowing form (00 FCVTN, 10 BFCVTN, 11 FCVTNT).
    if (word & 0xFFFF_F000) == 0x650A_3000 {
        let kind = match (word >> 10) & 3 {
            0 => SveFp8DownKind::Cvtn,
            1 => SveFp8DownKind::CvtnB,
            2 => SveFp8DownKind::BfCvtn,
            3 => SveFp8DownKind::CvtnT,
            _ => return None,
        };
        return Some(make(word, addr, Op::SveFp8Down { zd, zn, kind }));
    }
    None
}
// ---------------------------------------------------------------------------
// SME foundation (SVL = 512 bits)
// ---------------------------------------------------------------------------

/// Map an SME encoded element-size field (0..3) to `SveSize`.
#[inline]
fn sme_size(esz: u32) -> SveSize {
    match esz {
        0 => SveSize::B,
        1 => SveSize::H,
        2 => SveSize::S,
        _ => SveSize::D,
    }
}

/// Decode the SME foundation instructions.
///
/// This runs after every SVE family, so it cannot change an existing decode. It accepts the
/// complete FEAT_SME1 surface (`SMSTART/SMSTOP`, `ZERO`, `MOVA`, the ZA forms of
/// `LD1B/H/W/D`/`ST1B/H/W/D`, the quadword `MOVA`/`LD1Q`/`ST1Q` forms, `LDR/STR ZA`,
/// `ADDHA/ADDVA`, and the integer, floating-point and bf16-widening outer products) plus the
/// spec-pinned FEAT_SME2 subset: `LDR/STR ZT0`, `ZERO {ZT0}`, the scalar debug-only MOVT
/// encodings, FEAT_SME_LUTv2's vector MOVT, the consecutive `LUTI2`/`LUTI4` forms and the
/// two-way 16-bit-source integer outer products. The remaining SME2/optional space (FP16 and
/// non-widening bf16 outer products, four-register 8-bit LUTI4, SME2p1 strided LUTI groups,
/// multi-vector predicate-as-counter loads/stores and FP8) falls through to `Op::Unallocated`.
///
/// SME1 encodings were assembled with binutils 2.42 (`-march=armv8-a+sme`) and cross-checked
/// against qemu 8.2.2 with `-cpu max,sme=on,sme-default-vector-length=64`. qemu 8.2.2 has no
/// SME2 support, so the SME2 words are pinned by the Arm ARM 2025-12 pseudocode and by
/// binutils 2.42 where it can assemble them (it cannot assemble the SME2p1 or LUTv2 forms).
/// Decode the FEAT_SME2 and FEAT_SME2p1 multi-vector MOVA/MOVAZ forms.
///
/// The four groups are array-to-vector (0x6, bit 11 set), tile-to-vector (0x6, bit 11
/// clear), vector-to-array (0x4, bit 11 set) and vector-to-tile (0x4, bit 11 clear). Bit 10
/// selects a four-register group, bit 9 selects the MOVAZ zeroing form (to-vector only), and
/// bits 14:13 are the vector/slice select register. The remaining fields reuse the low bits
/// for the destination group and the array offset or tile number/slice offset.
fn decode_sme_mova_multi(word: u32, addr: u64) -> Option<Inst> {
    if word & 0xff00_0000 != 0xc000_0000 {
        return None;
    }
    let group = (word >> 16) & 0xf;
    if group != 0x6 && group != 0x4 {
        return None;
    }
    let to_vec = group == 0x6;
    let array = word & (1 << 11) != 0;
    let nreg = if word & (1 << 10) != 0 { 4 } else { 2 };
    let zero = word & (1 << 9) != 0;
    if !to_vec && zero {
        return None;
    }
    if word & 0x0000_0100 != 0 {
        // Bit 8 is fixed zero in every multi-vector form.
        return None;
    }
    // The array forms encode W8-W11 in Rv; the tile forms encode W12-W15 in Rs.
    let ws = (if array { 8 } else { 12 }) + ((word >> 13) & 3) as u8;
    let vertical = word & (1 << 15) != 0;
    let mut off = 0u8;
    let mut tile = 0u8;
    let mut size = SveSize::D;
    let zr;

    if array {
        if to_vec {
            off = ((word >> 5) & 7) as u8;
            if nreg == 4 {
                if word & 3 != 0 {
                    return None;
                }
                zr = (((word >> 2) & 7) << 2) as u8;
            } else {
                if word & 1 != 0 {
                    return None;
                }
                zr = (((word >> 1) & 15) << 1) as u8;
            }
        } else {
            off = (word & 7) as u8;
            if nreg == 4 {
                if word & 0x78 != 0 {
                    return None;
                }
                zr = (((word >> 7) & 3) << 2) as u8;
            } else {
                if word & 0x38 != 0 {
                    return None;
                }
                zr = (((word >> 6) & 3) << 1) as u8;
            }
        }
    } else {
        size = sme_size((word >> 22) & 3);
        if to_vec {
            match size {
                SveSize::B => {
                    if nreg == 4 {
                        if word & 0x80 != 0 {
                            return None;
                        }
                        off = (((word >> 5) & 3) << 2) as u8;
                    } else {
                        off = (((word >> 5) & 7) << 1) as u8;
                    }
                }
                SveSize::H => {
                    if nreg == 4 {
                        tile = ((word >> 6) & 3) as u8;
                        off = (((word >> 5) & 1) << 2) as u8;
                    } else {
                        tile = ((word >> 7) & 1) as u8;
                        off = (((word >> 5) & 3) << 1) as u8;
                    }
                }
                SveSize::S => {
                    if nreg == 4 {
                        if word & 0x80 != 0 {
                            return None;
                        }
                        tile = ((word >> 5) & 3) as u8;
                    } else {
                        tile = ((word >> 6) & 3) as u8;
                    }
                }
                SveSize::D => {
                    tile = ((word >> 5) & 7) as u8;
                }
            }
            if nreg == 4 {
                if word & 3 != 0 {
                    return None;
                }
                zr = (((word >> 2) & 7) << 2) as u8;
            } else {
                if word & 1 != 0 {
                    return None;
                }
                zr = (((word >> 1) & 15) << 1) as u8;
            }
        } else {
            match size {
                SveSize::B => {
                    if nreg == 4 {
                        if word & 0x7c != 0 {
                            return None;
                        }
                        off = ((word & 3) << 2) as u8;
                    } else {
                        if word & 0x38 != 0 {
                            return None;
                        }
                        off = ((word & 7) << 1) as u8;
                    }
                }
                SveSize::H => {
                    if nreg == 4 {
                        if word & 0x78 != 0 {
                            return None;
                        }
                        tile = ((word >> 1) & 3) as u8;
                        off = ((word & 1) << 2) as u8;
                    } else {
                        if word & 0x38 != 0 {
                            return None;
                        }
                        tile = ((word >> 2) & 1) as u8;
                        off = ((word & 3) << 1) as u8;
                    }
                }
                SveSize::S => {
                    if nreg == 4 {
                        if word & 0x7c != 0 {
                            return None;
                        }
                        tile = (word & 3) as u8;
                    } else {
                        if word & 0x39 != 0 {
                            return None;
                        }
                        tile = ((word >> 1) & 3) as u8;
                    }
                }
                SveSize::D => {
                    if nreg == 4 {
                        if word & 0x78 != 0 {
                            return None;
                        }
                    } else if word & 0x38 != 0 {
                        return None;
                    }
                    tile = (word & 7) as u8;
                }
            }
            zr = if nreg == 4 {
                (((word >> 7) & 3) << 2) as u8
            } else {
                (((word >> 6) & 3) << 1) as u8
            };
        }
    }
    Some(make(
        word,
        addr,
        Op::SmeMovaMulti {
            to_vec,
            zero,
            array,
            quad: false,
            size,
            nreg,
            tile,
            off,
            ws,
            vertical,
            zr,
        },
    ))
}

/// Decode the FEAT_SME2p1 single-register MOVAZ tile-to-vector form.
fn decode_sme_movaz_single(word: u32, addr: u64) -> Option<Inst> {
    if word & 0xff00_0000 != 0xc000_0000 {
        return None;
    }
    // Bits 21:16 are 00001Q: the fixed 00001 opcode plus the Q (128-bit) selector.
    if (word >> 16) & 0x3e != 0x02 {
        return None;
    }
    let quad = word & (1 << 16) != 0;
    if word & 0x0000_1c00 != 0 {
        return None;
    }
    if word & 0x0000_0200 == 0 {
        return None;
    }
    let size = sme_size((word >> 22) & 3);
    if quad && size != SveSize::D {
        return None;
    }
    let field = (word >> 5) & 0xf;
    let (tile, off) = match (size, quad) {
        (SveSize::B, false) => (0u8, (field & 0xf) as u8),
        (SveSize::H, false) => ((field >> 3) as u8, (field & 7) as u8),
        (SveSize::S, false) => ((field >> 2) as u8, (field & 3) as u8),
        (SveSize::D, false) => ((field >> 1) as u8, (field & 1) as u8),
        (SveSize::D, true) => (field as u8, 0u8),
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SmeMovaMulti {
            to_vec: true,
            zero: true,
            array: false,
            quad,
            size,
            nreg: 1,
            tile,
            off,
            ws: 12 + ((word >> 13) & 3) as u8,
            vertical: word & (1 << 15) != 0,
            zr: (word & 31) as u8,
        },
    ))
}

/// Decode the FEAT_SME2/SME2p1 LUTI2/LUTI4 lookup forms.
///
/// This covers the consecutive single/two/four-register groups, the FEAT_SME2p1 strided
/// two- and four-register groups, and the FEAT_SME_LUTv2 four-register 8-bit two-source
/// form (consecutive and strided).
fn decode_sme_luti(word: u32, addr: u64) -> Option<Inst> {
    // FEAT_SME_LUTv2 four-register 8-bit forms.
    let lutv2_hi = word & 0xffff_0000;
    if (lutv2_hi == 0xc08b_0000 || lutv2_hi == 0xc09b_0000) && word & 0x0000_c000 == 0 {
        let strided = lutv2_hi == 0xc09b_0000;
        if (word >> 12) & 3 != 0 || word & 0x0000_0c00 != 0 || word & (1 << 5) != 0 {
            return None;
        }
        let zn = (((word >> 6) & 0xf) << 1) as u8;
        let (zd, dstride) = if strided {
            if word & 0x0000_000c != 0 {
                return None;
            }
            ((((word >> 4) & 1) as u8) * 16 + (word & 3) as u8, 4)
        } else {
            if word & 3 != 0 {
                return None;
            }
            ((((word >> 2) & 7) as u8) << 2, 1)
        };
        return Some(make(
            word,
            addr,
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 4,
                dstride,
                two_source: true,
                imm: 0,
                zd,
                zn,
            },
        ));
    }

    let hi = word & 0xfffc_0000;
    let (lut4, strided, single) = match hi {
        0xc0cc_0000 => (false, false, true),
        0xc0c8_0000 => (true, false, true),
        0xc08c_0000 => (false, false, false),
        0xc09c_0000 => (false, true, false),
        0xc088_0000 => (true, false, false),
        0xc098_0000 => (true, true, false),
        _ => return None,
    };
    if lut4 && !single && word & 0x0002_0000 == 0 {
        return None;
    }
    let size_bits = (word >> 12) & 3;
    let size = sme_size(size_bits);
    let zn = ((word >> 5) & 31) as u8;
    if single {
        if lut4 {
            if word & 0x0002_0000 == 0 || size_bits == 3 {
                return None;
            }
            return Some(make(
                word,
                addr,
                Op::SmeLuti {
                    lut4,
                    size,
                    nreg: 1,
                    dstride: 1,
                    two_source: false,
                    imm: ((word >> 14) & 7) as u8,
                    zd: (word & 31) as u8,
                    zn,
                },
            ));
        }
        if size_bits == 3 {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::SmeLuti {
                lut4,
                size,
                nreg: 1,
                dstride: 1,
                two_source: false,
                imm: ((word >> 14) & 0xf) as u8,
                zd: (word & 31) as u8,
                zn,
            },
        ));
    }

    let nreg = if word & (1 << 14) != 0 {
        2
    } else if word & (1 << 15) != 0 {
        4
    } else {
        return None;
    };
    if nreg == 2 {
        if strided {
            if size_bits > 1 {
                return None;
            }
        } else if size_bits == 3 {
            return None;
        }
    } else if strided {
        if lut4 {
            if size_bits != 1 {
                return None;
            }
        } else if size_bits > 1 {
            return None;
        }
    } else if lut4 {
        if size_bits != 1 && size_bits != 2 {
            return None;
        }
    } else if size_bits == 3 {
        return None;
    }
    let imm = match (lut4, nreg) {
        (false, 2) => ((word >> 15) & 7) as u8,
        (false, 4) => ((word >> 16) & 3) as u8,
        (true, 2) => ((word >> 15) & 3) as u8,
        (true, 4) => ((word >> 16) & 1) as u8,
        _ => return None,
    };
    let (zd, dstride) = if strided {
        if nreg == 2 {
            if word & 0x8 != 0 {
                return None;
            }
            ((((word >> 4) & 1) as u8) * 16 + (word & 7) as u8, 8)
        } else {
            if word & 0xc != 0 {
                return None;
            }
            ((((word >> 4) & 1) as u8) * 16 + (word & 3) as u8, 4)
        }
    } else if nreg == 2 {
        if word & 1 != 0 {
            return None;
        }
        ((((word >> 1) & 15) as u8) << 1, 1)
    } else {
        if word & 3 != 0 {
            return None;
        }
        ((((word >> 2) & 7) as u8) << 2, 1)
    };
    Some(make(
        word,
        addr,
        Op::SmeLuti {
            lut4,
            size,
            nreg,
            dstride,
            two_source: false,
            imm,
            zd,
            zn,
        },
    ))
}

/// Decode the FEAT_SME2p3 LUTI6 table forms.
fn decode_sme_luti6_table(word: u32, addr: u64) -> Option<Inst> {
    let full_hi = word & 0xffff_0000;
    let hi = word & 0xfffc_0000;
    if (full_hi == 0xc08a_0000 || full_hi == 0xc09a_0000) && word & (1 << 15) == 0 {
        let strided = full_hi == 0xc09a_0000;
        if word & 0x0000_7c00 != 0 || word & 0x0000_0060 != 0 {
            return None;
        }
        let zn = ((word >> 7) & 7) as u8;
        let (zd, dstride) = if strided {
            if word & 0xc != 0 {
                return None;
            }
            ((((word >> 4) & 1) as u8) * 16 + (word & 3) as u8, 4)
        } else {
            if word & 3 != 0 {
                return None;
            }
            ((((word >> 2) & 7) as u8) << 2, 1)
        };
        return Some(make(
            word,
            addr,
            Op::SmeLuti6Table {
                nreg: 4,
                dstride,
                zd,
                zn,
            },
        ));
    }
    if hi == 0xc0c8_0000
        && word & 0x0002_0000 == 0
        && word & 0x0000_4000 != 0
        && word & 0x0001_8000 == 0
    {
        if word & 0x0000_3c00 != 0 {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::SmeLuti6Table {
                nreg: 1,
                dstride: 1,
                zd: (word & 31) as u8,
                zn: ((word >> 5) & 31) as u8,
            },
        ));
    }
    None
}

/// Decode the optional FEAT_SME_F16F16/FEAT_SME_B16B16 non-widening outer products and
/// the FEAT_SME_F16F32/FEAT_SME_F8F16/FEAT_SME_F8F32 widening outer products.
///
/// The group prefix is 0x8180 for the bf16/fp16 forms and 0x80a0 for the FP8 forms;
/// bits 3:2 select the non-widening (.H) or widening (.S or .H) class and bit 4 is the
/// subtract flag. The FP8 forms exist only as accumulating FMOPA, so bit 4 must be zero.
fn decode_sme_outer_fp2(word: u32, addr: u64) -> Option<Inst> {
    let (dest, src, kind, allow_sub) = match word & 0xffe0_000c {
        0x8180_0008 => (SveSize::H, SveSize::H, SmeOuterFpKind::F16F16, true),
        0x81a0_0008 => (SveSize::H, SveSize::H, SmeOuterFpKind::Bf16B16, true),
        0x81a0_0000 => (SveSize::S, SveSize::H, SmeOuterFpKind::F16F32, true),
        0x80a0_0008 => (SveSize::H, SveSize::B, SmeOuterFpKind::F8F16, false),
        0x80a0_0000 => (SveSize::S, SveSize::B, SmeOuterFpKind::F8F32, false),
        _ => return None,
    };
    let sub = word & (1 << 4) != 0;
    if sub && !allow_sub {
        return None;
    }
    // A half-precision destination tile is ZA0-ZA1; bit 1 is RES0 and must be zero.
    if dest == SveSize::H && word & 2 != 0 {
        return None;
    }
    let zad = if dest == SveSize::H {
        (word & 1) as u8
    } else {
        (word & 3) as u8
    };
    Some(make(
        word,
        addr,
        Op::SmeOuterFp2 {
            dest,
            src,
            kind,
            zad,
            zn: ((word >> 5) & 31) as Reg,
            zm: ((word >> 16) & 31) as Reg,
            pn: ((word >> 10) & 7) as Reg,
            pm: ((word >> 13) & 7) as Reg,
            sub,
        },
    ))
}

/// Decode the optional floating-point/bf16/FP8 FEAT_SME_MOP4 quarter-tile classes.
///
/// The 16/32-bit forms share the integer MOP4 quarter-tile geometry but clear bit 14 and
/// select their arithmetic with bit 24 (bf16/fp16 versus FP8/FP32), bit 23 (class), bit 21
/// (widening) and bit 3 (half-precision destination). The FP64 form lives in the separate
/// 64-bit quarter-tile group (bit 29 clear, bits 23:22 set).
fn decode_sme_outer4_fp(word: u32, addr: u64) -> Option<Inst> {
    if word & 0x8000_0000 == 0 || word & 0x7e00_0000 != 0 {
        return None;
    }
    // Bits 16, 15, 14 and 5 are fixed zero in every FP MOP4 class, as are bits 13:10.
    let common = word & 0x0001_c020 == 0 && word & 0x0000_3c00 == 0;
    if !common {
        return None;
    }

    // 64-bit quarter-tile group: 0x80c0_0008 base, FP64 non-widening.
    if word & 0x0100_0000 == 0
        && word & 0x00c0_0000 == 0x00c0_0000
        && word & 0x0020_0000 == 0
        && word & 0x0000_0008 != 0
    {
        return Some(make(
            word,
            addr,
            Op::SmeOuter4Fp {
                dest: SveSize::D,
                src: SveSize::D,
                kind: SmeOuter4FpKind::F64F64,
                zad: (word & 7) as u8,
                zn: ((((word >> 6) & 7) << 1) as Reg).min(30),
                zm: 16 + (((word >> 17) & 7) as Reg) * 2,
                nreg_n: if word & (1 << 9) != 0 { 2 } else { 1 },
                nreg_m: if word & (1 << 20) != 0 { 2 } else { 1 },
                sub: word & (1 << 4) != 0,
            },
        ));
    }

    // 16/32-bit group: bit 23, bit 22 and bit 2 are always clear; bit 24 selects the
    // bf16/FP16 classes over the FP8/FP32 ones, bit 21 distinguishes the widening classes
    // and bit 3 selects a half-precision destination.
    if word & 0x00c0_0004 != 0 {
        return None;
    }
    let half = word & 8 != 0;
    let kind = match (word & 0x0100_0000 != 0, word & 0x0020_0000 != 0, half) {
        (false, false, false) => SmeOuter4FpKind::F32F32,
        (false, true, false) => SmeOuter4FpKind::F8F32,
        (false, true, true) => SmeOuter4FpKind::F8F16,
        (true, false, false) => SmeOuter4FpKind::Bf16F32,
        (true, false, true) => SmeOuter4FpKind::F16F16,
        (true, true, false) => SmeOuter4FpKind::F16F32,
        (true, true, true) => SmeOuter4FpKind::Bf16B16,
        // A half-precision destination with the FP32 class bits is unallocated.
        (false, false, true) => return None,
    };
    let (dest, src) = match kind {
        SmeOuter4FpKind::F32F32 => (SveSize::S, SveSize::S),
        SmeOuter4FpKind::F64F64 => (SveSize::D, SveSize::D),
        SmeOuter4FpKind::F16F16 => (SveSize::H, SveSize::H),
        SmeOuter4FpKind::Bf16B16 => (SveSize::H, SveSize::H),
        SmeOuter4FpKind::F16F32 => (SveSize::S, SveSize::H),
        SmeOuter4FpKind::Bf16F32 => (SveSize::S, SveSize::H),
        SmeOuter4FpKind::F8F16 => (SveSize::H, SveSize::B),
        SmeOuter4FpKind::F8F32 => (SveSize::S, SveSize::B),
    };
    let sub = word & (1 << 4) != 0;
    if matches!(kind, SmeOuter4FpKind::F8F16 | SmeOuter4FpKind::F8F32) && sub {
        return None;
    }
    if dest == SveSize::H && word & 2 != 0 {
        return None;
    }
    let zad = if dest == SveSize::H {
        (word & 1) as u8
    } else {
        (word & 3) as u8
    };
    Some(make(
        word,
        addr,
        Op::SmeOuter4Fp {
            dest,
            src,
            kind,
            zad,
            zn: ((((word >> 6) & 7) << 1) as Reg).min(30),
            zm: 16 + (((word >> 17) & 7) as Reg) * 2,
            nreg_n: if word & (1 << 9) != 0 { 2 } else { 1 },
            nreg_m: if word & (1 << 20) != 0 { 2 } else { 1 },
            sub,
        },
    ))
}

/// Decode the FEAT_SME_MOP4 integer quarter-tile outer products.
fn decode_sme_outer4(word: u32, addr: u64) -> Option<Inst> {
    let u0 = word & (1 << 24) != 0;
    let u1 = word & (1 << 21) != 0;
    let m_multi = word & (1 << 20) != 0;
    let n_multi = word & (1 << 9) != 0;
    let sub = word & (1 << 4) != 0;
    let zn = ((((word >> 6) & 7) << 1) as u8).min(30);
    let zm = 16 + (((word >> 17) & 7) as u8) * 2;
    if word & 0x0001_0000 != 0 {
        // The Zm field is three bits (Z16-Z31); bit 16 is fixed zero.
        return None;
    }
    let nreg_n = if n_multi { 2 } else { 1 };
    let nreg_m = if m_multi { 2 } else { 1 };

    // 2-way H to S: bit 3 set, bit 2 clear.
    if word & 0x8000_0000 != 0
        && word & 0x7e00_0000 == 0
        && word & 0x00e0_0000 == 0
        && word & 0x0000_8000 == 0
        && word & 0x0000_4000 != 0
        && word & 0x0000_3c00 == 0
        && word & 0x0000_0020 == 0
        && word & 0x0000_0008 != 0
        && word & 0x0000_0004 == 0
    {
        return Some(make(
            word,
            addr,
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::S,
                zad: (word & 3) as u8,
                zn,
                zm,
                nreg_n,
                nreg_m,
                unsigned_n: u0,
                unsigned_m: u0,
                sub,
            },
        ));
    }
    // 4-way B to S: bit 3 clear, bit 2 clear.
    if word & 0x8000_0000 != 0
        && word & 0x7e00_0000 == 0
        && word & 0x00c0_0000 == 0
        && word & 0x0000_8000 == 0
        && word & 0x0000_4000 != 0
        && word & 0x0000_3c00 == 0
        && word & 0x0000_0020 == 0
        && word & 0x0000_0008 == 0
        && word & 0x0000_0004 == 0
    {
        return Some(make(
            word,
            addr,
            Op::SmeOuter4 {
                size: SveSize::B,
                dest_size: SveSize::S,
                zad: (word & 3) as u8,
                zn,
                zm,
                nreg_n,
                nreg_m,
                unsigned_n: u0,
                unsigned_m: u1,
                sub,
            },
        ));
    }
    // 4-way H to D: bit 3 set, bit 2 set.
    if word & 0x8000_0000 != 0
        && word & 0x4000_0000 == 0
        && word & 0x2000_0000 != 0
        && word & 0x1e00_0000 == 0
        && word & 0x00c0_0000 == 0x00c0_0000
        && word & 0x0000_8000 == 0
        && word & 0x0000_4000 == 0
        && word & 0x0000_3c00 == 0
        && word & 0x0000_0020 == 0
        && word & 0x0000_0008 != 0
    {
        return Some(make(
            word,
            addr,
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::D,
                zad: (word & 7) as u8,
                zn,
                zm,
                nreg_n,
                nreg_m,
                unsigned_n: u0,
                unsigned_m: u1,
                sub,
            },
        ));
    }
    None
}

/// Decode the FEAT_SME2 widening multiply-accumulate classes.
///
/// The non-indexed "long" forms (SMLAL/SMLSL/UMLAL/UMLSL and FMLAL/FMLSL/BFMLAL/BFMLSL)
/// share the 0xC1 prefix with bit 21 set, bits 12:11 = 01 and bit 15 clear. Bit 10 selects
/// the one-ZA-vector shape (set) or the group shapes (clear); in the group shapes bit 23
/// selects the "multiple vectors" shape (Zm is a group) and, when clear, the "multiple and
/// single vector" shape. Bit 22 selects the integer class (set) or the FP/BF16 class
/// (clear), and bits 4:3 select the operation within the class:
///
/// | bit 22 | bits 4:3 | operation |
/// |--------|----------|-----------|
/// | 1 | 00/01/10/11 | SMLAL/SMLSL/UMLAL/UMLSL |
/// | 0 | 00/01/10/11 | FMLAL/FMLSL/BFMLAL/BFMLSL |
///
/// The single shape encodes Zm in bits 19:16, Zn in bits 9:5 and the vector-select offset
/// in bits 2:0 (times two rows); bit 20 must be clear because it selects the FEAT_SME_F8F16
/// ZA.H destination of the FP8 form. The group shapes keep Zm in bits 19:16 for the
/// "multiple and single" shape and encode the Zn group base in bits 9:5; bit 20 selects
/// VGx4 over VGx2 and bit 2 must be zero (it is the FP8 selector there). The "multiple
/// vectors" shape stores base/2 in bits 20:17 and 9:6 (VGx2, bit 16 clear and bit 5 fixed
/// to zero) or base/4 in bits 20:18 and 9:7 (VGx4, bits 17:16 = 01 and bit 6 clear), with
/// bits 1:0 holding the offset times two.
fn decode_sme2_widen_mac(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 {
        return None;
    }
    if (word >> 21) & 1 == 0 {
        return decode_sme2_widen_mac_indexed(word, addr);
    }
    if (word >> 12) & 1 != 0 || (word >> 15) & 1 != 0 {
        return None;
    }
    if (word >> 11) & 1 == 0 {
        return decode_sme2_widen_mac_ll(word, addr);
    }
    let multi = (word >> 23) & 1 != 0;
    let fp = (word >> 22) & 1 == 0;
    let single = (word >> 10) & 1 != 0;
    let opcode = ((word >> 3) & 3) as u8;
    // FEAT_SME_F8F16 FMLAL: the ZA.H destination is selected by bit 20 in the one-vector
    // shape, bit 2 in the two/four-vector shapes and bit 5 in the multiple-vectors shape,
    // where the FP16-to-FP32 forms require those bits clear. Only opcode 00 (FMLAL) is
    // allocated; the 2025-12 tables define no FP8 multiply-subtract.
    let fp8 = fp
        && opcode == 0
        && if single {
            (word >> 20) & 1 != 0
        } else if multi {
            (word >> 5) & 1 != 0
        } else {
            (word >> 2) & 1 != 0
        };
    let op = if fp8 {
        Sme2WidenMacOp::Fmlal8
    } else if fp {
        match opcode {
            0 => Sme2WidenMacOp::Fmlal,
            1 => Sme2WidenMacOp::Fmlsl,
            2 => Sme2WidenMacOp::Bfmlal,
            _ => Sme2WidenMacOp::Bfmlsl,
        }
    } else {
        match opcode {
            0 => Sme2WidenMacOp::Smlal,
            1 => Sme2WidenMacOp::Smlsl,
            2 => Sme2WidenMacOp::Umlal,
            _ => Sme2WidenMacOp::Umlsl,
        }
    };
    let (dest, src) = if fp8 {
        (SveSize::H, SveSize::B)
    } else {
        (SveSize::S, SveSize::H)
    };
    let (nreg, multi, rv, off, zn, zm) = if single {
        if ((word >> 20) & 1 != 0) != fp8 || (word >> 15) & 1 != 0 {
            return None;
        }
        (
            1,
            false,
            8 + ((word >> 13) & 3) as Reg,
            ((word & 7) * 2) as u8,
            ((word >> 5) & 0x1f) as Reg,
            ((word >> 16) & 0xf) as Reg,
        )
    } else if multi {
        if (word >> 2) & 1 != 0 {
            return None;
        }
        if (word >> 16) & 1 != 0 {
            if (word >> 17) & 1 != 0 || (word >> 6) & 1 != 0 {
                return None;
            }
            if ((word >> 5) & 1 != 0) != fp8 {
                return None;
            }
            (
                4,
                true,
                8 + ((word >> 13) & 3) as Reg,
                ((word & 3) * 2) as u8,
                (((word >> 7) & 7) as Reg) * 4,
                (((word >> 18) & 7) as Reg) * 4,
            )
        } else {
            if ((word >> 5) & 1 != 0) != fp8 {
                return None;
            }
            (
                2,
                true,
                8 + ((word >> 13) & 3) as Reg,
                ((word & 3) * 2) as u8,
                (((word >> 6) & 0xf) as Reg) * 2,
                (((word >> 17) & 0xf) as Reg) * 2,
            )
        }
    } else {
        if ((word >> 2) & 1 != 0) != fp8 {
            return None;
        }
        let vg4 = (word >> 20) & 1 != 0;
        (
            if vg4 { 4 } else { 2 },
            false,
            8 + ((word >> 13) & 3) as Reg,
            ((word & 3) * 2) as u8,
            ((word >> 5) & 0x1f) as Reg,
            ((word >> 16) & 0xf) as Reg,
        )
    };
    Some(make(
        word,
        addr,
        Op::Sme2WidenMac {
            op,
            dest,
            src,
            nreg,
            multi,
            indexed: false,
            index: 0,
            rv,
            off,
            zn,
            zm,
        },
    ))
}

/// Decode the non-indexed FEAT_SME2 long-long widening multiply-accumulate classes.
///
/// SMLALL/SMLSLL/UMLALL/UMLSLL clear bit 11 (the "long" classes set it) and share bits
/// 12:10 = 001 for the one-ZA-vector shape or 000 for the group shapes. Bit 22 selects the
/// 8-bit-to-32-bit class (clear, ZA.S from .B) or the FEAT_SME_I16I64 16-bit-to-64-bit class
/// (set, ZA.D from .H). Bit 4 is the unsigned selector and bit 3 the subtracting selector.
/// The single shape puts Zm in bits 19:16, Zn in bits 9:5 and the offset times four in bits
/// 1:0; the "multiple and single" shape uses bit 20 for VGx4 and bit 0 for the offset, and
/// the "multiple vectors" shape stores base/2 in bits 20:17 and 9:6 (VGx2, bit 16 clear,
/// bit 5 fixed zero) or base/4 in bits 20:18 and 9:7 (VGx4, bits 17:16 = 01, bit 6 clear).
fn decode_sme2_widen_mac_ll(word: u32, addr: u64) -> Option<Inst> {
    let multi = (word >> 23) & 1 != 0;
    let sz = (word >> 22) & 1 != 0;
    let single = (word >> 10) & 1 != 0;
    // The mixed-sign classes (SUMLALL/USMLALL) mark themselves with bit 2 and exist only in
    // the 8-bit-to-32-bit size; they have no subtracting form.
    let mixed = (word >> 2) & 1 != 0;
    let unsigned = (word >> 4) & 1 != 0;
    let sub = (word >> 3) & 1 != 0;
    let op = if mixed {
        if sub || sz {
            return None;
        }
        if unsigned {
            Sme2WidenMacOp::SuMlall
        } else {
            Sme2WidenMacOp::UsMlall
        }
    } else {
        match (unsigned, sub) {
            (false, false) => Sme2WidenMacOp::Smlall,
            (false, true) => Sme2WidenMacOp::Smlsll,
            (true, false) => Sme2WidenMacOp::Umlall,
            _ => Sme2WidenMacOp::Umlsll,
        }
    };
    // SUMLALL has only the two- and four-vector "multiple and single" shapes; the
    // one-ZA-vector and multiple-vectors shapes exist for USMLALL alone.
    if matches!(op, Sme2WidenMacOp::SuMlall) && (single || multi) {
        return None;
    }
    let (dest, src) = if sz {
        (SveSize::D, SveSize::H)
    } else {
        (SveSize::S, SveSize::B)
    };
    let (nreg, multi, rv, off, zn, zm) = if single {
        if (word >> 20) & 1 != 0 {
            return None;
        }
        (
            1,
            false,
            8 + ((word >> 13) & 3) as Reg,
            ((word & 3) * 4) as u8,
            ((word >> 5) & 0x1f) as Reg,
            ((word >> 16) & 0xf) as Reg,
        )
    } else if multi {
        if (word >> 1) & 1 != 0 {
            return None;
        }
        if (word >> 16) & 1 != 0 {
            if (word >> 17) & 1 != 0 || (word >> 6) & 1 != 0 || (word >> 5) & 1 != 0 {
                return None;
            }
            (
                4,
                true,
                8 + ((word >> 13) & 3) as Reg,
                (word & 1) as u8 * 4,
                (((word >> 7) & 7) as Reg) * 4,
                (((word >> 18) & 7) as Reg) * 4,
            )
        } else {
            if (word >> 5) & 1 != 0 {
                return None;
            }
            (
                2,
                true,
                8 + ((word >> 13) & 3) as Reg,
                (word & 1) as u8 * 4,
                (((word >> 6) & 0xf) as Reg) * 2,
                (((word >> 17) & 0xf) as Reg) * 2,
            )
        }
    } else {
        if (word >> 1) & 1 != 0 {
            return None;
        }
        let vg4 = (word >> 20) & 1 != 0;
        (
            if vg4 { 4 } else { 2 },
            false,
            8 + ((word >> 13) & 3) as Reg,
            (word & 1) as u8 * 4,
            ((word >> 5) & 0x1f) as Reg,
            ((word >> 16) & 0xf) as Reg,
        )
    };
    Some(make(
        word,
        addr,
        Op::Sme2WidenMac {
            op,
            dest,
            src,
            nreg,
            multi,
            indexed: false,
            index: 0,
            rv,
            off,
            zn,
            zm,
        },
    ))
}

/// Decode the by-element FEAT_SME_F8F16 FP8-to-FP16 FMLAL classes.
///
/// The one-ZA-double-vector shape shares the SMLAL indexed space (bits 23:20 = 1100) and is
/// selected by bit 12 clear: bits 15, 11:10 and 3 hold the four-bit element index, Zn is
/// bits 9:5 and bits 2:0 the offset. The two/four-vector shapes are the FP class
/// (bits 23:20 = 1001) with bit 12 set and bit 20 set, bit 15 selecting VGx4, bits 11:10 and
/// 3:2 the four-bit index, the Zn group base divided by two in bits 9:6 (VGx2) or by four in
/// bits 9:7 (VGx4), bits 5:4 = 11 (VGx2) or 10 (VGx4) and bits 1:0 the offset. The FP16
/// two-register class requires bit 5 clear, so bit 5 is the FP8 selector here.
fn decode_sme2_widen_mac_f8_indexed(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 21) & 1 != 0 {
        return None;
    }
    let class = (word >> 20) & 0xf;
    if class == 0b1100 && (word >> 12) & 1 == 0 {
        if (word >> 4) & 1 != 0 {
            return None;
        }
        let index = (((word >> 15) & 1) << 3 | ((word >> 10) & 3) << 1 | ((word >> 3) & 1)) as u8;
        return Some(make(
            word,
            addr,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: true,
                index,
                rv: 8 + ((word >> 13) & 3) as Reg,
                off: ((word & 7) * 2) as u8,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0xf) as Reg,
            },
        ));
    }
    if class != 0b1001 || (word >> 12) & 1 == 0 {
        return None;
    }
    let vg4 = (word >> 15) & 1 != 0;
    // Bits 5:4 are 11 for VGx2 and 10 for VGx4; bit 5 is the FP8 selector.
    if (word >> 5) & 1 == 0 || (word >> 4) & 1 != u32::from(!vg4) {
        return None;
    }
    let (nreg, zn) = if vg4 {
        if (word >> 6) & 1 != 0 {
            return None;
        }
        (4, (((word >> 7) & 7) as Reg) * 4)
    } else {
        (2, (((word >> 6) & 0xf) as Reg) * 2)
    };
    Some(make(
        word,
        addr,
        Op::Sme2WidenMac {
            op: Sme2WidenMacOp::Fmlal8,
            dest: SveSize::H,
            src: SveSize::B,
            nreg,
            multi: false,
            indexed: true,
            index: (((word >> 10) & 3) << 2 | ((word >> 2) & 3)) as u8,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off: ((word & 3) * 2) as u8,
            zn,
            zm: ((word >> 16) & 0xf) as Reg,
        },
    ))
}

/// Decode the by-element (indexed) FEAT_SME2 widening multiply-accumulate classes.
///
/// This dispatches between the "long" classes (bits 23:22 = 10/11), the long-long
/// 8-bit-to-32-bit classes (bits 23:22 = 00) and the long-long 16-bit-to-64-bit classes
/// (bits 23:20 = 1000/1001).
///
/// For the long classes bit 21 is clear and bit 12 set. Bits 23:22 are 10 for the FP/BFloat16 classes and 11
/// for the integer classes. Bit 20 is set in the group shapes and clear in the one-ZA-vector
/// shape, where bit 15 holds the top index bit and bits 11:10 the low two. In the group
/// shapes bit 15 selects VGx4 over VGx2, bits 11:10 hold the top two index bits and bit 2
/// the low bit; bits 9:6 (VGx2) or 9:7 (VGx4) encode the Zn group base divided by two or
/// four, bit 5 (VGx2) or bit 6 (VGx4) is reserved zero, and bits 1:0 hold the offset times
/// two. The operation is selected by bits 4:3 exactly as in the non-indexed forms.
fn decode_sme2_widen_mac_indexed(word: u32, addr: u64) -> Option<Inst> {
    if let Some(inst) = decode_sme2_widen_mac_f8_indexed(word, addr) {
        return Some(inst);
    }
    match (word >> 22) & 3 {
        0b00 => decode_sme2_widen_mac_indexed_ll32(word, addr),
        0b10 if (word >> 12) & 1 == 0 => {
            if matches!((word >> 20) & 0xf, 0b1000 | 0b1001) {
                decode_sme2_widen_mac_indexed_ll64(word, addr)
            } else {
                None
            }
        }
        0b10 | 0b11 => decode_sme2_widen_mac_indexed_long(word, addr),
        _ => None,
    }
}

/// Decode the indexed "long" classes (bits 23:22 = 10/11 and bit 12 set).
fn decode_sme2_widen_mac_indexed_long(word: u32, addr: u64) -> Option<Inst> {
    let op0 = (word >> 22) & 3;
    let fp = match op0 {
        0b10 => true,
        0b11 => false,
        _ => return None,
    };
    if (word >> 12) & 1 == 0 {
        return None;
    }
    let opcode = ((word >> 3) & 3) as u8;
    let op = if fp {
        match opcode {
            0 => Sme2WidenMacOp::Fmlal,
            1 => Sme2WidenMacOp::Fmlsl,
            2 => Sme2WidenMacOp::Bfmlal,
            _ => Sme2WidenMacOp::Bfmlsl,
        }
    } else {
        match opcode {
            0 => Sme2WidenMacOp::Smlal,
            1 => Sme2WidenMacOp::Smlsl,
            2 => Sme2WidenMacOp::Umlal,
            _ => Sme2WidenMacOp::Umlsl,
        }
    };
    if (word >> 20) & 1 == 0 {
        // In the single shape bit 15 is the top index bit, not a group selector.
        let index = ((((word >> 15) & 1) << 2) | ((word >> 10) & 3)) as u8;
        return Some(make(
            word,
            addr,
            Op::Sme2WidenMac {
                op,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 1,
                multi: false,
                indexed: true,
                index,
                rv: 8 + ((word >> 13) & 3) as Reg,
                off: ((word & 7) * 2) as u8,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0xf) as Reg,
            },
        ));
    }
    let vg4 = (word >> 15) & 1 != 0;
    let (nreg, index, zn, off) = if vg4 {
        if (word >> 6) & 1 != 0 || (word >> 5) & 1 != 0 {
            return None;
        }
        let index = ((((word >> 10) & 3) << 1) | ((word >> 2) & 1)) as u8;
        (
            4,
            index,
            (((word >> 7) & 7) as Reg) * 4,
            ((word & 3) * 2) as u8,
        )
    } else {
        if (word >> 5) & 1 != 0 {
            return None;
        }
        let index = ((((word >> 10) & 3) << 1) | ((word >> 2) & 1)) as u8;
        (
            2,
            index,
            (((word >> 6) & 0xf) as Reg) * 2,
            ((word & 3) * 2) as u8,
        )
    };
    Some(make(
        word,
        addr,
        Op::Sme2WidenMac {
            op,
            dest: SveSize::S,
            src: SveSize::H,
            nreg,
            multi: false,
            indexed: true,
            index,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off,
            zn,
            zm: ((word >> 16) & 0xf) as Reg,
        },
    ))
}

/// Decode the indexed long-long 8-bit-to-32-bit classes (bits 23:22 = 00).
///
/// Bit 20 is clear in the one-ZA-vector shape, where bit 15 is the top index bit and bits
/// 12:10 the low three. The VGx2/VGx4 group shapes set bit 20 and use bit 15 for VGx4, bit
/// 12 fixed clear, bits 11:10 for the top two index bits, bits 2:1 for the low two, bits
/// 9:6 (VGx2) or 9:7 (VGx4) for the Zn group base divided by two or four, and bit 0 for the
/// offset times four. Bits 5:3 hold the operation with bit 5 fixed zero.
fn decode_sme2_widen_mac_indexed_ll32(word: u32, addr: u64) -> Option<Inst> {
    let single = (word >> 20) & 1 == 0;
    // The mixed-sign forms use bit 2 of the one-ZA-vector layout and bit 5 of the group
    // layouts as their marker (the group layout spends bit 2 on the index).
    let mixed = if single {
        (word >> 2) & 1 != 0
    } else {
        (word >> 5) & 1 != 0
    };
    let unsigned = (word >> 4) & 1 != 0;
    let sub = (word >> 3) & 1 != 0;
    let op = if mixed {
        if sub {
            return None;
        }
        if unsigned {
            Sme2WidenMacOp::SuMlall
        } else {
            Sme2WidenMacOp::UsMlall
        }
    } else {
        match (unsigned, sub) {
            (false, false) => Sme2WidenMacOp::Smlall,
            (false, true) => Sme2WidenMacOp::Smlsll,
            (true, false) => Sme2WidenMacOp::Umlall,
            _ => Sme2WidenMacOp::Umlsll,
        }
    };
    let (nreg, index, zn, off) = if single {
        let index = ((((word >> 15) & 1) << 3) | ((word >> 10) & 7)) as u8;
        (
            1,
            index,
            ((word >> 5) & 0x1f) as Reg,
            ((word & 3) * 4) as u8,
        )
    } else {
        if (word >> 12) & 1 != 0 {
            return None;
        }
        let index = ((((word >> 10) & 3) << 2) | ((word >> 1) & 3)) as u8;
        if (word >> 15) & 1 != 0 {
            if (word >> 6) & 1 != 0 {
                return None;
            }
            (
                4,
                index,
                (((word >> 7) & 7) as Reg) * 4,
                (word & 1) as u8 * 4,
            )
        } else {
            (
                2,
                index,
                (((word >> 6) & 0xf) as Reg) * 2,
                (word & 1) as u8 * 4,
            )
        }
    };
    Some(make(
        word,
        addr,
        Op::Sme2WidenMac {
            op,
            dest: SveSize::S,
            src: SveSize::B,
            nreg,
            multi: false,
            indexed: true,
            index,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off,
            zn,
            zm: ((word >> 16) & 0xf) as Reg,
        },
    ))
}

/// Decode the indexed long-long 16-bit-to-64-bit classes (bits 23:20 = 1000/1001).
///
/// Bit 20 is clear in the one-ZA-vector shape, where bit 15 is the top index bit and bits
/// 11:10 the low two. The group shapes set bit 20, clear bits 12:11, use bit 15 for VGx4,
/// bit 10 plus bits 2:1 for the three index bits, bits 9:6 (VGx2) or 9:7 (VGx4) for the Zn
/// group base divided by two or four, and bit 0 for the offset times four. Bits 4:3 hold
/// the unsigned/subtract selectors.
fn decode_sme2_widen_mac_indexed_ll64(word: u32, addr: u64) -> Option<Inst> {
    if (word >> 12) & 1 != 0 {
        return None;
    }
    let unsigned = (word >> 4) & 1 != 0;
    let sub = (word >> 3) & 1 != 0;
    let op = match (unsigned, sub) {
        (false, false) => Sme2WidenMacOp::Smlall,
        (false, true) => Sme2WidenMacOp::Smlsll,
        (true, false) => Sme2WidenMacOp::Umlall,
        _ => Sme2WidenMacOp::Umlsll,
    };
    let (nreg, index, zn, off) = if (word >> 20) & 1 == 0 {
        if (word >> 2) & 1 != 0 {
            return None;
        }
        let index = ((((word >> 15) & 1) << 2) | ((word >> 10) & 3)) as u8;
        (
            1,
            index,
            ((word >> 5) & 0x1f) as Reg,
            ((word & 3) * 4) as u8,
        )
    } else {
        if (word >> 11) & 1 != 0 {
            return None;
        }
        let index = ((((word >> 10) & 1) << 2) | ((word >> 1) & 3)) as u8;
        if (word >> 15) & 1 != 0 {
            if (word >> 6) & 1 != 0 {
                return None;
            }
            (
                4,
                index,
                (((word >> 7) & 7) as Reg) * 4,
                (word & 1) as u8 * 4,
            )
        } else {
            if (word >> 5) & 1 != 0 {
                return None;
            }
            (
                2,
                index,
                (((word >> 6) & 0xf) as Reg) * 2,
                (word & 1) as u8 * 4,
            )
        }
    };
    Some(make(
        word,
        addr,
        Op::Sme2WidenMac {
            op,
            dest: SveSize::D,
            src: SveSize::H,
            nreg,
            multi: false,
            indexed: true,
            index,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off,
            zn,
            zm: ((word >> 16) & 0xf) as Reg,
        },
    ))
}

/// Decode the FEAT_SME2 multi-vector integer dot products.
///
/// Every non-indexed form shares the 0xC1 prefix, bit 21 set, bit 15 clear and the 101
/// operation prefix in bits 12:10. The single-vector-group shape puts the second source in
/// bits 19:16 and the Zn group base in bits 9:5; the "multiple vectors" shape sets bit 23
/// and encodes the two group bases as base/2 (bits 20:17 and 9:6) or base/4 (bits 20:18 and
/// 9:7, with bits 17:15 = 010 and bit 6 zero). Bit 22 is the size selector and bits 4:3
/// choose the element class and signedness:
///
/// | bit 22 | bit 3 | bit 4 | form |
/// |--------|-------|-------|------|
/// | 0 | 0 | 0/1 | 4-way .B to .S (SDOT/UDOT) |
/// | 1 | 0 | 0/1 | 4-way .H to .D (FEAT_SME_I16I64) |
/// | 1 | 1 | 0/1 | 2-way .H to .S (SDOT/UDOT) |
/// | 0 | 1 | 0 | USDOT (unsigned by signed .B) |
/// | 0 | 1 | 1 | SUDOT (signed by unsigned .B) |
///
/// In the multiple-vectors shape the same bits select the class: bits 5:3 are 000/010 for
/// the 4-way forms, 001/011 for the 2-way H-to-S forms and 001 for the mixed USDOT (there is
/// no SUDOT multiple-vectors form).
fn decode_sme2_dot(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1
        || (word >> 21) & 1 == 0
        || (word >> 15) & 1 != 0
        || (word >> 10) & 7 != 0b101
    {
        return None;
    }
    let multi = (word >> 23) & 1 != 0;
    let sz = (word >> 22) & 1 != 0;
    let rv = 8 + ((word >> 13) & 3) as Reg;
    let off = (word & 7) as u8;
    let (nreg, zn, zm) = if multi {
        if (word >> 16) & 1 != 0 {
            if (word >> 15) & 7 != 0b010 || (word >> 6) & 1 != 0 {
                return None;
            }
            let n = (((word >> 7) & 7) as Reg) * 4;
            let m = (((word >> 18) & 7) as Reg) * 4;
            (4, n, m)
        } else {
            if (word >> 15) & 3 != 0 {
                return None;
            }
            let n = (((word >> 6) & 0xf) as Reg) * 2;
            let m = (((word >> 17) & 0xf) as Reg) * 2;
            (2, n, m)
        }
    } else {
        let vg4 = (word >> 20) & 1 != 0;
        let zn = ((word >> 5) & 0x1f) as Reg;
        if !zn.is_multiple_of(if vg4 { 4 } else { 2 }) {
            return None;
        }
        (if vg4 { 4 } else { 2 }, zn, ((word >> 16) & 0xf) as Reg)
    };
    let (op, dest, src) = if multi {
        match (sz, (word >> 3) & 7) {
            (false, 0b000) => (Sme2DotOp::S, SveSize::S, SveSize::B),
            (false, 0b010) => (Sme2DotOp::U, SveSize::S, SveSize::B),
            (false, 0b001) => (Sme2DotOp::US, SveSize::S, SveSize::B),
            (true, 0b000) => (Sme2DotOp::S, SveSize::D, SveSize::H),
            (true, 0b010) => (Sme2DotOp::U, SveSize::D, SveSize::H),
            (true, 0b001) => (Sme2DotOp::S, SveSize::S, SveSize::H),
            (true, 0b011) => (Sme2DotOp::U, SveSize::S, SveSize::H),
            _ => return None,
        }
    } else {
        let mixed = (word >> 3) & 1 != 0;
        let unsigned = (word >> 4) & 1 != 0;
        match (sz, mixed, unsigned) {
            (false, false, false) => (Sme2DotOp::S, SveSize::S, SveSize::B),
            (false, false, true) => (Sme2DotOp::U, SveSize::S, SveSize::B),
            (true, false, false) => (Sme2DotOp::S, SveSize::D, SveSize::H),
            (true, false, true) => (Sme2DotOp::U, SveSize::D, SveSize::H),
            (true, true, false) => (Sme2DotOp::S, SveSize::S, SveSize::H),
            (true, true, true) => (Sme2DotOp::U, SveSize::S, SveSize::H),
            (false, true, false) => (Sme2DotOp::US, SveSize::S, SveSize::B),
            (false, true, true) => (Sme2DotOp::SU, SveSize::S, SveSize::B),
        }
    };
    Some(make(
        word,
        addr,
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
        },
    ))
}

/// Decode the FEAT_SME2 by-element (indexed) integer dot products.
///
/// Every form sets bits 31:24 to 0xC1, bit 22, bit 20 and clears bit 21 (the non-indexed dot
/// products set it). The horizontal forms set bit 12 and put the index in bits 11:10; the
/// vertical `SVDOT`/`UVDOT`/`SUVDOT`/`USVDOT` families clear it. Bit 23 selects the 4-way
/// .H-to-.D class (the only class shared by the two families: bit 11 then separates the
/// horizontal form from the vertical one, which also fixes bit 11). In the remaining space
/// the class in bits 5:3 and bit 15 (VGx2/VGx4) select the operation:
///
/// | bit 12 | bit 23 | bit 15 | class 5:3 | form |
/// |--------|--------|--------|-----------|------|
/// | 1 | 0 | 0/1 | 100/110/111/101 | SDOT/UDOT/SUDOT/USDOT 4-way .B to .S |
/// | 1 | 0 | 0/1 | 000/010 | SDOT/UDOT 2-way .H to .S |
/// | 0 | 1 | 0/1 | 001/011 | SDOT/UDOT 4-way .H to .D (FEAT_SME_I16I64) |
/// | 0 | 0 | 1 | 100/110/111/101 | SVDOT/UVDOT/SUVDOT/USVDOT 4-way .B to .S |
/// | 0 | 0 | 0 | 100/110 | SVDOT/UVDOT 2-way .H to .S |
/// | 0 | 1 | 1 | 001/011 | SVDOT/UVDOT 4-way .H to .D |
///
/// The VGx2 class encodes the Zn group base divided by two in bits 9:6; the VGx4 class
/// divides by four in bits 9:7 and requires bit 6 clear. The single source register is the
/// four-bit Zm field, and bit 20 is always set in the indexed class.
fn decode_sme2_dot_indexed(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 22) & 1 == 0 || (word >> 21) & 1 != 0 || (word >> 20) & 1 == 0
    {
        return None;
    }
    let vg4 = (word >> 15) & 1 != 0;
    let class = (word >> 3) & 7;
    let sz = (word >> 23) & 1 != 0;
    let indexed_bit = (word >> 12) & 1 != 0;
    let mut vertical = false;
    let index: u8;
    let (op, dest, src) = if sz {
        // Bits 5:3 are 001 (SDOT) or 011 (UDOT), with bit 11 selecting the vertical family.
        if indexed_bit {
            return None;
        }
        let op = match class {
            0b001 => Sme2DotOp::S,
            0b011 => Sme2DotOp::U,
            _ => return None,
        };
        vertical = (word >> 11) & 1 != 0;
        if vertical && !vg4 {
            return None;
        }
        index = ((word >> 10) & 1) as u8;
        (op, SveSize::D, SveSize::H)
    } else if indexed_bit {
        // Horizontal 4-way .B (class bit 5 set) and 2-way .H (class bit 5 clear).
        index = ((word >> 10) & 3) as u8;
        if class & 0b100 != 0 {
            let op = match class {
                0b100 => Sme2DotOp::S,
                0b101 => Sme2DotOp::US,
                0b110 => Sme2DotOp::U,
                0b111 => Sme2DotOp::SU,
                _ => return None,
            };
            (op, SveSize::S, SveSize::B)
        } else {
            let op = match class {
                0b000 => Sme2DotOp::S,
                0b010 => Sme2DotOp::U,
                _ => return None,
            };
            (op, SveSize::S, SveSize::H)
        }
    } else {
        // Vertical families: VGx4 is the 4-way .B class, VGx2 the 2-way .H class.
        index = ((word >> 10) & 3) as u8;
        vertical = true;
        if vg4 {
            let op = match class {
                0b100 => Sme2DotOp::S,
                0b101 => Sme2DotOp::US,
                0b110 => Sme2DotOp::U,
                0b111 => Sme2DotOp::SU,
                _ => return None,
            };
            (op, SveSize::S, SveSize::B)
        } else {
            let op = match class {
                0b100 => Sme2DotOp::S,
                0b110 => Sme2DotOp::U,
                _ => return None,
            };
            (op, SveSize::S, SveSize::H)
        }
    };
    let (nreg, zn) = if vg4 {
        if (word >> 6) & 1 != 0 {
            return None;
        }
        (4, (((word >> 7) & 7) as Reg) * 4)
    } else {
        (2, (((word >> 6) & 0xf) as Reg) * 2)
    };
    Some(make(
        word,
        addr,
        Op::Sme2DotIndexed {
            op,
            dest,
            src,
            nreg,
            vertical,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off: (word & 7) as u8,
            zn,
            zm: ((word >> 16) & 0xf) as Reg,
            index,
        },
    ))
}

/// Decode the FEAT_SME2 by-element (indexed) FP, BFloat16 and FP8 dot products.
///
/// The four classes share the 0xC1 prefix with bit 21 clear and bit 20 set (the same space as
/// the indexed integer dot products) and are selected by bits 23:20 and bit 12:
///
/// | bits 23:20 | bit 12 | class 5:3 | form |
/// |------------|--------|-----------|------|
/// | 0101 | 1 | 001 | FDOT (2-way, FP16 to FP32), VGx2/VGx4 |
/// | 0101 | 1 | 011 | BFDOT, VGx2/VGx4 |
/// | 0101 | 0 | 111 / 001 | FDOT (4-way, FP8 to FP32), VGx2/VGx4 |
/// | 1101 | 0 | 10i | FDOT (2-way, FP8 to FP16), VGx2 |
/// | 0001 | 1 | i00 | FDOT (2-way, FP8 to FP16), VGx4 |
///
/// Bit 15 selects VGx4 over VGx2 and bits 14:13 the vector select register W8-W11; bits 19:16
/// are the single indexed source register Zm and bits 2:0 the vector select offset. The Zn
/// group base is encoded divided by two in bits 9:6 (VGx2) or by four in bits 9:7 (VGx4). The
/// element index selects one source group inside every 128-bit segment: bits 11:10 for the
/// 16-bit-pair and FP8-to-FP32 classes (0-3) and bits 11:10 plus bit 3 for the FP8-to-FP16
/// class (0-7). The VGx4 FP8-to-FP16 form fixes bit 6 set; the other VGx4 forms require it
/// clear.
fn decode_sme2_dot_indexed_fp(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 21) & 1 != 0 || (word >> 20) & 1 == 0 {
        return None;
    }
    let vg4 = (word >> 15) & 1 != 0;
    let class20 = (word >> 20) & 0xf;
    let low = (word >> 3) & 7;
    let bit12 = (word >> 12) & 1 != 0;
    let (op, dest, src, index, nreg, zn) = if class20 == 0b0101 && bit12 {
        // FDOT (2-way, FP16 to FP32) and BFDOT: 001 and 011 in bits 5:3.
        let op = match low {
            0b001 => Sme2DotOp::F,
            0b011 => Sme2DotOp::Bf,
            _ => return None,
        };
        let (nreg, zn) = if vg4 {
            if (word >> 6) & 1 != 0 {
                return None;
            }
            (4, (((word >> 7) & 7) as Reg) * 4)
        } else {
            (2, (((word >> 6) & 0xf) as Reg) * 2)
        };
        (
            op,
            SveSize::S,
            SveSize::H,
            ((word >> 10) & 3) as u8,
            nreg,
            zn,
        )
    } else if class20 == 0b0101 {
        // FDOT (4-way, FP8 to FP32): VGx2 has 111 in bits 5:3, VGx4 001 with bit 6 clear.
        let (nreg, zn) = if vg4 {
            if low != 0b001 || (word >> 6) & 1 != 0 {
                return None;
            }
            (4, (((word >> 7) & 7) as Reg) * 4)
        } else {
            if low != 0b111 {
                return None;
            }
            (2, (((word >> 6) & 0xf) as Reg) * 2)
        };
        (
            Sme2DotOp::F8,
            SveSize::S,
            SveSize::B,
            ((word >> 10) & 3) as u8,
            nreg,
            zn,
        )
    } else if class20 == 0b1101 {
        // FDOT (2-way, FP8 to FP16), VGx2: bits 5:4 are 10 and bit 3 is the low index bit.
        if bit12 || vg4 || (word >> 5) & 1 == 0 || (word >> 4) & 1 != 0 {
            return None;
        }
        (
            Sme2DotOp::F8,
            SveSize::H,
            SveSize::B,
            ((((word >> 10) & 3) << 1) | ((word >> 3) & 1)) as u8,
            2,
            (((word >> 6) & 0xf) as Reg) * 2,
        )
    } else if class20 == 0b0001 {
        // FDOT (2-way, FP8 to FP16), VGx4: bit 12 and bit 6 are set and bits 5:4 are zero.
        if !bit12 || !vg4 || (word >> 6) & 1 == 0 || (word >> 5) & 1 != 0 || (word >> 4) & 1 != 0 {
            return None;
        }
        (
            Sme2DotOp::F8,
            SveSize::H,
            SveSize::B,
            ((((word >> 10) & 3) << 1) | ((word >> 3) & 1)) as u8,
            4,
            (((word >> 7) & 7) as Reg) * 4,
        )
    } else {
        return None;
    };
    Some(make(
        word,
        addr,
        Op::Sme2DotIndexed {
            op,
            dest,
            src,
            nreg,
            vertical: false,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off: (word & 7) as u8,
            zn,
            zm: ((word >> 16) & 0xf) as Reg,
            index,
        },
    ))
}

/// Decode the FEAT_SME2 multi-vector FP and BFloat16 dot products.
///
/// These share the register layout of the integer dot products but use the 100 operation
/// prefix in bits 12:10 and leave bit 22 clear. The two-bit class code is bits 4:3 in the
/// single-vector-group shape (00 FDOT FP16, 01 FDOT FP8 to .H, 10 BFDOT, 11 FDOT FP8 to
/// .S) and bits 5:4 in the multiple-vectors shape (00 FDOT FP16, 01 BFDOT, 10 FDOT FP8 to
/// .H, 11 FDOT FP8 to .S), where bit 3 is zero so the encoding cannot collide with the
/// FMLA/BFMLA multiple-vectors class.
fn decode_sme2_dot_fp(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1
        || (word >> 21) & 1 == 0
        || (word >> 15) & 1 != 0
        || (word >> 10) & 7 != 0b100
        || (word >> 22) & 1 != 0
    {
        return None;
    }
    let multi = (word >> 23) & 1 != 0;
    let rv = 8 + ((word >> 13) & 3) as Reg;
    let off = (word & 7) as u8;
    let (nreg, zn, zm) = if multi {
        if (word >> 16) & 1 != 0 {
            if (word >> 15) & 7 != 0b010 || (word >> 6) & 1 != 0 {
                return None;
            }
            let n = (((word >> 7) & 7) as Reg) * 4;
            let m = (((word >> 18) & 7) as Reg) * 4;
            (4, n, m)
        } else {
            if (word >> 15) & 3 != 0 {
                return None;
            }
            let n = (((word >> 6) & 0xf) as Reg) * 2;
            let m = (((word >> 17) & 0xf) as Reg) * 2;
            (2, n, m)
        }
    } else {
        let vg4 = (word >> 20) & 1 != 0;
        let zn = ((word >> 5) & 0x1f) as Reg;
        if !zn.is_multiple_of(if vg4 { 4 } else { 2 }) {
            return None;
        }
        (if vg4 { 4 } else { 2 }, zn, ((word >> 16) & 0xf) as Reg)
    };
    let (op, dest, src) = if multi {
        if (word >> 3) & 1 != 0 {
            return None;
        }
        match (word >> 4) & 3 {
            0 => (Sme2DotOp::F, SveSize::S, SveSize::H),
            1 => (Sme2DotOp::Bf, SveSize::S, SveSize::H),
            2 => (Sme2DotOp::F8, SveSize::H, SveSize::B),
            _ => (Sme2DotOp::F8, SveSize::S, SveSize::B),
        }
    } else {
        match (word >> 3) & 3 {
            0 => (Sme2DotOp::F, SveSize::S, SveSize::H),
            1 => (Sme2DotOp::F8, SveSize::H, SveSize::B),
            2 => (Sme2DotOp::Bf, SveSize::S, SveSize::H),
            _ => (Sme2DotOp::F8, SveSize::S, SveSize::B),
        }
    };
    Some(make(
        word,
        addr,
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
        },
    ))
}

/// Decode the FEAT_SME2/SME2p1 by-element (indexed) non-widening ZA-array multiply-accumulate
/// forms: `FMLA/FMLS ZA.<T>[<Wv>, <offs>{, VGxN}], { <Zn...> }, <Zm>.<T>[<index>]`.
///
/// The three classes share the 0xC1 prefix, bit 21 clear and bit 20 set, and are selected by
/// bits 23:22: `00` is the FEAT_SME_F16F16 .H class (bit 12 set, bits 5:4 the FMLA/FMLS/
/// BFMLA/BFMLS selector with FEAT_SME_B16B16), `01` is the FEAT_SME2 .S class (bit 12
/// clear, bits 5:3 the operation code 000/010) and `11` is the FEAT_SME_F64F64 .D class
/// (bits 12:11 clear, bit 5 clear, bit 4 the subtracting selector). Bit 15 selects VGx4 over
/// VGx2, bits 14:13 are the selection register, bits 19:16 the single Zm register and bits
/// 2:0 the offset. The element index is bits 11:10 for .S, bits 11:10 plus bit 3 for .H and
/// bit 10 for .D. The Zn group base is encoded divided by two in bits 9:6 (VGx2) or by four
/// in bits 9:7 with bit 6 fixed clear (VGx4).
fn decode_sme2_za_mla_indexed(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 21) & 1 != 0 || (word >> 20) & 1 == 0 {
        return None;
    }
    let vg4 = (word >> 15) & 1 != 0;
    let (op, size, index) = match (word >> 22) & 3 {
        // .H / BF16: bit 12 set and bits 5:4 select the operation.
        0b00 => {
            if (word >> 12) & 1 == 0 {
                return None;
            }
            let op = match (word >> 4) & 3 {
                0 => Sme2ZaMlaOp::Fmla,
                1 => Sme2ZaMlaOp::Fmls,
                2 => Sme2ZaMlaOp::BfMla,
                _ => Sme2ZaMlaOp::BfMls,
            };
            (
                op,
                SveSize::H,
                (((word >> 10) & 3) << 1 | ((word >> 3) & 1)) as u8,
            )
        }
        // .S: bit 12 clear and bits 5:3 the operation code.
        0b01 => {
            if (word >> 12) & 1 != 0 {
                return None;
            }
            let op = match (word >> 3) & 7 {
                0b000 => Sme2ZaMlaOp::Fmla,
                0b010 => Sme2ZaMlaOp::Fmls,
                _ => return None,
            };
            (op, SveSize::S, ((word >> 10) & 3) as u8)
        }
        // .D: bits 12:11 clear, bit 5 clear (no BFloat16 form) and bit 4 the subtract.
        0b11 => {
            if (word >> 12) & 1 != 0
                || (word >> 11) & 1 != 0
                || (word >> 5) & 1 != 0
                || (word >> 3) & 1 != 0
            {
                return None;
            }
            let op = if (word >> 4) & 1 != 0 {
                Sme2ZaMlaOp::Fmls
            } else {
                Sme2ZaMlaOp::Fmla
            };
            (op, SveSize::D, ((word >> 10) & 1) as u8)
        }
        _ => return None,
    };
    let (nreg, zn) = if vg4 {
        if (word >> 6) & 1 != 0 {
            return None;
        }
        (4, (((word >> 7) & 7) as Reg) * 4)
    } else {
        (2, (((word >> 6) & 0xf) as Reg) * 2)
    };
    Some(make(
        word,
        addr,
        Op::Sme2ZaMlaIndexed {
            op,
            size,
            nreg,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off: (word & 7) as u8,
            index,
            zn,
            zm: ((word >> 16) & 0xf) as Reg,
        },
    ))
}

/// Decode the FEAT_SME2 ZA-array multiply-accumulate groups.
///
/// The single-Zm and Zm-group shapes share the 0xC1 prefix and bit 21, and differ in bit 23
/// (clear for "multiple and single vector", set for "multiple vectors"). The precision code
/// in bits 12:10 is 110 for the .S/.D forms - with bit 3 the subtracting FMLS/BFMLS selector
/// and bit 4 reserved - and the half-precision codes 111 (single-Zm) or 100 (Zm group), where
/// size bit 22 selects FMLA .H (clear) or the FEAT_SME_B16B16 BFMLA (set) and bits 4:3 hold
/// the FMLA (01) / FMLS (10) pair. Bit 20 selects VGx4 in the single-Zm shape; in the group
/// shape bit 16 is the VGx4 selector, bits 19:17 (or 20:18) the Zm group base divided by two
/// (or four), bits 9:6 (or 9:7) the Zn group base divided by two (or four), bits 14:13 the
/// vector select register (W8-W11) and bits 2:0 the offset.
fn decode_sme2_za_mla(word: u32, addr: u64) -> Option<Inst> {
    if let Some(inst) = decode_sme2_za_mla_indexed(word, addr) {
        return Some(inst);
    }
    if word >> 24 != 0xc1 || (word >> 21) & 1 == 0 || (word >> 15) & 1 != 0 {
        return None;
    }
    let multi = (word >> 23) & 1 != 0;
    let sz = (word >> 22) & 1 != 0;
    let prec = (word >> 10) & 7;
    let (op, size) = if multi {
        match prec {
            0b110 => {
                if (word >> 4) & 1 != 0 {
                    return None;
                }
                let op = if (word >> 3) & 1 != 0 {
                    Sme2ZaMlaOp::Fmls
                } else {
                    Sme2ZaMlaOp::Fmla
                };
                (op, if sz { SveSize::D } else { SveSize::S })
            }
            0b100 => {
                if (word >> 3) & 1 == 0 {
                    return None;
                }
                let sub = (word >> 4) & 1 != 0;
                let op = match (sz, sub) {
                    (false, false) => Sme2ZaMlaOp::Fmla,
                    (false, true) => Sme2ZaMlaOp::Fmls,
                    (true, false) => Sme2ZaMlaOp::BfMla,
                    (true, true) => Sme2ZaMlaOp::BfMls,
                };
                (op, SveSize::H)
            }
            _ => return None,
        }
    } else {
        match (prec, sz) {
            (0b110, false) => (Sme2ZaMlaOp::Fmla, SveSize::S),
            (0b110, true) => (Sme2ZaMlaOp::Fmla, SveSize::D),
            (0b111, false) => (Sme2ZaMlaOp::Fmla, SveSize::H),
            (0b111, true) => (Sme2ZaMlaOp::BfMla, SveSize::H),
            _ => return None,
        }
    };
    let op = if multi {
        op
    } else {
        if (word >> 4) & 1 != 0 {
            return None;
        }
        let sub = (word >> 3) & 1 != 0;
        match (op, sub) {
            (Sme2ZaMlaOp::Fmla, true) => Sme2ZaMlaOp::Fmls,
            (Sme2ZaMlaOp::BfMla, true) => Sme2ZaMlaOp::BfMls,
            _ => op,
        }
    };
    let (nreg, zn, zm) = if multi {
        let vg4 = (word >> 16) & 1 != 0;
        if vg4 {
            (
                4,
                ((word >> 7) & 0x7) as Reg * 4,
                ((word >> 18) & 0x7) as Reg * 4,
            )
        } else {
            (
                2,
                ((word >> 6) & 0xf) as Reg * 2,
                ((word >> 17) & 0x7) as Reg * 2,
            )
        }
    } else {
        let vg4 = (word >> 20) & 1 != 0;
        let zn = ((word >> 6) & 0xf) as Reg * 2;
        if vg4 && !zn.is_multiple_of(4) {
            return None;
        }
        (if vg4 { 4 } else { 2 }, zn, ((word >> 16) & 0xf) as Reg)
    };
    Some(make(
        word,
        addr,
        Op::Sme2ZaMla {
            op,
            size,
            nreg,
            multi,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off: (word & 7) as u8,
            zn,
            zm,
        },
    ))
}

/// Decode the FEAT_SME2 multi-vector conversion groups.
///
/// Every form shares the 0xC1 prefix and the fixed 111000 pattern in bits 15:10, so the
/// operation byte in bits 23:16 picks the group and the low bits carry the register fields.
/// The narrowing forms write one Z register from a two- or four-register source group (the
/// four-register integer forms use bit 23 as the 8-bit/16-bit destination selector), the
/// group forms keep the element width and consume two or four source registers, and the
/// widening FCVT writes a two-register group from one half-precision source.
fn decode_sme2_cvt(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 10) & 0x3f != 0b111000 {
        return None;
    }
    let opb = (word >> 16) & 0xff;
    let zd = word & 0x1f;
    let nflag = (word >> 5) & 1 != 0;
    match opb {
        // FCVT/FCVTN narrow from two single-precision sources into one half-precision
        // register; bit 5 is the interleaved N selector.
        0x20 => {
            let op = if nflag {
                Sme2CvtOp::FCvtN
            } else {
                Sme2CvtOp::FCvt
            };
            return Some(make(
                word,
                addr,
                Op::Sme2Cvt {
                    op,
                    to: SveSize::H,
                    from: SveSize::S,
                    nreg: 1,
                    nsrc: 2,
                    zd: zd as Reg,
                    zn: ((word >> 6) & 0xf) as Reg * 2,
                },
            ));
        }
        // BFCVT/BFCVTN narrow from two single-precision sources into one BFloat16 register.
        0x60 => {
            let op = if nflag {
                Sme2CvtOp::BfCvtN
            } else {
                Sme2CvtOp::BfCvt
            };
            return Some(make(
                word,
                addr,
                Op::Sme2Cvt {
                    op,
                    to: SveSize::H,
                    from: SveSize::S,
                    nreg: 1,
                    nsrc: 2,
                    zd: zd as Reg,
                    zn: ((word >> 6) & 0xf) as Reg * 2,
                },
            ));
        }
        // SQCVT/UQCVT: signed or unsigned saturating extract narrow from two 32-bit
        // sources; bit 5 is the unsigned selector.
        0x23 => {
            let op = if nflag {
                Sme2CvtOp::UqCvt
            } else {
                Sme2CvtOp::SqCvt
            };
            return Some(make(
                word,
                addr,
                Op::Sme2Cvt {
                    op,
                    to: SveSize::H,
                    from: SveSize::S,
                    nreg: 1,
                    nsrc: 2,
                    zd: zd as Reg,
                    zn: ((word >> 6) & 0xf) as Reg * 2,
                },
            ));
        }
        // SQCVTU: signed source saturated into an unsigned 16-bit result.
        0x63 if !nflag => {
            return Some(make(
                word,
                addr,
                Op::Sme2Cvt {
                    op: Sme2CvtOp::SqCvtU,
                    to: SveSize::H,
                    from: SveSize::S,
                    nreg: 1,
                    nsrc: 2,
                    zd: zd as Reg,
                    zn: ((word >> 6) & 0xf) as Reg * 2,
                },
            ));
        }
        // The four-register integer saturating narrows: bit 23 selects a 16-bit destination
        // from 32-bit sources (clear) or an 8-bit destination from 64-bit sources (set).
        0x33 | 0xb3 => {
            let wide = opb == 0xb3;
            let n = (word >> 6) & 1 != 0;
            let u = (word >> 5) & 1 != 0;
            let op = match (n, u) {
                (false, false) => Sme2CvtOp::SqCvt,
                (false, true) => Sme2CvtOp::UqCvt,
                (true, false) => Sme2CvtOp::SqCvtN,
                (true, true) => Sme2CvtOp::UqCvtN,
            };
            return Some(make(
                word,
                addr,
                Op::Sme2Cvt {
                    op,
                    to: if wide { SveSize::H } else { SveSize::B },
                    from: if wide { SveSize::D } else { SveSize::S },
                    nreg: 1,
                    nsrc: 4,
                    zd: zd as Reg,
                    zn: ((word >> 7) & 0x7) as Reg * 4,
                },
            ));
        }
        // SQCVTU/SQCVTUN, four registers.
        0x73 | 0xf3 => {
            if (word >> 5) & 1 != 0 {
                return None;
            }
            let wide = opb == 0xf3;
            let n = (word >> 6) & 1 != 0;
            return Some(make(
                word,
                addr,
                Op::Sme2Cvt {
                    op: if n {
                        Sme2CvtOp::SqCvtUN
                    } else {
                        Sme2CvtOp::SqCvtU
                    },
                    to: if wide { SveSize::H } else { SveSize::B },
                    from: if wide { SveSize::D } else { SveSize::S },
                    nreg: 1,
                    nsrc: 4,
                    zd: zd as Reg,
                    zn: ((word >> 7) & 0x7) as Reg * 4,
                },
            ));
        }
        // FCVT (widening): one half-precision source into a two-register single-precision
        // destination group. Bit 0 is the FCVTL selector and stays clear here.
        0xa0 if word & 1 == 0 => {
            return Some(make(
                word,
                addr,
                Op::Sme2Cvt {
                    op: Sme2CvtOp::FCvtWiden,
                    to: SveSize::S,
                    from: SveSize::H,
                    nreg: 2,
                    nsrc: 1,
                    zd: ((word >> 1) & 0xf) as Reg * 2,
                    zn: ((word >> 5) & 0x1f) as Reg,
                },
            ));
        }
        // The two-register same-size group forms: FCVTZS/FCVTZU (bit 5 unsigned), SCVTF/
        // UCVTF (bit 5 unsigned) and the four FRINT variants.
        _ => {}
    }
    let two = match opb {
        0x21 => Some(if nflag {
            Sme2CvtOp::FCvtZu
        } else {
            Sme2CvtOp::FCvtZs
        }),
        0x22 => Some(if nflag {
            Sme2CvtOp::UCvtF
        } else {
            Sme2CvtOp::SCvtF
        }),
        0xa8 => Some(Sme2CvtOp::FrintN),
        0xa9 => Some(Sme2CvtOp::FrintP),
        0xaa => Some(Sme2CvtOp::FrintM),
        0xac => Some(Sme2CvtOp::FrintA),
        _ => None,
    };
    if let Some(op) = two {
        if word & 1 != 0 {
            return None;
        }
        if !matches!(opb, 0x21 | 0x22) && nflag {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::Sme2Cvt {
                op,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: ((word >> 1) & 0xf) as Reg * 2,
                zn: ((word >> 6) & 0xf) as Reg * 2,
            },
        ));
    }
    let four = match opb {
        0x31 => Some(if nflag {
            Sme2CvtOp::FCvtZu
        } else {
            Sme2CvtOp::FCvtZs
        }),
        0x32 => Some(if nflag {
            Sme2CvtOp::UCvtF
        } else {
            Sme2CvtOp::SCvtF
        }),
        0xb8 => Some(Sme2CvtOp::FrintN),
        0xb9 => Some(Sme2CvtOp::FrintP),
        0xba => Some(Sme2CvtOp::FrintM),
        0xbc => Some(Sme2CvtOp::FrintA),
        _ => None,
    };
    if let Some(op) = four {
        if word & 3 != 0 || (word >> 6) & 1 != 0 {
            return None;
        }
        if !matches!(opb, 0x31 | 0x32) && nflag {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::Sme2Cvt {
                op,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 4,
                nsrc: 4,
                zd: ((word >> 2) & 0x7) as Reg * 4,
                zn: ((word >> 7) & 0x7) as Reg * 4,
            },
        ));
    }
    None
}

/// Decode the FEAT_SME2 multi-vector arithmetic groups.
///
/// The Arm ARM 2025-12 encoding tables fix the field placement. The ZA-array destination row
/// depends on the runtime value of the vector select register, so it is computed in execution
/// rather than decode.
/// Map the seven-bit SME2 multi-vector arithmetic opcode to its operation.
///
/// The flag says whether the opcode is a floating-point form, whose "00" size code selects
/// BF16 instead of ".B".
fn sme2_vec_op(op: u32) -> Option<(Sme2VecOp, bool)> {
    Some(match op {
        0b000_0000 => (Sme2VecOp::SMax, false),
        0b000_0001 => (Sme2VecOp::UMax, false),
        0b000_0010 => (Sme2VecOp::SMin, false),
        0b000_0011 => (Sme2VecOp::UMin, false),
        0b001_0000 => (Sme2VecOp::FMax, true),
        0b001_0001 => (Sme2VecOp::FMin, true),
        0b001_0010 => (Sme2VecOp::FMaxNm, true),
        0b001_0011 => (Sme2VecOp::FMinNm, true),
        0b010_0010 => (Sme2VecOp::Srshl, false),
        0b010_0011 => (Sme2VecOp::Urshl, false),
        0b011_0000 => (Sme2VecOp::Add, false),
        0b100_0000 => (Sme2VecOp::Sqdmulh, false),
        _ => return None,
    })
}

/// Decode the FEAT_SME2 multi-vector conditional select.
///
/// The two-register class is `11000001 size 1 Zm 0 100 PNv Zn 0 Zd 0` and the
/// four-register class `11000001 size 1 Zm 0 1 100 PNv Zn 00 Zd 00`. Bit 16 splits the two
/// classes: it is clear for two registers (where bits 20:17 hold Zm) and set for four
/// registers (where bits 20:18 hold Zm). The 4-bit/3-bit register fields are the group base
/// divided by two/four and PNv selects PN8-PN15.
fn decode_sme2_sel(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 21) & 1 == 0 || (word >> 13) & 7 != 0b100 {
        return None;
    }
    let size = SveSize::from_bits((word >> 22) & 3);
    let pn = 8 + ((word >> 10) & 7) as Reg;
    if (word >> 16) & 1 == 0 {
        if (word >> 5) & 1 != 0 || word & 1 != 0 {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::Sme2Sel {
                pn,
                size,
                nreg: 2,
                zd: ((word >> 1) & 0xf) as Reg * 2,
                zn: ((word >> 6) & 0xf) as Reg * 2,
                zm: ((word >> 17) & 0xf) as Reg * 2,
            },
        ));
    }
    if (word >> 17) & 1 != 0 || (word >> 5) & 3 != 0 || word & 3 != 0 {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::Sme2Sel {
            pn,
            size,
            nreg: 4,
            zd: ((word >> 2) & 7) as Reg * 4,
            zn: ((word >> 7) & 7) as Reg * 4,
            zm: ((word >> 18) & 7) as Reg * 4,
        },
    ))
}

/// Decode the FEAT_SME2 multi-vector permutes (`ZIP`/`UZP`).
///
/// The two-register class is `11000001 size 1 Zm 1101 quad Zn Zd op` (a full five-bit Zm
/// and Zn, since each source is one register) and the four-register class is
/// `11000001 size 1 1011 quad 111000 Zn 00 Zd op 0`. `quad` selects the 128-bit element
/// form, which fixes `size` = `00`; `op` is bit 0 for two registers and bit 1 for four
/// (0 = ZIP, 1 = UZP).
fn decode_sme2_permute(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 21) & 1 == 0 {
        return None;
    }
    let uzp = |bit: u32| {
        if (word >> bit) & 1 == 0 {
            Sme2PermuteOp::Zip
        } else {
            Sme2PermuteOp::Uzp
        }
    };
    if (word >> 11) & 0x1f == 0b11010 {
        let quad = (word >> 10) & 1 != 0;
        let size = SveSize::from_bits((word >> 22) & 3);
        if quad && size != SveSize::B {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::Sme2Permute {
                op: uzp(0),
                size,
                quad,
                nreg: 2,
                zd: ((word >> 1) & 0xf) as Reg * 2,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
            },
        ));
    }
    if (word >> 20) & 1 == 0 || (word >> 17) & 7 != 0b011 || (word >> 10) & 0x3f != 0b111000 {
        return None;
    }
    if (word >> 5) & 3 != 0 || word & 1 != 0 {
        return None;
    }
    let quad = (word >> 16) & 1 != 0;
    let size = SveSize::from_bits((word >> 22) & 3);
    if quad && size != SveSize::B {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::Sme2Permute {
            op: uzp(1),
            size,
            quad,
            nreg: 4,
            zd: ((word >> 2) & 7) as Reg * 4,
            zn: ((word >> 7) & 7) as Reg * 4,
            zm: 0,
        },
    ))
}

/// Decode the FEAT_SME2 and FEAT_SME_F8F16/F8F32 vertical dot products
/// (`FVDOT`, `BFVDOT`, the FP8-to-FP16 `FVDOT` and FP8-to-FP32 `FVDOTB/FVDOTT`).
///
/// The FP16/bf16 classes are `11000001 0101 Zm 0 Rv 0 i2 Zn 0 op 1 off3`: bit 15 clear,
/// bit 12 clear, bits 11:10 the halfword-pair index, bits 9:6 the `Zn` group base divided
/// by two, bit 5 clear, bit 4 selecting BFVDOT and bit 3 fixed set, with the vector select
/// offset in bits 2:0.
///
/// The two FP8 classes share `11000001 1101` and split on bit 12:
///
/// | bit 12 | bit 11 | bit 5 | bit 4 | form |
/// |--------|--------|-------|-------|------|
/// | 1 | i3h[1] | 1 | 0 | `FVDOT ZA.H` (FP8 to FP16), index = bits 11:10:3 |
/// | 0 | 1 | 0 | T | `FVDOTB/FVDOTT ZA.S` (FP8 to FP32), index = bit 10:bit 3 |
///
/// The FP8-to-FP16 form always addresses two ZA.H single-vector groups and the
/// FP8-to-FP32 form four ZA.S groups; bit 15 (the VGx4 selector of the horizontal
/// indexed dot classes) is clear in both.
fn decode_sme2_fvdot(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 15) & 1 != 0 {
        return None;
    }
    let class = (word >> 20) & 0xf;
    if class == 0b0101 {
        if (word >> 12) & 1 != 0 || (word >> 5) & 1 != 0 || (word >> 3) & 1 == 0 {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::Sme2Fvdot {
                bf16: (word >> 4) & 1 != 0,
                rv: 8 + ((word >> 13) & 3) as Reg,
                off: (word & 7) as u8,
                zn: ((word >> 6) & 0xf) as Reg * 2,
                zm: ((word >> 16) & 0xf) as Reg,
                index: ((word >> 10) & 3) as u8,
            },
        ));
    }
    if class != 0b1101 {
        return None;
    }
    if (word >> 12) & 1 != 0 {
        // FVDOT (FP8 to FP16): the op bit is set, the ZA.H destination is selected by the
        // clear bit 4 and the source index splits as i3h:i3l = bits 11:10:3.
        if (word >> 5) & 1 == 0 || (word >> 4) & 1 != 0 {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 8 + ((word >> 13) & 3) as Reg,
                off: (word & 7) as u8,
                zn: ((word >> 6) & 0xf) as Reg * 2,
                zm: ((word >> 16) & 0xf) as Reg,
                index: ((((word >> 10) & 3) << 1) | ((word >> 3) & 1)) as u8,
            },
        ));
    }
    // FVDOTB/FVDOTT (FP8 to FP32): bit 11 is fixed set, bits 5 clear, bit 4 is the
    // bottom/top selector and the index splits as i2h:i2l = bit 10:bit 3.
    if (word >> 11) & 1 == 0 || (word >> 5) & 1 != 0 {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::Sme2FvdotFp8 {
            dest: SveSize::S,
            top: (word >> 4) & 1 != 0,
            rv: 8 + ((word >> 13) & 3) as Reg,
            off: (word & 7) as u8,
            zn: ((word >> 6) & 0xf) as Reg * 2,
            zm: ((word >> 16) & 0xf) as Reg,
            index: (((word >> 10) & 1) << 1 | ((word >> 3) & 1)) as u8,
        },
    ))
}

/// Decode the FEAT_SME2 saturating rounding shift-right-narrow classes.
///
/// All six mnemonics share the `11000001` prefix and a 5:2 selector pair:
///
/// | class | bits 15:10 | extra |
/// |-------|------------|-------|
/// | two registers | `110101` | size = `11`, bit 20 `SqU`, bit 5 `Uq`, imm4 in 19:16 |
/// | four registers | `110110` | tsize in 23:22, imm5 in 20:16, bit 6 `SqU`, bit 5 `Uq` |
/// | interleaved | `110111` | the four-register layout with bit 10 (N) set |
///
/// The `SqU` and `Uq` bits together select the source/destination signedness; both set
/// is unallocated. The shift is `16 - imm4` for the two-register class and
/// `8 * esize - (tsize:imm5)` for the others, with `esize = 8 << HighestSetBitNZ(tsize)`
/// and `tsize = 00` reserved.
fn decode_sme2_rshr(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1 || (word >> 21) & 1 == 0 {
        return None;
    }
    let selector = (word >> 11) & 0x1f;
    if selector == 0b11010 {
        if (word >> 22) & 3 != 0b11 {
            return None;
        }
        let op = match ((word >> 20) & 1, (word >> 5) & 1) {
            (0, 0) => Sme2RshrOp::Sq,
            (1, 0) => Sme2RshrOp::SqU,
            (0, 1) => Sme2RshrOp::Uq,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sme2Rshr {
                op,
                size: SveSize::H,
                src: SveSize::S,
                nsrc: 2,
                interleaved: false,
                shift: (16 - ((word >> 16) & 0xf)) as u8,
                zd: (word & 0x1f) as Reg,
                zn: ((word >> 6) & 0xf) as Reg * 2,
            },
        ));
    }
    if selector != 0b11011 {
        return None;
    }
    // Four registers (selector 11011) and the interleaved N forms (the same selector with
    // bit 10 set).
    let tsize = (word >> 22) & 3;
    if tsize == 0 {
        return None;
    }
    let op = match ((word >> 6) & 1, (word >> 5) & 1) {
        (0, 0) => Sme2RshrOp::Sq,
        (1, 0) => Sme2RshrOp::SqU,
        (0, 1) => Sme2RshrOp::Uq,
        _ => return None,
    };
    let esize = 8u32 << tsize.ilog2();
    let field = (tsize << 5) | ((word >> 16) & 0x1f);
    Some(make(
        word,
        addr,
        Op::Sme2Rshr {
            op,
            size: if esize == 8 { SveSize::B } else { SveSize::H },
            src: if esize == 8 { SveSize::S } else { SveSize::D },
            nsrc: 4,
            interleaved: (word >> 10) & 1 != 0,
            shift: (8 * esize - field) as u8,
            zd: (word & 0x1f) as Reg,
            zn: ((word >> 7) & 7) as Reg * 4,
        },
    ))
}

/// Decode the FEAT_SME2 multi-vector unpack-and-extend classes (`SUNPK`/`UUNPK`).
///
/// Both classes live in the `11000001 size 1 ...` space with bits 15:10 = `111000`. The
/// two-register class is `11000001 size 1 00101 111000 Zn Zd op` (one source register,
/// five-bit Zn) and the four-register class is `11000001 size 1 10101 111000 Zn 0 Zd 0 op`
/// (a two-register Zn group and a four-register destination group). `size` is the
/// destination element size and `00` is reserved; `op` is bit 0 (0 = SUNPK, 1 = UUNPK).
fn decode_sme2_unpack(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0xc1
        || (word >> 21) & 1 == 0
        || (word >> 10) & 0x3f != 0b111000
        || (word >> 22) & 3 == 0
    {
        return None;
    }
    let unsigned = word & 1 != 0;
    let size = SveSize::from_bits((word >> 22) & 3);
    match (word >> 16) & 0x1f {
        0b00101 => Some(make(
            word,
            addr,
            Op::Sme2Unpack {
                unsigned,
                size,
                nreg: 2,
                zd: ((word >> 1) & 0xf) as Reg * 2,
                zn: ((word >> 5) & 0x1f) as Reg,
            },
        )),
        0b10101 => {
            if (word >> 5) & 1 != 0 || (word >> 1) & 1 != 0 {
                return None;
            }
            Some(make(
                word,
                addr,
                Op::Sme2Unpack {
                    unsigned,
                    size,
                    nreg: 4,
                    zd: ((word >> 2) & 7) as Reg * 4,
                    zn: ((word >> 6) & 0xf) as Reg * 2,
                },
            ))
        }
        _ => None,
    }
}

fn decode_sme2_arith(word: u32, addr: u64) -> Option<Inst> {
    // The by-element FP/BFloat16/FP8 dot products live inside the indexed integer dot-product
    // space, and one of their four classes shares bits 23:20 with the long-long indexed
    // multiply-accumulate classes, so they are matched before both.
    if let Some(inst) = decode_sme2_dot_indexed_fp(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_fvdot(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_sel(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_permute(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_unpack(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_rshr(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_widen_mac(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_cvt(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_dot(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_dot_fp(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_dot_indexed(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_za_mla(word, addr) {
        return Some(inst);
    }
    // FEAT_SME2 multi-vector Z-register arithmetic. The "multiple and single vector" shape
    // is 11000001 size 10 Zm 10100 op[6:1] Zdn op[0], with 10101 in 15:11 and Zdn/4 for the
    // four-register form. "Multiple vectors" sets bit 21 and replaces 16:11 with 010110
    // (0010111 with Zm/4 for four registers). The destination group is also the first source,
    // so one register field selects both; execution stages every result before writing.
    let vec_single2 = (word & 0xff30_f800) == 0xc120_a000;
    let vec_single4 = (word & 0xff30_f802) == 0xc120_a800;
    let vec_multi2 = (word & 0xff21_f800) == 0xc120_b000;
    let vec_multi4 = (word & 0xff23_f802) == 0xc120_b800;
    if vec_single2 || vec_single4 || vec_multi2 || vec_multi4 {
        let nreg = if vec_single4 || vec_multi4 { 4 } else { 2 };
        let multi = vec_multi2 || vec_multi4;
        let sz = (word >> 22) & 3;
        let op_bits = (((word >> 5) & 0x3f) << 1) | (word & 1);
        let (op, fp) = sme2_vec_op(op_bits)?;
        if multi && matches!(op, Sme2VecOp::Add) {
            return None;
        }
        let bf16 = fp && sz == 0;
        let size = if bf16 {
            SveSize::H
        } else {
            SveSize::from_bits(sz)
        };
        let (zdn, zm) = if multi && nreg == 2 {
            (
                (((word >> 1) & 0xf) as Reg) * 2,
                (((word >> 17) & 0xf) as Reg) * 2,
            )
        } else if multi {
            (
                (((word >> 2) & 0x7) as Reg) * 4,
                (((word >> 18) & 0x7) as Reg) * 4,
            )
        } else if nreg == 2 {
            (
                (((word >> 1) & 0xf) as Reg) * 2,
                ((word >> 16) & 0xf) as Reg,
            )
        } else {
            (
                (((word >> 2) & 0x7) as Reg) * 4,
                ((word >> 16) & 0xf) as Reg,
            )
        };
        return Some(make(
            word,
            addr,
            Op::Sme2VecArith {
                op,
                size,
                bf16,
                nreg,
                multi,
                zdn,
                zm,
            },
        ));
    }

    // FEAT_SME2 multi-vector clamp. The two-register form uses 15:10 = 110001 for
    // SCLAMP/UCLAMP (bit 0 selects unsigned) and 110000 for FCLAMP; the four-register form
    // uses 110011 and 110010. The size code 00 selects the BF16 FCLAMP.
    if (word & 0xff20_fc00) == 0xc120_c000
        || (word & 0xff20_fc00) == 0xc120_c400
        || (word & 0xff20_fc02) == 0xc120_c800
        || (word & 0xff20_fc02) == 0xc120_cc00
    {
        let field = (word >> 10) & 0x3f;
        // 110000/110001 are the two-register forms; 110010/110011 the four-register forms.
        let nreg = if field & !1 == 0b110000 { 2 } else { 4 };
        let unsigned = word & 1 != 0;
        let (op, bf16) = match field {
            0b110000 | 0b110010 => {
                if unsigned {
                    return None;
                }
                (Sme2ClampOp::FClamp, ((word >> 22) & 3) == 0)
            }
            0b110001 | 0b110011 => {
                if unsigned {
                    (Sme2ClampOp::UClamp, false)
                } else {
                    (Sme2ClampOp::SClamp, false)
                }
            }
            _ => return None,
        };
        let zd = if nreg == 2 {
            (((word >> 1) & 0xf) as Reg) * 2
        } else {
            (((word >> 2) & 0x7) as Reg) * 4
        };
        return Some(make(
            word,
            addr,
            Op::Sme2Clamp {
                op,
                size: if bf16 {
                    SveSize::H
                } else {
                    SveSize::from_bits((word >> 22) & 3)
                },
                bf16,
                nreg,
                zd,
                zn: ((word >> 5) & 31) as Reg,
                zm: ((word >> 16) & 31) as Reg,
            },
        ));
    }

    // ADD/SUB/FADD/FSUB/BFADD/BFSUB (to array, one source group), two or four ZA vectors.
    // The nine-bit prefix 110000011 and 100 in 21:19 select the family; bit 18 is the
    // half-precision/bf16 flag, bit 16 the four-register group and bits 4:3 the operation
    // (00/01 floating-point add/subtract, 10/11 integer add/subtract).
    if (word >> 23) & 0x1ff == 0b1_1000_0011
        && (word >> 19) & 7 == 0b100
        && (word >> 17) & 1 == 0
        && (word >> 15) & 1 == 0
        && (word >> 10) & 7 == 0b111
        && (word >> 5) & 1 == 0
    {
        let vg4 = (word >> 16) & 1 != 0;
        if vg4 && (word >> 6) & 1 != 0 {
            return None;
        }
        let sz = (word >> 22) & 1;
        let hi = (word >> 18) & 1;
        let op_sel = (word >> 3) & 3;
        let (op, size, bf16) = match op_sel {
            0 | 1 => {
                let (size, bf16) = match (sz, hi) {
                    (0, 0) => (SveSize::S, false),
                    (0, 1) => (SveSize::H, false),
                    (1, 0) => (SveSize::D, false),
                    _ => (SveSize::H, true),
                };
                let op = if op_sel == 0 {
                    Sme2ZaOp::FAdd
                } else {
                    Sme2ZaOp::FSub
                };
                (op, size, bf16)
            }
            2 | 3 => {
                if hi != 0 {
                    return None;
                }
                let size = if sz == 0 { SveSize::S } else { SveSize::D };
                let op = if op_sel == 2 {
                    Sme2ZaOp::Add
                } else {
                    Sme2ZaOp::Sub
                };
                (op, size, false)
            }
            _ => unreachable!(),
        };
        let zn = if vg4 {
            (((word >> 7) & 7) as Reg) * 4
        } else {
            (((word >> 6) & 0xf) as Reg) * 2
        };
        return Some(make(
            word,
            addr,
            Op::Sme2ZaArith {
                op,
                size,
                bf16,
                nreg: if vg4 { 4 } else { 2 },
                form: Sme2ZaForm::Group,
                rv: 8 + ((word >> 13) & 3) as Reg,
                off: (word & 7) as u8,
                zn,
                zm: 0,
            },
        ));
    }

    // ADD/SUB (to array, multiple and single vector): one source group plus one Zm register.
    // bit 23 is clear for this class; 21 is one, 20 the four-register group and 12:10 are 110.
    if (word >> 23) & 0x1ff == 0b1_1000_0010
        && (word >> 21) & 1 == 1
        && (word >> 15) & 1 == 0
        && (word >> 10) & 7 == 0b110
        && matches!((word >> 3) & 3, 2 | 3)
    {
        let vg4 = (word >> 20) & 1 != 0;
        let op = if (word >> 3) & 1 == 0 {
            Sme2ZaOp::Add
        } else {
            Sme2ZaOp::Sub
        };
        return Some(make(
            word,
            addr,
            Op::Sme2ZaArith {
                op,
                size: if (word >> 22) & 1 == 0 {
                    SveSize::S
                } else {
                    SveSize::D
                },
                bf16: false,
                nreg: if vg4 { 4 } else { 2 },
                form: Sme2ZaForm::Single,
                rv: 8 + ((word >> 13) & 3) as Reg,
                off: (word & 7) as u8,
                zn: ((word >> 5) & 31) as Reg,
                zm: ((word >> 16) & 0xf) as Reg,
            },
        ));
    }

    // ADD/SUB (to array, multiple vectors), two registers: both source groups are contiguous
    // and aligned, so the Zn and Zm fields hold base/2.
    if (word >> 23) & 0x1ff == 0b1_1000_0011
        && (word >> 21) & 1 == 1
        && (word >> 15) & 3 == 0
        && (word >> 10) & 7 == 0b110
        && (word >> 3) & 0b110 == 0b010
        && (word >> 5) & 1 == 0
    {
        return Some(make(
            word,
            addr,
            Op::Sme2ZaArith {
                op: if (word >> 3) & 1 == 0 {
                    Sme2ZaOp::Add
                } else {
                    Sme2ZaOp::Sub
                },
                size: if (word >> 22) & 1 == 0 {
                    SveSize::S
                } else {
                    SveSize::D
                },
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Multi,
                rv: 8 + ((word >> 13) & 3) as Reg,
                off: (word & 7) as u8,
                zn: (((word >> 6) & 0xf) as Reg) * 2,
                zm: (((word >> 17) & 0xf) as Reg) * 2,
            },
        ));
    }

    // ADD/SUB (to array, multiple vectors), four registers: the group fields hold base/4.
    if (word >> 23) & 0x1ff == 0b1_1000_0011
        && (word >> 21) & 1 == 1
        && (word >> 15) & 7 == 0b010
        && (word >> 6) & 1 == 0
        && (word >> 10) & 7 == 0b110
        && (word >> 3) & 0b110 == 0b010
        && (word >> 5) & 1 == 0
    {
        return Some(make(
            word,
            addr,
            Op::Sme2ZaArith {
                op: if (word >> 3) & 1 == 0 {
                    Sme2ZaOp::Add
                } else {
                    Sme2ZaOp::Sub
                },
                size: if (word >> 22) & 1 == 0 {
                    SveSize::S
                } else {
                    SveSize::D
                },
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Multi,
                rv: 8 + ((word >> 13) & 3) as Reg,
                off: (word & 7) as u8,
                zn: (((word >> 7) & 7) as Reg) * 4,
                zm: (((word >> 18) & 7) as Reg) * 4,
            },
        ));
    }

    None
}

/// Decode the FEAT_SME2 bitwise XNOR population-count outer products.
///
/// `BMOPA/BMOPS <ZAda>.S, <Pn>/M, <Pm>/M, <Zn>.S, <Zm>.S` is
/// `10000000 1 00 Zm Pm Pn Zn 0 1 0 ZAda`: bit 23 set with bits 22:21 clear, full five-bit
/// Zm and Zn, three-bit Pm (15:13) and Pn (12:10), bit 3 fixed set, bit 2 clear, bit 4 the
/// subtract selector and the two-bit tile in 1:0.
fn decode_sme2_bmop(word: u32, addr: u64) -> Option<Inst> {
    if word >> 24 != 0x80
        || (word >> 21) & 7 != 0b100
        || (word >> 3) & 1 == 0
        || (word >> 2) & 1 != 0
    {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::Sme2Bmop {
            sub: (word >> 4) & 1 != 0,
            zad: (word & 3) as u8,
            pn: ((word >> 10) & 7) as Reg,
            pm: ((word >> 13) & 7) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            zm: ((word >> 16) & 0x1f) as Reg,
        },
    ))
}

fn decode_sme(word: u32, addr: u64) -> Option<Inst> {
    if let Some(inst) = decode_sme2_bmop(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme2_arith(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme_mova_multi(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme_movaz_single(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme_luti6_table(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme_luti(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme_outer_fp2(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme_outer4_fp(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sme_outer4(word, addr) {
        return Some(inst);
    }

    // SMSTART/SMSTOP: MSR SVCR{SM,ZA,SMZA}, #imm. Fixed bits apart from the two-bit field
    // selector in 10:9 and the start/stop immediate in bit 8.
    if (word & 0xffff_f8ff) == 0xd503_407f {
        let field = ((word >> 9) & 3) as u8;
        if field == 0 {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::SmeSvcr {
                sm: field & 1 != 0,
                za: field & 2 != 0,
                start: (word >> 8) & 1 != 0,
            },
        ));
    }

    // ------------------------------------------------------------------
    // FEAT_SME2: ZT0, table lookup and two-way outer products.
    // ------------------------------------------------------------------

    // LDR/STR ZT0, [<Xn|SP>]: the whole 64-byte table register, no offset operand.
    if (word & 0xffff_fc1f) == 0xe11f_8000 {
        return Some(make(
            word,
            addr,
            Op::SmeZt0Mem {
                store: false,
                rn: ((word >> 5) & 31) as Reg,
            },
        ));
    }
    if (word & 0xffff_fc1f) == 0xe13f_8000 {
        return Some(make(
            word,
            addr,
            Op::SmeZt0Mem {
                store: true,
                rn: ((word >> 5) & 31) as Reg,
            },
        ));
    }

    // ZERO {ZT0}: the one fixed table-zero encoding.
    if word == 0xc048_0001 {
        return Some(make(word, addr, Op::SmeZt0Zero));
    }

    // MOVT scalar forms (FEAT_SME2). The Arm ARM makes both UNDEFINED in Non-debug state;
    // decode them so the encoding audit can pin the words, and execute them as UNDEFINED
    // because rox models no Debug state.
    if (word & 0xffff_8fe0) == 0xc04e_03e0 {
        return Some(make(
            word,
            addr,
            Op::SmeZt0MovtScalar {
                off: ((word >> 12) & 7) as u8,
                rt: (word & 31) as Reg,
                to_gpr: false,
            },
        ));
    }
    if (word & 0xffff_8fe0) == 0xc04c_03e0 {
        return Some(make(
            word,
            addr,
            Op::SmeZt0MovtScalar {
                off: ((word >> 12) & 7) as u8,
                rt: (word & 31) as Reg,
                to_gpr: true,
            },
        ));
    }
    // MOVT ZT0{[<offs>, MUL VL]}, <Zt> (FEAT_SME_LUTv2): off2 is 0..3.
    if (word & 0xffff_8fe0) == 0xc04f_03e0 {
        return Some(make(
            word,
            addr,
            Op::SmeZt0MovtVector {
                off: ((word >> 12) & 3) as u8,
                zt: (word & 31) as Reg,
            },
        ));
    }

    // The LUTI2/LUTI4 forms, including the FEAT_SME2p1 strided groups and the
    // FEAT_SME_LUTv2 two-source 8-bit form, are decoded by decode_sme_luti above.
    // SME2 two-way integer outer products. Bit 3 distinguishes the 16-bit-source form from
    // the 8-bit-source 4-way form; bit 24 is the single unsigned flag of this form and bit 4
    // is the subtract flag.
    if (word & 0xfec0_000c) == 0xa080_0008 {
        return Some(make(
            word,
            addr,
            Op::SmeOuterInt2 {
                zad: (word & 3) as u8,
                zn: ((word >> 5) & 31) as Reg,
                zm: ((word >> 16) & 31) as Reg,
                pn: ((word >> 10) & 7) as Reg,
                pm: ((word >> 13) & 7) as Reg,
                unsigned: word & (1 << 24) != 0,
                sub: word & (1 << 4) != 0,
            },
        ));
    }

    // ZERO {<mask>}: 11000000 00 001 00000000000 imm8.
    if (word & 0xffff_ff00) == 0xc008_0000 {
        return Some(make(
            word,
            addr,
            Op::SmeZero {
                mask: (word & 0xff) as u8,
            },
        ));
    }

    // MOVA quadword forms (FEAT_SME): 128-bit elements, so the encoded ZA immediate is the
    // tile number 0..15 and the slice index is Ws mod 4 with a fixed zero offset.
    if (word & 0xffff_0010) == 0xc0c1_0000 {
        return Some(make(
            word,
            addr,
            Op::SmeMovaQ {
                tile: (word & 0xf) as u8,
                ws: 12 + ((word >> 13) & 3) as u8,
                vertical: word & (1 << 15) != 0,
                pg: ((word >> 10) & 7) as Reg,
                zr: ((word >> 5) & 31) as Reg,
                to_vec: false,
            },
        ));
    }
    if (word & 0xffff_0200) == 0xc0c3_0000 {
        return Some(make(
            word,
            addr,
            Op::SmeMovaQ {
                tile: ((word >> 5) & 0xf) as u8,
                ws: 12 + ((word >> 13) & 3) as u8,
                vertical: word & (1 << 15) != 0,
                pg: ((word >> 10) & 7) as Reg,
                zr: (word & 31) as Reg,
                to_vec: true,
            },
        ));
    }

    // MOVA <ZAda>.<T>[<Ws>, <offs>], <Pg>/M, <Zn>.<T> (vector to tile).
    if (word & 0xff3f_0010) == 0xc000_0000 {
        let esz = (word >> 22) & 3;
        let za_imm = word & 0xf;
        return Some(make(
            word,
            addr,
            Op::SmeMova {
                size: sme_size(esz),
                tile: (za_imm >> (4 - esz)) as u8,
                off: (za_imm & ((1 << (4 - esz)) - 1)) as u8,
                ws: 12 + ((word >> 13) & 3) as u8,
                vertical: word & (1 << 15) != 0,
                pg: ((word >> 10) & 7) as Reg,
                zr: ((word >> 5) & 31) as Reg,
                to_vec: false,
            },
        ));
    }

    // MOVA <Zd>.<T>, <Pg>/M, <ZAda>.<T>[<Ws>, <offs>] (tile to vector).
    if (word & 0xff3f_0200) == 0xc002_0000 {
        let esz = (word >> 22) & 3;
        let za_imm = (word >> 5) & 0xf;
        return Some(make(
            word,
            addr,
            Op::SmeMova {
                size: sme_size(esz),
                tile: (za_imm >> (4 - esz)) as u8,
                off: (za_imm & ((1 << (4 - esz)) - 1)) as u8,
                ws: 12 + ((word >> 13) & 3) as u8,
                vertical: word & (1 << 15) != 0,
                pg: ((word >> 10) & 7) as Reg,
                zr: (word & 31) as Reg,
                to_vec: true,
            },
        ));
    }

    // ADDHA/ADDVA <ZAda>.S/.D, <Pn>/M, <Pm>/M, <Zn>.<T>: 11000000 1 0 01000 ha ...
    // The .S form (bits 23:22 = 10) uses a two-bit ZA tile number and fixes bits 4:2 = 000;
    // the FEAT_SME_I16I64 .D form (bits 23:22 = 11) uses three tile bits (ZAda = ZA0-ZA7) and
    // fixes only bits 4:3.
    if (word & 0xfffe_001c) == 0xc090_0000 || (word & 0xfffe_0018) == 0xc0d0_0000 {
        let is_d = (word >> 22) & 3 == 3;
        return Some(make(
            word,
            addr,
            Op::SmeAddVec {
                va: word & (1 << 16) != 0,
                size: if is_d { SveSize::D } else { SveSize::S },
                zad: (word & if is_d { 7 } else { 3 }) as u8,
                zn: ((word >> 5) & 31) as Reg,
                pn: ((word >> 10) & 7) as Reg,
                pm: ((word >> 13) & 7) as Reg,
            },
        ));
    }

    // BFloat16 widening outer products (FEAT_SME): BFMOPA/BFMOPS <ZAda>.S, <Pn>/M, <Pm>/M,
    // <Zn>.H, <Zm>.H. Bits 23:21 = 100 with bit 24 set select the bf16 widening group; bit 4
    // selects BFMOPS. The FP16 widening form (0x81a0_0000) and the non-widening .H form are
    // SME2 and deliberately do not match.
    if (word & 0xffe0_000c) == 0x8180_0000 {
        return Some(make(
            word,
            addr,
            Op::SmeOuterBf {
                zad: (word & 3) as u8,
                zn: ((word >> 5) & 31) as Reg,
                zm: ((word >> 16) & 31) as Reg,
                pn: ((word >> 10) & 7) as Reg,
                pm: ((word >> 13) & 7) as Reg,
                sub: word & (1 << 4) != 0,
            },
        ));
    }

    // Floating-point outer products: FMOPA/FMOPS <ZAda>.S/.D, <Pn>/M, <Pm>/M, <Zn>, <Zm>.
    // Bits 23:21 = 100 select the 32-bit ZA tile and 110 the FEAT_SME_F64F64 64-bit tile;
    // bit 4 selects FMOPS.
    if (word & 0xffe0_000c) == 0x8080_0000 || (word & 0xffe0_0008) == 0x80c0_0000 {
        let is_d = (word >> 22) & 3 == 3;
        return Some(make(
            word,
            addr,
            Op::SmeOuterFp {
                size: if is_d { SveSize::D } else { SveSize::S },
                zad: (word & if is_d { 7 } else { 3 }) as u8,
                zn: ((word >> 5) & 31) as Reg,
                zm: ((word >> 16) & 31) as Reg,
                pn: ((word >> 10) & 7) as Reg,
                pm: ((word >> 13) & 7) as Reg,
                sub: word & (1 << 4) != 0,
            },
        ));
    }

    // Integer outer products. The 32-bit ZA form takes 8-bit sources (bits 23:22 = 10) and
    // the FEAT_SME_I16I64 64-bit form takes 16-bit sources (bits 23:22 = 11); bit 24 selects
    // an unsigned Zn, bit 21 an unsigned Zm. The two bits are independent: SMOPA is 00,
    // UMOPA 11, SUMOPA 01 (signed Zn by unsigned Zm) and USMOPA 10.
    if (word & 0xfec0_000c) == 0xa080_0000 || (word & 0xfec0_0008) == 0xa0c0_0000 {
        let is_d = (word >> 22) & 3 == 3;
        let unsigned_n = word & (1 << 24) != 0;
        let unsigned_m = word & (1 << 21) != 0;
        return Some(make(
            word,
            addr,
            Op::SmeOuterInt {
                size: if is_d { SveSize::H } else { SveSize::B },
                zad: (word & if is_d { 7 } else { 3 }) as u8,
                zn: ((word >> 5) & 31) as Reg,
                zm: ((word >> 16) & 31) as Reg,
                pn: ((word >> 10) & 7) as Reg,
                pm: ((word >> 13) & 7) as Reg,
                unsigned_n,
                unsigned_m,
                sub: word & (1 << 4) != 0,
            },
        ));
    }

    // LDR/STR ZA[<Wv>, <offs>], [<Xn|SP>{, #<imm>, MUL VL}]: one full ZA row.
    if (word & 0xffff_9c10) == 0xe100_0000 || (word & 0xffff_9c10) == 0xe120_0000 {
        return Some(make(
            word,
            addr,
            Op::SmeZaMem {
                store: word & (1 << 21) != 0,
                rv: 12 + ((word >> 13) & 3) as u8,
                rn: ((word >> 5) & 31) as Reg,
                imm: (word & 0xf) as u8,
            },
        ));
    }

    // LD1Q/ST1Q {<ZAt>.<T>[<Ws>, 0]}, <Pg>/Z, [Xn, Xm, LSL #4]: the quadword tile-slice
    // forms. Bits 24:22 = 111 select 128-bit elements, bit 21 is ST1.
    if (word & 0xffe0_0010) == 0xe1c0_0000 || (word & 0xffe0_0010) == 0xe1e0_0000 {
        return Some(make(
            word,
            addr,
            Op::SmeLdStQ {
                tile: (word & 0xf) as u8,
                ws: 12 + ((word >> 13) & 3) as u8,
                vertical: word & (1 << 15) != 0,
                pg: ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 31) as Reg,
                rm: ((word >> 16) & 31) as Reg,
                store: word & (1 << 21) != 0,
            },
        ));
    }

    // LD1B/H/W/D {<ZAt>.<T>[<Ws>, <offs>]}, <Pg>/Z, [Xn, Xm, LSL #log2(size)]
    // and the ST1 counterpart.
    if (word & 0xff00_0010) == 0xe000_0000 {
        let esz = (word >> 22) & 3;
        let za_imm = word & 0xf;
        return Some(make(
            word,
            addr,
            Op::SmeLdSt1 {
                size: sme_size(esz),
                tile: (za_imm >> (4 - esz)) as u8,
                off: (za_imm & ((1 << (4 - esz)) - 1)) as u8,
                ws: 12 + ((word >> 13) & 3) as u8,
                vertical: word & (1 << 15) != 0,
                pg: ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 31) as Reg,
                rm: ((word >> 16) & 31) as Reg,
                store: word & (1 << 21) != 0,
            },
        ));
    }

    None
}

/// SVE2 pairwise operations: `ADDP/SMAXP/UMAXP/SMINP/UMINP` and their floating-point
/// counterparts.
///
/// The family keeps bits 20 = 1 and bits 15:13 = `101` (integer) or `100` (floating point),
/// with the operation in bits 19:16, the element size in 23:22, Pg in 12:10, `Zm` in 9:5 and
/// `Zd`/`Zn` (the same register) in 4:0.
fn decode_sve_pairwise(word: u32, addr: u64) -> Option<Inst> {
    let key = word & 0xFF3F_E000;
    let zdn = (word & 0x1f) as Reg;
    let pg = ((word >> 10) & 7) as Reg;
    let zm = ((word >> 5) & 0x1f) as Reg;
    let size = SveSize::from_bits(bits(word, 23, 22));
    if let Some(op) = match key {
        0x4411_A000 => Some(SvePairOp::Add),
        0x4414_A000 => Some(SvePairOp::Smax),
        0x4415_A000 => Some(SvePairOp::Umax),
        0x4416_A000 => Some(SvePairOp::Smin),
        0x4417_A000 => Some(SvePairOp::Umin),
        _ => None,
    } {
        return Some(make(
            word,
            addr,
            Op::Sve2Pair {
                zdn,
                pg,
                zm,
                size,
                op,
            },
        ));
    }
    if let Some(op) = match key {
        0x6410_8000 => Some(SveFpPairOp::Add),
        0x6414_8000 => Some(SveFpPairOp::MaxNum),
        0x6415_8000 => Some(SveFpPairOp::MinNum),
        0x6416_8000 => Some(SveFpPairOp::Max),
        0x6417_8000 => Some(SveFpPairOp::Min),
        _ => None,
    } {
        // The floating-point pairwise forms have no byte encoding.
        if size == SveSize::B {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::SveFpPair {
                zdn,
                pg,
                zm,
                size,
                op,
            },
        ));
    }
    None
}

/// Decode the SVE floating-point subset.
///
/// Every mask below was derived from the A64 assembler (binutils 2.42) by assembling
/// register/size variants of each form and keeping only the bits that never vary; the decode
/// tests pin the resulting words. The layout is:
///
/// * predicated binary `Zdn.T, Pg/M, Zdn.T, Zm.T`: bits 15:13 = `100`, the operation at
///   20:16, `Pg` at 12:10, `Zm` at 9:5 and `Zdn` at 4:0. The instruction is destructive,
///   so the first source is the destination and the assembler rejects any other register there.
/// * predicated unary `Zdn.T, Pg/M, Zn.T`: bits 15:13 = `101`, the operation at 20:16,
///   `Pg` at 12:10, `Zn` at 9:5 and `Zdn` at 4:0. The integer conversions repeat the
///   element size in bits 18:17, so an encoding whose repeated size disagrees with bits 23:22
///   is unallocated.
/// * fused multiply-add: bit 21 set, `Zm` at 20:16 and bits 15:13 selecting the variant.
/// * unpredicated `FADD/FSUB/FMUL Zd.T, Zn.T, Zm.T`: bits 15:10 = `000000`/`000100`/
///   `001000`, with `Zm` at 20:16.
/// * compares: `Zm` at 20:16, the relation at 15:13 plus bit 4 (which turns GE into GT, EQ
///   into NE and FACGE into FACGT), `Pg` at 12:10, `Zn` at 9:5 and the four-bit `Pd` at
///   3:0. The `#0.0` forms keep `Zn` at 9:5 but move the relation into bits 20:16 and have
///   no `Zm`.
/// * complex `FCADD`: `0x6480_0000`, with the rotation at bit 16, `Zm` at 9:5 and the
///   destination (which is also the first source) at 4:0. `FCMLA` is `0x6400_0000` with the
///   rotation at 14:13, `Zm` at 20:16 and a separate `Zn` at 9:5.
/// * `FDUP/FCPY` immediate: `0x2539_C000` / `0x0510_C000`, with the 8-bit floating-point
///   immediate at 12:5 (and the predicate of `FCPY` at 18:16).
///
/// Every family here supports `H` (binary16) unless noted; `FRECPE/FRSQRTE/FRECPS/FRSQRTS`
/// have no half-precision form in the architecture. Element size `B` (bits 23:22 = 00) is
/// never an SVE floating-point size, except for the fixed-size encodings that repurpose the
/// field: `FCVTX` (double to single, round-to-odd) and `FLOGB` (whose `size` lives in bits
/// 18:17 and whose bits 23:22 are zero). Both are matched before the size gate.
fn decode_sve_fp(word: u32, addr: u64) -> Option<Inst> {
    let size_bits = bits(word, 23, 22);
    let size = SveSize::from_bits(size_bits);
    let zdn = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;
    let pg = ((word >> 10) & 7) as Reg;

    // FCVTX is the one fixed-size conversion that uses element size 00: it always converts
    // binary64 to binary32 with round-to-odd. ADCLB's single form also puts 00 in the size
    // field (the architecture reuses it as a size selector), so both are matched before the
    // generic B-size rejection below.
    if size_bits == 0 && (word & 0xFF3F_E000) == 0x650A_A000 {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size: SveSize::D,
                op: SveFpUnaryOp::CvtX,
                src_size: None,
                merging: true,
            },
        ));
    }
    if size_bits == 0 && (word & 0xFF3F_E000) == 0x640A_A000 {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size: SveSize::D,
                op: SveFpUnaryOp::CvtXnt,
                src_size: None,
                merging: true,
            },
        ));
    }

    // FLOGB puts the element size in bits 18:17 and leaves bits 23:22 zero.
    if size_bits == 0 && (word & 0xFFF9_E000) == 0x6518_A000 {
        let esz = SveSize::from_bits(bits(word, 18, 17));
        if esz != SveSize::B {
            return Some(make(
                word,
                addr,
                Op::SveFpFlogb {
                    zdn,
                    pg,
                    zn,
                    size: esz,
                    merging: true,
                },
            ));
        }
    }

    // ADCLB/ADCLT: the size field is 00 for the single form and 01 for the double form,
    // not the usual 10/11 encoding.
    if (word & 0xFF80_F800) == 0x4500_D000 && (word & 0x0020_0000) == 0 && size_bits <= 1 {
        return Some(make(
            word,
            addr,
            Op::Sve2Adcl {
                zdn,
                zn,
                zm,
                size: if size_bits == 0 {
                    SveSize::S
                } else {
                    SveSize::D
                },
                top: word & 0x400 != 0,
            },
        ));
    }

    // FRECPX: the merging form is FEAT_SVE and the zeroing form FEAT_SVE2p2.
    let frecpx = match word & 0xFF3F_E000 {
        0x650C_A000 => Some(true),
        0x641B_8000 => Some(false),
        _ => None,
    };
    if let Some(merging) = frecpx {
        if size == SveSize::B {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size,
                src_size: None,
                op: SveFpUnaryOp::Recpx,
                merging,
            },
        ));
    }

    // FCVTX and FCVTXNT have fixed double-to-single encodings with an element size of 00;
    // FEAT_SVE2p2 adds the zeroing class of each.
    if size_bits == 0 {
        let zero = match word & 0xFFFF_E000 {
            0x641A_C000 => Some(SveFpUnaryOp::CvtX),
            0x6402_A000 => Some(SveFpUnaryOp::CvtXnt),
            _ => None,
        };
        if let Some(op) = zero {
            return Some(make(
                word,
                addr,
                Op::SveFpUnary {
                    zdn,
                    pg,
                    zn,
                    size: SveSize::D,
                    src_size: None,
                    op,
                    merging: false,
                },
            ));
        }
        // FLOGB zeroing: 0110 0100 00 01111 0 1 size 101 Pg Zn Zd, with the element size
        // in bits 14:13 (the merging form puts it in 18:17).
        if (word & 0xFFFF_8000) == 0x641E_8000 {
            let esz = SveSize::from_bits(bits(word, 14, 13));
            if esz != SveSize::B {
                return Some(make(
                    word,
                    addr,
                    Op::SveFpFlogb {
                        zdn,
                        pg,
                        zn,
                        size: esz,
                        merging: false,
                    },
                ));
            }
        }
        // FEAT_SVE_B16B16: the floating-point binary group with element size 00 operates on
        // BFloat16. The allocated opcodes are ADD/SUB/MUL/MAXNM/MINNM/MAX/MIN.
        let bf_binary = match word & 0xFF3F_E000 {
            0x6500_8000 => Some(SveFpBinaryOp::Add),
            0x6501_8000 => Some(SveFpBinaryOp::Sub),
            0x6502_8000 => Some(SveFpBinaryOp::Mul),
            0x6504_8000 => Some(SveFpBinaryOp::MaxNm),
            0x6505_8000 => Some(SveFpBinaryOp::MinNm),
            0x6506_8000 => Some(SveFpBinaryOp::Max),
            0x6507_8000 => Some(SveFpBinaryOp::Min),
            _ => None,
        };
        if let Some(op) = bf_binary {
            return Some(make(
                word,
                addr,
                Op::SveBfBinary {
                    zdn,
                    pg,
                    zm: zn,
                    op,
                },
            ));
        }
        // BFMLA/BFMLS reuse the FMLA encoding with element size 00: bit 21 is set, Zm is
        // 20:16 and bits 15:13 select MLA (000) or MLS (001).
        let bf_fma = match word & 0xFF20_E000 {
            0x6520_0000 => Some(SveFpFmaOp::Mla),
            0x6520_2000 => Some(SveFpFmaOp::Mls),
            _ => None,
        };
        if let Some(op) = bf_fma {
            return Some(make(
                word,
                addr,
                Op::SveBfFma {
                    zdn,
                    pg,
                    zm,
                    za: zn,
                    op,
                },
            ));
        }
        return None;
    }

    // FEAT_SVE2p2 zeroing class of the FEAT_SVE unary group: FABS/FNEG clear opcode bit
    // 20 (0000 0100 size 0001 10 101) and the FRINT family moves to the
    // 0110 0100 00 0110 opcode group (FRINTA/X/I at bit 16).
    let unary_zero = match word & 0xFF3F_E000 {
        0x040C_A000 => Some(SveFpUnaryOp::Abs),
        0x040D_A000 => Some(SveFpUnaryOp::Neg),
        0x6418_8000 => Some(SveFpUnaryOp::RintN),
        0x6418_A000 => Some(SveFpUnaryOp::RintP),
        0x6418_C000 => Some(SveFpUnaryOp::RintM),
        0x6418_E000 => Some(SveFpUnaryOp::RintZ),
        0x6419_8000 => Some(SveFpUnaryOp::RintA),
        0x6419_C000 => Some(SveFpUnaryOp::RintX),
        0x6419_E000 => Some(SveFpUnaryOp::RintI),
        0x641B_A000 => Some(SveFpUnaryOp::Sqrt),
        _ => None,
    };
    if let Some(op) = unary_zero {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size,
                src_size: None,
                op,
                merging: false,
            },
        ));
    }

    // FEAT_SVE2p2 zeroing class of FCVT: each source/destination pair has its own fixed
    // word, with the destination element size implied by the opcode.
    let cvt_zero = match word & 0xFFFF_E000 {
        0x649A_C000 => Some((SveFpUnaryOp::Bfcvt, SveSize::S)),
        0x649A_8000 => Some((SveFpUnaryOp::CvtHFromS, SveSize::S)),
        0x649A_A000 => Some((SveFpUnaryOp::CvtSFromH, SveSize::S)),
        0x64DA_8000 => Some((SveFpUnaryOp::CvtHFromD, SveSize::D)),
        0x64DA_A000 => Some((SveFpUnaryOp::CvtDFromH, SveSize::D)),
        0x64DA_C000 => Some((SveFpUnaryOp::CvtSFromD, SveSize::D)),
        0x64DA_E000 => Some((SveFpUnaryOp::CvtDFromS, SveSize::D)),
        _ => None,
    };
    if let Some((op, size)) = cvt_zero {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size,
                src_size: None,
                op,
                merging: false,
            },
        ));
    }

    // FSCALE shares the predicated binary group with FADD/FMUL, at opcode 001001:
    // 0110 0101 size 0010 01 0 Pg Zm Zdn. It is the only FEAT_SVE form in that slot and is
    // destructive in its first source.
    if (word & 0xFF3F_E000) == 0x6509_8000 {
        return Some(make(
            word,
            addr,
            Op::SveFpScale {
                zdn,
                pg,
                zm: zn,
                size,
            },
        ));
    }

    // Predicated binary arithmetic (bits 15:13 = 100, operation at 20:16).
    let binary = match word & 0xFF3F_E000 {
        0x6500_8000 => Some(SveFpBinaryOp::Add),
        0x6501_8000 => Some(SveFpBinaryOp::Sub),
        0x6502_8000 => Some(SveFpBinaryOp::Mul),
        0x6504_8000 => Some(SveFpBinaryOp::MaxNm),
        0x6505_8000 => Some(SveFpBinaryOp::MinNm),
        0x6506_8000 => Some(SveFpBinaryOp::Max),
        0x6507_8000 => Some(SveFpBinaryOp::Min),
        0x6508_8000 => Some(SveFpBinaryOp::Abd),
        0x650A_8000 => Some(SveFpBinaryOp::Mulx),
        0x650D_8000 => Some(SveFpBinaryOp::Div),
        // FEAT_FAMINMAX fills the two remaining operation codes of the same predicated
        // group. The size field must be H/S/D: size 00 has no floating-point meaning and
        // was already rejected above.
        0x650E_8000 => Some(SveFpBinaryOp::AbsMax),
        0x650F_8000 => Some(SveFpBinaryOp::AbsMin),
        _ => None,
    };
    if let Some(op) = binary {
        return Some(make(
            word,
            addr,
            Op::SveFpBinary {
                zdn,
                pg,
                zm: zn,
                size,
                op,
            },
        ));
    }

    // FCVT between the two implemented formats. The encoded element size is the source size
    // for the narrowing S<-D form and the destination size for the widening D<-S form, so the
    // destination comes from the opcode. The two FP16 pairs (H<-S and S<-H) are the only other
    // allocated combinations and are rejected below by the size gate.
    let cvt = match (word & 0xFF3F_E000, size_bits) {
        (0x6508_A000, 2) => Some(SveFpUnaryOp::CvtHFromS),
        (0x6509_A000, 2) => Some(SveFpUnaryOp::CvtSFromH),
        (0x650A_A000, 2) => Some(SveFpUnaryOp::Bfcvt),
        (0x6508_A000, 3) => Some(SveFpUnaryOp::CvtHFromD),
        (0x6509_A000, 3) => Some(SveFpUnaryOp::CvtDFromH),
        (0x650A_A000, 3) => Some(SveFpUnaryOp::CvtSFromD),
        (0x650B_A000, 3) => Some(SveFpUnaryOp::CvtDFromS),
        _ => None,
    };
    if let Some(op) = cvt {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size,
                op,
                src_size: None,
                merging: true,
            },
        ));
    }

    // Odd-element conversions. FCVTNT/BFCVTNT write the upper half of each wide element and
    // FCVTLT reads it, so they are separate operations from the plain FCVT forms. FEAT_SVE2p2
    // adds the zeroing class: the same operation with bits 21:16 = 00000x.
    let odd_zero = match word & 0xFFFF_E000 {
        0x6480_A000 => Some((SveFpUnaryOp::CvtNtH, SveSize::S)),
        0x6481_A000 => Some((SveFpUnaryOp::CvtLtS, SveSize::S)),
        0x6482_A000 => Some((SveFpUnaryOp::Bfcvtnt, SveSize::S)),
        0x64C2_A000 => Some((SveFpUnaryOp::CvtNtS, SveSize::D)),
        0x64C3_A000 => Some((SveFpUnaryOp::CvtLtD, SveSize::D)),
        _ => None,
    };
    if let Some((op, size)) = odd_zero {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size,
                src_size: None,
                op,
                merging: false,
            },
        ));
    }

    let odd = match (word & 0xFF3F_E000, size_bits) {
        (0x6408_A000, 2) => Some(SveFpUnaryOp::CvtNtH),
        (0x6409_A000, 2) => Some(SveFpUnaryOp::CvtLtS),
        (0x640A_A000, 2) => Some(SveFpUnaryOp::Bfcvtnt),
        (0x640A_A000, 3) => Some(SveFpUnaryOp::CvtNtS),
        (0x640B_A000, 3) => Some(SveFpUnaryOp::CvtLtD),
        _ => None,
    };
    if let Some(op) = odd {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size,
                op,
                src_size: None,
                merging: true,
            },
        ));
    }

    // Predicated unary (bits 15:13 = 101).
    let unary = match word & 0xFF3F_E000 {
        0x650D_A000 => Some(SveFpUnaryOp::Sqrt),
        0x6500_A000 => Some(SveFpUnaryOp::RintN),
        0x6501_A000 => Some(SveFpUnaryOp::RintP),
        0x6502_A000 => Some(SveFpUnaryOp::RintM),
        0x6503_A000 => Some(SveFpUnaryOp::RintZ),
        0x6504_A000 => Some(SveFpUnaryOp::RintA),
        0x6506_A000 => Some(SveFpUnaryOp::RintX),
        0x6507_A000 => Some(SveFpUnaryOp::RintI),
        0x041C_A000 => Some(SveFpUnaryOp::Abs),
        0x041D_A000 => Some(SveFpUnaryOp::Neg),
        _ => None,
    };
    if let Some(op) = unary {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size,
                op,
                src_size: None,
                merging: true,
            },
        ));
    }

    // SCVTF/UCVTF encode the source width independently of the destination width. The
    // merging class is 0110 0101 and the FEAT_SVE2p2 zeroing class 0110 0100; each legal
    // source/destination pair has a fixed word (bit 13 is part of that word, not a /M-/Z
    // selector).
    let int_convert = match word & 0xFFFF_E000 {
        0x6552_A000 => Some((SveFpUnaryOp::Scvtf, SveSize::H, SveSize::H, true)),
        0x6554_A000 => Some((SveFpUnaryOp::Scvtf, SveSize::H, SveSize::S, true)),
        0x6594_A000 => Some((SveFpUnaryOp::Scvtf, SveSize::S, SveSize::S, true)),
        0x65D0_A000 => Some((SveFpUnaryOp::Scvtf, SveSize::D, SveSize::S, true)),
        0x6556_A000 => Some((SveFpUnaryOp::Scvtf, SveSize::H, SveSize::D, true)),
        0x65D4_A000 => Some((SveFpUnaryOp::Scvtf, SveSize::S, SveSize::D, true)),
        0x65D6_A000 => Some((SveFpUnaryOp::Scvtf, SveSize::D, SveSize::D, true)),
        0x6553_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::H, SveSize::H, true)),
        0x6555_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::H, SveSize::S, true)),
        0x6595_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::S, SveSize::S, true)),
        0x65D1_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::D, SveSize::S, true)),
        0x6557_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::H, SveSize::D, true)),
        0x65D5_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::S, SveSize::D, true)),
        0x65D7_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::D, SveSize::D, true)),
        0x645C_C000 => Some((SveFpUnaryOp::Scvtf, SveSize::H, SveSize::H, false)),
        0x645D_8000 => Some((SveFpUnaryOp::Scvtf, SveSize::H, SveSize::S, false)),
        0x649D_8000 => Some((SveFpUnaryOp::Scvtf, SveSize::S, SveSize::S, false)),
        0x64DC_8000 => Some((SveFpUnaryOp::Scvtf, SveSize::D, SveSize::S, false)),
        0x645D_C000 => Some((SveFpUnaryOp::Scvtf, SveSize::H, SveSize::D, false)),
        0x64DD_8000 => Some((SveFpUnaryOp::Scvtf, SveSize::S, SveSize::D, false)),
        0x64DD_C000 => Some((SveFpUnaryOp::Scvtf, SveSize::D, SveSize::D, false)),
        0x645C_E000 => Some((SveFpUnaryOp::Ucvtf, SveSize::H, SveSize::H, false)),
        0x645D_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::H, SveSize::S, false)),
        0x649D_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::S, SveSize::S, false)),
        0x64DC_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::D, SveSize::S, false)),
        0x645D_E000 => Some((SveFpUnaryOp::Ucvtf, SveSize::H, SveSize::D, false)),
        0x64DD_A000 => Some((SveFpUnaryOp::Ucvtf, SveSize::S, SveSize::D, false)),
        0x64DD_E000 => Some((SveFpUnaryOp::Ucvtf, SveSize::D, SveSize::D, false)),
        _ => None,
    };
    if let Some((op, dst, src, merging)) = int_convert {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size: dst,
                src_size: if src == dst { None } else { Some(src) },
                op,
                merging,
            },
        ));
    }

    // Float-to-integer conversions encode the source floating-point width and the
    // destination integer width independently (FCVTZS/FCVTZU). The merging class repeats
    // the destination width through the opcode; FEAT_SVE2p2 adds a third class with bit 21
    // clear where the opcode also identifies the /Z form. Each legal width pair has its own
    // fixed word, so the table is exhaustive rather than field-driven.
    let fp_to_int = match word & 0xFFFF_E000 {
        // Merging, signed then unsigned.
        0x655A_A000 => Some((SveFpUnaryOp::CvtZs, SveSize::H, SveSize::H, true)),
        0x655B_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::H, SveSize::H, true)),
        0x655C_A000 => Some((SveFpUnaryOp::CvtZs, SveSize::S, SveSize::H, true)),
        0x655D_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::S, SveSize::H, true)),
        0x655E_A000 => Some((SveFpUnaryOp::CvtZs, SveSize::D, SveSize::H, true)),
        0x655F_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::D, SveSize::H, true)),
        0x659C_A000 => Some((SveFpUnaryOp::CvtZs, SveSize::S, SveSize::S, true)),
        0x659D_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::S, SveSize::S, true)),
        0x65D8_A000 => Some((SveFpUnaryOp::CvtZs, SveSize::S, SveSize::D, true)),
        0x65D9_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::S, SveSize::D, true)),
        0x65DC_A000 => Some((SveFpUnaryOp::CvtZs, SveSize::D, SveSize::S, true)),
        0x65DD_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::D, SveSize::S, true)),
        0x65DE_A000 => Some((SveFpUnaryOp::CvtZs, SveSize::D, SveSize::D, true)),
        0x65DF_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::D, SveSize::D, true)),
        // Zeroing (FEAT_SVE2p2), signed then unsigned.
        0x645E_C000 => Some((SveFpUnaryOp::CvtZs, SveSize::H, SveSize::H, false)),
        0x645E_E000 => Some((SveFpUnaryOp::CvtZu, SveSize::H, SveSize::H, false)),
        0x645F_8000 => Some((SveFpUnaryOp::CvtZs, SveSize::S, SveSize::H, false)),
        0x645F_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::S, SveSize::H, false)),
        0x645F_C000 => Some((SveFpUnaryOp::CvtZs, SveSize::D, SveSize::H, false)),
        0x645F_E000 => Some((SveFpUnaryOp::CvtZu, SveSize::D, SveSize::H, false)),
        0x649F_8000 => Some((SveFpUnaryOp::CvtZs, SveSize::S, SveSize::S, false)),
        0x649F_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::S, SveSize::S, false)),
        0x64DF_8000 => Some((SveFpUnaryOp::CvtZs, SveSize::D, SveSize::S, false)),
        0x64DF_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::D, SveSize::S, false)),
        0x64DE_8000 => Some((SveFpUnaryOp::CvtZs, SveSize::S, SveSize::D, false)),
        0x64DE_A000 => Some((SveFpUnaryOp::CvtZu, SveSize::S, SveSize::D, false)),
        0x64DF_C000 => Some((SveFpUnaryOp::CvtZs, SveSize::D, SveSize::D, false)),
        0x64DF_E000 => Some((SveFpUnaryOp::CvtZu, SveSize::D, SveSize::D, false)),
        _ => None,
    };
    if let Some((op, dst, src, merging)) = fp_to_int {
        return Some(make(
            word,
            addr,
            Op::SveFpUnary {
                zdn,
                pg,
                zn,
                size: dst,
                src_size: if src == dst { None } else { Some(src) },
                op,
                merging,
            },
        ));
    }

    // FADDA: strictly ordered reduction into the scalar register named by the encoding.
    if (word & 0xFF3F_E000) == 0x6518_2000 {
        return Some(make(
            word,
            addr,
            Op::SveFpFadda {
                zdn,
                pg,
                zm: zn,
                size,
            },
        ));
    }

    // FTMAD: element size at 23:22, imm3 at 18:16, opcode bits 21:19 = 010, 15:10 = 100000.
    if (word & 0xFF38_FC00) == 0x6510_8000 {
        return Some(make(
            word,
            addr,
            Op::SveFpFtmad {
                zdn,
                zm: zn,
                imm3: bits(word, 18, 16) as u8,
                size,
            },
        ));
    }

    // FEXPA and FTSSEL: unpredicated, with the element size in bits 23:22.
    if (word & 0xFF3F_FC00) == 0x0420_B800 {
        return Some(make(word, addr, Op::SveFpFexpa { zd: zdn, zn, size }));
    }
    if (word & 0xFF20_FC00) == 0x0420_B000 {
        return Some(make(
            word,
            addr,
            Op::SveFpFtssel {
                zd: zdn,
                zn,
                zm,
                size,
            },
        ));
    }

    // FCMLA by element: only the half (index at 20:19, Zm at 18:16) and single (index at 20,
    // Zm at 19:16) forms are allocated, and both are unpredicated. There is no double form.
    if (word & 0xFFE0_F000) == 0x64A0_1000 {
        return Some(make(
            word,
            addr,
            Op::SveFpCmlaElem {
                zdn,
                zn,
                zm: ((word >> 16) & 7) as Reg,
                index: bits(word, 20, 19) as u8,
                rot: 90 * bits(word, 11, 10) as u16,
                size: SveSize::H,
            },
        ));
    }
    if (word & 0xFFE0_F000) == 0x64E0_1000 {
        return Some(make(
            word,
            addr,
            Op::SveFpCmlaElem {
                zdn,
                zn,
                zm: ((word >> 16) & 0xf) as Reg,
                index: bits(word, 20, 20) as u8,
                rot: 90 * bits(word, 11, 10) as u16,
                size: SveSize::S,
            },
        ));
    }

    // SQRDMLAH/SQRDMLSH (by vector): bit 10 selects subtract.
    if (word & 0xFF20_F800) == 0x4400_7000 {
        return Some(make(
            word,
            addr,
            Op::Sve2Sqrdml {
                zdn,
                zn,
                zm,
                size,
                sub: word & 0x400 != 0,
            },
        ));
    }

    // Fused multiply-add family (bit 21 set).
    if (word & 0xFF20_0000) == 0x6520_0000 {
        let op = match bits(word, 15, 13) {
            0 => SveFpFmaOp::Mla,
            1 => SveFpFmaOp::Mls,
            2 => SveFpFmaOp::Nmla,
            3 => SveFpFmaOp::Nmls,
            4 => SveFpFmaOp::Mad,
            5 => SveFpFmaOp::Msb,
            6 => SveFpFmaOp::Nmad,
            _ => SveFpFmaOp::Nmsb,
        };
        // The two FMA sub-families swap the meaning of the vector fields: FMLA/FMLS/FNMLA/
        // FNMLS put the multiplier in 20:16 and the second multiplicand in 9:5, while
        // FMAD/FMSB/FNMAD/FNMSB put the addend in 20:16 and the multiplier in 9:5.
        let (zm, za) = if op.is_mla_family() {
            (zm, zn)
        } else {
            (zn, zm)
        };
        return Some(make(
            word,
            addr,
            Op::SveFpFma {
                zdn,
                pg,
                zm,
                za,
                size,
                op,
            },
        ));
    }

    // Unpredicated FADD/FSUB/FMUL.
    let arith = match word & 0xFF20_FC00 {
        0x6500_0000 => Some(SveFpBinaryOp::Add),
        0x6500_0400 => Some(SveFpBinaryOp::Sub),
        0x6500_0800 => Some(SveFpBinaryOp::Mul),
        _ => None,
    };
    if let Some(op) = arith {
        return Some(make(
            word,
            addr,
            Op::SveFpArith {
                zd: zdn,
                zn,
                zm,
                size,
                op,
            },
        ));
    }

    // Reciprocal estimates (unpredicated, one source) and reciprocal steps (two sources).
    // The architecture has no half-precision form for these four instructions.
    let estimate = match word & 0xFF3F_FC00 {
        0x650E_3000 => Some(false),
        0x650F_3000 => Some(true),
        _ => None,
    }
    .filter(|_| size != SveSize::H);
    if let Some(rsqrt) = estimate {
        return Some(make(
            word,
            addr,
            Op::SveFpEstimate {
                zd: zdn,
                zn,
                size,
                rsqrt,
            },
        ));
    }
    let step = match word & 0xFF20_FC00 {
        0x6500_1800 => Some(false),
        0x6500_1C00 => Some(true),
        _ => None,
    }
    .filter(|_| size != SveSize::H);
    // FTSMUL: unpredicated, Zn squared with the sign taken from Zm's low bit.
    if (word & 0xFF20_FC00) == 0x6500_0C00 {
        return Some(make(
            word,
            addr,
            Op::SveFpFtsmul {
                zd: zdn,
                zn,
                zm,
                size,
            },
        ));
    }
    if let Some(rsqrt) = step {
        return Some(make(
            word,
            addr,
            Op::SveFpStep {
                zd: zdn,
                zn,
                zm,
                size,
                rsqrt,
            },
        ));
    }

    // Predicate-writing compares. The register forms put Zm at 20:16 and the relation at 15:13
    // plus bit 4; the #0.0 forms put the relation at 20:16 and have no Zm.
    let pd = (word & 0xf) as Reg;
    let cmp_reg = match word & 0xFF20_E010 {
        0x6500_4000 => Some(SveFpCmpKind::Ge),
        0x6500_4010 => Some(SveFpCmpKind::Gt),
        0x6500_6000 => Some(SveFpCmpKind::Eq),
        0x6500_6010 => Some(SveFpCmpKind::Ne),
        0x6500_C000 => Some(SveFpCmpKind::Uo),
        0x6500_C010 => Some(SveFpCmpKind::AbsGe),
        0x6500_E010 => Some(SveFpCmpKind::AbsGt),
        _ => None,
    };
    if let Some(kind) = cmp_reg {
        return Some(make(
            word,
            addr,
            Op::SveFpCompare {
                pd,
                pg,
                zn,
                zm,
                size,
                kind,
                zero: false,
            },
        ));
    }
    let cmp_zero = match word & 0xFF3F_E010 {
        0x6510_2000 => Some(SveFpCmpKind::Ge),
        0x6510_2010 => Some(SveFpCmpKind::Gt),
        0x6511_2000 => Some(SveFpCmpKind::Lt),
        0x6511_2010 => Some(SveFpCmpKind::Le),
        0x6512_2000 => Some(SveFpCmpKind::Eq),
        0x6513_2000 => Some(SveFpCmpKind::Ne),
        _ => None,
    };
    if let Some(kind) = cmp_zero {
        return Some(make(
            word,
            addr,
            Op::SveFpCompare {
                pd,
                pg,
                zn,
                zm: 31,
                size,
                kind,
                zero: true,
            },
        ));
    }

    // Complex add and multiply-accumulate.
    let cadd = match word & 0xFF3F_E000 {
        0x6400_8000 => Some(false),
        0x6401_8000 => Some(true),
        _ => None,
    };
    if let Some(rot270) = cadd {
        return Some(make(
            word,
            addr,
            Op::SveFpCadd {
                zdn,
                pg,
                zm: zn,
                size,
                rot270,
            },
        ));
    }
    // FCMLA (vectors): the four allocated rotations, with Zm at 20:16 and a separate Zn at 9:5.
    let cmla = match word & 0xFF20_E000 {
        0x6400_0000 => Some(0u16),
        0x6400_2000 => Some(90),
        0x6400_4000 => Some(180),
        0x6400_6000 => Some(270),
        _ => None,
    };
    if let Some(rot) = cmla {
        return Some(make(
            word,
            addr,
            Op::SveFpCmla {
                zdn,
                pg,
                zn,
                zm,
                size,
                rot,
            },
        ));
    }

    // Floating-point immediates: FDUP (whole vector) and FCPY (predicated merge).
    if (word & 0xFF3F_E000) == 0x2539_C000 {
        return Some(make(
            word,
            addr,
            Op::SveFpDupImm {
                zd: zdn,
                imm8: bits(word, 12, 5) as u8,
                size,
            },
        ));
    }
    if (word & 0xFF30_E000) == 0x0510_C000 {
        return Some(make(
            word,
            addr,
            Op::SveFpCpyImm {
                zdn,
                pg: ((word >> 16) & 0xf) as Reg,
                imm8: bits(word, 12, 5) as u8,
                size,
            },
        ));
    }

    None
}

/// FDOT/BFDOT and the FMMLA/BFMMLA matrix multiply-accumulates.
///
/// FDOT and BFDOT share the 0x64 group: bit 22 selects the BF16 form, the 0x8000/0x4000
/// fixed bits select the vector/indexed form, and the indexed forms put a two-bit pair index
/// in 20:19 above a three-bit Zm. The matrix forms fix bits 15:10 to 111001 (FMMLA/BFMMLA) or
/// select FMMLA's widening H-to-S form with bit 22 clear, and use the full five-bit register
/// fields.
fn decode_sve_fp_matrix(word: u32, addr: u64) -> Option<Inst> {
    let zda = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;
    if (word & 0xFFE0_FC00) == 0x6420_E400 {
        return Some(make(
            word,
            addr,
            Op::SveFmmla {
                zda,
                zn,
                zm,
                kind: SveFmmlaKind::F16ToF32,
            },
        ));
    }
    if (word & 0xFFE0_FC00) == 0x64A0_E400 {
        return Some(make(
            word,
            addr,
            Op::SveFmmla {
                zda,
                zn,
                zm,
                kind: SveFmmlaKind::F32,
            },
        ));
    }
    if (word & 0xFFE0_FC00) == 0x64E0_E400 {
        return Some(make(
            word,
            addr,
            Op::SveFmmla {
                zda,
                zn,
                zm,
                kind: SveFmmlaKind::F64,
            },
        ));
    }
    if (word & 0xFFE0_FC00) == 0x6460_E400 {
        return Some(make(word, addr, Op::SveBfmmla { zda, zn, zm }));
    }
    let dot = match word & 0xFFE0_FC00 {
        0x6420_8000 => Some((SveFpDotKind::F16, None)),
        0x6420_4000 => Some((SveFpDotKind::F16, Some(bits(word, 20, 19) as u8))),
        0x6460_8000 => Some((SveFpDotKind::Bf16, None)),
        0x6460_4000 => Some((SveFpDotKind::Bf16, Some(bits(word, 20, 19) as u8))),
        _ => None,
    };
    if let Some((kind, index)) = dot {
        return Some(make(
            word,
            addr,
            Op::SveFpDot {
                zda,
                zn,
                zm: if index.is_some() {
                    ((word >> 16) & 7) as Reg
                } else {
                    zm
                },
                index,
                kind,
            },
        ));
    }
    None
}

/// `FMLALB/FMLALT/FMLSLB/FMLSLT` (FEAT_SVE2): widening half-precision fused
/// multiply-add/subtract into single precision.
///
/// The vector forms put `Zm` in 20:16, bit 10 selects the top half and bit 13 the subtract
/// form. The indexed forms reuse the `Zm` field as a three-bit register plus the two-bit
/// segment index in 20:19, with the low index bit in bit 11.
fn decode_sve_fp_mla_long(word: u32, addr: u64) -> Option<Inst> {
    if (word & 0xFFE0_D800) == 0x64A0_8000 {
        return Some(make(
            word,
            addr,
            Op::SveFpMlaLong {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                top: word & 0x400 != 0,
                index: None,
                sub: word & 0x2000 != 0,
            },
        ));
    }
    if (word & 0xFFE0_D000) == 0x64A0_4000 {
        return Some(make(
            word,
            addr,
            Op::SveFpMlaLong {
                zda: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 7) as Reg,
                top: word & 0x400 != 0,
                index: Some(((bits(word, 20, 19) << 1) | bits(word, 11, 11)) as u8),
                sub: word & 0x2000 != 0,
            },
        ));
    }
    None
}

/// SVE reductions to scalar and the SVE2 pairwise add-and-accumulate-long form.
///
/// The reductions share the fixed bits 15:13 = 001 with the element size in 23:22, the
/// operation in 21:16 and Pg in 12:10. SADDV/UADDV write 64 bits and reserve size 11; the
/// bitwise and min/max forms write one element of the encoded size. The floating-point group
/// lives in the 0x65 space with the same field layout and reserves size 00. SADALP/UADALP
/// use bits 15:13 = 101 and bit 16 as the unsigned selector, with the destination element
/// size in 23:22 (size 00 is reserved).
fn decode_sve_reduce(word: u32, addr: u64) -> Option<Inst> {
    let key = word & 0xFF00_E000;
    let size = SveSize::from_bits(bits(word, 23, 22));
    let pg = ((word >> 10) & 7) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let vd = (word & 0x1f) as Reg;
    // Bit 21 is clear for every integer reduction and set by the unpredicated
    // `AND/ORR/EOR/BIC` group that shares this opcode space.
    if (word & 0xFF20_E000) == 0x0400_2000 {
        let op = match bits(word, 20, 16) {
            0x00 => SveReduceOp::SAdd,
            0x01 => SveReduceOp::UAdd,
            0x18 => SveReduceOp::Orr,
            0x19 => SveReduceOp::Eor,
            0x1A => SveReduceOp::And,
            0x08 => SveReduceOp::SMax,
            0x09 => SveReduceOp::UMax,
            0x0A => SveReduceOp::SMin,
            0x0B => SveReduceOp::UMin,
            _ => return None,
        };
        // SADDV has no 64-bit form; UADDV Dd, Pg, Zn.D is allocated.
        if op == SveReduceOp::SAdd && size == SveSize::D {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::SveReduce {
                vd,
                pg,
                zn,
                size,
                op,
            },
        ));
    }
    if key == 0x6500_2000 && size != SveSize::B {
        let op = match bits(word, 20, 16) {
            0x04 => SveFpReduceOp::MaxNm,
            0x05 => SveFpReduceOp::MinNm,
            0x06 => SveFpReduceOp::Max,
            0x07 => SveFpReduceOp::Min,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::SveFpReduce {
                vd,
                pg,
                zn,
                size,
                op,
            },
        ));
    }
    if (word & 0xFF3E_E200) == 0x4404_A000 && size != SveSize::B {
        return Some(make(
            word,
            addr,
            Op::Sve2AddLongPair {
                zda: vd,
                pg,
                zn,
                size,
                unsigned: word & 0x0001_0000 != 0,
            },
        ));
    }
    None
}

/// Predicated integer arithmetic/logic and CNT.
///
/// Encoding (`ADD` example): `0000 0100 size 0 0 0 0 0 0 000 Pg Zm Zdn` with the Pg field only
/// three bits wide (P0-P7), as the architecture specifies for these forms.
fn decode_sve_predicated(word: u32, addr: u64) -> Option<Inst> {
    let key = word & 0xFF3F_E000;
    let size = SveSize::from_bits(bits(word, 23, 22));
    let pg = ((word >> 10) & 7) as Reg;
    let zm = ((word >> 5) & 0x1f) as Reg;
    let zdn = (word & 0x1f) as Reg;

    let op = match key {
        0x0400_0000 => SvePredOp::Add,
        0x0401_0000 => SvePredOp::Sub,
        0x0418_0000 => SvePredOp::Orr,
        0x0419_0000 => SvePredOp::Eor,
        0x041A_0000 => SvePredOp::And,
        0x041A_A000 => {
            return Some(make(
                word,
                addr,
                Op::SveCnt {
                    zdn,
                    pg,
                    zm,
                    size,
                    merging: true,
                },
            ));
        }
        0x040A_A000 => {
            return Some(make(
                word,
                addr,
                Op::SveCnt {
                    zdn,
                    pg,
                    zm,
                    size,
                    merging: false,
                },
            ));
        }
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SvePredicate {
            zdn,
            pg,
            zm,
            size,
            op,
        },
    ))
}

/// Unpredicated vector operations: MOV, MOVPRFX, DUP (scalar) and ADD/SUB immediate.
fn decode_sve_vector(word: u32, addr: u64) -> Option<Inst> {
    let size = SveSize::from_bits(bits(word, 23, 22));
    let zdn = (word & 0x1f) as Reg;
    let zm = ((word >> 5) & 0x1f) as Reg;

    // ADD/SUB Zdn.T, Zn.T, Zm.T (unpredicated).
    let arith_key = word & 0xFF20_FC00;
    if arith_key == 0x0420_0000 || arith_key == 0x0420_0400 {
        let zd = (word & 0x1f) as Reg;
        let zn = ((word >> 5) & 0x1f) as Reg;
        let zm = ((word >> 16) & 0x1f) as Reg;
        return Some(make(
            word,
            addr,
            Op::SveArith {
                zd,
                zn,
                zm,
                size,
                sub: arith_key == 0x0420_0400,
            },
        ));
    }
    // INDEX Zdn.T, <first>, <second>. Bits 10 and 11 flag a register operand for the first and
    // second addend; each 5-bit field at 9:5 / 20:16 then holds a register number or a signed
    // immediate.
    if (word & 0xFF20_F000) == 0x0420_4000 {
        let zd = (word & 0x1f) as Reg;
        let first = if word & 0x0400 != 0 {
            SveIndexOperand::Reg(((word >> 5) & 0x1f) as Reg)
        } else {
            SveIndexOperand::Imm(sx(bits(word, 9, 5), 5) as i8)
        };
        let second = if word & 0x0800 != 0 {
            SveIndexOperand::Reg(((word >> 16) & 0x1f) as Reg)
        } else {
            SveIndexOperand::Imm(sx(bits(word, 20, 16), 5) as i8)
        };
        return Some(make(
            word,
            addr,
            Op::SveIndex {
                zd,
                size,
                first,
                second,
            },
        ));
    }
    // INCH/INCW/INCD and DECH/DECW/DECD (vector): pattern at 9:5, MUL #n at 19:16 (n - 1)
    // and bit 10 selects the decrement. There is no byte-sized vector form (INCB/DECB exist
    // only as scalar aliases).
    if (word & 0xFF30_F800) == 0x0430_C000 && size != SveSize::B {
        let pattern = SvePattern::from_bits(bits(word, 9, 5) as u8);
        let mul = (((word >> 16) & 0xf) + 1) as u8;
        let dec = word & 0x0400 != 0;
        return Some(make(
            word,
            addr,
            Op::SveIncDecVector {
                zdn,
                size,
                dec,
                pattern,
                mul,
            },
        ));
    }
    // SEL Zdn.T, Pg, Zn.T, Zm.T (four-bit Pg, P0-P15). MOV Zdn.T, Pg/M, Zm.T is the alias
    // with Zm == Zdn, which the assembler emits and disassembles as "mov".
    if (word & 0xFF20_C000) == 0x0520_C000 {
        let pg = ((word >> 10) & 0xf) as Reg;
        let zn = ((word >> 5) & 0x1f) as Reg;
        let zm = ((word >> 16) & 0x1f) as Reg;
        if zm == zdn {
            return Some(make(
                word,
                addr,
                Op::SveMovPred {
                    zdn,
                    pg,
                    zm: zn,
                    size,
                },
            ));
        }
        return Some(make(
            word,
            addr,
            Op::SveSel {
                zdn,
                pg,
                zn,
                zm,
                size,
            },
        ));
    }
    // MOVPRFX Zdn, Zm.
    if (word & 0xFFFF_FC00) == 0x0420_BC00 {
        return Some(make(word, addr, Op::SveMovprfx { zdn, zm }));
    }
    // MOVPRFX Zdn.T, Pg/Z, Zm.T (three-bit Pg); bit 16 selects the merging form.
    if (word & 0xFF3E_E000) == 0x0410_2000 {
        let pg = ((word >> 10) & 7) as Reg;
        let op = if word & 0x0001_0000 != 0 {
            Op::SveMovprfxMerge { zdn, pg, zm, size }
        } else {
            Op::SveMovprfxPred { zdn, pg, zm, size }
        };
        return Some(make(word, addr, op));
    }
    // DUP Zdn.T, Rn.
    if (word & 0xFF3F_FC00) == 0x0520_3800 {
        let rn = ((word >> 5) & 0x1f) as Reg;
        return Some(make(word, addr, Op::SveDupScalar { zdn, rn, size }));
    }
    // ADD/SUB Zdn.T, Zdn.T, #imm{, LSL #8}. LSL #8 is UNDEFINED for byte elements.
    if (word & 0xFF3E_C000) == 0x2520_C000 {
        let imm = ((word >> 5) & 0xff) as u8;
        let shift8 = word & 0x2000 != 0;
        let sub = word & 0x0001_0000 != 0;
        if shift8 && size == SveSize::B {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::SveAddSubImm {
                zdn,
                imm,
                shift8,
                size,
                sub,
            },
        ));
    }
    None
}

/// Predicate-producing and predicate-consuming integer instructions.
fn decode_sve_predicate(word: u32, addr: u64) -> Option<Inst> {
    let size = SveSize::from_bits(bits(word, 23, 22));

    // CNTB/CNTH/CNTW/CNTD, INCB/INCH/INCW/INCD and the DEC* forms. The size field selects the
    // element size, bit 20 selects count vs increment and bit 10 selects decrement.
    if (word & 0xFF20_F800) == 0x0420_E000 {
        let rd = (word & 0x1f) as Reg;
        let pattern = SvePattern::from_bits(bits(word, 9, 5) as u8);
        let mul = (((word >> 16) & 0xf) + 1) as u8;
        if word & 0x0010_0000 == 0 {
            return Some(make(
                word,
                addr,
                Op::SveCountScalar {
                    rd,
                    size,
                    pattern,
                    mul,
                },
            ));
        }
        let dec = word & 0x400 != 0;
        return Some(make(
            word,
            addr,
            Op::SveIncDecScalar {
                rd,
                size,
                dec,
                pattern,
                mul,
            },
        ));
    }

    // WHILEGT/WHILEGE/WHILEHI/WHILEHS and WHILELT/WHILELE/WHILELO/WHILELS Pd.T, Rn, Rm.
    // Bit 10 selects the less-than form, bit 11 the unsigned one and bit 4 or-equal.
    if (word & 0xFF20_E400) == 0x2520_0400 || (word & 0xFF20_E400) == 0x2520_0000 {
        let pd = (word & 0xf) as Reg;
        let rn = ((word >> 5) & 0x1f) as Reg;
        let rm = ((word >> 16) & 0x1f) as Reg;
        let is_64 = word & 0x1000 != 0;
        let unsigned = word & 0x800 != 0;
        let less = word & 0x400 != 0;
        // Bit 4 is the strict form of the less-than encodings but the *strict greater* form of
        // the greater-than ones, so its sense depends on bit 10.
        let strict = word & 0x10 != 0;
        let or_equal = if less { strict } else { !strict };
        return Some(make(
            word,
            addr,
            Op::SveWhile {
                pd,
                rn,
                rm,
                size,
                unsigned,
                or_equal,
                less,
                is_64,
            },
        ));
    }

    // PTEST Pg, Pn.B. The .B suffix is the only valid one; the corresponding bits are part of
    // the opcode, not a size field.
    if (word & 0xFFFF_C21F) == 0x2550_C000 {
        let pg = ((word >> 10) & 0xf) as Reg;
        let pn = ((word >> 5) & 0xf) as Reg;
        return Some(make(
            word,
            addr,
            Op::SvePtest {
                pg,
                pn,
                size: SveSize::B,
            },
        ));
    }
    // RDFFR Pd.B (unpredicated).
    if (word & 0xFFFF_FFF0) == 0x2519_F000 {
        return Some(make(
            word,
            addr,
            Op::SveRdffr {
                pd: (word & 0xf) as Reg,
            },
        ));
    }
    // RDFFR Pd.B, Pg/Z.
    if (word & 0xFFFF_FE10) == 0x2518_F000 {
        return Some(make(
            word,
            addr,
            Op::SveRdffrPred {
                pd: (word & 0xf) as Reg,
                pg: ((word >> 5) & 0xf) as Reg,
            },
        ));
    }
    // WRFFR Pn.B.
    if (word & 0xFFFF_FE1F) == 0x2528_9000 {
        return Some(make(
            word,
            addr,
            Op::SveWrffr {
                pn: ((word >> 5) & 0xf) as Reg,
            },
        ));
    }
    // SETFFR.
    if word == 0x252C_9000 {
        return Some(make(word, addr, Op::SveSetffr));
    }
    // PTRUE Pd.T, pattern.
    if (word & 0xFF3F_FC00) == 0x2518_E000 {
        let pd = (word & 0xf) as Reg;
        let pattern = SvePattern::from_bits(bits(word, 9, 5) as u8);
        return Some(make(word, addr, Op::SvePtrue { pd, size, pattern }));
    }
    // PFALSE Pd.B.
    if (word & 0xFFFF_FFE0) == 0x2518_E400 {
        return Some(make(
            word,
            addr,
            Op::SvePfalse {
                pd: (word & 0xf) as Reg,
            },
        ));
    }
    // CNTP Xd, Pg, Pn.T: four-bit Pg and Pn, bit 21 set (which is what separates it from
    // the compare-with-immediate forms in the same field space).
    if (word & 0xFF3F_C200) == 0x2520_8000 {
        return Some(make(
            word,
            addr,
            Op::SveCntp {
                rd: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 0xf) as Reg,
                pn: ((word >> 5) & 0xf) as Reg,
                size,
            },
        ));
    }
    // INCP Xdn, Pn.T: bits 21:16 and 15:10 are fixed; Pn is four bits at 8:5.
    if (word & 0xFF3F_FE00) == 0x252C_8800 {
        return Some(make(
            word,
            addr,
            Op::SveIncp {
                rd: (word & 0x1f) as Reg,
                pn: ((word >> 5) & 0xf) as Reg,
                size,
            },
        ));
    }
    // PFIRST Pdn.B, Pg, Pdn.B: .B only, Pg four bits at 8:5.
    if (word & 0xFFFF_FE10) == 0x2558_C000 {
        return Some(make(
            word,
            addr,
            Op::SvePfirst {
                pdn: (word & 0xf) as Reg,
                pg: ((word >> 5) & 0xf) as Reg,
            },
        ));
    }
    // PNEXT Pdn.T, Pv, Pdn.T: all four element sizes, Pv four bits at 8:5.
    if (word & 0xFF3F_FE10) == 0x2519_C400 {
        return Some(make(
            word,
            addr,
            Op::SvePnext {
                pdn: (word & 0xf) as Reg,
                pv: ((word >> 5) & 0xf) as Reg,
                size,
            },
        ));
    }
    // BRKPA/BRKPB Pd.B, Pg/Z, Pn.B, Pm.B: two sources plus the governing predicate, with
    // bit 4 selecting the before form.
    if (word & 0xFFF0_C200) == 0x2500_C000 {
        return Some(make(
            word,
            addr,
            Op::SveBrkProp {
                pd: (word & 0xf) as Reg,
                pg: ((word >> 10) & 0xf) as Reg,
                pn: ((word >> 5) & 0xf) as Reg,
                pm: ((word >> 16) & 0xf) as Reg,
                before: word & 0x10 != 0,
            },
        ));
    }
    // BRKN/BRKNS Pdm.B, Pg/Z, Pn.B, Pdm.B: bit 26 selects the flag-setting form.
    if (word & 0xFFFF_C210) == 0x2518_4000 || (word & 0xFFFF_C210) == 0x2558_4000 {
        return Some(make(
            word,
            addr,
            Op::SveBrkn {
                pdm: (word & 0xf) as Reg,
                pg: ((word >> 10) & 0xf) as Reg,
                pn: ((word >> 5) & 0xf) as Reg,
                setflags: word & 0x0040_0000 != 0,
            },
        ));
    }
    // BRKA/BRKB: bit 23 selects before/after, bit 4 the merging form.
    // Bit 22 (S) set is the flag-setting BRKAS/BRKBS, decoded as `SveBrkFlags`.
    let brk = match word & 0xFFFF_C200 {
        0x2510_4000 => Some(false),
        0x2590_4000 => Some(true),
        _ => return predicate_logic(word, addr),
    };
    Some(make(
        word,
        addr,
        Op::SveBrk {
            pd: (word & 0xf) as Reg,
            pg: ((word >> 10) & 0xf) as Reg,
            pn: ((word >> 5) & 0xf) as Reg,
            merging: word & 0x10 != 0,
            before: brk.unwrap(),
        },
    ))
}

/// `AND/ORR/EOR/BIC/ORN Pd.B, Pg/Z, Pn.B, Pm.B` and `SEL Pd.B, Pg, Pn.B, Pm.B`.
///
/// The group is `.B`-only and uses four-bit predicate fields: bits 23:20 select the
/// logical operation (`0000` AND-family, `1000` ORR-family), bit 9 turns AND/BIC into
/// EOR/SEL and bit 4 inverts the second source. `NOT` and `MOV` have no encodings of
/// their own: they are the `Eor` with `Pm == Pg` and the `And`/`Orr` with `Pn == Pm`.
fn predicate_logic(word: u32, addr: u64) -> Option<Inst> {
    // Bit 23 is an opcode bit here (AND-family vs ORR-family), so the B-only group cannot be
    // gated on the 23:22 size field; bits 22:20 must all be zero instead.
    if bits(word, 31, 24) != 0x25 || bits(word, 22, 20) != 0 || bits(word, 15, 14) != 0b01 {
        return None;
    }
    let pd = (word & 0xf) as Reg;
    let pn = ((word >> 5) & 0xf) as Reg;
    let pg = ((word >> 10) & 0xf) as Reg;
    let pm = ((word >> 16) & 0xf) as Reg;
    let op = match (
        word & 0x0080_0000 != 0,
        word & 0x0000_0200 != 0,
        word & 0x10 != 0,
    ) {
        (false, false, false) => SvePredLogicOp::And,
        (true, false, false) => SvePredLogicOp::Orr,
        (false, true, false) => SvePredLogicOp::Eor,
        (false, false, true) => SvePredLogicOp::Bic,
        (true, false, true) => SvePredLogicOp::Orn,
        (false, true, true) => {
            return Some(make(word, addr, Op::SvePredSel { pd, pg, pn, pm }));
        }
        _ => return None,
    };
    Some(make(word, addr, Op::SvePredLogic { pd, pg, pn, pm, op }))
}

/// LD1B/H/W/D {Zt.T}, Pg/Z, [Xn, ...] and the ST1* counterparts.
///
/// The mnemonic pair (memory element size, vector element size) selects one of ten fixed
/// opcodes; bit 30 is the store bit, bits 15:13 the addressing mode and bits 20:16 either a
/// signed `MUL VL` multiplier or the offset register.
fn decode_sve_ldst(word: u32, addr: u64) -> Option<Inst> {
    let (msize, esize, signed) = match word & 0xBFE0_0000 {
        0xA400_0000 => (SveSize::B, SveSize::B, false),
        0xA420_0000 => (SveSize::B, SveSize::H, false),
        0xA440_0000 => (SveSize::B, SveSize::S, false),
        0xA460_0000 => (SveSize::B, SveSize::D, false),
        0xA4A0_0000 => (SveSize::H, SveSize::H, false),
        0xA4C0_0000 => (SveSize::H, SveSize::S, false),
        0xA4E0_0000 => (SveSize::H, SveSize::D, false),
        0xA540_0000 => (SveSize::S, SveSize::S, false),
        0xA560_0000 => (SveSize::S, SveSize::D, false),
        0xA5E0_0000 => (SveSize::D, SveSize::D, false),
        // Sign-extending `LD1SB/SH/SW {Zt.H/S/D}, Pg/Z, [Xn, ...]`.
        0xA5C0_0000 => (SveSize::B, SveSize::H, true),
        0xA5A0_0000 => (SveSize::B, SveSize::S, true),
        0xA580_0000 => (SveSize::B, SveSize::D, true),
        0xA520_0000 => (SveSize::H, SveSize::S, true),
        0xA500_0000 => (SveSize::H, SveSize::D, true),
        0xA480_0000 => (SveSize::S, SveSize::D, true),
        _ => return None,
    };
    let store = word & 0x4000_0000 != 0;
    if signed && store {
        return None;
    }
    let mode = (word >> 13) & 7;
    let addressing = match (store, mode) {
        (false, 0b101) | (true, 0b111) if word & 0x0010_0000 == 0 => {
            SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8)
        }
        // Rm = 31 is unallocated in the scalar-plus-scalar form.
        (_, 0b010) if bits(word, 20, 16) != 31 => SveAddr::Scalar {
            rm: ((word >> 16) & 0x1f) as Reg,
        },
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SveLdSt {
            zt: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            rn: ((word >> 5) & 0x1f) as Reg,
            msize,
            esize,
            addr: addressing,
            store,
            signed,
        },
    ))
}

/// `LDNT1B/H/W/D` and `STNT1B/H/W/D` single-register non-temporal contiguous accesses.
///
/// The family reuses the LD1/ST1 addressing layout but puts the memory size in bits 24:23
/// (LD1 uses 23:22) and fixes bit 20 for the store immediate form, which is the bit that
/// would otherwise be the sign of the LD1/ST1 immediate. The loads use addressing mode 111
/// (immediate) or 110 (scalar index), the stores 111 (immediate, bit 20 set) or 011 (scalar).
fn decode_sve_nontemporal(word: u32, addr: u64) -> Option<Inst> {
    let store = word & 0x4000_0000 != 0;
    let expected = if store { 0xE400_0000 } else { 0xA400_0000 };
    // Bits 22:21 are the register count minus one of the LD2/LD3/LD4 family sharing this
    // shape; only 00 is the non-temporal single-register form.
    if (word & 0xFE00_0000) != expected || word & 0x0060_0000 != 0 {
        return None;
    }
    let msize = SveSize::from_bits(bits(word, 24, 23));
    let mode = bits(word, 15, 13);
    let addressing = match (store, mode) {
        (false, 0b111) if word & 0x0010_0000 == 0 => {
            SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8)
        }
        (false, 0b110) => {
            let rm = ((word >> 16) & 0x1f) as Reg;
            if rm == 31 {
                return None;
            }
            SveAddr::Scalar { rm }
        }
        (true, 0b111) if word & 0x0010_0000 != 0 => SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8),
        (true, 0b011) => {
            let rm = ((word >> 16) & 0x1f) as Reg;
            if rm == 31 {
                return None;
            }
            SveAddr::Scalar { rm }
        }
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SveLdnt1 {
            zt: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            rn: ((word >> 5) & 0x1f) as Reg,
            msize,
            addr: addressing,
            store,
        },
    ))
}

/// `PRFB/PRFH/PRFW/PRFD` scalar-plus-immediate and scalar-plus-register prefetches.
///
/// The type is in bits 14:13 and the 4-bit prefetch operation in 3:0. The immediate form has
/// bits 23:22 = 11 and an imm6 in 21:16, the register form has bits 23:22 = 00 and Rm in
/// 20:16.
fn decode_sve_prefetch(word: u32, addr: u64) -> Option<Inst> {
    let pg = ((word >> 10) & 7) as Reg;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let prfop = (word & 0xf) as u8;
    // Immediate: the 0x85 high byte, an imm6 in 21:16 and the access size in bits 14:13.
    // Bits 23:22 = 11 separate it from the vector-plus-scalar gather encodings.
    if (word & 0xFF00_0000) == 0x8500_0000 && bits(word, 23, 22) == 0b11 && word & 0x8000 == 0 {
        return Some(make(
            word,
            addr,
            Op::SvePrf {
                prfop,
                pg,
                rn,
                msize: SveSize::from_bits(bits(word, 14, 13)),
                addr: SveAddr::MulVl(sx(bits(word, 21, 16), 6) as i8),
            },
        ));
    }
    // Register: the 0x84 high byte, the access size in bits 24:23, fixed bits 22:21 = 00
    // (the gathers set bit 21) and addressing mode 110.
    if (word & 0xFE00_0000) == 0x8400_0000 && word & 0x0060_0000 == 0 && bits(word, 15, 13) == 0b110
    {
        let rm = ((word >> 16) & 0x1f) as Reg;
        if rm == 31 {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::SvePrf {
                prfop,
                pg,
                rn,
                msize: SveSize::from_bits(bits(word, 24, 23)),
                addr: SveAddr::Scalar { rm },
            },
        ));
    }
    None
}

/// SVE2 permute instructions: vector ZIP/UZP/TRN, the `.B` predicate permutes, the `.D`
/// bitwise ternary group (BSL/EOR3/BCAX), REV and the predicated REVB/REVH/REVW forms.
///
/// None of the vector permutes has a predicate operand; the architecture only defines the
/// unpredicated `ZIP1 Zd.T, Zn.T, Zm.T` form. The predicate-register permutes are the `.B`
/// forms (`ZIP1 Pd.B, Pn.B, Pm.B`).
fn decode_sve_permute(word: u32, addr: u64) -> Option<Inst> {
    let kind_of = |op: u32| match op {
        0x10 => Some(SvePermuteKind::Zip1),
        0x11 => Some(SvePermuteKind::Zip2),
        0x12 => Some(SvePermuteKind::Uzp1),
        0x13 => Some(SvePermuteKind::Uzp2),
        0x14 => Some(SvePermuteKind::Trn1),
        0x15 => Some(SvePermuteKind::Trn2),
        _ => None,
    };

    // Predicate permutes: `ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 Pd.B, Pn.B, Pm.B`.
    // Byte elements only (the sized forms are `SvePredPermute`); bit 20 must be clear (set,
    // the shape is PUNPKLO/PUNPKHI/REV), and bits 9 and 4 are zero.
    let pred_key = word & 0xFFE0_FC00;
    if (0x0520_4000..=0x0520_5400).contains(&pred_key)
        && pred_key & 0x3ff == 0
        && word & 0x0010_0210 == 0
    {
        let kind = kind_of((word >> 10) & 0x1f)?;
        return Some(make(
            word,
            addr,
            Op::SvePPermute {
                pd: (word & 0xf) as Reg,
                pn: ((word >> 5) & 0xf) as Reg,
                pm: ((word >> 16) & 0xf) as Reg,
                kind,
            },
        ));
    }

    // Vector permutes: `ZIP1 Zd.T, Zn.T, Zm.T` and friends.
    let vector = match word & 0xFF20_FC00 {
        0x0520_6000 => Some(SvePermuteKind::Zip1),
        0x0520_6400 => Some(SvePermuteKind::Zip2),
        0x0520_6800 => Some(SvePermuteKind::Uzp1),
        0x0520_6C00 => Some(SvePermuteKind::Uzp2),
        0x0520_7000 => Some(SvePermuteKind::Trn1),
        0x0520_7400 => Some(SvePermuteKind::Trn2),
        _ => None,
    };
    if let Some(kind) = vector {
        return Some(make(
            word,
            addr,
            Op::SvePermute {
                zd: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                kind,
            },
        ));
    }

    // `BSL/EOR3/BCAX Zdn.D, Zdn.D, Zm.D, Zk.D`. The encoding has no predicate and no other
    // element size; BCAX is the only one with bit 22 set.
    let bitwise = match word & 0xFFE0_FC00 {
        0x0420_3C00 => Some(SveBitwiseOp::Bsl),
        0x0420_3800 => Some(SveBitwiseOp::Eor3),
        0x0460_3800 => Some(SveBitwiseOp::Bcax),
        // The SVE2 negated-selects share the BSL layout; bits 23:22 select the form.
        0x0460_3C00 => Some(SveBitwiseOp::Bsl1n),
        0x04A0_3C00 => Some(SveBitwiseOp::Bsl2n),
        0x04E0_3C00 => Some(SveBitwiseOp::Nbsl),
        _ => None,
    };
    if let Some(op) = bitwise {
        return Some(make(
            word,
            addr,
            Op::SveBitwise {
                zdn: (word & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                zk: ((word >> 5) & 0x1f) as Reg,
                op,
            },
        ));
    }

    // `XAR Zdn.T, Zdn.T, Zm.T, #shift`: tszh in 23:22, a fixed 1 in bit 21, tszl in 20:19 and
    // imm3 in 18:16 form the architectural `tsz:imm3` field, with `shift = 2 * esize - tsz`.
    if (word & 0xFF20_FC00) == 0x0420_3400 {
        let tsize = (bits(word, 23, 22) << 2) | bits(word, 20, 19);
        let (size, esize) = decode_sve2_tsize(tsize)?;
        let encoded = (tsize << 3) | bits(word, 18, 16);
        let rot = 2 * esize - encoded;
        if rot < 1 || rot > esize {
            return None;
        }
        return Some(make(
            word,
            addr,
            Op::Sve2Xar {
                zdn: (word & 0x1f) as Reg,
                zm: ((word >> 5) & 0x1f) as Reg,
                size,
                shift: rot as u8,
            },
        ));
    }

    // `REV Zd.T, Zn.T` (unpredicated, all element sizes). Bits 20:16 are the fixed 0b11000
    // part of the opcode and distinguish REV from DUP, which shares 0x0520_3800.
    if (word & 0xFF3F_FC00) == 0x0538_3800 {
        return Some(make(
            word,
            addr,
            Op::SveRev {
                zd: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
            },
        ));
    }

    // `REVB/REVH/REVW Zdn.T, Pg/M|Z, Zm.T`: bits 20:18 are the reversing unit
    // (`100` byte, `101` halfword, `110` word), the element size is bits 23:22 and must be
    // at least the unit width. Bit 13 selects the FEAT_SVE2p2 zeroing form; the merging
    // form is FEAT_SVE.
    if let Some(unit) = match word & 0xFF3F_C000 {
        0x0524_8000 => Some(SveSize::H),
        0x0525_8000 => Some(SveSize::S),
        0x0526_8000 => Some(SveSize::D),
        _ => None,
    } {
        let size = SveSize::from_bits(bits(word, 23, 22));
        if size.bytes() >= unit.bytes() {
            return Some(make(
                word,
                addr,
                Op::SveRevElem {
                    zdn: (word & 0x1f) as Reg,
                    pg: ((word >> 10) & 7) as Reg,
                    zm: ((word >> 5) & 0x1f) as Reg,
                    size,
                    unit,
                    merging: word & 0x2000 == 0,
                },
            ));
        }
    }

    // `RBIT Zd.T, Pg/M|Z, Zn.T`: all element sizes, with bit 13 selecting the FEAT_SVE2p2
    // zeroing form.
    if (word & 0xFF3F_E000) == 0x0527_8000 || (word & 0xFF3F_E000) == 0x0527_A000 {
        return Some(make(
            word,
            addr,
            Op::Sve2PredUnary {
                zdn: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                op: Sve2UnaryOp::Rbit,
                merging: word & 0x2000 == 0,
            },
        ));
    }

    None
}

/// `LD1RB/RH/RW/RD` (broadcast) and `LD1RQB/RQH/RQW/RQD` (quadword replicate).
fn decode_sve_ld1r(word: u32, addr: u64) -> Option<Inst> {
    let (msize, quad) = match word & 0xFFC0_E000 {
        0x8440_8000 => (SveSize::B, false),
        0x84C0_A000 => (SveSize::H, false),
        0x8540_C000 => (SveSize::S, false),
        0x85C0_E000 => (SveSize::D, false),
        // LD1RQ* (scalar plus immediate): bits 21:20 are clear; 01 is LD1RO* (FEAT_F64MM).
        0xA400_2000 | 0xA480_2000 | 0xA500_2000 | 0xA580_2000 if word & 0x0030_0000 == 0 => {
            (SveSize::from_bits(bits(word, 24, 23)), true)
        }
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SveLd1r {
            zt: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            rn: ((word >> 5) & 0x1f) as Reg,
            msize,
            // LD1RQ*: a signed imm4 in units of 16 bytes, stored as its two's complement.
            imm: if quad {
                sx(bits(word, 19, 16), 4) as i8 as u8
            } else {
                ((word >> 16) & 0x3f) as u8
            },
            quad,
        },
    ))
}

/// `LD2/LD3/LD4` and `ST2/ST3/ST4` (predicated, interleaved).
///
/// `msz` is bits 24:23, the register count minus one is bits 22:21, the immediate is the
/// signed 5-bit field at 20:16 (in units of `nregs * VL`), and bits 15:13 are `111` for the
/// immediate form resp. `110` (loads) / `011` (stores) for the scalar-register form.
fn decode_sve_ldst_multi(word: u32, addr: u64) -> Option<Inst> {
    let (store, imm_form) = match word & 0xFF00_E000 {
        0xA400_E000 | 0xA500_E000 => (false, true),
        0xA400_C000 | 0xA500_C000 => (false, false),
        0xE400_E000 | 0xE500_E000 => (true, true),
        0xE400_6000 | 0xE500_6000 => (true, false),
        _ => return None,
    };
    let nreg_field = (word >> 21) & 3;
    // A zero register-count field in the store immediate form is the contiguous ST1 family,
    // which the single-register decoder below owns. Loads have no such collision, but an
    // LD1 with this opcode shape does not exist either.
    if nreg_field == 0 {
        return None;
    }
    // Bit 20 is set only by the immediate store form; every other form has it clear. The
    // immediate itself is the signed 4-bit field at 19:16, in units of `nregs * VL`.
    // Bit 20 is set only by the immediate store form (in the scalar forms it is part of Rm,
    // and Rm = 31 is unallocated there).
    let bit20 = (word >> 20) & 1 != 0;
    if imm_form && bit20 != store {
        return None;
    }
    if !imm_form && bits(word, 20, 16) == 31 {
        return None;
    }
    let nregs = (nreg_field + 1) as u8;
    let msize = match (word >> 23) & 3 {
        0 => SveSize::B,
        1 => SveSize::H,
        2 => SveSize::S,
        _ => SveSize::D,
    };
    let addressing = if imm_form {
        SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8)
    } else {
        SveAddr::Scalar {
            rm: ((word >> 16) & 0x1f) as Reg,
        }
    };
    Some(make(
        word,
        addr,
        Op::SveLdStMulti {
            zt: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            rn: ((word >> 5) & 0x1f) as Reg,
            msize,
            nregs,
            addr: addressing,
            store,
        },
    ))
}

/// Gather/scatter `LD1*`/`ST1*` with a vector index (`[Xn, Zm.S, UXTW|SXTW]` or `[Xn, Zm.D]`).
fn decode_sve_gather(word: u32, addr: u64) -> Option<Inst> {
    // (store, msize, esize, signed, index_signed)
    let (store, msize, esize, signed, index_signed) = match word & 0xFFE0_E000 {
        // 32-bit index, 32-bit destination elements.
        0x8400_0000 => (false, SveSize::B, SveSize::S, true, false),
        0x8440_0000 => (false, SveSize::B, SveSize::S, true, true),
        0x8400_4000 => (false, SveSize::B, SveSize::S, false, false),
        0x8440_4000 => (false, SveSize::B, SveSize::S, false, true),
        0x8480_0000 => (false, SveSize::H, SveSize::S, true, false),
        0x84C0_0000 => (false, SveSize::H, SveSize::S, true, true),
        0x8480_4000 => (false, SveSize::H, SveSize::S, false, false),
        0x84C0_4000 => (false, SveSize::H, SveSize::S, false, true),
        // 64-bit index, 64-bit destination elements.
        0xC440_8000 => (false, SveSize::B, SveSize::D, true, false),
        0xC440_C000 => (false, SveSize::B, SveSize::D, false, false),
        0xC4C0_8000 => (false, SveSize::H, SveSize::D, true, false),
        0xC4C0_C000 => (false, SveSize::H, SveSize::D, false, false),
        0xC540_8000 => (false, SveSize::S, SveSize::D, true, false),
        0xC540_C000 => (false, SveSize::S, SveSize::D, false, false),
        0xC5C0_C000 => (false, SveSize::D, SveSize::D, false, false),
        // Scatter stores: the vector element size is the source lane width.
        0xE440_8000 => (true, SveSize::B, SveSize::S, false, false),
        0xE440_C000 => (true, SveSize::B, SveSize::S, false, true),
        0xE4C0_8000 => (true, SveSize::H, SveSize::S, false, false),
        0xE4C0_C000 => (true, SveSize::H, SveSize::S, false, true),
        0xE540_8000 => (true, SveSize::S, SveSize::S, false, false),
        0xE540_C000 => (true, SveSize::S, SveSize::S, false, true),
        0xE400_A000 => (true, SveSize::B, SveSize::D, false, false),
        0xE480_A000 => (true, SveSize::H, SveSize::D, false, false),
        0xE500_A000 => (true, SveSize::S, SveSize::D, false, false),
        0xE580_A000 => (true, SveSize::D, SveSize::D, false, false),
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SveGather {
            zt: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            rn: ((word >> 5) & 0x1f) as Reg,
            zm: ((word >> 16) & 0x1f) as Reg,
            msize,
            esize,
            store,
            signed,
            index_signed,
        },
    ))
}

/// `LDFF1B/H/W/D`, `LDFF1SB/SH/SW` (first-fault) and the `LDNF1*` non-fault forms.
///
/// `LDFF1*` takes a scalar index register; `LDNF1*` takes a signed `MUL VL` immediate.
fn decode_sve_ldff(word: u32, addr: u64) -> Option<Inst> {
    let first_fault = (word & 0xFFE0_E000) != (word & 0xFFF0_E000);
    let _ = first_fault;
    // LDFF1*: scalar index in bits 20:16, mode 0b011.
    let ldff = match word & 0xFFE0_E000 {
        0xA400_6000 => Some((SveSize::B, SveSize::B, false)),
        0xA420_6000 => Some((SveSize::B, SveSize::H, false)),
        0xA440_6000 => Some((SveSize::B, SveSize::S, false)),
        0xA460_6000 => Some((SveSize::B, SveSize::D, false)),
        0xA5C0_6000 => Some((SveSize::B, SveSize::H, true)),
        0xA5A0_6000 => Some((SveSize::B, SveSize::S, true)),
        0xA580_6000 => Some((SveSize::B, SveSize::D, true)),
        0xA4A0_6000 => Some((SveSize::H, SveSize::H, false)),
        0xA4C0_6000 => Some((SveSize::H, SveSize::S, false)),
        0xA4E0_6000 => Some((SveSize::H, SveSize::D, false)),
        0xA520_6000 => Some((SveSize::H, SveSize::S, true)),
        0xA500_6000 => Some((SveSize::H, SveSize::D, true)),
        0xA540_6000 => Some((SveSize::S, SveSize::S, false)),
        0xA560_6000 => Some((SveSize::S, SveSize::D, false)),
        0xA480_6000 => Some((SveSize::S, SveSize::D, true)),
        0xA5E0_6000 => Some((SveSize::D, SveSize::D, false)),
        _ => None,
    };
    if let Some((msize, esize, signed)) = ldff {
        return Some(make(
            word,
            addr,
            Op::SveLdFf {
                zt: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                rm: ((word >> 16) & 0x1f) as Reg,
                imm: 0,
                msize,
                esize,
                signed,
                first_fault: true,
            },
        ));
    }

    // LDNF1*: bit 20 is set and the signed immediate is the 4-bit field at 19:16.
    let ldnf = match word & 0xFFF0_E000 {
        0xA410_A000 => Some((SveSize::B, SveSize::B, false)),
        0xA430_A000 => Some((SveSize::B, SveSize::H, false)),
        0xA450_A000 => Some((SveSize::B, SveSize::S, false)),
        0xA470_A000 => Some((SveSize::B, SveSize::D, false)),
        0xA5D0_A000 => Some((SveSize::B, SveSize::H, true)),
        0xA5B0_A000 => Some((SveSize::B, SveSize::S, true)),
        0xA590_A000 => Some((SveSize::B, SveSize::D, true)),
        0xA4B0_A000 => Some((SveSize::H, SveSize::H, false)),
        0xA4D0_A000 => Some((SveSize::H, SveSize::S, false)),
        0xA4F0_A000 => Some((SveSize::H, SveSize::D, false)),
        0xA530_A000 => Some((SveSize::H, SveSize::S, true)),
        0xA510_A000 => Some((SveSize::H, SveSize::D, true)),
        0xA550_A000 => Some((SveSize::S, SveSize::S, false)),
        0xA570_A000 => Some((SveSize::S, SveSize::D, false)),
        0xA490_A000 => Some((SveSize::S, SveSize::D, true)),
        0xA5F0_A000 => Some((SveSize::D, SveSize::D, false)),
        _ => None,
    };
    let (msize, esize, signed) = ldnf?;
    Some(make(
        word,
        addr,
        Op::SveLdFf {
            zt: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            rn: ((word >> 5) & 0x1f) as Reg,
            rm: 0,
            imm: sx(bits(word, 19, 16), 4) as i8,
            msize,
            esize,
            signed,
            first_fault: false,
        },
    ))
}

/// Decode the FEAT_SVE2p1 128-bit-element memory forms: `LD1W/LD1D`/`ST1W/ST1D`
/// with a `.Q` destination, and the vector-base `LD1Q/ST1Q` gather/scatter.
///
/// This runs before the `LD1R`/`LD1` decoders because their wider immediate masks
/// otherwise claim the `.Q` words (for example `0xa5102000` used to decode as
/// `ld1rqw`).
fn decode_sve2p1_qelement(word: u32, addr: u64) -> Option<Inst> {
    // LD1W/LD1D (128-bit element): 1010010 x100 1 imm4 001 or 1010010 x100 rm 100.
    if (word & 0xFFE0_E000) == 0xA500_8000 || (word & 0xFFE0_E000) == 0xA580_8000 {
        let msize = if word & 0x0080_0000 != 0 {
            SveSize::D
        } else {
            SveSize::S
        };
        return Some(make(
            word,
            addr,
            Op::SveLdStQuadElement {
                zt: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                msize,
                addr: SveAddr::Scalar {
                    rm: ((word >> 16) & 0x1f) as Reg,
                },
                store: false,
            },
        ));
    }
    if (word & 0xFFF0_E000) == 0xA510_2000 || (word & 0xFFF0_E000) == 0xA590_2000 {
        let msize = if word & 0x0080_0000 != 0 {
            SveSize::D
        } else {
            SveSize::S
        };
        return Some(make(
            word,
            addr,
            Op::SveLdStQuadElement {
                zt: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                msize,
                addr: SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8),
                store: false,
            },
        ));
    }

    // ST1W/ST1D (128-bit element): 1110010 x100 0 imm4 111 or 1110010 x100 rm 010.
    if (word & 0xFFE0_E000) == 0xE500_4000 || (word & 0xFFE0_E000) == 0xE5C0_4000 {
        let msize = if word & 0x0080_0000 != 0 {
            SveSize::D
        } else {
            SveSize::S
        };
        return Some(make(
            word,
            addr,
            Op::SveLdStQuadElement {
                zt: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                msize,
                addr: SveAddr::Scalar {
                    rm: ((word >> 16) & 0x1f) as Reg,
                },
                store: true,
            },
        ));
    }
    // Bit 20 is clear: with it set the same shape is STNT1W (`0xE510_E000`) or ST3D.
    if (word & 0xFFF0_E000) == 0xE500_E000 || (word & 0xFFF0_E000) == 0xE5C0_E000 {
        let msize = if word & 0x0080_0000 != 0 {
            SveSize::D
        } else {
            SveSize::S
        };
        return Some(make(
            word,
            addr,
            Op::SveLdStQuadElement {
                zt: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                rn: ((word >> 5) & 0x1f) as Reg,
                msize,
                addr: SveAddr::MulVl(sx(bits(word, 19, 16), 4) as i8),
                store: true,
            },
        ));
    }

    // LD1Q/ST1Q: 1100 0100 000 rm 101 pg rn rd and 1110 0100 001 rm 001 pg rn rd.
    if (word & 0xFFE0_E000) == 0xC400_A000 {
        return Some(make(
            word,
            addr,
            Op::SveLdStGatherQ {
                zt: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                rm: ((word >> 16) & 0x1f) as Reg,
                store: false,
            },
        ));
    }
    if (word & 0xFFE0_E000) == 0xE420_2000 {
        return Some(make(
            word,
            addr,
            Op::SveLdStGatherQ {
                zt: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                rm: ((word >> 16) & 0x1f) as Reg,
                store: true,
            },
        ));
    }

    None
}

/// SVE2 permute and memory families, matched before the original contiguous decoder.
fn decode_sve_mem2(word: u32, addr: u64) -> Option<Inst> {
    decode_sve_ld1r(word, addr)
        .or_else(|| decode_sve_ldst_multi(word, addr))
        .or_else(|| decode_sve_gather(word, addr))
        .or_else(|| decode_sve_ldff(word, addr))
}

/// Integer operations added by the SVE2 integer wave: predicated max/min/absolute-difference/
/// multiply/saturating-add/rounding-halving-add/unary and immediate shifts. Most of these are
/// FEAT_SVE forms that were previously unallocated here; `SRHADD`, `SQADD/UQADD` and
/// `SRI/SLI` are the FEAT_SVE2 additions.
///
/// The predicated binary and unary groups share the SVE1 `0x04` layout: bits 23:22 are the
/// element size, bits 21:16 select the operation, bits 15:13 distinguish the group from the SVE1
/// predicated arithmetic/logic encodings and bits 12:10 hold the three-bit Pg field. Predicated
/// shifts instead carry `tszh` in bits 23:22 and `tszl:imm3` in bits 9:5, exactly as the
/// architecture specifies, so their key mask excludes both fields.
/// `WHILERW/WHILEWR Pd.T, Xn, Xm`.
fn decode_sve2_while_ptr(word: u32, addr: u64) -> Option<Inst> {
    if (word & 0xFF00_FC00) != 0x2500_3000 {
        return None;
    }
    // The compare-with-immediate forms reuse bits 15:10 of this group and clear bit 21,
    // which WHILERW/WHILEWR always set. Requiring bit 21 keeps every compare relation out of
    // this decoder while still accepting the legal WHILERW/WHILEWR XZR operand (Rn = 31).
    if word & 0x0020_0000 == 0 {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::SveWhilePtr {
            pd: (word & 0xf) as Reg,
            rn: ((word >> 5) & 0x1f) as Reg,
            rm: ((word >> 16) & 0x1f) as Reg,
            size: SveSize::from_bits(bits(word, 23, 22)),
            rw: word & 0x10 != 0,
        },
    ))
}

/// Vector-base non-temporal loads and stores.
///
/// Bit 31 is set, bit 29 selects store, bit 30 selects the destination element size for loads
/// and bit 22 does so for stores, bits 24:23 are the memory size, bits 15:13 are 101 for an
/// unsigned load or 100 for a signed one (001 for stores), Rm is the unscaled scalar offset,
/// and Pg/Zn/Zt are in their usual positions.
fn decode_sve2_ldnt1_base(word: u32, addr: u64) -> Option<Inst> {
    let key = word & 0xFE20_0000;
    let store = word & 0x2000_0000 != 0;
    if key != 0x8400_0000 && key != 0xC400_0000 && key != 0xE400_0000 {
        return None;
    }
    // The loads have bit 22 clear: with it set the same shape is LD1R* (32-bit class) or a
    // 64-bit-offset gather.
    if !store && word & 0x0040_0000 != 0 {
        return None;
    }
    let op = bits(word, 15, 13);
    let (esize, signed) = if store {
        if op != 1 {
            return None;
        }
        (
            if word & 0x0040_0000 != 0 {
                SveSize::S
            } else {
                SveSize::D
            },
            false,
        )
    } else {
        let esize = if word & 0x4000_0000 != 0 {
            SveSize::D
        } else {
            SveSize::S
        };
        // 100 is signed, 101 is an unsigned 32-bit destination and 110 an unsigned 64-bit
        // destination: the U bit moves from bit 13 to bit 14 in the 64-bit class.
        let signed = match (op, esize) {
            (4, _) => true,
            (5, SveSize::S) | (6, SveSize::D) => false,
            _ => return None,
        };
        (esize, signed)
    };
    let msize = SveSize::from_bits(bits(word, 24, 23));
    if msize.log2_bytes() > esize.log2_bytes() || (signed && msize == esize) {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::SveLdnt1Base {
            zt: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            rm: ((word >> 16) & 0x1f) as Reg,
            msize,
            esize,
            store,
            signed,
        },
    ))
}

/// Reversed shift and reversed subtract forms: `SQSHLR`, `UQSHLR`, `SQRSHLR`,
/// `UQRSHLR`, `SRSHLR`, `URSHLR`, `SHSUBR`, `UHSUBR`, `SQSUBR` and `UQSUBR`.
///
/// They reuse the predicated shift layout with an extra bit 18 set, so the operation is in
/// bits 21:16 and the size, Pg, Zm and Zdn fields are unchanged.
fn decode_sve2_reversed(word: u32, addr: u64) -> Option<Inst> {
    let key = word & 0xFF3F_E000;
    let zdn = (word & 0x1f) as Reg;
    let pg = ((word >> 10) & 7) as Reg;
    let zm = ((word >> 5) & 0x1f) as Reg;
    let size = SveSize::from_bits(bits(word, 23, 22));
    let shift = match key {
        0x4406_8000 => Some(Sve2ShiftRegOp::Srshl),
        0x4407_8000 => Some(Sve2ShiftRegOp::Urshl),
        0x440C_8000 => Some(Sve2ShiftRegOp::Sqshl),
        0x440D_8000 => Some(Sve2ShiftRegOp::Uqshl),
        0x440E_8000 => Some(Sve2ShiftRegOp::Sqrshl),
        0x440F_8000 => Some(Sve2ShiftRegOp::Uqrshl),
        _ => None,
    };
    if let Some(op) = shift {
        return Some(make(
            word,
            addr,
            Op::Sve2PredShiftRev {
                zdn,
                pg,
                zm,
                size,
                op,
            },
        ));
    }
    let sub = match key {
        0x4416_8000 => Some(Sve2RevSubOp::Shsubr),
        0x4417_8000 => Some(Sve2RevSubOp::Uhsubr),
        0x441E_8000 => Some(Sve2RevSubOp::Sqsubr),
        0x441F_8000 => Some(Sve2RevSubOp::Uqsubr),
        _ => None,
    };
    sub.map(|op| {
        make(
            word,
            addr,
            Op::Sve2RevSub {
                zdn,
                pg,
                zm,
                size,
                op,
            },
        )
    })
}

/// Complex integer and CADD forms: `CADD/SQCADD`, `CMLA` (vector and indexed) and
/// `CDOT` (vector and indexed).
///
/// All of them put the rotation in bits 11:10. `CADD` rotates `Zm` from bits 9:5 and
/// has no `Zn`; `CMLA` vector keeps `Zm` at 20:16 and `Zn` at 9:5; the indexed forms
/// reuse the upper `Zm` bits as the index. `CDOT` accumulates an S/D element from a
/// B/H source.
fn decode_sve2_complex(word: u32, addr: u64) -> Option<Inst> {
    let key = word & 0xFF00_F000;
    let vector = word & 0xFF20_F000;
    let indexed = word & 0xFF20_F000;
    let size_bits = bits(word, 23, 22);
    let zdn = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;
    let rot = match bits(word, 11, 10) {
        0 => 0,
        1 => 90,
        2 => 180,
        _ => 270,
    };
    // Bits 21:17 are zero and bit 11 is set (`11011`); otherwise the shape is SBCLB/SBCLT.
    if key == 0x4500_D000 && (word & 0x003e_0800) == 0x0000_0800 {
        return Some(make(
            word,
            addr,
            Op::Sve2Cadd {
                zdn,
                zm: zn,
                size: SveSize::from_bits(size_bits),
                rot: if word & 0x400 != 0 { 270 } else { 90 },
                saturating: word & 0x0001_0000 != 0,
            },
        ));
    }
    if indexed == 0x4420_6000 || indexed == 0x4420_4000 {
        let cdot = indexed == 0x4420_4000;
        let (size, zm, index) = match size_bits {
            2 => (
                if cdot { SveSize::S } else { SveSize::H },
                ((word >> 16) & 7) as Reg,
                (((word >> 19) & 3) as u8),
            ),
            3 => (
                if cdot { SveSize::D } else { SveSize::S },
                ((word >> 16) & 0xf) as Reg,
                (((word >> 20) & 1) as u8),
            ),
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            if cdot {
                Op::Sve2Cdot {
                    zda: zdn,
                    zn,
                    zm,
                    size,
                    rot,
                    index: Some(index),
                }
            } else {
                Op::Sve2Cmla {
                    zdn,
                    zn,
                    zm,
                    size,
                    rot,
                    index: Some(index),
                }
            },
        ));
    }
    match vector {
        0x4400_2000 => Some(make(
            word,
            addr,
            Op::Sve2Cmla {
                zdn,
                zn,
                zm,
                size: SveSize::from_bits(size_bits),
                rot,
                index: None,
            },
        )),
        0x4400_1000 => {
            let size = match size_bits {
                2 => SveSize::S,
                3 => SveSize::D,
                _ => return None,
            };
            Some(make(
                word,
                addr,
                Op::Sve2Cdot {
                    zda: zdn,
                    zn,
                    zm,
                    size,
                    rot,
                    index: None,
                },
            ))
        }
        _ => None,
    }
}

/// The remaining widening and permute families from the SVE2 breadth wave:
/// `SADDWB/T`/`SSUBWB/T`/`UADDWB/T`/`USUBWB/T`, `SABALB/T`/`SABA`/`UABA`,
/// `SBCLB/T`, `PMUL`, `SMULH/UMULH`, `EORBT/EORTB`, `TBX`, constructive
/// `EXT` and `SPLICE`.
fn decode_sve2_wide_extra(word: u32, addr: u64) -> Option<Inst> {
    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;
    let size = SveSize::from_bits(bits(word, 23, 22));

    // SADDWB/T, SSUBWB/T, UADDWB/T, USUBWB/T. The destination width is H/S/D.
    if (word & 0xFF20_E000) == 0x4500_4000 && size != SveSize::B {
        return Some(make(
            word,
            addr,
            Op::Sve2WideWord {
                zd,
                zn,
                zm,
                size,
                top: word & 0x400 != 0,
                sub: word & 0x1000 != 0,
                unsigned: word & 0x800 != 0,
            },
        ));
    }
    // SABALB/T (long, accumulator) and SABA/UABA (same width, accumulator).
    if (word & 0xFF20_F000) == 0x4500_C000 && size != SveSize::B {
        return Some(make(
            word,
            addr,
            Op::Sve2AbsAcc {
                zda: zd,
                zn,
                zm,
                size,
                top: word & 0x400 != 0,
                long: true,
                unsigned: word & 0x800 != 0,
            },
        ));
    }
    if (word & 0xFF20_F800) == 0x4500_F800 {
        return Some(make(
            word,
            addr,
            Op::Sve2AbsAcc {
                zda: zd,
                zn,
                zm,
                size,
                top: false,
                long: false,
                unsigned: word & 0x400 != 0,
            },
        ));
    }
    // SBCLB/T: the standard size field is 10 for S and 11 for D.
    if (word & 0xFF00_F000) == 0x4500_D000 {
        let size = match size {
            SveSize::S => SveSize::S,
            SveSize::D => SveSize::D,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2Sbc {
                zda: zd,
                zn,
                zm,
                size,
                top: word & 0x400 != 0,
            },
        ));
    }
    // PMUL is byte-only.
    if (word & 0xFFE0_FC00) == 0x0420_6400 {
        return Some(make(word, addr, Op::Sve2Pmul { zd, zn, zm }));
    }
    // SMULH/UMULH: the high half of the full product.
    if let Some(unsigned) = match word & 0xFF20_FC00 {
        0x0420_6800 => Some(false),
        0x0420_6C00 => Some(true),
        _ => None,
    } {
        return Some(make(
            word,
            addr,
            Op::Sve2MulHigh {
                zd,
                zn,
                zm,
                size,
                unsigned,
            },
        ));
    }
    // EORBT/EORTB: bit 10 selects the odd destination elements.
    if (word & 0xFF00_F000) == 0x4500_9000 {
        return Some(make(
            word,
            addr,
            Op::Sve2EorBt {
                zd,
                zn,
                zm,
                size,
                top: word & 0x400 != 0,
            },
        ));
    }
    // TBX: one table register, out-of-range indexes preserve Zd. Bits 23:22 are the
    // element size, so the mask keeps them out of the match.
    if (word & 0xFF20_FC00) == 0x0520_2C00 {
        return Some(make(word, addr, Op::SveTbx { zd, zn, zm, size }));
    }
    // Constructive EXT: two consecutive source registers.
    if (word & 0xFFE0_E000) == 0x0560_0000 {
        let imm = ((bits(word, 20, 16) << 3) | bits(word, 12, 10)) as u16;
        return Some(make(
            word,
            addr,
            Op::SveExtConstruct {
                zd,
                zn: ((word >> 5) & 0x1f) as Reg,
                imm,
            },
        ));
    }
    // SPLICE: the destination is also the first source.
    if (word & 0xFF3F_E000) == 0x052C_8000 {
        return Some(make(
            word,
            addr,
            Op::SveSplice {
                zdn: zd,
                pg: ((word >> 10) & 7) as Reg,
                zm: ((word >> 5) & 0x1f) as Reg,
                size,
            },
        ));
    }
    None
}

/// Indexed widening multiply and multiply-accumulate long (FEAT_SVE2).
///
/// `SMLALB/T`, `SMLSLB/T`, `UMLALB/T`, `UMLSLB/T`, `SMULLB/T`, `UMULLB/T`,
/// `SQDMULLB/T`, `SQDMLALB/T` and `SQDMLSLB/T` by element share one layout: bits
/// 31:24 are `0x44`, bit 23 is set, bit 21 is set, bits 23:22 name the *destination*
/// width (`S` or `D`; `H` has no indexed widening form). The operation is in bits
/// 15:12 plus bit 10 (`B`/`T`), bit 11 is the low index bit, and the upper index bits
/// share the `Zm` field: bits 20:19 select a `Z0-Z7` halfword source, bit 20 selects
/// a `Z0-Z15` word source.
fn decode_sve2_wide_indexed(word: u32, addr: u64) -> Option<Inst> {
    if (word & 0xFFA0_0000) != 0x44A0_0000 {
        return None;
    }
    let size_bits = bits(word, 23, 22);
    let (size, zm, index) = match size_bits {
        2 => (
            SveSize::H,
            ((word >> 16) & 7) as Reg,
            ((((word >> 19) & 3) << 1) | ((word >> 11) & 1)) as u8,
        ),
        3 => (
            SveSize::S,
            ((word >> 16) & 0xf) as Reg,
            ((((word >> 20) & 1) << 1) | ((word >> 11) & 1)) as u8,
        ),
        _ => return None,
    };
    let op = match bits(word, 15, 12) {
        0b0010 => Sve2WideIndexedOp::Sqdmlal,
        0b0011 => Sve2WideIndexedOp::Sqdmlsl,
        0b1000 => Sve2WideIndexedOp::Smlal,
        0b1001 => Sve2WideIndexedOp::Umlal,
        0b1010 => Sve2WideIndexedOp::Smlsl,
        0b1011 => Sve2WideIndexedOp::Umlsl,
        0b1100 => Sve2WideIndexedOp::Smull,
        0b1101 => Sve2WideIndexedOp::Umull,
        0b1110 => Sve2WideIndexedOp::Sqdmull,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Sve2WideIndexed {
            zda: (word & 0x1f) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            zm,
            size,
            top: word & 0x400 != 0,
            index,
            op,
        },
    ))
}

/// Indexed integer multiply and multiply-accumulate: `MUL/MLA/MLS/SQDMULH/SQRDMULH/
/// SQRDMLAH/SQRDMLSH Zd.T, Zn.T, Zm.T[index]` (FEAT_SVE2).
///
/// The family is unpredicated and shares the `0x44` group with the indexed widening forms.
/// Bits 23:21 select the element width: `0x1`/`0x3` are `.H` (bit 22 is the high index
/// bit), `0x5` is `.S` and `0x7` is `.D`. The second source is `Z0-Z7` for
/// `.H`/`.S` and `Z0-Z15` for `.D`; bits 15:12 plus bits 11:10 select the operation.
fn decode_sve2_indexed_int(word: u32, addr: u64) -> Option<Inst> {
    if bits(word, 31, 24) != 0x44 {
        return None;
    }
    let (size, zm, index) = match bits(word, 23, 21) {
        0b001 | 0b011 => (
            SveSize::H,
            bits(word, 18, 16) as Reg,
            ((bits(word, 22, 22) << 2) | bits(word, 20, 19)) as u8,
        ),
        0b101 => (
            SveSize::S,
            bits(word, 18, 16) as Reg,
            bits(word, 20, 19) as u8,
        ),
        0b111 => (
            SveSize::D,
            bits(word, 19, 16) as Reg,
            bits(word, 20, 20) as u8,
        ),
        _ => return None,
    };
    let op = match (bits(word, 15, 12), bits(word, 11, 11), bits(word, 10, 10)) {
        (0b0000, 1, 0) => Sve2IndexedIntOp::Mla,
        (0b0000, 1, 1) => Sve2IndexedIntOp::Mls,
        (0b0001, 0, 0) => Sve2IndexedIntOp::Sqrdmlah,
        (0b0001, 0, 1) => Sve2IndexedIntOp::Sqrdmlsh,
        (0b1111, 1, 0) => Sve2IndexedIntOp::Mul,
        (0b1111, 0, 0) => Sve2IndexedIntOp::Sqdmulh,
        (0b1111, 0, 1) => Sve2IndexedIntOp::Sqrdmulh,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Sve2IndexedInt {
            zdn: (word & 0x1f) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            zm,
            size,
            index,
            op,
        },
    ))
}

/// `SQRDCMLAH` (vectors and indexed): saturating rounding doubling complex multiply-add
/// high.
///
/// The vector form keeps bit 21 clear and `Zm` in bits 20:16; the indexed forms set
/// bits 23:21 to `101` (`.H`, `Zm` in 18:16 and a two-bit index in 20:19) or
/// `111` (`.S`, `Zm` in 19:16 and a one-bit index in bit 20). Bits 11:10 are the
/// rotation.
fn decode_sve2_sqrdcmlah(word: u32, addr: u64) -> Option<Inst> {
    let rot = match bits(word, 11, 10) {
        0 => 0,
        1 => 90,
        2 => 180,
        _ => 270,
    };
    let zdn = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    if (word & 0xFF20_F000) == 0x4400_3000 {
        return Some(make(
            word,
            addr,
            Op::Sve2Sqrdcmlah {
                zda: zdn,
                zn,
                zm: ((word >> 16) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                rot,
                index: None,
            },
        ));
    }
    let (size, zm, index) = match word & 0xFFE0_F000 {
        0x44A0_7000 => (
            SveSize::H,
            ((word >> 16) & 7) as Reg,
            ((word >> 19) & 3) as u8,
        ),
        0x44E0_7000 => (
            SveSize::S,
            ((word >> 16) & 0xf) as Reg,
            ((word >> 20) & 1) as u8,
        ),
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Sve2Sqrdcmlah {
            zda: zdn,
            zn,
            zm,
            size,
            rot,
            index: Some(index),
        },
    ))
}

/// `SMMLA/UMMLA/USMMLA Zda.S, Zn.B, Zm.B` (FEAT_I8MM).
fn decode_sve2_matmul(word: u32, addr: u64) -> Option<Inst> {
    let op = match word & 0xFFE0_FC00 {
        0x4500_9800 => Sve2MatMulOp::Smmla,
        0x4580_9800 => Sve2MatMulOp::Usmmla,
        0x45C0_9800 => Sve2MatMulOp::Ummla,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Sve2MatMul {
            zda: (word & 0x1f) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            zm: ((word >> 16) & 0x1f) as Reg,
            op,
        },
    ))
}

fn decode_sve2(word: u32, addr: u64) -> Option<Inst> {
    if let Some(inst) = decode_sve2_div(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_indexed_int(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_sqrdcmlah(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_matmul(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve_dot(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_match_hist_compact(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_while_ptr(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_ldnt1_base(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_reversed(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_complex(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_wide_extra(word, addr) {
        return Some(inst);
    }
    if let Some(inst) = decode_sve2_wide_indexed(word, addr) {
        return Some(inst);
    }
    let key = word & 0xFF3F_E000;
    let zdn = (word & 0x1f) as Reg;
    let zm = ((word >> 5) & 0x1f) as Reg;
    let pg = ((word >> 10) & 7) as Reg;
    let size = SveSize::from_bits(bits(word, 23, 22));

    let binary = match key {
        0x0408_0000 => Sve2IntOp::Smax,
        0x040A_0000 => Sve2IntOp::Smin,
        0x0409_0000 => Sve2IntOp::Umax,
        0x040B_0000 => Sve2IntOp::Umin,
        0x0410_0000 => Sve2IntOp::Mul,
        0x040C_0000 => Sve2IntOp::Sabd,
        0x040D_0000 => Sve2IntOp::Uabd,
        0x4410_8000 => Sve2IntOp::Shadd,
        0x4411_8000 => Sve2IntOp::Uhadd,
        0x4412_8000 => Sve2IntOp::Shsub,
        0x4413_8000 => Sve2IntOp::Uhsub,
        0x4414_8000 => Sve2IntOp::Srhadd,
        0x4415_8000 => Sve2IntOp::Urhadd,
        _ => {
            if let Some(op) = decode_sve2_saturating(key, word, addr, zdn, pg, zm, size) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_unary(key, word, addr, zdn, pg, size) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_pred_shift(word, addr, zdn, pg) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_shift(word, addr) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_shift_reg(word, addr) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_mulh(word, addr) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_compare(word, addr) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_compare_imm(word, addr) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_minmax_imm(word, addr) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_mla(word, addr) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_long(word, addr) {
                return Some(op);
            }
            if let Some(op) = decode_sve2_extend(word, addr) {
                return Some(op);
            }
            return decode_sve_tbl(word, addr);
        }
    };
    Some(make(
        word,
        addr,
        Op::Sve2PredBinary {
            zdn,
            pg,
            zm,
            size,
            op: binary,
        },
    ))
}

/// `SDIV/UDIV Zdn.T, Pg/M, Zdn.T, Zm.T` (FEAT_SVE2).
///
/// The two share the key `0x0414_0000` and differ in bit 16; only `.S` and `.D` are
/// architecturally allocated (a `size` of `.B` or `.H` is UNDEFINED and stays unallocated).
fn decode_sve2_div(word: u32, addr: u64) -> Option<Inst> {
    // The predicate is in 12:10, so the key must leave those bits out: only 15:13 belong to
    // the opcode (`000` here) and bit 16 selects the unsigned form.
    let unsigned = match word & 0xFF3F_E000 {
        0x0414_0000 => false,
        0x0415_0000 => true,
        _ => return None,
    };
    let size = SveSize::from_bits(bits(word, 23, 22));
    if !matches!(size, SveSize::S | SveSize::D) {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::Sve2Div {
            zdn: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            zm: ((word >> 5) & 0x1f) as Reg,
            size,
            unsigned,
        },
    ))
}

/// `MATCH/NMATCH`, `HISTCNT`, `HISTSEG` and `COMPACT`.
///
/// MATCH and HISTSEG live in the `0x45` group with bit 23 clear; HISTCNT sets bit 23 and
/// uses bit 22 as the S/D selector, while MATCH uses bit 22 as the B/H selector and
/// HISTSEG requires it clear. COMPACT is in the `0x05` group with bit 23 set, bits 21:16
/// fixed to `100001` and bits 15:10 fixed to `100011`.
fn decode_sve2_match_hist_compact(word: u32, addr: u64) -> Option<Inst> {
    let pg3 = ((word >> 10) & 7) as Reg;
    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;

    // MATCH/NMATCH: 0x4520_8000 with bit 4 selecting the negated form.
    match word & 0xFFA0_E010 {
        0x4520_8000 | 0x4520_8010 => {
            return Some(make(
                word,
                addr,
                Op::SveMatch {
                    pd: (word & 0xf) as Reg,
                    pg: pg3,
                    zn,
                    zm,
                    size: SveSize::from_bits(bits(word, 23, 22)),
                    negate: word & 0x10 != 0,
                },
            ));
        }
        _ => {}
    }
    // HISTCNT: bit 23 set, bits 15:13 = 110 and bit 22 selecting .S or .D.
    if (word & 0xFFA0_E000) == 0x45A0_C000 {
        return Some(make(
            word,
            addr,
            Op::SveHistcnt {
                zd,
                pg: pg3,
                zn,
                zm,
                size: if word & 0x0040_0000 != 0 {
                    SveSize::D
                } else {
                    SveSize::S
                },
            },
        ));
    }
    // HISTSEG: unpredicated, .B only, bits 15:10 = 101000.
    if (word & 0xFFA0_FC00) == 0x4520_A000 {
        return Some(make(word, addr, Op::SveHistseg { zd, zn, zm }));
    }
    // COMPACT: bit 23 selects the class, so the same three-bit size field spells .B/.H for
    // FEAT_SVE2p2 (bit 23 clear) and .S/.D for FEAT_SVE. All four widths share the same
    // packing semantics.
    if (word & 0xFF3F_E000) == 0x0521_8000 {
        let size = SveSize::from_bits(bits(word, 23, 22));
        return Some(make(
            word,
            addr,
            Op::SveCompact {
                zd,
                pg: pg3,
                zn,
                size,
            },
        ));
    }
    None
}

/// `SDOT/UDOT/SUDOT/USDOT`: four-way dot products, vector and indexed.
///
/// The family lives in the `0x44` group with bit 23 set. Bits 23:21 select the shape:
/// `100`/`110` are the unpredicated vector forms accumulating into `.S` (from `.B`
/// elements) resp. `.D` (from `.H` elements), and `101`/`111` are the indexed forms.
/// The indexed forms reuse the `Zm` bits for a group index above a narrowed register field
/// (`Z0-Z7` for `.S`, `Z0-Z15` for `.D`). Bits 12:10 carry the sign combination: `000`
/// signed, `100` unsigned, `110` unsigned-by-signed (`USDOT`) and `111`
/// signed-by-unsigned (`SUDOT`); the mixed forms exist only for `.S` and only indexed.
/// Bits 15:13 are fixed zero.
fn decode_sve_dot(word: u32, addr: u64) -> Option<Inst> {
    if bits(word, 31, 24) != 0x44 || bits(word, 15, 13) != 0 {
        return None;
    }
    let (size, indexed) = match bits(word, 23, 21) {
        0b100 => (SveSize::S, false),
        0b110 => (SveSize::D, false),
        0b101 => (SveSize::S, true),
        0b111 => (SveSize::D, true),
        _ => return None,
    };
    let kind = match (indexed, bits(word, 12, 10)) {
        (_, 0b000) => SveDotKind::Signed,
        (_, 0b001) => SveDotKind::Unsigned,
        (true, 0b110) if size == SveSize::S => SveDotKind::UnsignedBySigned,
        (true, 0b111) if size == SveSize::S => SveDotKind::SignedByUnsigned,
        _ => return None,
    };
    let (zm, index) = if !indexed {
        (bits(word, 20, 16) as Reg, None)
    } else if size == SveSize::S {
        (bits(word, 18, 16) as Reg, Some(bits(word, 20, 19) as u8))
    } else {
        (bits(word, 19, 16) as Reg, Some(bits(word, 20, 20) as u8))
    };
    Some(make(
        word,
        addr,
        Op::SveDot {
            zda: (word & 0x1f) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            zm,
            size,
            kind,
            index,
        },
    ))
}

/// `SQADD/UQADD/SQSUB/UQSUB Zdn.T, Pg/M, Zdn.T, Zm.T`.
fn decode_sve2_saturating(
    key: u32,
    word: u32,
    addr: u64,
    zdn: Reg,
    pg: Reg,
    zm: Reg,
    size: SveSize,
) -> Option<Inst> {
    // SUQADD/USQADD are the mixed-signedness accumulate forms of the same group.
    if key == 0x441C_8000 || key == 0x441D_8000 {
        return Some(make(
            word,
            addr,
            Op::Sve2PredSatAcc {
                zdn,
                pg,
                zm,
                size,
                unsigned: key == 0x441D_8000,
            },
        ));
    }
    let (unsigned, sub) = match key {
        0x4418_8000 => (false, false),
        0x4419_8000 => (true, false),
        0x441A_8000 => (false, true),
        0x441B_8000 => (true, true),
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Sve2PredSat {
            zdn,
            pg,
            zm,
            size,
            unsigned,
            sub,
        },
    ))
}

/// `ABS/NEG Zdn.T, Pg/M, Zn.T`.
fn decode_sve2_unary(
    key: u32,
    word: u32,
    addr: u64,
    zdn: Reg,
    pg: Reg,
    size: SveSize,
) -> Option<Inst> {
    let op = match key {
        0x0416_A000 => Sve2UnaryOp::Abs,
        0x0417_A000 => Sve2UnaryOp::Neg,
        0x0418_A000 => Sve2UnaryOp::Cls,
        0x0419_A000 => Sve2UnaryOp::Clz,
        0x041B_A000 => Sve2UnaryOp::Cnot,
        0x041E_A000 => Sve2UnaryOp::Not,
        0x4408_A000 => Sve2UnaryOp::Sqabs,
        0x4409_A000 => Sve2UnaryOp::Sqneg,
        0x4400_A000 => Sve2UnaryOp::Urecpe,
        0x4401_A000 => Sve2UnaryOp::Ursqrte,
        _ => return None,
    };
    if matches!(op, Sve2UnaryOp::Urecpe | Sve2UnaryOp::Ursqrte) && size != SveSize::S {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::Sve2PredUnary {
            zdn,
            pg,
            zn: ((word >> 5) & 0x1f) as Reg,
            size,
            op,
            merging: true,
        },
    ))
}

/// Decode the architectural `tsize` field into an element size.
///
/// `tsize` is a one-hot-ish 4-bit code: 0001 selects B, 001x H, 01xx S and 1xxx D. Zero is
/// reserved. The same encoding is used by every shift-by-immediate form.
fn decode_sve2_tsize(tsize: u32) -> Option<(SveSize, u32)> {
    match tsize {
        1 => Some((SveSize::B, 8)),
        2..=3 => Some((SveSize::H, 16)),
        4..=7 => Some((SveSize::S, 32)),
        8..=15 => Some((SveSize::D, 64)),
        _ => None,
    }
}

/// `LSL/LSR/ASR Zdn.T, Pg/M, Zdn.T, #shift`.
///
/// `tszh` is in bits 23:22 and `tszl:imm3` in bits 9:5; the 7-bit concatenation encodes the
/// shift as `2*esize - shift` for the right shifts and `esize + shift` for the left shift.
fn decode_sve2_pred_shift(word: u32, addr: u64, zdn: Reg, pg: Reg) -> Option<Inst> {
    let key = word & 0xFF3F_E000;
    // SRSHR reuses the predicated shift layout with opc = 001100 and the same rounded
    // right-shift encoding (2 * esize - shift), but has no LSL/LSR sibling.
    if key == 0x040C_8000 || key == 0x040D_8000 {
        let unsigned = key == 0x040D_8000;
        let tsize = (bits(word, 23, 22) << 2) | bits(word, 9, 8);
        let (size, esize) = decode_sve2_tsize(tsize)?;
        let encoded = (bits(word, 23, 22) << 5) | bits(word, 9, 5);
        let kind = if unsigned {
            Sve2ShiftKind::Lsr
        } else {
            Sve2ShiftKind::Asr
        };
        let shift = shift_from_encoded(kind, esize, encoded)?;
        if unsigned {
            return Some(make(
                word,
                addr,
                Op::Sve2PredShiftRoundU {
                    zdn,
                    pg,
                    size,
                    shift,
                },
            ));
        }
        return Some(make(
            word,
            addr,
            Op::Sve2PredShiftRound {
                zdn,
                pg,
                size,
                shift,
            },
        ));
    }
    // SQSHL/UQSHL/SQSHLU by immediate reuse the same tsz:imm3 encoding as LSL.
    if let Some(op) = match key {
        0x0406_8000 => Some(Sve2SatShiftImmOp::Sqshl),
        0x0407_8000 => Some(Sve2SatShiftImmOp::Uqshl),
        0x040F_8000 => Some(Sve2SatShiftImmOp::Sqshlu),
        _ => None,
    } {
        let tsize = (bits(word, 23, 22) << 2) | bits(word, 9, 8);
        let (size, esize) = decode_sve2_tsize(tsize)?;
        let encoded = (bits(word, 23, 22) << 5) | bits(word, 9, 5);
        let shift = shift_from_encoded(Sve2ShiftKind::Lsl, esize, encoded)?;
        return Some(make(
            word,
            addr,
            Op::Sve2PredShiftSatImm {
                zdn,
                pg,
                size,
                shift,
                op,
            },
        ));
    }
    let kind = match key {
        0x0400_8000 => Sve2ShiftKind::Asr,
        0x0401_8000 => Sve2ShiftKind::Lsr,
        0x0403_8000 => Sve2ShiftKind::Lsl,
        _ => return None,
    };
    let tsize = (bits(word, 23, 22) << 2) | bits(word, 9, 8);
    let (size, esize) = decode_sve2_tsize(tsize)?;
    let encoded = (bits(word, 23, 22) << 5) | bits(word, 9, 5);
    let shift = shift_from_encoded(kind, esize, encoded)?;
    Some(make(
        word,
        addr,
        Op::Sve2PredShift {
            zdn,
            pg,
            size,
            shift,
            kind,
        },
    ))
}

/// `LSL/LSR/ASR Zd.T, Zn.T, #shift` and `SRI/SLI Zd.T, Zn.T, #shift`.
///
/// The unpredicated forms place `tszh` in bits 23:22 and `tszl:imm3` in bits 20:16; SRI/SLI
/// use the same field layout with the `0x45` prefix and bits 15:10 selecting the insert side.
fn decode_sve2_shift(word: u32, addr: u64) -> Option<Inst> {
    let key = word & 0xFF20_FC00;
    let kind = match key {
        0x0420_9000 => Some(Sve2ShiftKind::Asr),
        0x0420_9400 => Some(Sve2ShiftKind::Lsr),
        0x0420_9C00 => Some(Sve2ShiftKind::Lsl),
        _ => None,
    };
    let insert = match key {
        0x4500_F000 => Some(false),
        0x4500_F400 => Some(true),
        _ => None,
    };
    let round_acc = key == 0x4500_E800;
    let acc = match key {
        0x4500_E000 => Some((false, false)),
        0x4500_E400 => Some((true, false)),
        0x4500_EC00 => Some((true, true)),
        _ => None,
    };
    if kind.is_none() && insert.is_none() && !round_acc && acc.is_none() {
        return None;
    }
    let tsize = (bits(word, 23, 22) << 2) | bits(word, 20, 19);
    let (size, esize) = decode_sve2_tsize(tsize)?;
    let encoded = (bits(word, 23, 22) << 5) | bits(word, 20, 16);
    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    if round_acc {
        // SRSRA is the accumulating rounding form: Zda and Zn are independent registers and
        // the shift encoding is the same rounded right shift as ASR/LSR.
        let shift = shift_from_encoded(Sve2ShiftKind::Asr, esize, encoded)?;
        return Some(make(
            word,
            addr,
            Op::Sve2ShiftRoundAcc {
                zda: zd,
                zn,
                size,
                shift,
            },
        ));
    }
    if let Some((unsigned, rounding)) = acc {
        let kind = if unsigned {
            Sve2ShiftKind::Lsr
        } else {
            Sve2ShiftKind::Asr
        };
        let shift = shift_from_encoded(kind, esize, encoded)?;
        return Some(make(
            word,
            addr,
            Op::Sve2ShiftAcc {
                zda: zd,
                zn,
                size,
                shift,
                rounding,
                unsigned,
            },
        ));
    }
    if let Some(left) = insert {
        // SRI shifts right, SLI shifts left; both use the same encoded field.
        let insert_kind = if left {
            Sve2ShiftKind::Lsl
        } else {
            Sve2ShiftKind::Lsr
        };
        let shift = shift_from_encoded(insert_kind, esize, encoded)?;
        return Some(make(
            word,
            addr,
            Op::Sve2ShiftInsert {
                zd,
                zn,
                size,
                shift,
                left,
            },
        ));
    }
    let kind = kind?;
    let shift = shift_from_encoded(kind, esize, encoded)?;
    Some(make(
        word,
        addr,
        Op::Sve2ShiftImm {
            zd,
            zn,
            size,
            shift,
            kind,
        },
    ))
}

/// `ASR/LSR/LSL Zdn.T, Pg/M, Zdn.T, Zm.T`: shift by a vector.
///
/// The SVE2 register-shift forms reuse the predicated `0x04` layout with the size field in bits
/// 23:22, Pg in 12:10 and Zm in 9:5; the operation is selected by bits 21:16.
fn decode_sve2_shift_reg(word: u32, addr: u64) -> Option<Inst> {
    // The FEAT_SVE2 rounding/saturating shifts live in the same 0x44 layout.
    if let Some(op) = match word & 0xFF3F_E000 {
        0x4402_8000 => Some(Sve2ShiftRegOp::Srshl),
        0x4403_8000 => Some(Sve2ShiftRegOp::Urshl),
        0x4408_8000 => Some(Sve2ShiftRegOp::Sqshl),
        0x4409_8000 => Some(Sve2ShiftRegOp::Uqshl),
        0x440A_8000 => Some(Sve2ShiftRegOp::Sqrshl),
        0x440B_8000 => Some(Sve2ShiftRegOp::Uqrshl),
        _ => None,
    } {
        return Some(make(
            word,
            addr,
            Op::Sve2PredShiftSatReg {
                zdn: (word & 0x1f) as Reg,
                pg: ((word >> 10) & 7) as Reg,
                zm: ((word >> 5) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
                op,
            },
        ));
    }
    let kind = match word & 0xFF3F_E000 {
        0x0410_8000 => Sve2ShiftKind::Asr,
        0x0411_8000 => Sve2ShiftKind::Lsr,
        0x0413_8000 => Sve2ShiftKind::Lsl,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Sve2PredShiftReg {
            zdn: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            zm: ((word >> 5) & 0x1f) as Reg,
            size: SveSize::from_bits(bits(word, 23, 22)),
            kind,
        },
    ))
}

/// `SQDMULH/SQRDMULH Zd.T, Zn.T, Zm.T`.
///
/// These are unpredicated: the source registers are in bits 9:5 (Zn) and 20:16 (Zm), bit 21 is
/// fixed and bit 10 selects the rounding form.
fn decode_sve2_mulh(word: u32, addr: u64) -> Option<Inst> {
    // MUL Zd.T, Zn.T, Zm.T: the unpredicated FEAT_SVE2 multiply shares the layout with the
    // high-half forms but has bit 10 clear and the 0x20 opcode.
    if (word & 0xFF20_FC00) == 0x0420_6000 {
        return Some(make(
            word,
            addr,
            Op::Sve2MulVec {
                zd: (word & 0x1f) as Reg,
                zn: ((word >> 5) & 0x1f) as Reg,
                zm: ((word >> 16) & 0x1f) as Reg,
                size: SveSize::from_bits(bits(word, 23, 22)),
            },
        ));
    }
    let rounding = match word & 0xFF20_FC00 {
        0x0420_7000 => false,
        0x0420_7400 => true,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Sve2MulH {
            zd: (word & 0x1f) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            zm: ((word >> 16) & 0x1f) as Reg,
            size: SveSize::from_bits(bits(word, 23, 22)),
            rounding,
        },
    ))
}

/// `CMPEQ/CMPGT/CMPGE Pd.T, Pg/Z, Zn.T, Zm.T`.
///
/// The destination is a predicate (four-bit Pd at 3:0) and the governing predicate is three bits
/// (P0-P7). Bits 15:13 select the operation and bit 4 is the GT/GE discriminator, so the key
/// mask keeps those bits and clears the size, Zm (20:16), Pg, Zn (9:5) and Pd fields.
fn decode_sve2_compare(word: u32, addr: u64) -> Option<Inst> {
    // CMPEQ/CMPNE share the 0x2400_A000 key and differ in bit 4; CMPGT/CMPGE share
    // 0x2400_8000. CMPLT/CMPLE have no register encoding of their own (the assembler emits
    // CMPGT/CMPGE with the sources swapped, which decodes to the equivalent operation).
    let kind = match word & 0xFF20_E010 {
        0x2400_A000 => SveCmpKind::Eq,
        0x2400_A010 => SveCmpKind::Ne,
        0x2400_8010 => SveCmpKind::Gt,
        0x2400_8000 => SveCmpKind::Ge,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SveCmp {
            pd: (word & 0xf) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            zm: ((word >> 16) & 0x1f) as Reg,
            size: SveSize::from_bits(bits(word, 23, 22)),
            kind,
        },
    ))
}

/// `TBL Zd.T, {Zn.T[, Zn+1.T]}, Zm.T`.
///
/// The single-register form is FEAT_SVE; the two-register table is FEAT_SVE2. Bits 13:11 carry
/// the register-list shape (single 110, two 101), so the key includes them; SVE has no TBX.
fn decode_sve_tbl(word: u32, addr: u64) -> Option<Inst> {
    let count = match word & 0xFF20_FC00 {
        0x0520_3000 => 1,
        0x0520_2800 => 2,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SveTbl {
            zd: (word & 0x1f) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            zm: ((word >> 16) & 0x1f) as Reg,
            size: SveSize::from_bits(bits(word, 23, 22)),
            count,
        },
    ))
}

/// `CMPEQ/CMPNE/CMPGT/CMPGE/CMPLT/CMPLE Pd.T, Pg/Z, Zn.T, #imm5`.
///
/// The compare-with-immediate encoding lives in the `0x25` group. Bits 15:13 select the relation
/// (`000` GE/GT, `001` LT/LE, `100` EQ/NE) and bit 4 selects the strict form, so all six
/// conditions have their own encoding; the signed 5-bit immediate sits in bits 20:16, which makes
/// the compare-with-zero form simply the immediate zero. Bit 21 must be clear: the same field
/// space holds `CNTP` when it is set.
fn decode_sve2_compare_imm(word: u32, addr: u64) -> Option<Inst> {
    let kind = match word & 0xFF20_E010 {
        0x2500_0000 => SveCmpKind::Ge,
        0x2500_0010 => SveCmpKind::Gt,
        0x2500_2000 => SveCmpKind::Lt,
        0x2500_2010 => SveCmpKind::Le,
        0x2500_8000 => SveCmpKind::Eq,
        0x2500_8010 => SveCmpKind::Ne,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::SveCmpImm {
            pd: (word & 0xf) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            imm: sx(bits(word, 20, 16), 5) as i8,
            size: SveSize::from_bits(bits(word, 23, 22)),
            kind,
        },
    ))
}

/// `SMAX/SMIN/UMAX/UMIN Zdn.T, Zdn.T, #imm8`: the unpredicated min/max immediate forms.
///
/// The family sits in the `0x2528_C000` group: bits 21:16 select the operation, bits 12:5 hold
/// the 8-bit immediate and bits 4:0 are the single vector operand (which is also the
/// destination).
fn decode_sve2_minmax_imm(word: u32, addr: u64) -> Option<Inst> {
    let op = match word & 0xFF3F_E000 {
        0x2528_C000 => Sve2MinMaxOp::Smax,
        0x2529_C000 => Sve2MinMaxOp::Umax,
        0x252A_C000 => Sve2MinMaxOp::Smin,
        0x252B_C000 => Sve2MinMaxOp::Umin,
        _ => return None,
    };
    Some(make(
        word,
        addr,
        Op::Sve2MinMaxImm {
            zdn: (word & 0x1f) as Reg,
            imm: bits(word, 12, 5) as u8,
            size: SveSize::from_bits(bits(word, 23, 22)),
            op,
        },
    ))
}

/// `MLA/MLS Zdn.T, Pg/M, Zn.T, Zm.T` and `MAD Zdn.T, Pg/M, Zm.T, Za.T`.
///
/// All three share the SVE1 predicated layout: size in 23:22, Pg in 12:10, the second vector
/// source in 9:5 and the third in 20:16. MAD (which reads two independent sources) has bits
/// 15:13 = `110`; MLA and MLS use `010`/`011` and are distinguished by bit 13.
fn decode_sve2_mla(word: u32, addr: u64) -> Option<Inst> {
    let zdn = (word & 0x1f) as Reg;
    let pg = ((word >> 10) & 7) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;
    let size = SveSize::from_bits(bits(word, 23, 22));
    match word & 0xFF20_E000 {
        0x0400_4000 => Some(make(
            word,
            addr,
            Op::Sve2Mla {
                zdn,
                pg,
                zn,
                zm,
                size,
                sub: false,
            },
        )),
        0x0400_6000 => Some(make(
            word,
            addr,
            Op::Sve2Mla {
                zdn,
                pg,
                zn,
                zm,
                size,
                sub: true,
            },
        )),
        0x0400_C000 => Some(make(
            word,
            addr,
            Op::Sve2Mad {
                zdn,
                pg,
                zm,
                za: zn,
                size,
            },
        )),
        _ => None,
    }
}

/// The SVE2 long families: widening arithmetic/multiplies, shift-left-long, shift-right-narrow
/// and the saturating narrowing extracts.
///
/// All of them live in the `0x45` group (the widening *accumulating* `SQDMLAL/SQDMLSL` are in
/// `0x44`). Their `size` field is the *destination* element size and the other operand is half
/// as wide, so a `size` of B (widening) or D (narrowing) is unallocated. `B`/`T` is bit 10.
///
/// The shift-bearing forms encode `tsz:imm3` across bits 23:16: for the shift-left-long family it
/// is `esize_src + shift`, and for the narrowing family `2 * esize_src - shift`; both leave the
/// value outside the ranges used by the plain widening forms, which keep bits 21:16 zero.
fn decode_sve2_long(word: u32, addr: u64) -> Option<Inst> {
    let zd = (word & 0x1f) as Reg;
    let zn = ((word >> 5) & 0x1f) as Reg;
    let zm = ((word >> 16) & 0x1f) as Reg;
    let size_bits = bits(word, 23, 22);
    let top = word & 0x400 != 0;
    let field = bits(word, 23, 16);

    // Widening: destination elements twice as wide as the sources, bits 21:16 hold Zm.
    if let Some(op) = match word & 0xFF20_F800 {
        0x4500_0000 => Some(Sve2WideOp::Saddl),
        0x4500_0800 => Some(Sve2WideOp::Uaddl),
        0x4500_1000 => Some(Sve2WideOp::Ssubl),
        0x4500_1800 => Some(Sve2WideOp::Usubl),
        0x4500_3000 => Some(Sve2WideOp::Sabdl),
        0x4500_3800 => Some(Sve2WideOp::Uabdl),
        0x4500_6000 => Some(Sve2WideOp::Sqdmull),
        0x4500_7000 => Some(Sve2WideOp::Smull),
        0x4500_7800 => Some(Sve2WideOp::Umull),
        0x4500_8000 => Some(Sve2WideOp::SaddlBt),
        0x4500_8800 if word & 0x400 != 0 => Some(Sve2WideOp::SsublTb),
        0x4500_8800 => Some(Sve2WideOp::SsublBt),
        _ => None,
    } {
        // The widening forms name the destination width in `size`, so B is unallocated.
        let source = match size_bits {
            1 => SveSize::B,
            2 => SveSize::H,
            3 => SveSize::S,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2Wide {
                zd,
                zn,
                zm,
                size: source,
                top,
                op,
            },
        ));
    }
    // Saturating widening accumulate: destination is also the accumulator.
    if let Some(sub) = match word & 0xFF20_F800 {
        0x4400_6000 => Some(false),
        0x4400_6800 => Some(true),
        _ => None,
    } {
        let source = match size_bits {
            1 => SveSize::B,
            2 => SveSize::H,
            3 => SveSize::S,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2WideAcc {
                zdn: zd,
                zn,
                zm,
                size: source,
                top,
                sub,
            },
        ));
    }
    // Widening multiply-accumulate long (SMLALB/T, UMLALB/T, SMLSLB/T, UMLSLB/T) and the
    // mixed saturating-doubling pair (SQDMLALBT/SQDMLSLBT). The six bits at 15:10 select the
    // operation, with bit 12 = subtract, bit 11 = unsigned and bit 10 = top for the plain
    // forms; the BT pair uses its own two encodings because it takes bottom x top.
    if let Some(op) = match word & 0xFF20_FC00 {
        0x4400_4000 => Some(Sve2WideMlaOp::Smlal),
        0x4400_4400 => Some(Sve2WideMlaOp::Smlal),
        0x4400_4800 => Some(Sve2WideMlaOp::Umlal),
        0x4400_4C00 => Some(Sve2WideMlaOp::Umlal),
        0x4400_5000 => Some(Sve2WideMlaOp::Smlsl),
        0x4400_5400 => Some(Sve2WideMlaOp::Smlsl),
        0x4400_5800 => Some(Sve2WideMlaOp::Umlsl),
        0x4400_5C00 => Some(Sve2WideMlaOp::Umlsl),
        0x4400_0800 => Some(Sve2WideMlaOp::SqdmlalBt),
        0x4400_0C00 => Some(Sve2WideMlaOp::SqdmlslBt),
        _ => None,
    } {
        let source = match size_bits {
            1 => SveSize::B,
            2 => SveSize::H,
            3 => SveSize::S,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2WideMla {
                zda: zd,
                zn,
                zm,
                size: source,
                // Bit 10 is the half selector for the plain forms; for the BT pair it is the
                // add/subtract selector and the operands are always bottom x top.
                top: !op.is_mixed() && word & 0x400 != 0,
                op,
            },
        ));
    }
    // Polynomial multiply long: PMULLB/T. Only the halfword-from-byte and doubleword-from-word
    // sizes exist as FEAT_SVE2; `size` reads 01 for the former and 1x for the latter (the
    // 10 encoding is the 128-bit FEAT_SVE_PMULL128 class, which is not implemented).
    if let Some(top) = match word & 0xFF20_FC00 {
        0x4500_6800 => Some(false),
        0x4500_6C00 => Some(true),
        _ => None,
    } {
        let source = match size_bits {
            1 => SveSize::B,
            3 => SveSize::S,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2Pmull {
                zd,
                zn,
                zm,
                size: source,
                top,
            },
        ));
    }
    // Narrowing high-half add/subtract: ADDHNB/T, RADDHNB/T, SUBHNB/T, RSUBHNB/T.
    // Bit 12 selects subtraction, bit 11 the rounding form and bit 10 the top half; the
    // destination element is half as wide as the sources.
    if (word & 0xFF20_E000) == 0x4520_6000 {
        let op = match bits(word, 12, 11) {
            0 => Sve2AddhnOp::Add,
            1 => Sve2AddhnOp::Radd,
            2 => Sve2AddhnOp::Sub,
            _ => Sve2AddhnOp::Rsub,
        };
        let size = match size_bits {
            1 => SveSize::B,
            2 => SveSize::H,
            3 => SveSize::S,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2Addhn {
                zd,
                zn,
                zm,
                size,
                top,
                op,
            },
        ));
    }
    // Shift left long: SSHLLB/T, USHLLB/T. The 8-bit `tsz` field is `esize_src + shift`.
    if let Some(unsigned) = match word & 0xFF00_F800 {
        0x4500_A000 => Some(false),
        0x4500_A800 => Some(true),
        _ => None,
    } {
        let (size, base) = match field {
            8..=15 => (SveSize::B, 8u32),
            16..=31 => (SveSize::H, 16),
            64..=95 => (SveSize::S, 64),
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2ShiftLong {
                zd,
                zn,
                size,
                top,
                shift: (field - base) as u8,
                unsigned,
            },
        ));
    }
    // Shift right narrow. The 8-bit `tsz` field names both the source width and the shift:
    // 40..47 is B from H with shift 48 - tsz, 48..63 is H from S with 64 - tsz and 96..127 is
    // S from D with 128 - tsz.
    let narrow_op = match word & 0xFF00_F800 {
        0x4500_0000 => Some(Sve2NarrowOp::Sqshrun),
        0x4500_0800 => Some(Sve2NarrowOp::Sqrshrun),
        0x4500_1000 => Some(Sve2NarrowOp::Shrn),
        0x4500_1800 => Some(Sve2NarrowOp::Rshrn),
        0x4500_2000 => Some(Sve2NarrowOp::Sqshrn),
        0x4500_2800 => Some(Sve2NarrowOp::Sqrshrn),
        0x4500_3000 => Some(Sve2NarrowOp::Uqshrn),
        0x4500_3800 => Some(Sve2NarrowOp::Uqrshrn),
        _ => None,
    };
    if let Some(op) = narrow_op {
        let (size, base) = match field {
            40..=47 => (SveSize::B, 48u32),
            48..=63 => (SveSize::H, 64),
            96..=127 => (SveSize::S, 128),
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2ShiftNarrow {
                zd,
                zn,
                size,
                top,
                shift: (base - field) as u8,
                op,
            },
        ));
    }
    // Saturating narrowing extract: no shift, and the tsz field pins the destination width.
    if let Some(op) = match word & 0xFF00_F800 {
        0x4500_4000 => Some(Sve2XtnOp::Sqxtn),
        0x4500_4800 => Some(Sve2XtnOp::Uqxtn),
        0x4500_5000 => Some(Sve2XtnOp::Sqxtun),
        _ => None,
    } {
        let size = match field {
            40 => SveSize::B,
            48 => SveSize::H,
            96 => SveSize::S,
            _ => return None,
        };
        return Some(make(
            word,
            addr,
            Op::Sve2Xtn {
                zd,
                zn,
                size,
                top,
                op,
            },
        ));
    }
    None
}

/// `SXTB/UXTB/SXTH/UXTH/SXTW/UXTW Zdn.T, Pg/M|Z, Zn.T`.
///
/// The destination element size (H/S/D) is the `size` field; bits 21:16 select sign or zero
/// extension and the source width (B, H or W), independently of the destination width. The
/// merging class has bits 21:19 = `010` and the FEAT_SVE2p2 zeroing class bits 21:19 = `000`
/// (`0000 0100 size 000 opc 101`). A destination width that does not exceed the source width is
/// unallocated, as is a byte destination.
fn decode_sve2_extend(word: u32, addr: u64) -> Option<Inst> {
    // Pg lives in 12:10, so the key only keeps the fixed opcode bits at 21:16 and 15:13.
    let (source, unsigned, merging) = match word & 0xFF3F_E000 {
        0x0400_A000 => (SveSize::B, false, false),
        0x0401_A000 => (SveSize::B, true, false),
        0x0402_A000 => (SveSize::H, false, false),
        0x0403_A000 => (SveSize::H, true, false),
        0x0404_A000 => (SveSize::S, false, false),
        0x0405_A000 => (SveSize::S, true, false),
        0x0410_A000 => (SveSize::B, false, true),
        0x0411_A000 => (SveSize::B, true, true),
        0x0412_A000 => (SveSize::H, false, true),
        0x0413_A000 => (SveSize::H, true, true),
        0x0414_A000 => (SveSize::S, false, true),
        0x0415_A000 => (SveSize::S, true, true),
        _ => return None,
    };
    let size = SveSize::from_bits(bits(word, 23, 22));
    if size.bits() <= source.bits() {
        return None;
    }
    Some(make(
        word,
        addr,
        Op::Sve2Extend {
            zdn: (word & 0x1f) as Reg,
            pg: ((word >> 10) & 7) as Reg,
            zn: ((word >> 5) & 0x1f) as Reg,
            size,
            source,
            unsigned,
            merging,
        },
    ))
}

/// Turn the architectural `tsize:imm3` encoding into the shift amount, rejecting combinations
/// outside the instruction's architectural range.
fn shift_from_encoded(kind: Sve2ShiftKind, esize: u32, encoded: u32) -> Option<u8> {
    let shift = match kind {
        Sve2ShiftKind::Lsl => encoded.checked_sub(esize)?,
        Sve2ShiftKind::Lsr | Sve2ShiftKind::Asr => (2 * esize).checked_sub(encoded)?,
    };
    let valid = match kind {
        Sve2ShiftKind::Lsl => shift < esize,
        Sve2ShiftKind::Lsr | Sve2ShiftKind::Asr => shift >= 1 && shift <= esize,
    };
    if !valid {
        return None;
    }
    u8::try_from(shift).ok()
}

// ---------------------------------------------------------------------------
// Crypto extensions (AES, SHA-1, SHA-256)
// ---------------------------------------------------------------------------

/// Encodings of crypto-extension instructions this CPU model does not implement.
///
/// The baseline persona advertises FEAT_AES, FEAT_SHA1 and FEAT_SHA2 only, so FEAT_SHA512,
/// FEAT_SHA3 and FEAT_SM3/FEAT_SM4 are not available and their encodings are UNDEFINED here
/// rather than approximated. Each (mask, value) pair was derived from the assembler encoding by
/// varying every register and immediate field, so it captures exactly one instruction and can
/// never steal a NEON, FP or SVE word. Returning Unallocated also keeps these words out of the
/// generic Simd path, where a lookalike opcode could otherwise execute as something else.
const UNSUPPORTED_CRYPTO: &[(u32, u32)] = &[
    (0xFFFF_FC00, 0xCEC0_8000), // sha512su0
    (0xFFFF_FC00, 0xCEC0_8400), // sm4e
    (0xFFE0_FC00, 0xCE60_8000), // sha512h
    (0xFFE0_FC00, 0xCE60_8400), // sha512h2
    (0xFFE0_FC00, 0xCE60_8800), // sha512su1
    (0xFFE0_FC00, 0xCE60_8C00), // rax1
    (0xFFE0_FC00, 0xCE60_C800), // sm4ekey
    (0xFFE0_FC00, 0xCE40_8000), // sm3tt1a
    (0xFFE0_FC00, 0xCE40_8400), // sm3tt1b
    (0xFFE0_FC00, 0xCE40_8800), // sm3tt2a
    (0xFFE0_FC00, 0xCE40_8C00), // sm3tt2b
    (0xFFE0_CC00, 0xCE40_8000), // sm3tt1a/sm3tt1b/sm3tt2a/sm3tt2b with imm2
    (0xFFE0_8000, 0xCE00_0000), // eor3
    (0xFFE0_8000, 0xCE20_0000), // bcax
    (0xFFE0_8000, 0xCE40_0000), // sm3ss1
    (0xFFE0_0000, 0xCE80_0000), // xar
];

/// Crypto extension: AES single rounds, SHA-1 and SHA-256.
///
/// Every encoding here lives in the Advanced SIMD space (class bits 0x0E00_0000), so the caller
/// must try this before the generic Simd fallback. The masks cover the whole opcode field and
/// were checked against the assembler for every register value (see the decode tests).
fn decode_crypto(word: u32, addr: u64) -> Option<Inst> {
    let rd = rd(word);
    let rn = rn(word);
    let rm = rm(word);

    // PMULL/PMULL2. The 1D form multiplies one doubleword lane and widens to 128 bits; the
    // 8H form multiplies eight byte lanes and widens each to 16 bits. Bit 30 is the Q bit,
    // which selects the lower or upper operand lane, and bits 23:22 distinguish 1D (11) from
    // 8H (00). Each pair was checked against aarch64-linux-gnu-as 2.42 by varying every
    // register field, so the masks cover the whole opcode and only Rm/Rn/Rd vary.
    let pmull = match word & 0xFFE0_FC00 {
        0x0EE0_E000 => Some((PmullSize::D, false)),
        0x4EE0_E000 => Some((PmullSize::D, true)),
        0x0E20_E000 => Some((PmullSize::H, false)),
        0x4E20_E000 => Some((PmullSize::H, true)),
        _ => None,
    };
    if let Some((size, upper)) = pmull {
        return Some(make(
            word,
            addr,
            Op::Pmull {
                rd,
                rn,
                rm,
                size,
                upper,
            },
        ));
    }

    // AES single round: 0100 1110 0010 1000 0111 op[3:0] Rn Rd with Q = 1.
    let aes = match word & 0xFFFF_FC00 {
        0x4E28_4800 => Some(AesOp::Ese),
        0x4E28_5800 => Some(AesOp::Dse),
        0x4E28_6800 => Some(AesOp::Mc),
        0x4E28_7800 => Some(AesOp::Imc),
        _ => None,
    };
    if let Some(op) = aes {
        return Some(make(word, addr, Op::Aes { rd, rn, op }));
    }

    // SHA-1 three-register forms: 0101 1110 0000 0000 0001 opc[3:0] Rm 000 Rn Rd.
    let sha1 = match word & 0xFFE0_FC00 {
        0x5E00_0000 => Some(Sha1Op::C),
        0x5E00_1000 => Some(Sha1Op::P),
        0x5E00_2000 => Some(Sha1Op::M),
        0x5E00_3000 => Some(Sha1Op::Su0),
        _ => None,
    };
    if let Some(op) = sha1 {
        return Some(make(word, addr, Op::Sha1 { rd, rn, rm, op }));
    }

    // SHA-256 three-register forms: 0101 1110 0000 0000 01 opc[3:0] Rm 000 Rn Rd.
    let sha256 = match word & 0xFFE0_FC00 {
        0x5E00_4000 => Some(Sha256Op::H),
        0x5E00_5000 => Some(Sha256Op::H2),
        0x5E00_6000 => Some(Sha256Op::Su1),
        _ => None,
    };
    if let Some(op) = sha256 {
        return Some(make(word, addr, Op::Sha256 { rd, rn, rm, op }));
    }

    // Two-register forms, where the Rm field is part of the opcode instead of a register.
    match word & 0xFFFF_FC00 {
        0x5E28_0800 => {
            return Some(make(
                word,
                addr,
                Op::Sha1 {
                    rd,
                    rn,
                    rm: 0,
                    op: Sha1Op::H,
                },
            ));
        }
        0x5E28_1800 => {
            return Some(make(
                word,
                addr,
                Op::Sha1 {
                    rd,
                    rn,
                    rm: 0,
                    op: Sha1Op::Su1,
                },
            ));
        }
        0x5E28_2800 => {
            return Some(make(
                word,
                addr,
                Op::Sha256 {
                    rd,
                    rn,
                    rm: 0,
                    op: Sha256Op::Su0,
                },
            ));
        }
        _ => {}
    }

    for &(mask, value) in UNSUPPORTED_CRYPTO {
        if word & mask == value {
            return Some(unallocated(word, addr));
        }
    }
    None
}

fn is_simd_vector(word: u32) -> bool {
    // NEON/FP vector space (0Q 001110 / 0Q 101110) plus the load/store multiple-structure
    // family (0Q 001100 / 0Q 101100), which glibc's ld.so uses for its built-in strlen.
    let class = word & 0x0E00_0000;
    class == 0x0E00_0000 || class == 0x0C00_0000
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(word: u32) -> Op {
        decode(word, 0x4000, &Persona::baseline()).op
    }

    #[test]
    fn branches_are_absolute() {
        // b +8 at 0x4000
        assert_eq!(d(0x14000002), Op::Branch { target: 0x4008 });
        // bl -4 at 0x4000
        assert_eq!(d(0x97ffffff), Op::BranchLink { target: 0x3ffc });
        // ret x30
        assert_eq!(d(0xd65f03c0), Op::Ret { rn: 30 });
        // b.eq +8
        assert_eq!(
            d(0x54000040),
            Op::CondBranch {
                cond: Cond::Eq,
                target: 0x4008
            }
        );
        // cbz x0, +8
        assert_eq!(
            d(0xb4000040),
            Op::CompareBranch {
                rt: 0,
                target: 0x4008,
                nonzero: false,
                is_64: true
            }
        );
    }

    #[test]
    fn pc_relative() {
        assert_eq!(
            d(0x90000001),
            Op::PcRel {
                rd: 1,
                target: 0x4000,
                page: true
            }
        );
    }

    #[test]
    fn moves_and_alu() {
        // mov x1, x0 is orr x1, xzr, x0
        assert_eq!(
            d(0xaa0003e1),
            Op::LogicalReg {
                rd: 1,
                rn: 31,
                rm: 0,
                shift: Shift::NONE,
                op: LogicalOp::Orr,
                is_64: true,
            }
        );
        // add x2, x2, #1
        assert_eq!(
            d(0x91000442),
            Op::AddSubImm {
                rd: 2,
                rn: 2,
                imm: 1,
                shift12: false,
                op: AddSubOp::Add,
                is_64: true,
            }
        );
        // sub x0, x19, #1
        assert_eq!(
            d(0xd1000660),
            Op::AddSubImm {
                rd: 0,
                rn: 19,
                imm: 1,
                shift12: false,
                op: AddSubOp::Sub,
                is_64: true,
            }
        );
        // cmp x0, #1 is subs xzr, x0, #1
        assert_eq!(
            d(0xf100041f),
            Op::AddSubImm {
                rd: 31,
                rn: 0,
                imm: 1,
                shift12: false,
                op: AddSubOp::Subs,
                is_64: true,
            }
        );
        // and x20, x20, #1
        assert_eq!(
            d(0x92400294),
            Op::LogicalImm {
                rd: 20,
                rn: 20,
                imm: 1,
                op: LogicalOp::And,
                is_64: true,
            }
        );
        // movz x8, #0x40
        assert_eq!(
            d(0xd2800808),
            Op::MoveWide {
                rd: 8,
                imm16: 0x40,
                shift: 0,
                op: MoveWideOp::MovZ,
                is_64: true
            }
        );
        // movk x6, #0xcccd
        assert_eq!(
            d(0xf29999a6),
            Op::MoveWide {
                rd: 6,
                imm16: 0xcccd,
                shift: 0,
                op: MoveWideOp::MovK,
                is_64: true
            }
        );
        // lsr x2, x2, #3 is ubfm x2, x2, #3, #60
        assert_eq!(
            d(0xd343fc42),
            Op::Bitfield {
                rd: 2,
                rn: 2,
                lsb: 3,
                width: 64,
                op: BitfieldOp::Ubfm,
                is_64: true
            }
        );
        // umulh x2, x3, x6
        assert_eq!(
            d(0x9bc67c62),
            Op::MulHigh {
                rd: 2,
                rn: 3,
                rm: 6,
                signed: false,
                is_64: true
            }
        );
        // smull x2, w0, w2
        assert_eq!(
            d(0x9b227c02),
            Op::MulLong {
                rd: 2,
                rn: 0,
                rm: 2,
                ra: 31,
                sub: false,
                signed: true
            }
        );
        // smaddl x1, w1, w7, x4
        assert_eq!(
            d(0x9b271021),
            Op::MulLong {
                rd: 1,
                rn: 1,
                rm: 7,
                ra: 4,
                sub: false,
                signed: true
            }
        );
        // smsubl x3, w5, w6, x7
        assert_eq!(
            d(0x9b269ca3),
            Op::MulLong {
                rd: 3,
                rn: 5,
                rm: 6,
                ra: 7,
                sub: true,
                signed: true
            }
        );
        // umull x9, w10, w11
        assert_eq!(
            d(0x9bab7d49),
            Op::MulLong {
                rd: 9,
                rn: 10,
                rm: 11,
                ra: 31,
                sub: false,
                signed: false
            }
        );
        // umaddl x12, w13, w14, x15
        assert_eq!(
            d(0x9bae3dac),
            Op::MulLong {
                rd: 12,
                rn: 13,
                rm: 14,
                ra: 15,
                sub: false,
                signed: false
            }
        );
        // umsubl x16, w17, w18, x19
        assert_eq!(
            d(0x9bb2ce30),
            Op::MulLong {
                rd: 16,
                rn: 17,
                rm: 18,
                ra: 19,
                sub: true,
                signed: false
            }
        );
        // madd x0, x1, x2, x3 and msub w4, w5, w6, w7 keep the 32/64-bit MADD forms.
        assert_eq!(
            d(0x9b020c20),
            Op::Madd {
                rd: 0,
                rn: 1,
                rm: 2,
                ra: 3,
                sub: false,
                is_64: true
            }
        );
        assert_eq!(
            d(0x1b069ca4),
            Op::Madd {
                rd: 4,
                rn: 5,
                rm: 6,
                ra: 7,
                sub: true,
                is_64: false
            }
        );
        // The long multiply forms have no W-result encoding; 0x1b227c02 is unallocated.
        assert_eq!(d(0x1b227c02), Op::Unallocated);
    }

    #[test]
    fn loads_and_stores() {
        // ldrb w0, [x0]
        assert_eq!(
            d(0x39400000),
            Op::LoadStore {
                rt: 0,
                addr: MemAddr::Offset { rn: 0, imm: 0 },
                size: 1,
                signed: false,
                load: true,
                reg64: false,
                vector: false,
            }
        );
        // ldrb w3, [x1, x2]
        assert_eq!(
            d(0x38626823),
            Op::LoadStore {
                rt: 3,
                addr: MemAddr::Register {
                    rn: 1,
                    rm: 2,
                    extend: None,
                    shift: 0
                },
                size: 1,
                signed: false,
                load: true,
                reg64: false,
                vector: false,
            }
        );
        // strb w1, [x4], #-1
        assert_eq!(
            d(0x381ff481),
            Op::LoadStore {
                rt: 1,
                addr: MemAddr::PostIndex { rn: 4, imm: -1 },
                size: 1,
                signed: false,
                load: false,
                reg64: false,
                vector: false,
            }
        );
        // ldr x21, [sp, #32]
        assert_eq!(
            d(0xf94013f5),
            Op::LoadStore {
                rt: 21,
                addr: MemAddr::Offset { rn: 31, imm: 32 },
                size: 8,
                signed: false,
                load: true,
                reg64: true,
                vector: false,
            }
        );
        // stp x29, x30, [sp, #-48]!
        assert_eq!(
            d(0xa9bd7bfd),
            Op::LoadStorePair {
                rt: 29,
                rt2: 30,
                addr: MemAddr::PreIndex { rn: 31, imm: -48 },
                size: 8,
                load: false,
                signed: false,
                vector: false,
            }
        );
        // ldp x29, x30, [sp], #48
        assert_eq!(
            d(0xa8c37bfd),
            Op::LoadStorePair {
                rt: 29,
                rt2: 30,
                addr: MemAddr::PostIndex { rn: 31, imm: 48 },
                size: 8,
                load: true,
                signed: false,
                vector: false,
            }
        );
        // ldpsw x0, x1, [x2, #8]: LDPSW sign-extends, so the decode must say so.
        assert_eq!(
            d(0x69410440),
            Op::LoadStorePair {
                rt: 0,
                rt2: 1,
                addr: MemAddr::Offset { rn: 2, imm: 8 },
                size: 4,
                load: true,
                signed: true,
                vector: false,
            }
        );
    }

    #[test]
    fn system_and_hints() {
        assert_eq!(d(0xd503201f), Op::System { op: SysOp::Nop });
        assert_eq!(d(0xd4000001), Op::System { op: SysOp::Svc(0) });
        assert_eq!(d(0xd5033fdf), Op::System { op: SysOp::Isb });
        assert_eq!(d(0xd65f03c0), Op::Ret { rn: 30 });
    }

    fn sve(word: u32) -> Op {
        decode(word, 0x4000, &Persona::baseline()).op
    }

    #[test]
    fn sve_immediate_moves_spills_and_vl_arithmetic() {
        use crate::{SveFpBinaryOp as B, SveReduceOp};
        assert_eq!(
            sve(0x25b8_dfa1),
            Op::SveDupImm {
                zd: 1,
                imm: -3,
                size: SveSize::S
            }
        );
        assert_eq!(
            sve(0x2578_e062),
            Op::SveDupImm {
                zd: 2,
                imm: 768,
                size: SveSize::H
            }
        );
        // LSL #8 is unallocated for bytes.
        assert_eq!(sve(0x2538_e062), Op::Unallocated);
        assert_eq!(
            sve(0x0591_00e3),
            Op::SveCpyImm {
                zd: 3,
                pg: 1,
                imm: 7,
                size: SveSize::S,
                merging: false
            }
        );
        assert_eq!(
            sve(0x05d1_5004),
            Op::SveCpyImm {
                zd: 4,
                pg: 1,
                imm: -128,
                size: SveSize::D,
                merging: true
            }
        );
        assert_eq!(
            sve(0x053c_20c5),
            Op::SveDupIndexed {
                zd: 5,
                zn: 6,
                esize_log2: 2,
                index: 3
            }
        );
        assert_eq!(
            sve(0x0570_20c5),
            Op::SveDupIndexed {
                zd: 5,
                zn: 6,
                esize_log2: 4,
                index: 1
            }
        );
        assert_eq!(
            sve(0x05ff_20c5),
            Op::SveDupIndexed {
                zd: 5,
                zn: 6,
                esize_log2: 0,
                index: 63
            }
        );
        assert_eq!(
            sve(0x65da_8000),
            Op::SveFpArithImm {
                zdn: 0,
                pg: 0,
                size: SveSize::D,
                op: B::Mul,
                reversed: false,
                one: false
            }
        );
        assert_eq!(
            sve(0x659b_8421),
            Op::SveFpArithImm {
                zdn: 1,
                pg: 1,
                size: SveSize::S,
                op: B::Sub,
                reversed: true,
                one: true
            }
        );
        assert_eq!(
            sve(0x659e_8002),
            Op::SveFpArithImm {
                zdn: 2,
                pg: 0,
                size: SveSize::S,
                op: B::Max,
                reversed: false,
                one: false
            }
        );
        assert_eq!(
            sve(0x04c1_2083),
            Op::SveReduce {
                vd: 3,
                pg: 0,
                zn: 4,
                size: SveSize::D,
                op: SveReduceOp::UAdd
            }
        );
        // SADDV has no .D form.
        assert_eq!(sve(0x04c0_2083), Op::Unallocated);
        assert_eq!(
            sve(0x8580_4825),
            Op::SveLdrStr {
                rt: 5,
                rn: 1,
                imm: 2,
                pred: false,
                store: false
            }
        );
        assert_eq!(
            sve(0xe5bf_1fe3),
            Op::SveLdrStr {
                rt: 3,
                rn: 31,
                imm: -1,
                pred: true,
                store: true
            }
        );
        assert_eq!(
            sve(0x043f_57a2),
            Op::SveAddVl {
                rd: 2,
                rn: 31,
                imm: -3,
                pred: false,
                streaming: false
            }
        );
        assert_eq!(
            sve(0x0465_53e4),
            Op::SveAddVl {
                rd: 4,
                rn: 5,
                imm: 31,
                pred: true,
                streaming: false
            }
        );
        assert_eq!(
            sve(0x2570_d386),
            Op::SveMulImm {
                zdn: 6,
                imm: -100,
                size: SveSize::H
            }
        );
    }

    #[test]
    fn sve_compare_with_immediate_and_zero() {
        // cmpeq p0.b, p1/z, z2.b, #0: the compare-with-zero form is the immediate zero.
        assert_eq!(
            sve(0x2500_8440),
            Op::SveCmpImm {
                pd: 0,
                pg: 1,
                zn: 2,
                imm: 0,
                size: SveSize::B,
                kind: SveCmpKind::Eq,
            }
        );
        // cmpne p3.h, p5/z, z6.h, #-16
        assert_eq!(
            sve(0x2550_94d3),
            Op::SveCmpImm {
                pd: 3,
                pg: 5,
                zn: 6,
                imm: -16,
                size: SveSize::H,
                kind: SveCmpKind::Ne,
            }
        );
        // cmpgt p0.s, p1/z, z2.s, #0
        assert_eq!(
            sve(0x2580_0450),
            Op::SveCmpImm {
                pd: 0,
                pg: 1,
                zn: 2,
                imm: 0,
                size: SveSize::S,
                kind: SveCmpKind::Gt,
            }
        );
        // cmpge p0.d, p1/z, z2.d, #15
        assert_eq!(
            sve(0x25cf_0440),
            Op::SveCmpImm {
                pd: 0,
                pg: 1,
                zn: 2,
                imm: 15,
                size: SveSize::D,
                kind: SveCmpKind::Ge,
            }
        );
        // cmplt p1.b, p2/z, z3.b, #-5
        assert_eq!(
            sve(0x251b_2861),
            Op::SveCmpImm {
                pd: 1,
                pg: 2,
                zn: 3,
                imm: -5,
                size: SveSize::B,
                kind: SveCmpKind::Lt,
            }
        );
        // cmple p4.s, p6/z, z7.s, #7
        assert_eq!(
            sve(0x2587_38f4),
            Op::SveCmpImm {
                pd: 4,
                pg: 6,
                zn: 7,
                imm: 7,
                size: SveSize::S,
                kind: SveCmpKind::Le,
            }
        );
    }

    #[test]
    fn sve2_unpredicated_minmax_immediate() {
        assert_eq!(
            sve(0x2528_df63),
            Op::Sve2MinMaxImm {
                zdn: 3,
                imm: 0xfb,
                size: SveSize::B,
                op: Sve2MinMaxOp::Smax,
            }
        );
        assert_eq!(
            sve(0x256a_c0e3),
            Op::Sve2MinMaxImm {
                zdn: 3,
                imm: 7,
                size: SveSize::H,
                op: Sve2MinMaxOp::Smin,
            }
        );
        assert_eq!(
            sve(0x25a9_d903),
            Op::Sve2MinMaxImm {
                zdn: 3,
                imm: 200,
                size: SveSize::S,
                op: Sve2MinMaxOp::Umax,
            }
        );
        assert_eq!(
            sve(0x25eb_d003),
            Op::Sve2MinMaxImm {
                zdn: 3,
                imm: 128,
                size: SveSize::D,
                op: Sve2MinMaxOp::Umin,
            }
        );
    }

    #[test]
    fn sve2_halving_subtract_and_multiply_add() {
        assert_eq!(
            sve(0x4412_8020),
            Op::Sve2PredBinary {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::B,
                op: Sve2IntOp::Shsub,
            }
        );
        assert_eq!(
            sve(0x4453_8462),
            Op::Sve2PredBinary {
                zdn: 2,
                pg: 1,
                zm: 3,
                size: SveSize::H,
                op: Sve2IntOp::Uhsub,
            }
        );
        assert_eq!(
            sve(0x4495_88a4),
            Op::Sve2PredBinary {
                zdn: 4,
                pg: 2,
                zm: 5,
                size: SveSize::S,
                op: Sve2IntOp::Urhadd,
            }
        );
        assert_eq!(
            sve(0x0482_4020),
            Op::Sve2Mla {
                zdn: 0,
                pg: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                sub: false,
            }
        );
        assert_eq!(
            sve(0x04c5_6483),
            Op::Sve2Mla {
                zdn: 3,
                pg: 1,
                zn: 4,
                zm: 5,
                size: SveSize::D,
                sub: true,
            }
        );
        // mad z6.h, p2/m, z7.h, z8.h: the multiplier is the third operand and the addend the
        // fourth, while the destination is also the multiplicand.
        assert_eq!(
            sve(0x0447_c906),
            Op::Sve2Mad {
                zdn: 6,
                pg: 2,
                zm: 7,
                za: 8,
                size: SveSize::H,
            }
        );
    }

    #[test]
    fn sve2_long_arithmetic_and_multiplies() {
        // saddlb/saddlt, uaddlb, usublb/ssublt, sabdlb/uabdlt.
        assert_eq!(
            sve(0x4542_0024),
            Op::Sve2Wide {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: false,
                op: Sve2WideOp::Saddl,
            }
        );
        assert_eq!(
            sve(0x4582_0424),
            Op::Sve2Wide {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                top: true,
                op: Sve2WideOp::Saddl,
            }
        );
        assert_eq!(
            sve(0x45c2_0824),
            Op::Sve2Wide {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                top: false,
                op: Sve2WideOp::Uaddl,
            }
        );
        assert_eq!(
            sve(0x4542_1824),
            Op::Sve2Wide {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: false,
                op: Sve2WideOp::Usubl,
            }
        );
        assert_eq!(
            sve(0x4542_1424),
            Op::Sve2Wide {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: true,
                op: Sve2WideOp::Ssubl,
            }
        );
        assert_eq!(
            sve(0x4542_3024),
            Op::Sve2Wide {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: false,
                op: Sve2WideOp::Sabdl,
            }
        );
        assert_eq!(
            sve(0x4582_3c24),
            Op::Sve2Wide {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                top: true,
                op: Sve2WideOp::Uabdl,
            }
        );
        for (word, size, top, op) in [
            (0x4542_7024, SveSize::B, false, Sve2WideOp::Smull),
            (0x4582_7424, SveSize::H, true, Sve2WideOp::Smull),
            (0x45c2_7824, SveSize::S, false, Sve2WideOp::Umull),
            (0x4542_7c24, SveSize::B, true, Sve2WideOp::Umull),
            (0x4542_6024, SveSize::B, false, Sve2WideOp::Sqdmull),
            (0x45c2_6424, SveSize::S, true, Sve2WideOp::Sqdmull),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2Wide {
                    zd: 4,
                    zn: 1,
                    zm: 2,
                    size,
                    top,
                    op,
                }
            );
        }
        // Saturating doubling multiply with accumulate, into the destination.
        assert_eq!(
            sve(0x4442_6024),
            Op::Sve2WideAcc {
                zdn: 4,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: false,
                sub: false,
            }
        );
        assert_eq!(
            sve(0x4482_6424),
            Op::Sve2WideAcc {
                zdn: 4,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                top: true,
                sub: false,
            }
        );
        assert_eq!(
            sve(0x4442_6824),
            Op::Sve2WideAcc {
                zdn: 4,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: false,
                sub: true,
            }
        );
        assert_eq!(
            sve(0x44c2_6c24),
            Op::Sve2WideAcc {
                zdn: 4,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                top: true,
                sub: true,
            }
        );
        // A widening form cannot be byte-destination: size 0 is unallocated.
        assert_eq!(sve(0x4502_0024), Op::Unallocated);
    }

    #[test]
    fn sve2_wide_multiply_accumulate_pmull_xar_and_negated_selects() {
        // SMLALB/T, SMLSLB/T, UMLALB/T, UMLSLB/T at the three valid destination sizes.
        for (word, size, top, op) in [
            (0x4482_4024, SveSize::H, false, Sve2WideMlaOp::Smlal),
            (0x4482_4424, SveSize::H, true, Sve2WideMlaOp::Smlal),
            (0x4482_4824, SveSize::H, false, Sve2WideMlaOp::Umlal),
            (0x4482_4C24, SveSize::H, true, Sve2WideMlaOp::Umlal),
            (0x4482_5024, SveSize::H, false, Sve2WideMlaOp::Smlsl),
            (0x4482_5424, SveSize::H, true, Sve2WideMlaOp::Smlsl),
            (0x4482_5824, SveSize::H, false, Sve2WideMlaOp::Umlsl),
            (0x4482_5C24, SveSize::H, true, Sve2WideMlaOp::Umlsl),
            // size 01 is B source, 10 is H source and 11 is S source.
            (0x4442_4024, SveSize::B, false, Sve2WideMlaOp::Smlal),
            (0x44C2_4024, SveSize::S, false, Sve2WideMlaOp::Smlal),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2WideMla {
                    zda: 4,
                    zn: 1,
                    zm: 2,
                    size,
                    top,
                    op,
                },
                "{word:08x}"
            );
        }
        // The mixed bottom-by-top saturating forms.
        assert_eq!(
            sve(0x4482_0824),
            Op::Sve2WideMla {
                zda: 4,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                top: false,
                op: Sve2WideMlaOp::SqdmlalBt,
            }
        );
        assert_eq!(
            sve(0x44C2_0C24),
            Op::Sve2WideMla {
                zda: 4,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                top: false,
                op: Sve2WideMlaOp::SqdmlslBt,
            }
        );
        // Size 00 has no source width.
        assert_eq!(sve(0x4402_4024), Op::Unallocated);

        // PMULLB/T have only the halfword and doubleword destinations.
        assert_eq!(
            sve(0x4542_6824),
            Op::Sve2Pmull {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: false,
            }
        );
        assert_eq!(
            sve(0x45C2_6C24),
            Op::Sve2Pmull {
                zd: 4,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                top: true,
            }
        );
        // size 10 is the 128-bit FEAT_SVE_PMULL128 class, not FEAT_SVE2.
        assert_eq!(sve(0x4582_6824), Op::Unallocated);

        // XAR: the tsz:imm3 field encodes 2 * esize - rotate, so #3 at .D is 125.
        assert_eq!(
            sve(0x04FD_3424),
            Op::Sve2Xar {
                zdn: 4,
                zm: 1,
                size: SveSize::D,
                shift: 3,
            }
        );
        assert_eq!(
            sve(0x04E0_3424),
            Op::Sve2Xar {
                zdn: 4,
                zm: 1,
                size: SveSize::D,
                shift: 32,
            }
        );
        // The .S form: tsize 0111, 2 * 32 - 61 = 3.
        assert_eq!(
            sve(0x047D_3424),
            Op::Sve2Xar {
                zdn: 4,
                zm: 1,
                size: SveSize::S,
                shift: 3,
            }
        );

        // BSL1N/BSL2N/NBSL share the BSL layout and differ in bits 23:22.
        assert_eq!(
            sve(0x0461_3C44),
            Op::SveBitwise {
                zdn: 4,
                zm: 1,
                zk: 2,
                op: SveBitwiseOp::Bsl1n,
            }
        );
        assert_eq!(
            sve(0x04A1_3C44),
            Op::SveBitwise {
                zdn: 4,
                zm: 1,
                zk: 2,
                op: SveBitwiseOp::Bsl2n,
            }
        );
        assert_eq!(
            sve(0x04E1_3C44),
            Op::SveBitwise {
                zdn: 4,
                zm: 1,
                zk: 2,
                op: SveBitwiseOp::Nbsl,
            }
        );
    }

    #[test]
    fn sve2_pairwise_mul_and_greater_while() {
        // ADDP/SMAXP/UMAXP/SMINP/UMINP at .B, .S and .D.
        for (word, size, op) in [
            (0x4411_A020u32, SveSize::B, SvePairOp::Add),
            (0x4494_A020, SveSize::S, SvePairOp::Smax),
            (0x4495_A020, SveSize::S, SvePairOp::Umax),
            (0x4496_A020, SveSize::S, SvePairOp::Smin),
            (0x44D7_A020, SveSize::D, SvePairOp::Umin),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2Pair {
                    zdn: 0,
                    pg: 0,
                    zm: 1,
                    size,
                    op,
                },
                "{word:08x}"
            );
        }
        // The floating-point forms have no byte encoding.
        for (word, size, op) in [
            (0x6490_8020u32, SveSize::S, SveFpPairOp::Add),
            (0x64D4_8020, SveSize::D, SveFpPairOp::MaxNum),
            (0x6495_8020, SveSize::S, SveFpPairOp::MinNum),
            (0x64D6_8020, SveSize::D, SveFpPairOp::Max),
            (0x6497_8020, SveSize::S, SveFpPairOp::Min),
        ] {
            assert_eq!(
                sve(word),
                Op::SveFpPair {
                    zdn: 0,
                    pg: 0,
                    zm: 1,
                    size,
                    op,
                },
                "{word:08x}"
            );
        }
        assert_eq!(sve(0x6410_8020), Op::Unallocated);

        // Unpredicated MUL.
        for (word, size) in [
            (0x0422_6020u32, SveSize::B),
            (0x0462_6020, SveSize::H),
            (0x04A2_6020, SveSize::S),
            (0x04E2_6020, SveSize::D),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2MulVec {
                    zd: 0,
                    zn: 1,
                    zm: 2,
                    size,
                },
                "{word:08x}"
            );
        }

        // WHILEGE/GT/HI/HS. The greater family walks downwards and its bit 4 is the strict
        // *greater* form, so WHILEGE has bit 4 clear.
        for (word, size, unsigned, or_equal) in [
            (0x2522_1020u32, SveSize::B, false, true),
            (0x2522_1030, SveSize::B, false, false),
            (0x2522_1820, SveSize::B, true, true),
            (0x2522_1830, SveSize::B, true, false),
            (0x25E2_1020, SveSize::D, false, true),
        ] {
            assert_eq!(
                sve(word),
                Op::SveWhile {
                    pd: 0,
                    rn: 1,
                    rm: 2,
                    size,
                    unsigned,
                    or_equal,
                    less: false,
                    is_64: true,
                },
                "{word:08x}"
            );
        }
    }

    #[test]
    fn sve2_narrowing_add_sub_rsqadd_and_saturating_shifts() {
        // ADDHNB/T, RADDHNB/T, SUBHNB/T, RSUBHNB/T at .B, .H and .S destinations.
        for (word, size, top, op) in [
            (0x4562_6024, SveSize::B, false, Sve2AddhnOp::Add),
            (0x4562_6424, SveSize::B, true, Sve2AddhnOp::Add),
            (0x4562_6824, SveSize::B, false, Sve2AddhnOp::Radd),
            (0x4562_6C24, SveSize::B, true, Sve2AddhnOp::Radd),
            (0x4562_7024, SveSize::B, false, Sve2AddhnOp::Sub),
            (0x4562_7424, SveSize::B, true, Sve2AddhnOp::Sub),
            (0x4562_7824, SveSize::B, false, Sve2AddhnOp::Rsub),
            (0x4562_7C24, SveSize::B, true, Sve2AddhnOp::Rsub),
            (0x45A2_6024, SveSize::H, false, Sve2AddhnOp::Add),
            (0x45E2_6024, SveSize::S, false, Sve2AddhnOp::Add),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2Addhn {
                    zd: 4,
                    zn: 1,
                    zm: 2,
                    size,
                    top,
                    op,
                },
                "{word:08x}"
            );
        }

        // RSHRNB/T.
        assert_eq!(
            sve(0x452D_1824),
            Op::Sve2ShiftNarrow {
                zd: 4,
                zn: 1,
                size: SveSize::B,
                top: false,
                shift: 3,
                op: Sve2NarrowOp::Rshrn,
            }
        );
        assert_eq!(
            sve(0x452D_1C24),
            Op::Sve2ShiftNarrow {
                zd: 4,
                zn: 1,
                size: SveSize::B,
                top: true,
                shift: 3,
                op: Sve2NarrowOp::Rshrn,
            }
        );

        // SUQADD/USQADD.
        assert_eq!(
            sve(0x441C_8444),
            Op::Sve2PredSatAcc {
                zdn: 4,
                pg: 1,
                zm: 2,
                size: SveSize::B,
                unsigned: false,
            }
        );
        assert_eq!(
            sve(0x441D_8444),
            Op::Sve2PredSatAcc {
                zdn: 4,
                pg: 1,
                zm: 2,
                size: SveSize::B,
                unsigned: true,
            }
        );

        // SQSHL/UQSHL/SQSHLU by immediate.
        assert_eq!(
            sve(0x0406_8564),
            Op::Sve2PredShiftSatImm {
                zdn: 4,
                pg: 1,
                size: SveSize::B,
                shift: 3,
                op: Sve2SatShiftImmOp::Sqshl,
            }
        );
        assert_eq!(
            sve(0x0407_8564),
            Op::Sve2PredShiftSatImm {
                zdn: 4,
                pg: 1,
                size: SveSize::B,
                shift: 3,
                op: Sve2SatShiftImmOp::Uqshl,
            }
        );
        assert_eq!(
            sve(0x040F_8564),
            Op::Sve2PredShiftSatImm {
                zdn: 4,
                pg: 1,
                size: SveSize::B,
                shift: 3,
                op: Sve2SatShiftImmOp::Sqshlu,
            }
        );

        // The six register forms.
        for (word, op) in [
            (0x4402_8444, Sve2ShiftRegOp::Srshl),
            (0x4403_8444, Sve2ShiftRegOp::Urshl),
            (0x4408_8444, Sve2ShiftRegOp::Sqshl),
            (0x4409_8444, Sve2ShiftRegOp::Uqshl),
            (0x440A_8444, Sve2ShiftRegOp::Sqrshl),
            (0x440B_8444, Sve2ShiftRegOp::Uqrshl),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2PredShiftSatReg {
                    zdn: 4,
                    pg: 1,
                    zm: 2,
                    size: SveSize::B,
                    op,
                },
                "{word:08x}"
            );
        }
    }

    #[test]
    fn sve2_long_shifts() {
        assert_eq!(
            sve(0x450b_a024),
            Op::Sve2ShiftLong {
                zd: 4,
                zn: 1,
                size: SveSize::B,
                top: false,
                shift: 3,
                unsigned: false,
            }
        );
        assert_eq!(
            sve(0x4510_a424),
            Op::Sve2ShiftLong {
                zd: 4,
                zn: 1,
                size: SveSize::H,
                top: true,
                shift: 0,
                unsigned: false,
            }
        );
        assert_eq!(
            sve(0x455f_a824),
            Op::Sve2ShiftLong {
                zd: 4,
                zn: 1,
                size: SveSize::S,
                top: false,
                shift: 31,
                unsigned: true,
            }
        );
        assert_eq!(
            sve(0x450f_ac24),
            Op::Sve2ShiftLong {
                zd: 4,
                zn: 1,
                size: SveSize::B,
                top: true,
                shift: 7,
                unsigned: true,
            }
        );
        for (word, size, top, shift, op) in [
            (0x452d_1024, SveSize::B, false, 3, Sve2NarrowOp::Shrn),
            (0x4530_1424, SveSize::H, true, 16, Sve2NarrowOp::Shrn),
            (0x4528_2024, SveSize::B, false, 8, Sve2NarrowOp::Sqshrn),
            (0x457f_2424, SveSize::S, true, 1, Sve2NarrowOp::Sqshrn),
            (0x452d_0024, SveSize::B, false, 3, Sve2NarrowOp::Sqshrun),
            (0x4530_0424, SveSize::H, true, 16, Sve2NarrowOp::Sqshrun),
            (0x4528_3024, SveSize::B, false, 8, Sve2NarrowOp::Uqshrn),
            (0x4560_3424, SveSize::S, true, 32, Sve2NarrowOp::Uqshrn),
            (0x452d_2824, SveSize::B, false, 3, Sve2NarrowOp::Sqrshrn),
            (0x4530_2c24, SveSize::H, true, 16, Sve2NarrowOp::Sqrshrn),
            (0x4528_3824, SveSize::B, false, 8, Sve2NarrowOp::Uqrshrn),
            (0x457f_3c24, SveSize::S, true, 1, Sve2NarrowOp::Uqrshrn),
            (0x452d_0824, SveSize::B, false, 3, Sve2NarrowOp::Sqrshrun),
            (0x4530_0c24, SveSize::H, true, 16, Sve2NarrowOp::Sqrshrun),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2ShiftNarrow {
                    zd: 4,
                    zn: 1,
                    size,
                    top,
                    shift,
                    op,
                }
            );
        }
        // A narrowing form cannot target D: the tsz field has no such range.
        assert_eq!(sve(0x45e0_1024), Op::Unallocated);
        for (word, size, top, op) in [
            (0x4528_4024, SveSize::B, false, Sve2XtnOp::Sqxtn),
            (0x4530_4424, SveSize::H, true, Sve2XtnOp::Sqxtn),
            (0x4528_5024, SveSize::B, false, Sve2XtnOp::Sqxtun),
            (0x4560_5424, SveSize::S, true, Sve2XtnOp::Sqxtun),
            (0x4560_4824, SveSize::S, false, Sve2XtnOp::Uqxtn),
            (0x4528_4c24, SveSize::B, true, Sve2XtnOp::Uqxtn),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2Xtn {
                    zd: 4,
                    zn: 1,
                    size,
                    top,
                    op,
                }
            );
        }
    }

    #[test]
    fn sve2_extend_narrow() {
        // The merging class is FEAT_SVE2; every destination width above the source width is
        // allocated, and the source width is carried by the opcode rather than inferred from
        // the destination.
        for (word, size, source, unsigned) in [
            (0x0450_a8c5, SveSize::H, SveSize::B, false),
            (0x0451_a8c5, SveSize::H, SveSize::B, true),
            (0x0490_a8c5, SveSize::S, SveSize::B, false),
            (0x0491_a8c5, SveSize::S, SveSize::B, true),
            (0x04d0_a8c5, SveSize::D, SveSize::B, false),
            (0x04d1_a8c5, SveSize::D, SveSize::B, true),
            (0x0492_a8c5, SveSize::S, SveSize::H, false),
            (0x0493_a8c5, SveSize::S, SveSize::H, true),
            (0x04d2_a8c5, SveSize::D, SveSize::H, false),
            (0x04d3_a8c5, SveSize::D, SveSize::H, true),
            (0x04d4_a8c5, SveSize::D, SveSize::S, false),
            (0x04d5_a8c5, SveSize::D, SveSize::S, true),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2Extend {
                    zdn: 5,
                    pg: 2,
                    zn: 6,
                    size,
                    source,
                    unsigned,
                    merging: true,
                }
            );
        }
        // FEAT_SVE2p2 adds the zeroing class: the same opcodes with bits 21:19 = 000.
        for (word, size, source, unsigned) in [
            (0x0440_a8c5, SveSize::H, SveSize::B, false),
            (0x0441_a8c5, SveSize::H, SveSize::B, true),
            (0x0480_a8c5, SveSize::S, SveSize::B, false),
            (0x0481_a8c5, SveSize::S, SveSize::B, true),
            (0x04c0_a8c5, SveSize::D, SveSize::B, false),
            (0x04c1_a8c5, SveSize::D, SveSize::B, true),
            (0x0482_a8c5, SveSize::S, SveSize::H, false),
            (0x0483_a8c5, SveSize::S, SveSize::H, true),
            (0x04c2_a8c5, SveSize::D, SveSize::H, false),
            (0x04c3_a8c5, SveSize::D, SveSize::H, true),
            (0x04c4_a8c5, SveSize::D, SveSize::S, false),
            (0x04c5_a8c5, SveSize::D, SveSize::S, true),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2Extend {
                    zdn: 5,
                    pg: 2,
                    zn: 6,
                    size,
                    source,
                    unsigned,
                    merging: false,
                }
            );
        }
        // There is no byte-destination extend form, and the destination must be wider than
        // the encoded source (so SXTH .H and SXTW .S are unallocated in both classes).
        for word in [
            0x0410_a8c5,
            0x0452_a8c5,
            0x0494_a8c5,
            0x0400_a8c5,
            0x0442_a8c5,
            0x0484_a8c5,
        ] {
            assert_eq!(sve(word), Op::Unallocated, "{word:08x}");
        }
    }

    #[test]
    fn sve_predicated_integer_ops() {
        use SvePredOp::*;
        let cases = [
            (0x0400_0020, 0, 0, 1, SveSize::B, Add),
            (0x0400_0d25, 5, 3, 9, SveSize::B, Add),
            (0x0440_0462, 2, 1, 3, SveSize::H, Add),
            (0x0480_08a4, 4, 2, 5, SveSize::S, Add),
            (0x04c0_0ce6, 6, 3, 7, SveSize::D, Add),
            (0x0401_0128, 8, 0, 9, SveSize::B, Sub),
            (0x04c1_0dee, 14, 3, 15, SveSize::D, Sub),
            (0x041a_0020, 0, 0, 1, SveSize::B, And),
            (0x045a_0020, 0, 0, 1, SveSize::H, And),
            (0x0498_0462, 2, 1, 3, SveSize::S, Orr),
            (0x0459_08a4, 4, 2, 5, SveSize::H, Eor),
            (0x04d9_0d25, 5, 3, 9, SveSize::D, Eor),
        ];
        for (word, zdn, pg, zm, size, op) in cases {
            assert_eq!(
                sve(word),
                Op::SvePredicate {
                    zdn,
                    pg,
                    zm,
                    size,
                    op
                },
                "{word:08x}"
            );
        }
    }

    #[test]
    fn sve_unpredicated_arithmetic() {
        assert_eq!(
            sve(0x04a1_0000),
            Op::SveArith {
                zd: 0,
                zn: 0,
                zm: 1,
                size: SveSize::S,
                sub: false
            }
        );
        assert_eq!(
            sve(0x0423_0041),
            Op::SveArith {
                zd: 1,
                zn: 2,
                zm: 3,
                size: SveSize::B,
                sub: false
            }
        );
        assert_eq!(
            sve(0x04e9_04a0),
            Op::SveArith {
                zd: 0,
                zn: 5,
                zm: 9,
                size: SveSize::D,
                sub: true
            }
        );
        // UQADD has a different opcode and must not be mistaken for ADD.
        assert!(matches!(
            sve(0x0421_1400),
            Op::SveSatArith {
                op: crate::SveSatOp::Uqadd,
                ..
            }
        ));
    }

    #[test]
    fn sve_compare_shapes_and_new_divide() {
        // CMPNE shares CMPEQ's key and differs in bit 4; CMPLT/CMPLE have no register
        // encoding (the assembler emits CMPGT/CMPGE with swapped sources).
        assert_eq!(
            sve(0x249f_ae16),
            Op::SveCmp {
                pd: 6,
                pg: 3,
                zn: 16,
                zm: 31,
                size: SveSize::S,
                kind: SveCmpKind::Ne
            }
        );
        assert_eq!(
            sve(0x2480_8030),
            Op::SveCmp {
                pd: 0,
                pg: 0,
                zn: 1,
                zm: 0,
                size: SveSize::S,
                kind: SveCmpKind::Gt
            }
        );
        // SDIV/UDIV (FEAT_SVE2), .S and .D only.
        assert_eq!(
            sve(0x0494_16a5),
            Op::Sve2Div {
                zdn: 5,
                pg: 5,
                zm: 21,
                size: SveSize::S,
                unsigned: false
            }
        );
        assert_eq!(
            sve(0x0495_07ca),
            Op::Sve2Div {
                zdn: 10,
                pg: 1,
                zm: 30,
                size: SveSize::S,
                unsigned: true
            }
        );
        assert_eq!(
            sve(0x04d4_0020),
            Op::Sve2Div {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::D,
                unsigned: false
            }
        );
        assert_eq!(
            sve(0x04d5_0020),
            Op::Sve2Div {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::D,
                unsigned: true
            }
        );
        // The byte and halfword element widths are UNDEFINED for SDIV/UDIV.
        assert_eq!(sve(0x0414_16a5), Op::Unallocated);
        assert_eq!(sve(0x0454_16a5), Op::Unallocated);
    }

    #[test]
    fn sve_unpredicated_logical_register() {
        // AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D. The class has no element size and the assembler
        // only accepts the plain `.D` (non-destructive) spelling.
        assert_eq!(
            sve(0x0422_3020),
            Op::SveLogical {
                zd: 0,
                zn: 1,
                zm: 2,
                op: SveLogicalOp::And
            }
        );
        assert_eq!(
            sve(0x0461_3020),
            Op::SveLogical {
                zd: 0,
                zn: 1,
                zm: 1,
                op: SveLogicalOp::Orr
            }
        );
        assert_eq!(
            sve(0x04a2_3020),
            Op::SveLogical {
                zd: 0,
                zn: 1,
                zm: 2,
                op: SveLogicalOp::Eor
            }
        );
        assert_eq!(
            sve(0x04e2_3020),
            Op::SveLogical {
                zd: 0,
                zn: 1,
                zm: 2,
                op: SveLogicalOp::Bic
            }
        );
        // Every register index is decoded, including z31 for all three operands.
        assert_eq!(
            sve(0x04ff_33ff),
            Op::SveLogical {
                zd: 31,
                zn: 31,
                zm: 31,
                op: SveLogicalOp::Bic
            }
        );
        // The reduction decoders must not claim the group: the same word with bit 21 clear is
        // a real reduction, and with it set (and the size field cleared) it is a logical op.
        assert_eq!(
            sve(0x0400_2000),
            Op::SveReduce {
                vd: 0,
                pg: 0,
                zn: 0,
                size: SveSize::B,
                op: SveReduceOp::SAdd
            }
        );
    }

    #[test]
    fn sve_unpredicated_logical_immediate() {
        // AND/ORR/EOR Zdn.T, Zdn.T, #imm. The 13-bit N:immr:imms field uses DecodeBitMasks,
        // and the printed element width is the repeat of the expanded 64-bit pattern.
        assert_eq!(
            sve(0x0582_00e0),
            Op::SveLogicalImm {
                zdn: 0,
                imm: 0xff,
                size: SveSize::D,
                op: SveLogicalImmOp::And
            }
        );
        assert_eq!(
            sve(0x0502_00e0),
            Op::SveLogicalImm {
                zdn: 0,
                imm: 0xff,
                size: SveSize::D,
                op: SveLogicalImmOp::Orr
            }
        );
        assert_eq!(
            sve(0x0542_00e0),
            Op::SveLogicalImm {
                zdn: 0,
                imm: 0xff,
                size: SveSize::D,
                op: SveLogicalImmOp::Eor
            }
        );
        // ORN/EON are ORR/EOR with the inverted immediate.
        assert_eq!(
            sve(0x0503_c6e0),
            Op::SveLogicalImm {
                zdn: 0,
                imm: 0xffff_ffff_ffff_ff00,
                size: SveSize::D,
                op: SveLogicalImmOp::Orr
            }
        );
        assert_eq!(
            sve(0x0543_c6e0),
            Op::SveLogicalImm {
                zdn: 0,
                imm: 0xffff_ffff_ffff_ff00,
                size: SveSize::D,
                op: SveLogicalImmOp::Eor
            }
        );
        // A byte pattern whose repeat is narrower than a byte prints at byte width.
        assert_eq!(
            sve(0x0580_0780),
            Op::SveLogicalImm {
                zdn: 0,
                imm: 0x5555_5555_5555_5555,
                size: SveSize::B,
                op: SveLogicalImmOp::And
            }
        );
        // and z0.h, z0.h, #0xff: the stored value is the full 64-bit repeating pattern, the
        // element size only selects the printed width.
        assert_eq!(
            sve(0x0580_04e0),
            Op::SveLogicalImm {
                zdn: 0,
                imm: 0x00ff_00ff_00ff_00ff,
                size: SveSize::H,
                op: SveLogicalImmOp::And
            }
        );
        assert_eq!(
            sve(0x0580_00e0),
            Op::SveLogicalImm {
                zdn: 0,
                imm: 0x0000_00ff_0000_00ff,
                size: SveSize::S,
                op: SveLogicalImmOp::And
            }
        );
        // The destination is the same register as the source and can be z31.
        assert_eq!(
            sve(0x0582_00ff),
            Op::SveLogicalImm {
                zdn: 31,
                imm: 0xff,
                size: SveSize::D,
                op: SveLogicalImmOp::And
            }
        );
        // imms all ones in the selected element is an architecturally UNDEFINED immediate, so
        // the word stays unallocated rather than decoding to a pattern.
        assert_eq!(sve(0x0500_dfe0), Op::Unallocated);
        // Bits 23:22 = 11 select DUPM (MOV Zd.T, #bitmask), a different class that must not
        // decode as an AND: mov z0.d, #0xff.
        assert_eq!(
            sve(0x05c2_00e0),
            Op::SveDupm {
                zd: 0,
                imm: 0xff,
                size: SveSize::D
            }
        );
    }

    #[test]
    fn sve2_predicated_integer_ops() {
        use Sve2IntOp::*;
        let cases = [
            (0x0488_1523, 3, 5, 9, SveSize::S, Smax),
            (0x04ca_1523, 3, 5, 9, SveSize::D, Smin),
            (0x0449_1523, 3, 5, 9, SveSize::H, Umax),
            (0x040b_1523, 3, 5, 9, SveSize::B, Umin),
            (0x0490_1523, 3, 5, 9, SveSize::S, Mul),
            (0x040c_1523, 3, 5, 9, SveSize::B, Sabd),
            (0x044d_1523, 3, 5, 9, SveSize::H, Uabd),
            (0x4414_9523, 3, 5, 9, SveSize::B, Srhadd),
        ];
        for (word, zdn, pg, zm, size, op) in cases {
            assert_eq!(
                sve(word),
                Op::Sve2PredBinary {
                    zdn,
                    pg,
                    zm,
                    size,
                    op
                },
                "{word:08x}"
            );
        }
        assert_eq!(
            sve(0x4498_8a93),
            Op::Sve2PredSat {
                zdn: 19,
                pg: 2,
                zm: 20,
                size: SveSize::S,
                unsigned: false,
                sub: false
            }
        );
        assert_eq!(
            sve(0x44d9_8ed5),
            Op::Sve2PredSat {
                zdn: 21,
                pg: 3,
                zm: 22,
                size: SveSize::D,
                unsigned: true,
                sub: false
            }
        );
        assert_eq!(
            sve(0x0496_a149),
            Op::Sve2PredUnary {
                zdn: 9,
                pg: 0,
                zn: 10,
                size: SveSize::S,
                op: Sve2UnaryOp::Abs,
                merging: true,
            }
        );
        assert_eq!(
            sve(0x04d7_a58b),
            Op::Sve2PredUnary {
                zdn: 11,
                pg: 1,
                zn: 12,
                size: SveSize::D,
                op: Sve2UnaryOp::Neg,
                merging: true,
            }
        );
    }

    #[test]
    fn sve2_shifts_by_immediate() {
        assert_eq!(
            sve(0x0443_94e3),
            Op::Sve2PredShift {
                zdn: 3,
                pg: 5,
                size: SveSize::S,
                shift: 7,
                kind: Sve2ShiftKind::Lsl
            }
        );
        assert_eq!(
            sve(0x0400_95e3),
            Op::Sve2PredShift {
                zdn: 3,
                pg: 5,
                size: SveSize::B,
                shift: 1,
                kind: Sve2ShiftKind::Asr
            }
        );
        assert_eq!(
            sve(0x0401_95e3),
            Op::Sve2PredShift {
                zdn: 3,
                pg: 5,
                size: SveSize::B,
                shift: 1,
                kind: Sve2ShiftKind::Lsr
            }
        );
        assert_eq!(
            sve(0x04a5_9fde),
            Op::Sve2ShiftImm {
                zd: 30,
                zn: 30,
                size: SveSize::D,
                shift: 5,
                kind: Sve2ShiftKind::Lsl
            }
        );
        assert_eq!(
            sve(0x042e_97ff),
            Op::Sve2ShiftImm {
                zd: 31,
                zn: 31,
                size: SveSize::B,
                shift: 2,
                kind: Sve2ShiftKind::Lsr
            }
        );
        assert_eq!(
            sve(0x047a_9000),
            Op::Sve2ShiftImm {
                zd: 0,
                zn: 0,
                size: SveSize::S,
                shift: 6,
                kind: Sve2ShiftKind::Asr
            }
        );
        assert_eq!(
            sve(0x450c_f39c),
            Op::Sve2ShiftInsert {
                zd: 28,
                zn: 28,
                size: SveSize::B,
                shift: 4,
                left: false
            }
        );
        assert_eq!(
            sve(0x4547_f7bd),
            Op::Sve2ShiftInsert {
                zd: 29,
                zn: 29,
                size: SveSize::S,
                shift: 7,
                left: true
            }
        );
        // tsize == 0 is reserved for both the predicated and the insert layouts.
        assert_eq!(sve(0x0400_8000), Op::Unallocated);
        assert_eq!(sve(0x4500_f000), Op::Unallocated);
    }

    #[test]
    fn sve2_saturating_sub_halving_and_saturating_unary() {
        use Sve2IntOp::*;
        for (word, zdn, pg, zm, size, op) in [
            (0x4410_8128, 8, 0, 9, SveSize::B, Shadd),
            (0x44d0_8d8b, 11, 3, 12, SveSize::D, Shadd),
            (0x4411_91ac, 12, 4, 13, SveSize::B, Uhadd),
            (0x44d1_9e0f, 15, 7, 16, SveSize::D, Uhadd),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2PredBinary {
                    zdn,
                    pg,
                    zm,
                    size,
                    op
                },
                "{word:08x}"
            );
        }
        for (word, zdn, pg, zm, size, unsigned) in [
            (0x441a_8020, 0, 0, 1, SveSize::B, false),
            (0x445a_8441, 1, 1, 2, SveSize::H, false),
            (0x449a_8862, 2, 2, 3, SveSize::S, false),
            (0x44da_8c83, 3, 3, 4, SveSize::D, false),
            (0x441b_90a4, 4, 4, 5, SveSize::B, true),
            (0x44db_9d07, 7, 7, 8, SveSize::D, true),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2PredSat {
                    zdn,
                    pg,
                    zm,
                    size,
                    unsigned,
                    sub: true
                },
                "{word:08x}"
            );
        }
        for (word, zdn, pg, zn, size, op) in [
            (0x4408_a230, 16, 0, 17, SveSize::B, Sve2UnaryOp::Sqabs),
            (0x44c8_ae93, 19, 3, 20, SveSize::D, Sve2UnaryOp::Sqabs),
            (0x4409_b2b4, 20, 4, 21, SveSize::B, Sve2UnaryOp::Sqneg),
            (0x44c9_bf17, 23, 7, 24, SveSize::D, Sve2UnaryOp::Sqneg),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2PredUnary {
                    zdn,
                    pg,
                    zn,
                    size,
                    op,
                    merging: true,
                },
                "{word:08x}"
            );
        }
    }

    #[test]
    fn sve2_multiply_high_and_shift_by_register() {
        for (word, zd, zn, zm, size, rounding) in [
            (0x0425_7084, 4, 4, 5, SveSize::B, false),
            (0x04e8_70e7, 7, 7, 8, SveSize::D, false),
            (0x0429_7508, 8, 8, 9, SveSize::B, true),
            (0x04ec_756b, 11, 11, 12, SveSize::D, true),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2MulH {
                    zd,
                    zn,
                    zm,
                    size,
                    rounding
                },
                "{word:08x}"
            );
        }
        for (word, zdn, pg, zm, size, kind) in [
            (0x0410_8338, 24, 0, 25, SveSize::B, Sve2ShiftKind::Asr),
            (0x04d0_8f9b, 27, 3, 28, SveSize::D, Sve2ShiftKind::Asr),
            (0x0411_93bc, 28, 4, 29, SveSize::B, Sve2ShiftKind::Lsr),
            (0x04d1_9c1f, 31, 7, 0, SveSize::D, Sve2ShiftKind::Lsr),
            (0x0413_8020, 0, 0, 1, SveSize::B, Sve2ShiftKind::Lsl),
            (0x04d3_8c83, 3, 3, 4, SveSize::D, Sve2ShiftKind::Lsl),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2PredShiftReg {
                    zdn,
                    pg,
                    zm,
                    size,
                    kind
                },
                "{word:08x}"
            );
        }
    }

    #[test]
    fn sve2_rounding_shifts_and_bottom_top_widening() {
        // Encodings assembled with binutils 2.42 from -march=armv8-a+sve2 sources.
        for (word, zdn, pg, size, shift) in [
            (0x040c_8da5, 5, 3, SveSize::B, 3),
            (0x040c_86e6, 6, 1, SveSize::H, 9),
            (0x044c_89e7, 7, 2, SveSize::S, 17),
            (0x048c_93e8, 8, 4, SveSize::D, 33),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2PredShiftRound {
                    zdn,
                    pg,
                    size,
                    shift
                },
                "{word:08x}"
            );
        }
        for (word, zda, zn, size, shift) in [
            (0x450e_e949, 9, 10, SveSize::B, 2),
            (0x4519_e98b, 11, 12, SveSize::H, 7),
            (0x4551_e9cd, 13, 14, SveSize::S, 15),
            (0x45c1_ea0f, 15, 16, SveSize::D, 31),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2ShiftRoundAcc {
                    zda,
                    zn,
                    size,
                    shift
                },
                "{word:08x}"
            );
        }
        for (word, zd, zn, zm, size, op) in [
            (0x4553_8251, 17, 18, 19, SveSize::B, Sve2WideOp::SaddlBt),
            (0x4596_82b4, 20, 21, 22, SveSize::H, Sve2WideOp::SaddlBt),
            (0x45d9_8317, 23, 24, 25, SveSize::S, Sve2WideOp::SaddlBt),
            (0x455c_8b7a, 26, 27, 28, SveSize::B, Sve2WideOp::SsublBt),
            (0x459f_8bdd, 29, 30, 31, SveSize::H, Sve2WideOp::SsublBt),
            (0x45c2_8820, 0, 1, 2, SveSize::S, Sve2WideOp::SsublBt),
        ] {
            assert_eq!(
                sve(word),
                Op::Sve2Wide {
                    zd,
                    zn,
                    zm,
                    size,
                    top: false,
                    op
                },
                "{word:08x}"
            );
        }
    }

    #[test]
    fn sve_compare_register_forms_and_aliases() {
        for (word, pd, pg, zn, zm, size, kind) in [
            (0x2401_a000, 0, 0, 0, 1, SveSize::B, SveCmpKind::Eq),
            (0x2442_a421, 1, 1, 1, 2, SveSize::H, SveCmpKind::Eq),
            (0x2483_a842, 2, 2, 2, 3, SveSize::S, SveCmpKind::Eq),
            (0x24c4_ac63, 3, 3, 3, 4, SveSize::D, SveCmpKind::Eq),
            (0x2405_9094, 4, 4, 4, 5, SveSize::B, SveCmpKind::Gt),
            (0x24c8_9cf7, 7, 7, 7, 8, SveSize::D, SveCmpKind::Gt),
            (0x2409_8108, 8, 0, 8, 9, SveSize::B, SveCmpKind::Ge),
            (0x24cc_8d6b, 11, 3, 11, 12, SveSize::D, SveCmpKind::Ge),
        ] {
            assert_eq!(
                sve(word),
                Op::SveCmp {
                    pd,
                    pg,
                    zn,
                    zm,
                    size,
                    kind
                },
                "{word:08x}"
            );
        }
        // CMLT/CMLE are aliases of CMPGT/CMPGE with the sources swapped; the encoding is
        // identical, so decode must keep the encoded operand order.
        assert_eq!(
            sve(0x24c0_8030),
            Op::SveCmp {
                pd: 0,
                pg: 0,
                zn: 1,
                zm: 0,
                size: SveSize::D,
                kind: SveCmpKind::Gt
            }
        );
        assert_eq!(
            sve(0x2400_8020),
            Op::SveCmp {
                pd: 0,
                pg: 0,
                zn: 1,
                zm: 0,
                size: SveSize::B,
                kind: SveCmpKind::Ge
            }
        );
    }

    #[test]
    fn sve_table_lookup_forms() {
        for (word, zd, zn, zm, size, count) in [
            (0x0522_3020, 0, 1, 2, SveSize::B, 1),
            (0x0525_2862, 2, 3, 5, SveSize::B, 2),
            (0x0566_30a4, 4, 5, 6, SveSize::H, 1),
            (0x05a8_30e6, 6, 7, 8, SveSize::S, 1),
            (0x05ea_3128, 8, 9, 10, SveSize::D, 1),
            (0x056d_296a, 10, 11, 13, SveSize::H, 2),
        ] {
            assert_eq!(
                sve(word),
                Op::SveTbl {
                    zd,
                    zn,
                    zm,
                    size,
                    count
                },
                "{word:08x}"
            );
        }
    }

    #[test]
    fn sve_index_and_vector_incdec() {
        use SveIndexOperand::{Imm, Reg};
        assert_eq!(
            sve(0x043d_40a0),
            Op::SveIndex {
                zd: 0,
                size: SveSize::B,
                first: Imm(5),
                second: Imm(-3)
            }
        );
        assert_eq!(
            sve(0x0422_4c21),
            Op::SveIndex {
                zd: 1,
                size: SveSize::B,
                first: Reg(1),
                second: Reg(2)
            }
        );
        assert_eq!(
            sve(0x047e_4462),
            Op::SveIndex {
                zd: 2,
                size: SveSize::H,
                first: Reg(3),
                second: Imm(-2)
            }
        );
        assert_eq!(
            sve(0x04a4_4863),
            Op::SveIndex {
                zd: 3,
                size: SveSize::S,
                first: Imm(3),
                second: Reg(4)
            }
        );
        assert_eq!(
            sve(0x04e1_4004),
            Op::SveIndex {
                zd: 4,
                size: SveSize::D,
                first: Imm(0),
                second: Imm(1)
            }
        );
        assert_eq!(
            sve(0x04f1_c3e5),
            Op::SveIncDecVector {
                zdn: 5,
                size: SveSize::D,
                dec: false,
                pattern: SvePattern::All,
                mul: 2
            }
        );
        assert_eq!(
            sve(0x04f0_c3e3),
            Op::SveIncDecVector {
                zdn: 3,
                size: SveSize::D,
                dec: false,
                pattern: SvePattern::All,
                mul: 1
            }
        );
        assert_eq!(
            sve(0x04f1_c7e3),
            Op::SveIncDecVector {
                zdn: 3,
                size: SveSize::D,
                dec: true,
                pattern: SvePattern::All,
                mul: 2
            }
        );
        assert_eq!(
            sve(0x04b0_c406),
            Op::SveIncDecVector {
                zdn: 6,
                size: SveSize::S,
                dec: true,
                pattern: SvePattern::Pow2,
                mul: 1
            }
        );
        assert_eq!(
            sve(0x0472_c007),
            Op::SveIncDecVector {
                zdn: 7,
                size: SveSize::H,
                dec: false,
                pattern: SvePattern::Pow2,
                mul: 3
            }
        );
    }

    #[test]
    fn sve_mov_and_movprfx_and_dup() {
        assert_eq!(
            sve(0x0520_c020),
            Op::SveMovPred {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::B
            }
        );
        // MOV predicated carries a four-bit Pg; P8 is encodable here.
        assert_eq!(
            sve(0x0520_e020),
            Op::SveMovPred {
                zdn: 0,
                pg: 8,
                zm: 1,
                size: SveSize::B
            }
        );
        assert_eq!(
            sve(0x05e5_cd25),
            Op::SveMovPred {
                zdn: 5,
                pg: 3,
                zm: 9,
                size: SveSize::D
            }
        );
        // The general SEL form keeps both sources: 0x0522_c020 is sel z0.b, p0, z1.b, z2.b.
        assert_eq!(
            sve(0x0522_c020),
            Op::SveSel {
                zdn: 0,
                pg: 0,
                zn: 1,
                zm: 2,
                size: SveSize::B
            }
        );
        assert_eq!(sve(0x0420_bc20), Op::SveMovprfx { zdn: 0, zm: 1 });
        assert_eq!(
            sve(0x04d0_2d25),
            Op::SveMovprfxPred {
                zdn: 5,
                pg: 3,
                zm: 9,
                size: SveSize::D
            }
        );
        // Bit 16 selects the merging form.
        assert_eq!(
            sve(0x0411_2020),
            Op::SveMovprfxMerge {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::B
            }
        );
        assert_eq!(
            sve(0x04d1_2d25),
            Op::SveMovprfxMerge {
                zdn: 5,
                pg: 3,
                zm: 9,
                size: SveSize::D
            }
        );
        assert_eq!(
            sve(0x0520_3820),
            Op::SveDupScalar {
                zdn: 0,
                rn: 1,
                size: SveSize::B
            }
        );
        assert_eq!(
            sve(0x05e0_38e6),
            Op::SveDupScalar {
                zdn: 6,
                rn: 7,
                size: SveSize::D
            }
        );
    }

    #[test]
    fn sve_cnt_and_scalar_counts() {
        assert_eq!(
            sve(0x041a_a020),
            Op::SveCnt {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::B,
                merging: true,
            }
        );
        assert_eq!(
            sve(0x045a_ad25),
            Op::SveCnt {
                zdn: 5,
                pg: 3,
                zm: 9,
                size: SveSize::H,
                merging: true,
            }
        );
        assert_eq!(
            sve(0x0420_e3e0),
            Op::SveCountScalar {
                rd: 0,
                size: SveSize::B,
                pattern: SvePattern::All,
                mul: 1
            }
        );
        assert_eq!(
            sve(0x04e2_e3e6),
            Op::SveCountScalar {
                rd: 6,
                size: SveSize::D,
                pattern: SvePattern::All,
                mul: 3
            }
        );
        assert_eq!(
            sve(0x04a0_e088),
            Op::SveCountScalar {
                rd: 8,
                size: SveSize::S,
                pattern: SvePattern::Vl(4),
                mul: 1
            }
        );
        assert_eq!(
            sve(0x0430_e7e4),
            Op::SveIncDecScalar {
                rd: 4,
                size: SveSize::B,
                dec: true,
                pattern: SvePattern::All,
                mul: 1
            }
        );
        assert_eq!(
            sve(0x0472_e3e6),
            Op::SveIncDecScalar {
                rd: 6,
                size: SveSize::H,
                dec: false,
                pattern: SvePattern::All,
                mul: 3
            }
        );
        // Pattern field 0b00000 is POW2, 0b11100 is a raw count.
        assert_eq!(
            sve(0x0420_e007),
            Op::SveCountScalar {
                rd: 7,
                size: SveSize::B,
                pattern: SvePattern::Pow2,
                mul: 1
            }
        );
        assert_eq!(
            sve(0x0420_e3a0),
            Op::SveCountScalar {
                rd: 0,
                size: SveSize::B,
                pattern: SvePattern::Mul4,
                mul: 1
            }
        );
    }

    #[test]
    fn sve_while_and_add_immediate() {
        assert_eq!(
            sve(0x2521_1400),
            Op::SveWhile {
                pd: 0,
                rn: 0,
                rm: 1,
                size: SveSize::B,
                unsigned: false,
                or_equal: false,
                less: true,
                is_64: true
            }
        );
        assert_eq!(
            sve(0x2563_1441),
            Op::SveWhile {
                pd: 1,
                rn: 2,
                rm: 3,
                size: SveSize::H,
                unsigned: false,
                or_equal: false,
                less: true,
                is_64: true
            }
        );
        assert_eq!(
            sve(0x25a3_0c51),
            Op::SveWhile {
                pd: 1,
                rn: 2,
                rm: 3,
                size: SveSize::S,
                unsigned: true,
                or_equal: true,
                less: true,
                is_64: false
            }
        );
        assert_eq!(
            sve(0x25e5_1492),
            Op::SveWhile {
                pd: 2,
                rn: 4,
                rm: 5,
                size: SveSize::D,
                unsigned: false,
                or_equal: true,
                less: true,
                is_64: true
            }
        );
        assert_eq!(
            sve(0x2520_c020),
            Op::SveAddSubImm {
                zdn: 0,
                imm: 1,
                shift8: false,
                size: SveSize::B,
                sub: false
            }
        );
        assert_eq!(
            sve(0x25e0_e020),
            Op::SveAddSubImm {
                zdn: 0,
                imm: 1,
                shift8: true,
                size: SveSize::D,
                sub: false
            }
        );
        assert_eq!(
            sve(0x25a1_c067),
            Op::SveAddSubImm {
                zdn: 7,
                imm: 3,
                shift8: false,
                size: SveSize::S,
                sub: true
            }
        );
    }

    #[test]
    fn sve_predicate_instructions() {
        assert_eq!(
            sve(0x2550_c020),
            Op::SvePtest {
                pg: 0,
                pn: 1,
                size: SveSize::B
            }
        );
        assert_eq!(
            sve(0x2550_cce0),
            Op::SvePtest {
                pg: 3,
                pn: 7,
                size: SveSize::B
            }
        );
        assert_eq!(sve(0x2519_f000), Op::SveRdffr { pd: 0 });
        assert_eq!(sve(0x2519_f00f), Op::SveRdffr { pd: 15 });
        assert_eq!(sve(0x2518_f0e9), Op::SveRdffrPred { pd: 9, pg: 7 });
        assert_eq!(sve(0x2528_9120), Op::SveWrffr { pn: 9 });
        assert_eq!(sve(0x252c_9000), Op::SveSetffr);
        assert_eq!(
            sve(0x2518_e3e0),
            Op::SvePtrue {
                pd: 0,
                size: SveSize::B,
                pattern: SvePattern::All
            }
        );
        assert_eq!(
            sve(0x25d8_e047),
            Op::SvePtrue {
                pd: 7,
                size: SveSize::D,
                pattern: SvePattern::Vl(2)
            }
        );
        assert_eq!(
            sve(0x2558_e103),
            Op::SvePtrue {
                pd: 3,
                size: SveSize::H,
                pattern: SvePattern::Vl(8)
            }
        );
        assert_eq!(sve(0x2518_e403), Op::SvePfalse { pd: 3 });
    }

    #[test]
    fn sve_contiguous_load_store() {
        assert_eq!(
            sve(0xa400_a020),
            Op::SveLdSt {
                zt: 0,
                pg: 0,
                rn: 1,
                msize: SveSize::B,
                esize: SveSize::B,
                addr: SveAddr::MulVl(0),
                store: false,
                signed: false
            }
        );
        assert_eq!(
            sve(0xa40f_a024),
            Op::SveLdSt {
                zt: 4,
                pg: 0,
                rn: 1,
                msize: SveSize::B,
                esize: SveSize::B,
                addr: SveAddr::MulVl(-1),
                store: false,
                signed: false
            }
        );
        assert_eq!(
            sve(0xa403_4122),
            Op::SveLdSt {
                zt: 2,
                pg: 0,
                rn: 9,
                msize: SveSize::B,
                esize: SveSize::B,
                addr: SveAddr::Scalar { rm: 3 },
                store: false,
                signed: false
            }
        );
        assert_eq!(
            sve(0xa5e0_a025),
            Op::SveLdSt {
                zt: 5,
                pg: 0,
                rn: 1,
                msize: SveSize::D,
                esize: SveSize::D,
                addr: SveAddr::MulVl(0),
                store: false,
                signed: false
            }
        );
        assert_eq!(
            sve(0xa460_ad25),
            Op::SveLdSt {
                zt: 5,
                pg: 3,
                rn: 9,
                msize: SveSize::B,
                esize: SveSize::D,
                addr: SveAddr::MulVl(0),
                store: false,
                signed: false
            }
        );
        assert_eq!(
            sve(0xe402_e120),
            Op::SveLdSt {
                zt: 0,
                pg: 0,
                rn: 9,
                msize: SveSize::B,
                esize: SveSize::B,
                addr: SveAddr::MulVl(2),
                store: true,
                signed: false
            }
        );
        assert_eq!(
            sve(0xe5e3_4120),
            Op::SveLdSt {
                zt: 0,
                pg: 0,
                rn: 9,
                msize: SveSize::D,
                esize: SveSize::D,
                addr: SveAddr::Scalar { rm: 3 },
                store: true,
                signed: false
            }
        );
    }

    #[test]
    fn sve_rejects_unknown_encodings_without_touching_neon() {
        // Words inside the SVE space that the subset does not implement fall through to
        // Unallocated rather than being guessed at.
        for word in [
            0x0400_8020, // reserved predicated opcode
            0x0500_dfe0, // logical immediate with imms all ones in the selected element
            0xa4e0_2020, // reserved contiguous load opcode
            0x0420_c000, // scalar count with bit 21 clear
            0x2520_e020, // byte ADD with LSL #8 is UNDEFINED
            0x0430_c000, // there is no byte-sized vector INC
        ] {
            assert_eq!(sve(word), Op::Unallocated, "{word:08x}");
        }
        // 0xe400_2000 is now allocated: STNT1B {Zt.D}, Pg, [Zn.D, Xm] (vector base).
        assert_eq!(
            sve(0xe400_2000),
            Op::SveLdnt1Base {
                zt: 0,
                pg: 0,
                zn: 0,
                rm: 0,
                msize: SveSize::B,
                esize: SveSize::D,
                store: true,
                signed: false,
            }
        );
        // Advanced SIMD encodings are never captured by the SVE matcher.
        for word in [
            0x4ea1_8400, // add v0.4s, v0.4s, v1.4s
            0x4e22_cc20, // fmla v0.4s, v1.4s, v2.4s
            0x4c40_7000, // ld1 {v0.16b}, [x0]
            0x4e02_0020, // tbl v0.16b, {v1.16b}, v2.16b
            0x4e03_1c00, // mov v0.b[1], w0
            0x4e04_0c20, // dup v0.4s, w1
            0x4f00_0400, // movi v0.4s, #0
            0x0e20_5820, // cnt v0.8b, v1.8b
            0x6e22_1c20, // eor v0.16b, v1.16b, v2.16b
        ] {
            assert_eq!(
                decode(word, 0x4000, &Persona::baseline()).op,
                Op::Simd { word },
                "{word:08x}"
            );
        }
    }

    #[test]
    fn scalar_binary16_is_left_to_the_simd_path() {
        // FEAT_FP16 scalar arithmetic reuses the scalar FP encoding with type 11; the
        // interpreter owns those words, so the decoder must not turn them into the binary64
        // lookalikes. The two-register miscellaneous conversion shape reads like binary64 but
        // has its own opcode layout and is left raw as well.
        for word in [
            0x1EE2_2820, // fadd h0, h1, h2
            0x1EE2_1820, // fdiv h0, h1, h2
            0x1FC2_0C20, // fmadd h0, h1, h2, h3
            0x1EE0_C020, // fabs h0, h1
            0x1EE1_2000, // fcmp h0, h1
            0x1E63_C020, // fcvt h0, d1
            0x1EE2_C020, // fcvt d0, h1
            0x1EE0_4020, // fmov h0, h1
            0x9EE6_0020, // fmov x0, h1
            0x1EEE_1000, // fmov h0, #1.0
            0x5E79_A820, // fcvtns h0, h1
            0x5E79_D820, // scvtf h0, h1
            0x5EF8_D820, // fcmeq h0, h1, #0.0
            0x5F1F_E400, // scvtf h0, h1, #1
        ] {
            assert_eq!(
                decode(word, 0x4000, &Persona::baseline()).op,
                Op::Simd { word },
                "{word:08x}"
            );
        }
        // The binary32/binary64 forms keep their structured decode.
        assert_eq!(
            d(0x1E22_2820),
            Op::FpBinary {
                rd: 0,
                rn: 1,
                rm: 2,
                op: FpBinaryOp::Add,
                is_double: false
            }
        );
        assert_eq!(
            d(0x1E62_2820),
            Op::FpBinary {
                rd: 0,
                rn: 1,
                rm: 2,
                op: FpBinaryOp::Add,
                is_double: true
            }
        );
        // The scalar two-register miscellaneous conversion shape also stays raw.
        assert_eq!(d(0x5E21_A820), Op::Simd { word: 0x5E21_A820 });
    }

    #[test]
    fn crypto_decodes_the_assembler_encodings() {
        // Every word here was produced by aarch64-linux-gnu-as 2.42 with
        // -march=armv8.2-a+crypto (+sha3+sm4 for the unsupported list below).
        assert_eq!(
            d(0x0EE2_E020),
            Op::Pmull {
                rd: 0,
                rn: 1,
                rm: 2,
                size: PmullSize::D,
                upper: false
            }
        );
        assert_eq!(
            d(0x4EE5_E083),
            Op::Pmull {
                rd: 3,
                rn: 4,
                rm: 5,
                size: PmullSize::D,
                upper: true
            }
        );
        assert_eq!(
            d(0x0E28_E0E6),
            Op::Pmull {
                rd: 6,
                rn: 7,
                rm: 8,
                size: PmullSize::H,
                upper: false
            }
        );
        assert_eq!(
            d(0x4E2B_E149),
            Op::Pmull {
                rd: 9,
                rn: 10,
                rm: 11,
                size: PmullSize::H,
                upper: true
            }
        );
        assert_eq!(
            d(0x0EFD_E3DF),
            Op::Pmull {
                rd: 31,
                rn: 30,
                rm: 29,
                size: PmullSize::D,
                upper: false
            }
        );
        assert_eq!(
            d(0x4E3D_E3DF),
            Op::Pmull {
                rd: 31,
                rn: 30,
                rm: 29,
                size: PmullSize::H,
                upper: true
            }
        );
        assert_eq!(
            d(0x4E28_4820),
            Op::Aes {
                rd: 0,
                rn: 1,
                op: AesOp::Ese
            }
        );
        assert_eq!(
            d(0x4E28_5862),
            Op::Aes {
                rd: 2,
                rn: 3,
                op: AesOp::Dse
            }
        );
        assert_eq!(
            d(0x4E28_68A4),
            Op::Aes {
                rd: 4,
                rn: 5,
                op: AesOp::Mc
            }
        );
        assert_eq!(
            d(0x4E28_78E6),
            Op::Aes {
                rd: 6,
                rn: 7,
                op: AesOp::Imc
            }
        );
        assert_eq!(
            d(0x5E02_0020),
            Op::Sha1 {
                rd: 0,
                rn: 1,
                rm: 2,
                op: Sha1Op::C
            }
        );
        assert_eq!(
            d(0x5E05_1083),
            Op::Sha1 {
                rd: 3,
                rn: 4,
                rm: 5,
                op: Sha1Op::P
            }
        );
        assert_eq!(
            d(0x5E08_20E6),
            Op::Sha1 {
                rd: 6,
                rn: 7,
                rm: 8,
                op: Sha1Op::M
            }
        );
        assert_eq!(
            d(0x5E0B_3149),
            Op::Sha1 {
                rd: 9,
                rn: 10,
                rm: 11,
                op: Sha1Op::Su0
            }
        );
        assert_eq!(
            d(0x5E28_09AC),
            Op::Sha1 {
                rd: 12,
                rn: 13,
                rm: 0,
                op: Sha1Op::H
            }
        );
        assert_eq!(
            d(0x5E28_19EE),
            Op::Sha1 {
                rd: 14,
                rn: 15,
                rm: 0,
                op: Sha1Op::Su1
            }
        );
        assert_eq!(
            d(0x5E12_4230),
            Op::Sha256 {
                rd: 16,
                rn: 17,
                rm: 18,
                op: Sha256Op::H
            }
        );
        assert_eq!(
            d(0x5E15_5293),
            Op::Sha256 {
                rd: 19,
                rn: 20,
                rm: 21,
                op: Sha256Op::H2
            }
        );
        assert_eq!(
            d(0x5E28_2AF6),
            Op::Sha256 {
                rd: 22,
                rn: 23,
                rm: 0,
                op: Sha256Op::Su0
            }
        );
        assert_eq!(
            d(0x5E1A_6338),
            Op::Sha256 {
                rd: 24,
                rn: 25,
                rm: 26,
                op: Sha256Op::Su1
            }
        );
    }

    #[test]
    fn crypto_masks_cover_only_the_register_fields() {
        // If a mask were too wide it would alias another instruction; if too narrow it would
        // reject valid register numbers. Sweep every field value for each family.
        let regs = [0u32, 1, 7, 16, 30, 31];
        for &rd in &regs {
            for &rn in &regs {
                for &rm in &regs {
                    let low = (rm << 16) | (rn << 5) | rd;
                    for (base, op) in [
                        (0x4E28_4800, AesOp::Ese),
                        (0x4E28_5800, AesOp::Dse),
                        (0x4E28_6800, AesOp::Mc),
                        (0x4E28_7800, AesOp::Imc),
                    ] {
                        assert_eq!(
                            d(base | (rn << 5) | rd),
                            Op::Aes {
                                rd: rd as Reg,
                                rn: rn as Reg,
                                op
                            },
                            "{:08x}",
                            base | (rn << 5) | rd
                        );
                    }
                    for (base, op) in [
                        (0x5E00_0000, Sha1Op::C),
                        (0x5E00_1000, Sha1Op::P),
                        (0x5E00_2000, Sha1Op::M),
                        (0x5E00_3000, Sha1Op::Su0),
                    ] {
                        assert_eq!(
                            d(base | low),
                            Op::Sha1 {
                                rd: rd as Reg,
                                rn: rn as Reg,
                                rm: rm as Reg,
                                op
                            }
                        );
                    }
                    for (base, op) in [
                        (0x5E00_4000, Sha256Op::H),
                        (0x5E00_5000, Sha256Op::H2),
                        (0x5E00_6000, Sha256Op::Su1),
                    ] {
                        assert_eq!(
                            d(base | low),
                            Op::Sha256 {
                                rd: rd as Reg,
                                rn: rn as Reg,
                                rm: rm as Reg,
                                op
                            }
                        );
                    }
                    assert_eq!(
                        d(0x5E28_0800 | (rn << 5) | rd),
                        Op::Sha1 {
                            rd: rd as Reg,
                            rn: rn as Reg,
                            rm: 0,
                            op: Sha1Op::H
                        }
                    );
                    assert_eq!(
                        d(0x5E28_1800 | (rn << 5) | rd),
                        Op::Sha1 {
                            rd: rd as Reg,
                            rn: rn as Reg,
                            rm: 0,
                            op: Sha1Op::Su1
                        }
                    );
                    assert_eq!(
                        d(0x5E28_2800 | (rn << 5) | rd),
                        Op::Sha256 {
                            rd: rd as Reg,
                            rn: rn as Reg,
                            rm: 0,
                            op: Sha256Op::Su0
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn pmull_masks_cover_only_the_register_fields() {
        // Sweep every register field for all four decoded forms.
        let regs = [0u32, 1, 7, 16, 30, 31];
        for &rd in &regs {
            for &rn in &regs {
                for &rm in &regs {
                    let fields = (rm << 16) | (rn << 5) | rd;
                    for (base, size, upper) in [
                        (0x0EE0_E000, PmullSize::D, false),
                        (0x4EE0_E000, PmullSize::D, true),
                        (0x0E20_E000, PmullSize::H, false),
                        (0x4E20_E000, PmullSize::H, true),
                    ] {
                        assert_eq!(
                            d(base | fields),
                            Op::Pmull {
                                rd: rd as Reg,
                                rn: rn as Reg,
                                rm: rm as Reg,
                                size,
                                upper
                            },
                            "{:08x}",
                            base | fields
                        );
                    }
                }
            }
        }
        // Neighbouring size, reserved-bit and regular NEON words must not be captured.
        for word in [
            0x0E60_E020,             // size = 01: not a PMULL opcode
            0x0EA0_E020,             // size = 10
            0x0E20_E420,             // opcode bits 15:10 differ
            0x2EE0_E020,             // bit 29 set: not the Q form
            0x0EE0_E020 | (1 << 29), // reserved bit
            0x0E22_8420,             // add v0.8b, v1.8b, v2.8b
            0x0E20_5820,             // cnt v0.8b, v1.8b
        ] {
            assert!(
                !matches!(d(word), Op::Pmull { .. }),
                "{word:08x} decoded as PMULL"
            );
        }
    }

    #[test]
    fn crypto_requires_q_and_rejects_unimplemented_extensions() {
        // Bit 30 is fixed to 1: 0x0E28_4800 is not AESE.
        assert_eq!(d(0x0E28_4820), Op::Simd { word: 0x0E28_4820 });
        // SHA-512, SHA-3 and SM3/SM4 (FEAT_SHA512/SHA3/SM3/SM4) decode to their own raw words,
        // executed by rox-interp's crypto path, never as a lookalike NEON opcode.
        for word in [
            0xCE7D_839B, // sha512h q27, q28, v29.2d
            0xCE60_87FE, // sha512h2 q30, q31, v0.2d
            0xCEC0_8041, // sha512su0 v1.2d, v2.2d
            0xCE65_8883, // sha512su1 v3.2d, v4.2d, v5.2d
            0xCE08_24E6, // eor3 v6.16b, v7.16b, v8.16b, v9.16b
            0xCE6B_8D49, // rax1 v9.2d, v10.2d, v11.2d
            0xCE8E_1DAC, // xar v12.2d, v13.2d, v14.2d, #7
            0xCE30_45EE, // bcax v14.16b, v15.16b, v16.16b, v17.16b
            0xCE54_5672, // sm3ss1 v18.4s, v19.4s, v20.4s, v21.4s
            0xCE58_82F6, // sm3tt1a v22.4s, v23.4s, v24.s[0]
            0xCEC0_8759, // sm4e v25.4s, v26.4s
            0xCE7D_CB9B, // sm4ekey v27.4s, v28.4s, v29.4s
        ] {
            assert_eq!(d(word), Op::Simd { word }, "{word:08x}");
            assert!(crate::is_sha3_sm_word(word), "{word:08x}");
        }
    }

    #[test]
    fn sve2_permute_and_memory() {
        use crate::SveBitwiseOp;
        use crate::SvePermuteKind;
        // zip1 z0.b, z1.b, z3.b / zip2 z0.h ... / uzp1 z0.s ... / trn2 z0.d ...
        assert_eq!(
            d(0x0523_6020),
            Op::SvePermute {
                zd: 0,
                zn: 1,
                zm: 3,
                size: SveSize::B,
                kind: SvePermuteKind::Zip1,
            }
        );
        assert_eq!(
            d(0x0563_6420),
            Op::SvePermute {
                zd: 0,
                zn: 1,
                zm: 3,
                size: SveSize::H,
                kind: SvePermuteKind::Zip2,
            }
        );
        assert_eq!(
            d(0x05a3_6820),
            Op::SvePermute {
                zd: 0,
                zn: 1,
                zm: 3,
                size: SveSize::S,
                kind: SvePermuteKind::Uzp1,
            }
        );
        assert_eq!(
            d(0x05e3_7420),
            Op::SvePermute {
                zd: 0,
                zn: 1,
                zm: 3,
                size: SveSize::D,
                kind: SvePermuteKind::Trn2,
            }
        );
        // zip1 p4.b, p1.b, p2.b / trn2 p4.b, p1.b, p2.b
        assert_eq!(
            d(0x0522_4024),
            Op::SvePPermute {
                pd: 4,
                pn: 1,
                pm: 2,
                kind: SvePermuteKind::Zip1,
            }
        );
        assert_eq!(
            d(0x0522_5424),
            Op::SvePPermute {
                pd: 4,
                pn: 1,
                pm: 2,
                kind: SvePermuteKind::Trn2,
            }
        );
        // bsl/eor3/bcax z5.d, z5.d, z1.d, z3.d
        assert_eq!(
            d(0x0421_3c65),
            Op::SveBitwise {
                zdn: 5,
                zm: 1,
                zk: 3,
                op: SveBitwiseOp::Bsl,
            }
        );
        assert_eq!(
            d(0x0421_3865),
            Op::SveBitwise {
                zdn: 5,
                zm: 1,
                zk: 3,
                op: SveBitwiseOp::Eor3,
            }
        );
        assert_eq!(
            d(0x0461_3865),
            Op::SveBitwise {
                zdn: 5,
                zm: 1,
                zk: 3,
                op: SveBitwiseOp::Bcax,
            }
        );
        // rev z0.b, z1.b; revb/revh/revw z5.[hsd], p4/m, z1.[hsd]
        assert_eq!(
            d(0x0538_3820),
            Op::SveRev {
                zd: 0,
                zn: 1,
                size: SveSize::B,
            }
        );
        assert_eq!(
            d(0x0564_9025),
            Op::SveRevElem {
                zdn: 5,
                pg: 4,
                zm: 1,
                size: SveSize::H,
                unit: SveSize::H,
                merging: true,
            }
        );
        assert_eq!(
            d(0x05e6_9025),
            Op::SveRevElem {
                zdn: 5,
                pg: 4,
                zm: 1,
                size: SveSize::D,
                unit: SveSize::D,
                merging: true,
            }
        );

        // ld1sb {z3.s}, p1/z, [x4, #1, mul vl]
        assert_eq!(
            d(0xa5a1_a483),
            Op::SveLdSt {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::B,
                esize: SveSize::S,
                addr: SveAddr::MulVl(1),
                store: false,
                signed: true,
            }
        );
        // ld1sw {z3.d}, p1/z, [x4, x5, lsl #2]
        assert_eq!(
            d(0xa485_4483),
            Op::SveLdSt {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::S,
                esize: SveSize::D,
                addr: SveAddr::Scalar { rm: 5 },
                store: false,
                signed: true,
            }
        );
        // ld1rqb {z3.b}, p1/z, [x4, #16]
        assert_eq!(
            d(0xa401_2483),
            Op::SveLd1r {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::B,
                imm: 1,
                quad: true,
            }
        );
        // ld1rd {z3.d}, p1/z, [x4, #8]
        assert_eq!(
            d(0x85c1_e483),
            Op::SveLd1r {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::D,
                imm: 1,
                quad: false,
            }
        );
        // ld2b {z3.b, z4.b}, p1/z, [x4, #2, mul vl]
        assert_eq!(
            d(0xa421_e483),
            Op::SveLdStMulti {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::B,
                nregs: 2,
                addr: SveAddr::MulVl(1),
                store: false,
            }
        );
        // st3h {z3.h, z4.h, z5.h}, p1, [x4, #3, mul vl]
        assert_eq!(
            d(0xe4d1_e483),
            Op::SveLdStMulti {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::H,
                nregs: 3,
                addr: SveAddr::MulVl(1),
                store: true,
            }
        );
        // ld4d {z3.d-z6.d}, p1/z, [x4, x5, lsl #3]
        assert_eq!(
            d(0xa5e5_c483),
            Op::SveLdStMulti {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::D,
                nregs: 4,
                addr: SveAddr::Scalar { rm: 5 },
                store: false,
            }
        );
        // st2b {z3.b, z4.b}, p1, [x4, x5]
        assert_eq!(
            d(0xe425_6483),
            Op::SveLdStMulti {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::B,
                nregs: 2,
                addr: SveAddr::Scalar { rm: 5 },
                store: true,
            }
        );
        // ld1b {z3.s}, p1/z, [x4, z5.s, uxtw] (gather)
        assert_eq!(
            d(0x8405_4483),
            Op::SveGather {
                zt: 3,
                pg: 1,
                rn: 4,
                zm: 5,
                msize: SveSize::B,
                esize: SveSize::S,
                store: false,
                signed: false,
                index_signed: false,
            }
        );
        // ld1sw {z3.d}, p1/z, [x4, z5.d]
        assert_eq!(
            d(0xc545_8483),
            Op::SveGather {
                zt: 3,
                pg: 1,
                rn: 4,
                zm: 5,
                msize: SveSize::S,
                esize: SveSize::D,
                store: false,
                signed: true,
                index_signed: false,
            }
        );
        // st1w {z3.s}, p1, [x4, z5.s, uxtw]
        assert_eq!(
            d(0xe545_8483),
            Op::SveGather {
                zt: 3,
                pg: 1,
                rn: 4,
                zm: 5,
                msize: SveSize::S,
                esize: SveSize::S,
                store: true,
                signed: false,
                index_signed: false,
            }
        );
        // ldff1b {z3.d}, p1/z, [x4, x5]
        assert_eq!(
            d(0xa465_6483),
            Op::SveLdFf {
                zt: 3,
                pg: 1,
                rn: 4,
                rm: 5,
                imm: 0,
                msize: SveSize::B,
                esize: SveSize::D,
                signed: false,
                first_fault: true,
            }
        );
        // ldnf1d {z3.d}, p1/z, [x4, #1, mul vl]
        assert_eq!(
            d(0xa5f1_a483),
            Op::SveLdFf {
                zt: 3,
                pg: 1,
                rn: 4,
                rm: 0,
                imm: 1,
                msize: SveSize::D,
                esize: SveSize::D,
                signed: false,
                first_fault: false,
            }
        );
    }

    #[test]
    fn sve_fp_dot_and_matrix() {
        use crate::{SveFmmlaKind, SveFpDotKind};
        // fdot z0.s, z1.h, z2.h / fdot z0.s, z1.h, z0.h[3]
        assert_eq!(
            d(0x6422_8020),
            Op::SveFpDot {
                zda: 0,
                zn: 1,
                zm: 2,
                index: None,
                kind: SveFpDotKind::F16,
            }
        );
        assert_eq!(
            d(0x6438_4020),
            Op::SveFpDot {
                zda: 0,
                zn: 1,
                zm: 0,
                index: Some(3),
                kind: SveFpDotKind::F16,
            }
        );
        // bfdot z0.s, z1.h, z2.h / bfdot z0.s, z1.h, z2.h[1]
        assert_eq!(
            d(0x6462_8020),
            Op::SveFpDot {
                zda: 0,
                zn: 1,
                zm: 2,
                index: None,
                kind: SveFpDotKind::Bf16,
            }
        );
        assert_eq!(
            d(0x646A_4020),
            Op::SveFpDot {
                zda: 0,
                zn: 1,
                zm: 2,
                index: Some(1),
                kind: SveFpDotKind::Bf16,
            }
        );
        // bfmmla and the three FMMLA shapes.
        assert_eq!(
            d(0x6462_E420),
            Op::SveBfmmla {
                zda: 0,
                zn: 1,
                zm: 2,
            }
        );
        assert_eq!(
            d(0x64A2_E420),
            Op::SveFmmla {
                zda: 0,
                zn: 1,
                zm: 2,
                kind: SveFmmlaKind::F32,
            }
        );
        assert_eq!(
            d(0x64E2_E420),
            Op::SveFmmla {
                zda: 0,
                zn: 1,
                zm: 2,
                kind: SveFmmlaKind::F64,
            }
        );
        assert_eq!(
            d(0x6422_E420),
            Op::SveFmmla {
                zda: 0,
                zn: 1,
                zm: 2,
                kind: SveFmmlaKind::F16ToF32,
            }
        );
    }

    #[test]
    fn sve_nontemporal_and_prefetch() {
        // ldnt1b {z0.b}, p0/z, [x0] and stnt1b {z0.b}, p0, [x0]
        assert_eq!(
            d(0xA400_E000),
            Op::SveLdnt1 {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::B,
                addr: SveAddr::MulVl(0),
                store: false,
            }
        );
        assert_eq!(
            d(0xE410_E000),
            Op::SveLdnt1 {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::B,
                addr: SveAddr::MulVl(0),
                store: true,
            }
        );
        // ldnt1h {z3.h}, p4/z, [x12, x5, lsl #1] and stnt1b {z0.b}, p0, [x0, x1]
        assert_eq!(
            d(0xA485_D183),
            Op::SveLdnt1 {
                zt: 3,
                pg: 4,
                rn: 12,
                msize: SveSize::H,
                addr: SveAddr::Scalar { rm: 5 },
                store: false,
            }
        );
        assert_eq!(
            d(0xE401_6000),
            Op::SveLdnt1 {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::B,
                addr: SveAddr::Scalar { rm: 1 },
                store: true,
            }
        );
        // prfh pstl1strm, p2, [x3, #5, mul vl] and prfd pstl1keep, p2, [x3, x4, lsl #3]
        assert_eq!(
            d(0x85C5_2869),
            Op::SvePrf {
                prfop: 9,
                pg: 2,
                rn: 3,
                msize: SveSize::H,
                addr: SveAddr::MulVl(5),
            }
        );
        assert_eq!(
            d(0x8584_C868),
            Op::SvePrf {
                prfop: 8,
                pg: 2,
                rn: 3,
                msize: SveSize::D,
                addr: SveAddr::Scalar { rm: 4 },
            }
        );
        // The prefetch register form must not steal a vector-plus-scalar gather.
        assert!(matches!(
            d(0x8405_4483),
            Op::SveGather {
                msize: SveSize::B,
                esize: SveSize::S,
                ..
            }
        ));
    }

    #[test]
    fn sve_reductions_and_pairwise_add() {
        use crate::{SveFpReduceOp, SveReduceOp};
        // saddv d0, p1, z2.b / uaddv d0, p1, z2.h
        assert_eq!(
            d(0x0400_2440),
            Op::SveReduce {
                vd: 0,
                pg: 1,
                zn: 2,
                size: SveSize::B,
                op: SveReduceOp::SAdd,
            }
        );
        assert_eq!(
            d(0x0441_2440),
            Op::SveReduce {
                vd: 0,
                pg: 1,
                zn: 2,
                size: SveSize::H,
                op: SveReduceOp::UAdd,
            }
        );
        // smaxv d0, p1, z2.d / andv d0, p1, z2.d
        assert_eq!(
            d(0x04C8_2440),
            Op::SveReduce {
                vd: 0,
                pg: 1,
                zn: 2,
                size: SveSize::D,
                op: SveReduceOp::SMax,
            }
        );
        assert_eq!(
            d(0x04DA_2440),
            Op::SveReduce {
                vd: 0,
                pg: 1,
                zn: 2,
                size: SveSize::D,
                op: SveReduceOp::And,
            }
        );
        // fmaxv h0, p1, z2.h / fminnmv d0, p1, z2.d
        assert_eq!(
            d(0x6546_2440),
            Op::SveFpReduce {
                vd: 0,
                pg: 1,
                zn: 2,
                size: SveSize::H,
                op: SveFpReduceOp::Max,
            }
        );
        assert_eq!(
            d(0x65C5_2440),
            Op::SveFpReduce {
                vd: 0,
                pg: 1,
                zn: 2,
                size: SveSize::D,
                op: SveFpReduceOp::MinNm,
            }
        );
        // sadalp z0.s, p1/m, z2.h / uadalp z5.d, p3/m, z9.s
        assert_eq!(
            d(0x4484_A440),
            Op::Sve2AddLongPair {
                zda: 0,
                pg: 1,
                zn: 2,
                size: SveSize::S,
                unsigned: false,
            }
        );
        assert_eq!(
            d(0x44C5_AD25),
            Op::Sve2AddLongPair {
                zda: 5,
                pg: 3,
                zn: 9,
                size: SveSize::D,
                unsigned: true,
            }
        );
        // SADDV reserves size 11 and SADALP size 00.
        assert_eq!(d(0x04C0_2440), Op::Unallocated);
        assert_eq!(d(0x4404_A440), Op::Unallocated);
    }

    #[test]
    fn sve_break_propagate_and_next() {
        // brkpa p0.b, p1/z, p2.b, p3.b / brkpb ...
        assert_eq!(
            d(0x2503_C440),
            Op::SveBrkProp {
                pd: 0,
                pg: 1,
                pn: 2,
                pm: 3,
                before: false,
            }
        );
        assert_eq!(
            d(0x2503_C450),
            Op::SveBrkProp {
                pd: 0,
                pg: 1,
                pn: 2,
                pm: 3,
                before: true,
            }
        );
        // brkn p0.b, p1/z, p2.b, p0.b / brkns p4.b, p1/z, p2.b, p4.b
        assert_eq!(
            d(0x2518_4440),
            Op::SveBrkn {
                pdm: 0,
                pg: 1,
                pn: 2,
                setflags: false,
            }
        );
        assert_eq!(
            d(0x2558_4444),
            Op::SveBrkn {
                pdm: 4,
                pg: 1,
                pn: 2,
                setflags: true,
            }
        );
    }

    #[test]
    fn sve_fp_mla_long() {
        // fmlalb z0.s, z1.h, z2.h / fmlalt z5.s, z9.h, z12.h
        assert_eq!(
            d(0x64A2_8020),
            Op::SveFpMlaLong {
                zda: 0,
                zn: 1,
                zm: 2,
                top: false,
                index: None,
                sub: false,
            }
        );
        assert_eq!(
            d(0x64AC_8525),
            Op::SveFpMlaLong {
                zda: 5,
                zn: 9,
                zm: 12,
                top: true,
                index: None,
                sub: false,
            }
        );
        // fmlslb z0.s, z1.h, z2.h / fmlslt z5.s, z9.h, z12.h
        assert_eq!(
            d(0x64A2_A020),
            Op::SveFpMlaLong {
                zda: 0,
                zn: 1,
                zm: 2,
                top: false,
                index: None,
                sub: true,
            }
        );
        assert_eq!(
            d(0x64AC_A525),
            Op::SveFpMlaLong {
                zda: 5,
                zn: 9,
                zm: 12,
                top: true,
                index: None,
                sub: true,
            }
        );
        // fmlalb z0.s, z1.h, z2.h[3] and fmlalt z0.s, z1.h, z2.h[7] (indexed Zm is Z0-Z7).
        assert_eq!(
            d(0x64AA_4820),
            Op::SveFpMlaLong {
                zda: 0,
                zn: 1,
                zm: 2,
                top: false,
                index: Some(3),
                sub: false,
            }
        );
        assert_eq!(
            d(0x64BA_4C20),
            Op::SveFpMlaLong {
                zda: 0,
                zn: 1,
                zm: 2,
                top: true,
                index: Some(7),
                sub: false,
            }
        );
        // fmlslb z0.s, z1.h, z2.h[0]: the indexed subtract form sets bit 13.
        assert_eq!(
            d(0x64A2_6020),
            Op::SveFpMlaLong {
                zda: 0,
                zn: 1,
                zm: 2,
                top: false,
                index: Some(0),
                sub: true,
            }
        );
    }

    #[test]
    fn sve_dot_products() {
        use crate::SveDotKind;
        // Vector forms: sdot/udot z5.s, z9.b, z12.b and z5.d, z9.h, z12.h.
        assert_eq!(
            d(0x448C_0125),
            Op::SveDot {
                zda: 5,
                zn: 9,
                zm: 12,
                size: SveSize::S,
                kind: SveDotKind::Signed,
                index: None,
            }
        );
        assert_eq!(
            d(0x448C_0525),
            Op::SveDot {
                zda: 5,
                zn: 9,
                zm: 12,
                size: SveSize::S,
                kind: SveDotKind::Unsigned,
                index: None,
            }
        );
        assert_eq!(
            d(0x44CC_0525),
            Op::SveDot {
                zda: 5,
                zn: 9,
                zm: 12,
                size: SveSize::D,
                kind: SveDotKind::Unsigned,
                index: None,
            }
        );
        // Indexed forms reuse the Zm bits for the group index: z0.s, z1.b, z2.b[2] and
        // z0.d, z1.h, z2.h[1].
        assert_eq!(
            d(0x44B2_0020),
            Op::SveDot {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                kind: SveDotKind::Signed,
                index: Some(2),
            }
        );
        assert_eq!(
            d(0x44F2_0020),
            Op::SveDot {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::D,
                kind: SveDotKind::Signed,
                index: Some(1),
            }
        );
        // The FEAT_I8MM mixed-sign indexed forms: sudot and usdot.
        assert_eq!(
            d(0x44A2_1C20),
            Op::SveDot {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                kind: SveDotKind::SignedByUnsigned,
                index: Some(0),
            }
        );
        assert_eq!(
            d(0x44B7_1925),
            Op::SveDot {
                zda: 5,
                zn: 9,
                zm: 7,
                size: SveSize::S,
                kind: SveDotKind::UnsignedBySigned,
                index: Some(2),
            }
        );
        // Unallocated: the mixed forms do not exist for .D.
        assert_eq!(d(0x44E2_1C20), Op::Unallocated);
        // 0x4482_2020 is no longer unallocated: it is the SVE2 CMLA .S #0 encoding.
        assert_eq!(
            d(0x4482_2020),
            Op::Sve2Cmla {
                zdn: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                rot: 0,
                index: None,
            }
        );
    }

    #[test]
    fn sve2_match_hist_and_compact() {
        // match/nmatch p0.b, p1/z, z2.b, z3.b
        assert_eq!(
            d(0x4523_8440),
            Op::SveMatch {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::B,
                negate: false,
            }
        );
        assert_eq!(
            d(0x4523_8450),
            Op::SveMatch {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::B,
                negate: true,
            }
        );
        // match p3.h, p5/z, z7.h, z9.h
        assert_eq!(
            d(0x4569_94E3),
            Op::SveMatch {
                pd: 3,
                pg: 5,
                zn: 7,
                zm: 9,
                size: SveSize::H,
                negate: false,
            }
        );
        // histcnt z5.s, p3/z, z9.s, z12.s and the .D form.
        assert_eq!(
            d(0x45AC_CD25),
            Op::SveHistcnt {
                zd: 5,
                pg: 3,
                zn: 9,
                zm: 12,
                size: SveSize::S,
            }
        );
        assert_eq!(
            d(0x45EC_CD25),
            Op::SveHistcnt {
                zd: 5,
                pg: 3,
                zn: 9,
                zm: 12,
                size: SveSize::D,
            }
        );
        // histseg z5.b, z9.b, z12.b
        assert_eq!(
            d(0x452C_A125),
            Op::SveHistseg {
                zd: 5,
                zn: 9,
                zm: 12,
            }
        );
        // compact z5.s/z5.d: the byte and halfword classes are FEAT_SVE2p2 and stay
        // unallocated.
        assert_eq!(
            d(0x05A1_8D25),
            Op::SveCompact {
                zd: 5,
                pg: 3,
                zn: 9,
                size: SveSize::S,
            }
        );
        assert_eq!(
            d(0x05E1_8D25),
            Op::SveCompact {
                zd: 5,
                pg: 3,
                zn: 9,
                size: SveSize::D,
            }
        );
        // The byte and halfword classes are FEAT_SVE2p2 and now decode.
        assert_eq!(
            d(0x0521_8D25),
            Op::SveCompact {
                zd: 5,
                pg: 3,
                zn: 9,
                size: SveSize::B,
            }
        );
        assert_eq!(
            d(0x0561_8D25),
            Op::SveCompact {
                zd: 5,
                pg: 3,
                zn: 9,
                size: SveSize::H,
            }
        );
        // The tightened REV mask still accepts the real REVB/REVH/REVW words.
        assert_eq!(
            d(0x0564_9025),
            Op::SveRevElem {
                zdn: 5,
                pg: 4,
                zm: 1,
                size: SveSize::H,
                unit: SveSize::H,
                merging: true,
            }
        );
        // `cpy z5.h, p4/m, h1` (CPY from a SIMD&FP scalar), not a COMPACT form.
        assert!(matches!(d(0x0560_9025), Op::SveCpyScalar { simd: true, .. }));
    }

    #[test]
    fn sve_predicate_ops() {
        // cntp x5, p3, p2.b / cntp x5, p15, p14.h / cntp x5, p3, p2.d
        assert_eq!(
            d(0x2520_8C45),
            Op::SveCntp {
                rd: 5,
                pg: 3,
                pn: 2,
                size: SveSize::B,
            }
        );
        assert_eq!(
            d(0x2560_BDC5),
            Op::SveCntp {
                rd: 5,
                pg: 15,
                pn: 14,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x25E0_8C45),
            Op::SveCntp {
                rd: 5,
                pg: 3,
                pn: 2,
                size: SveSize::D,
            }
        );
        // incp x5, p3.b / incp x7, p9.d
        assert_eq!(
            d(0x252C_8865),
            Op::SveIncp {
                rd: 5,
                pn: 3,
                size: SveSize::B,
            }
        );
        assert_eq!(
            d(0x25EC_8927),
            Op::SveIncp {
                rd: 7,
                pn: 9,
                size: SveSize::D,
            }
        );
        // pfirst p5.b, p7, p5.b
        assert_eq!(d(0x2558_C0E5), Op::SvePfirst { pdn: 5, pg: 7 });
        // pnext p9.h, p3, p9.h
        assert_eq!(
            d(0x2559_C469),
            Op::SvePnext {
                pdn: 9,
                pv: 3,
                size: SveSize::H,
            }
        );
        // brka/brkb p0.b, p1/{z,m}, p2.b
        assert_eq!(
            d(0x2510_4440),
            Op::SveBrk {
                pd: 0,
                pg: 1,
                pn: 2,
                merging: false,
                before: false,
            }
        );
        assert_eq!(
            d(0x2510_4450),
            Op::SveBrk {
                pd: 0,
                pg: 1,
                pn: 2,
                merging: true,
                before: false,
            }
        );
        assert_eq!(
            d(0x2590_4450),
            Op::SveBrk {
                pd: 0,
                pg: 1,
                pn: 2,
                merging: true,
                before: true,
            }
        );
        // The predicate logical group and the SEL form.
        assert_eq!(
            d(0x250C_4D25),
            Op::SvePredLogic {
                pd: 5,
                pg: 3,
                pn: 9,
                pm: 12,
                op: crate::SvePredLogicOp::And,
            }
        );
        assert_eq!(
            d(0x258C_4D25),
            Op::SvePredLogic {
                pd: 5,
                pg: 3,
                pn: 9,
                pm: 12,
                op: crate::SvePredLogicOp::Orr,
            }
        );
        assert_eq!(
            d(0x250C_4F25),
            Op::SvePredLogic {
                pd: 5,
                pg: 3,
                pn: 9,
                pm: 12,
                op: crate::SvePredLogicOp::Eor,
            }
        );
        assert_eq!(
            d(0x250C_4D35),
            Op::SvePredLogic {
                pd: 5,
                pg: 3,
                pn: 9,
                pm: 12,
                op: crate::SvePredLogicOp::Bic,
            }
        );
        assert_eq!(
            d(0x258C_4D35),
            Op::SvePredLogic {
                pd: 5,
                pg: 3,
                pn: 9,
                pm: 12,
                op: crate::SvePredLogicOp::Orn,
            }
        );
        assert_eq!(
            d(0x250C_4F35),
            Op::SvePredSel {
                pd: 5,
                pg: 3,
                pn: 9,
                pm: 12,
            }
        );
        // MOV and NOT are aliases of the logical group, not encodings of their own.
        assert_eq!(
            d(0x2589_6525),
            Op::SvePredLogic {
                pd: 5,
                pg: 9,
                pn: 9,
                pm: 9,
                op: crate::SvePredLogicOp::Orr,
            }
        );
        assert_eq!(
            d(0x2503_4F25),
            Op::SvePredLogic {
                pd: 5,
                pg: 3,
                pn: 9,
                pm: 3,
                op: crate::SvePredLogicOp::Eor,
            }
        );
        // The ORR-family o2 forms are NOR and NAND.
        assert!(matches!(
            d(0x258C_4F25),
            Op::SvePredLogicExt {
                op: crate::SvePredLogicOp::Nor,
                flags: false,
                ..
            }
        ));
        assert!(matches!(
            d(0x258C_4F35),
            Op::SvePredLogicExt {
                op: crate::SvePredLogicOp::Nand,
                flags: false,
                ..
            }
        ));
    }

    #[test]
    fn never_panics_on_random_words() {
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let word = state as u32;
            let inst = decode(word, 0x1000, &Persona::baseline());
            assert_eq!(inst.word, word);
        }
    }

    #[test]
    fn sve_floating_point() {
        use crate::{SveFpBinaryOp, SveFpCmpKind, SveFpFmaOp, SveFpUnaryOp};

        // Predicated binary arithmetic: fadd/fsub/fmul/fmax/fmin/fmaxnm/fminnm/fabd/fmulx/fdiv.
        assert_eq!(
            d(0x6580_8020),
            Op::SveFpBinary {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::S,
                op: SveFpBinaryOp::Add,
            }
        );
        assert_eq!(
            d(0x6581_8ca2),
            Op::SveFpBinary {
                zdn: 2,
                pg: 3,
                zm: 5,
                size: SveSize::S,
                op: SveFpBinaryOp::Sub,
            }
        );
        assert_eq!(
            d(0x6582_8440),
            Op::SveFpBinary {
                zdn: 0,
                pg: 1,
                zm: 2,
                size: SveSize::S,
                op: SveFpBinaryOp::Mul,
            }
        );
        assert_eq!(
            d(0x65cd_8860),
            Op::SveFpBinary {
                zdn: 0,
                pg: 2,
                zm: 3,
                size: SveSize::D,
                op: SveFpBinaryOp::Div,
            }
        );
        assert_eq!(
            d(0x6586_80c4),
            Op::SveFpBinary {
                zdn: 4,
                pg: 0,
                zm: 6,
                size: SveSize::S,
                op: SveFpBinaryOp::Max,
            }
        );
        assert_eq!(
            d(0x65c7_84c4),
            Op::SveFpBinary {
                zdn: 4,
                pg: 1,
                zm: 6,
                size: SveSize::D,
                op: SveFpBinaryOp::Min,
            }
        );
        assert_eq!(
            d(0x6584_80c4),
            Op::SveFpBinary {
                zdn: 4,
                pg: 0,
                zm: 6,
                size: SveSize::S,
                op: SveFpBinaryOp::MaxNm,
            }
        );
        assert_eq!(
            d(0x65c5_80c4),
            Op::SveFpBinary {
                zdn: 4,
                pg: 0,
                zm: 6,
                size: SveSize::D,
                op: SveFpBinaryOp::MinNm,
            }
        );
        assert_eq!(
            d(0x6588_8440),
            Op::SveFpBinary {
                zdn: 0,
                pg: 1,
                zm: 2,
                size: SveSize::S,
                op: SveFpBinaryOp::Abd,
            }
        );
        assert_eq!(
            d(0x65ca_8c40),
            Op::SveFpBinary {
                zdn: 0,
                pg: 3,
                zm: 2,
                size: SveSize::D,
                op: SveFpBinaryOp::Mulx,
            }
        );

        // Predicated unary forms, including every FRINT variant.
        assert_eq!(
            d(0x049c_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::S,
                op: SveFpUnaryOp::Abs,
                src_size: None,
                merging: true,
            }
        );
        assert_eq!(
            d(0x04dd_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::D,
                op: SveFpUnaryOp::Neg,
                src_size: None,
                merging: true,
            }
        );
        assert_eq!(
            d(0x658d_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::S,
                op: SveFpUnaryOp::Sqrt,
                src_size: None,
                merging: true,
            }
        );
        for (word, op) in [
            (0x6580_a440, SveFpUnaryOp::RintN),
            (0x65c1_a440, SveFpUnaryOp::RintP),
            (0x6582_b0a3, SveFpUnaryOp::RintM),
            (0x65c3_b0a3, SveFpUnaryOp::RintZ),
            (0x6584_b0a3, SveFpUnaryOp::RintA),
            (0x65c6_b0a3, SveFpUnaryOp::RintX),
            (0x6587_b0a3, SveFpUnaryOp::RintI),
        ] {
            let inst = d(word);
            match inst {
                Op::SveFpUnary { op: decoded, .. } => assert_eq!(decoded, op, "{word:08x}"),
                other => panic!("{word:08x} decoded to {other:?}"),
            }
        }

        // FCVT between single and double precision: the encoded size is the *wide* format.
        assert_eq!(
            d(0x65ca_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::D,
                op: SveFpUnaryOp::CvtSFromD,
                src_size: None,
                merging: true,
            }
        );
        assert_eq!(
            d(0x65cb_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::D,
                op: SveFpUnaryOp::CvtDFromS,
                src_size: None,
                merging: true,
            }
        );
        // Integer conversions, whose encoding repeats the element size in bits 18:17.
        assert_eq!(
            d(0x659c_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::S,
                op: SveFpUnaryOp::CvtZs,
                src_size: None,
                merging: true,
            }
        );
        assert_eq!(
            d(0x65df_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::D,
                op: SveFpUnaryOp::CvtZu,
                src_size: None,
                merging: true,
            }
        );
        assert_eq!(
            d(0x6594_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::S,
                op: SveFpUnaryOp::Scvtf,
                src_size: None,
                merging: true,
            }
        );
        assert_eq!(
            d(0x65d7_a440),
            Op::SveFpUnary {
                zdn: 0,
                pg: 1,
                zn: 2,
                size: SveSize::D,
                op: SveFpUnaryOp::Ucvtf,
                src_size: None,
                merging: true,
            }
        );
        // A conversion whose repeated size disagrees with bits 23:22 is unallocated.
        assert_eq!(d(0x6590_a440), Op::Unallocated);

        // Fused multiply-add family: the FMLA forms keep Zm at 20:16 and Zn at 9:5, while the
        // FMAD forms keep the addend at 20:16 and the multiplier at 9:5.
        assert_eq!(
            d(0x65a1_0000),
            Op::SveFpFma {
                zdn: 0,
                pg: 0,
                zm: 1,
                za: 0,
                size: SveSize::S,
                op: SveFpFmaOp::Mla,
            }
        );
        assert_eq!(
            d(0x65a3_0441),
            Op::SveFpFma {
                zdn: 1,
                pg: 1,
                zm: 3,
                za: 2,
                size: SveSize::S,
                op: SveFpFmaOp::Mla,
            }
        );
        assert_eq!(
            d(0x65e3_8440),
            Op::SveFpFma {
                zdn: 0,
                pg: 1,
                zm: 2,
                za: 3,
                size: SveSize::D,
                op: SveFpFmaOp::Mad,
            }
        );
        for (word, op) in [
            (0x65a1_2000, SveFpFmaOp::Mls),
            (0x65a1_4000, SveFpFmaOp::Nmla),
            (0x65a1_6000, SveFpFmaOp::Nmls),
            (0x65a3_a440, SveFpFmaOp::Msb),
            (0x65e3_c440, SveFpFmaOp::Nmad),
            (0x65e3_e440, SveFpFmaOp::Nmsb),
        ] {
            match d(word) {
                Op::SveFpFma { op: decoded, .. } => assert_eq!(decoded, op, "{word:08x}"),
                other => panic!("{word:08x} decoded to {other:?}"),
            }
        }

        // Unpredicated arithmetic.
        assert_eq!(
            d(0x6582_0020),
            Op::SveFpArith {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                op: SveFpBinaryOp::Add,
            }
        );
        assert_eq!(
            d(0x65c2_0420),
            Op::SveFpArith {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::D,
                op: SveFpBinaryOp::Sub,
            }
        );
        assert_eq!(
            d(0x6585_0883),
            Op::SveFpArith {
                zd: 3,
                zn: 4,
                zm: 5,
                size: SveSize::S,
                op: SveFpBinaryOp::Mul,
            }
        );

        // Compares: register forms carry the relation in bits 15:13 plus bit 4.
        assert_eq!(
            d(0x6583_6440),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::S,
                kind: SveFpCmpKind::Eq,
                zero: false,
            }
        );
        assert_eq!(
            d(0x6583_6450),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::S,
                kind: SveFpCmpKind::Ne,
                zero: false,
            }
        );
        assert_eq!(
            d(0x65c3_4450),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::D,
                kind: SveFpCmpKind::Gt,
                zero: false,
            }
        );
        assert_eq!(
            d(0x6583_4440),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::S,
                kind: SveFpCmpKind::Ge,
                zero: false,
            }
        );
        // CMLT/CMLE are FCMGT/FCMGE with the sources swapped.
        assert_eq!(
            d(0x6582_4470),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 3,
                zm: 2,
                size: SveSize::S,
                kind: SveFpCmpKind::Gt,
                zero: false,
            }
        );
        assert_eq!(
            d(0x65c2_4460),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 3,
                zm: 2,
                size: SveSize::D,
                kind: SveFpCmpKind::Ge,
                zero: false,
            }
        );
        assert_eq!(
            d(0x6583_c440),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::S,
                kind: SveFpCmpKind::Uo,
                zero: false,
            }
        );
        assert_eq!(
            d(0x6583_c450),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::S,
                kind: SveFpCmpKind::AbsGe,
                zero: false,
            }
        );
        assert_eq!(
            d(0x65c3_e450),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::D,
                kind: SveFpCmpKind::AbsGt,
                zero: false,
            }
        );
        // FACGT with bit 4 clear is unallocated.
        assert_eq!(d(0x65c3_e440), Op::Unallocated);
        // Zero comparisons move the relation into bits 20:16 and have no Zm.
        assert_eq!(
            d(0x6592_2440),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 31,
                size: SveSize::S,
                kind: SveFpCmpKind::Eq,
                zero: true,
            }
        );
        assert_eq!(
            d(0x6593_2440),
            Op::SveFpCompare {
                pd: 0,
                pg: 1,
                zn: 2,
                zm: 31,
                size: SveSize::S,
                kind: SveFpCmpKind::Ne,
                zero: true,
            }
        );
        for (word, kind) in [
            (0x6590_2440, SveFpCmpKind::Ge),
            (0x65d0_2450, SveFpCmpKind::Gt),
            (0x6591_2440, SveFpCmpKind::Lt),
            (0x65d1_2450, SveFpCmpKind::Le),
        ] {
            match d(word) {
                Op::SveFpCompare { kind: decoded, .. } => assert_eq!(decoded, kind, "{word:08x}"),
                other => panic!("{word:08x} decoded to {other:?}"),
            }
        }

        // Complex add and multiply-accumulate.
        assert_eq!(
            d(0x6480_8440),
            Op::SveFpCadd {
                zdn: 0,
                pg: 1,
                zm: 2,
                size: SveSize::S,
                rot270: false,
            }
        );
        assert_eq!(
            d(0x64c1_8440),
            Op::SveFpCadd {
                zdn: 0,
                pg: 1,
                zm: 2,
                size: SveSize::D,
                rot270: true,
            }
        );
        assert_eq!(
            d(0x6483_2441),
            Op::SveFpCmla {
                zdn: 1,
                pg: 1,
                zn: 2,
                zm: 3,
                size: SveSize::S,
                rot: 90,
            }
        );
        assert_eq!(
            d(0x6482_0400),
            Op::SveFpCmla {
                zdn: 0,
                pg: 1,
                zn: 0,
                zm: 2,
                size: SveSize::S,
                rot: 0,
            }
        );
        for (word, rot) in [(0x6481_5c63, 180u16), (0x64c7_68a5, 270)] {
            match d(word) {
                Op::SveFpCmla { rot: decoded, .. } => assert_eq!(decoded, rot, "{word:08x}"),
                other => panic!("{word:08x} decoded to {other:?}"),
            }
        }
        // An opcode in the conversion group that the architecture does not allocate stays
        // unallocated (0x6480_a000 is the FEAT_SVE2p2 FCVTNT /Z form now).
        assert_eq!(d(0x6483_a000), Op::Unallocated);

        // Reciprocal estimates and steps.
        assert_eq!(
            d(0x658e_3040),
            Op::SveFpEstimate {
                zd: 0,
                zn: 2,
                size: SveSize::S,
                rsqrt: false,
            }
        );
        assert_eq!(
            d(0x65cf_3040),
            Op::SveFpEstimate {
                zd: 0,
                zn: 2,
                size: SveSize::D,
                rsqrt: true,
            }
        );
        assert_eq!(
            d(0x6582_1800),
            Op::SveFpStep {
                zd: 0,
                zn: 0,
                zm: 2,
                size: SveSize::S,
                rsqrt: false,
            }
        );
        assert_eq!(
            d(0x65c2_1c00),
            Op::SveFpStep {
                zd: 0,
                zn: 0,
                zm: 2,
                size: SveSize::D,
                rsqrt: true,
            }
        );

        // Floating-point immediates.
        assert_eq!(
            d(0x25b9_ce00),
            Op::SveFpDupImm {
                zd: 0,
                imm8: 0x70,
                size: SveSize::S,
            }
        );
        assert_eq!(
            d(0x25f9_d005),
            Op::SveFpDupImm {
                zd: 5,
                imm8: 0x80,
                size: SveSize::D,
            }
        );
        assert_eq!(
            d(0x0591_ce00),
            Op::SveFpCpyImm {
                zdn: 0,
                pg: 1,
                imm8: 0x70,
                size: SveSize::S,
            }
        );
        assert_eq!(
            d(0x05d3_dc05),
            Op::SveFpCpyImm {
                zdn: 5,
                pg: 3,
                imm8: 0xe0,
                size: SveSize::D,
            }
        );

        // Element size 00 is BFloat16 for the FEAT_SVE_B16B16 binary and FMA groups.
        assert_eq!(
            d(0x6500_8020),
            Op::SveBfBinary {
                zdn: 0,
                pg: 0,
                zm: 1,
                op: SveFpBinaryOp::Add,
            }
        );
        assert_eq!(
            d(0x6501_8021),
            Op::SveBfBinary {
                zdn: 1,
                pg: 0,
                zm: 1,
                op: SveFpBinaryOp::Sub,
            }
        );
        assert_eq!(
            d(0x6522_0020),
            Op::SveBfFma {
                zdn: 0,
                pg: 0,
                zm: 2,
                za: 1,
                op: SveFpFmaOp::Mla,
            }
        );
        assert_eq!(
            d(0x6522_2020),
            Op::SveBfFma {
                zdn: 0,
                pg: 0,
                zm: 2,
                za: 1,
                op: SveFpFmaOp::Mls,
            }
        );
        // Opcode 3 of the size-00 binary group (FSUBR) has no BFloat16 form.
        assert_eq!(d(0x6503_8020), Op::Unallocated);

        // FP16 is now part of the surface: arithmetic, unary, compares, FMA and the complex
        // forms all accept every H-sized encoding the assembler emits.
        assert_eq!(
            d(0x6540_8041),
            Op::SveFpBinary {
                zdn: 1,
                pg: 0,
                zm: 2,
                size: SveSize::H,
                op: SveFpBinaryOp::Add,
            }
        );
        assert_eq!(
            d(0x6549_0107),
            Op::SveFpArith {
                zd: 7,
                zn: 8,
                zm: 9,
                size: SveSize::H,
                op: SveFpBinaryOp::Add,
            }
        );
        assert_eq!(
            d(0x045c_a041),
            Op::SveFpUnary {
                zdn: 1,
                pg: 0,
                zn: 2,
                size: SveSize::H,
                op: SveFpUnaryOp::Abs,
                src_size: None,
                merging: true,
            }
        );
        assert_eq!(
            d(0x654d_a041),
            Op::SveFpUnary {
                zdn: 1,
                pg: 0,
                zn: 2,
                size: SveSize::H,
                op: SveFpUnaryOp::Sqrt,
                src_size: None,
                merging: true,
            }
        );
        assert_eq!(
            d(0x6546_a041),
            Op::SveFpUnary {
                zdn: 1,
                pg: 0,
                zn: 2,
                size: SveSize::H,
                op: SveFpUnaryOp::RintX,
                src_size: None,
                merging: true,
            }
        );
        // FCVT covers H<->S and H<->D as well as the previously implemented S<->D pair.
        for (word, op, size) in [
            (0x6588_a041, SveFpUnaryOp::CvtHFromS, SveSize::S),
            (0x6589_a483, SveFpUnaryOp::CvtSFromH, SveSize::S),
            (0x65c8_a041, SveFpUnaryOp::CvtHFromD, SveSize::D),
            (0x65c9_a041, SveFpUnaryOp::CvtDFromH, SveSize::D),
            (0x658a_a041, SveFpUnaryOp::Bfcvt, SveSize::S),
            (0x650a_b149, SveFpUnaryOp::CvtX, SveSize::D),
            (0x6488_a041, SveFpUnaryOp::CvtNtH, SveSize::S),
            (0x6489_a483, SveFpUnaryOp::CvtLtS, SveSize::S),
            (0x648a_b58b, SveFpUnaryOp::Bfcvtnt, SveSize::S),
            (0x64ca_a8c5, SveFpUnaryOp::CvtNtS, SveSize::D),
            (0x64cb_ad07, SveFpUnaryOp::CvtLtD, SveSize::D),
        ] {
            assert_eq!(
                d(word),
                Op::SveFpUnary {
                    zdn: (word & 0x1f) as Reg,
                    pg: ((word >> 10) & 7) as Reg,
                    zn: ((word >> 5) & 0x1f) as Reg,
                    size,
                    op,
                    src_size: None,
                    merging: true,
                },
                "word {word:#010x}"
            );
        }
        assert_eq!(
            d(0x6440_8041),
            Op::SveFpCadd {
                zdn: 1,
                pg: 0,
                zm: 2,
                size: SveSize::H,
                rot270: false,
            }
        );
        assert_eq!(
            d(0x6442_2021),
            Op::SveFpCmla {
                zdn: 1,
                pg: 0,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                rot: 90,
            }
        );
        assert_eq!(
            d(0x6562_0021),
            Op::SveFpFma {
                zdn: 1,
                pg: 0,
                zm: 2,
                za: 1,
                size: SveSize::H,
                op: SveFpFmaOp::Mla,
            }
        );
        assert_eq!(
            d(0x2579_ce01),
            Op::SveFpDupImm {
                zd: 1,
                imm8: 0x70,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x0550_c004),
            Op::SveFpCpyImm {
                zdn: 4,
                pg: 0,
                imm8: 0x00,
                size: SveSize::H,
            }
        );
        // The reciprocal estimates and steps have no half-precision form.
        assert_eq!(d(0x654e_3040), Op::Unallocated);
        assert_eq!(d(0x6540_1c20), Op::Unallocated);

        // The remaining FEAT_SVE2 floating-point group.
        assert_eq!(
            d(0x6558_2041),
            Op::SveFpFadda {
                zdn: 1,
                pg: 0,
                zm: 2,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x6555_8041),
            Op::SveFpFtmad {
                zdn: 1,
                zm: 2,
                imm3: 5,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x0460_b841),
            Op::SveFpFexpa {
                zd: 1,
                zn: 2,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x0463_b041),
            Op::SveFpFtssel {
                zd: 1,
                zn: 2,
                zm: 3,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x6543_0c41),
            Op::SveFpFtsmul {
                zd: 1,
                zn: 2,
                zm: 3,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x651a_a041),
            Op::SveFpFlogb {
                zdn: 1,
                pg: 0,
                zn: 2,
                size: SveSize::H,
                merging: true,
            }
        );
        assert_eq!(
            d(0x64b5_1907),
            Op::SveFpCmlaElem {
                zdn: 7,
                zn: 8,
                zm: 5,
                index: 2,
                rot: 180,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x64e3_1441),
            Op::SveFpCmlaElem {
                zdn: 1,
                zn: 2,
                zm: 3,
                index: 0,
                rot: 90,
                size: SveSize::S,
            }
        );
        assert_eq!(
            d(0x4443_7041),
            Op::Sve2Sqrdml {
                zdn: 1,
                zn: 2,
                zm: 3,
                size: SveSize::H,
                sub: false,
            }
        );
        assert_eq!(
            d(0x448f_75cd),
            Op::Sve2Sqrdml {
                zdn: 13,
                zn: 14,
                zm: 15,
                size: SveSize::S,
                sub: true,
            }
        );
        assert_eq!(
            d(0x4503_d041),
            Op::Sve2Adcl {
                zdn: 1,
                zn: 2,
                zm: 3,
                size: SveSize::S,
                top: false,
            }
        );
        assert_eq!(
            d(0x454c_d56a),
            Op::Sve2Adcl {
                zdn: 10,
                zn: 11,
                zm: 12,
                size: SveSize::D,
                top: true,
            }
        );
    }

    #[test]
    fn sve2_while_pointer_and_vector_base_nontemporal_encodings() {
        assert_eq!(
            d(0x2521_3010),
            Op::SveWhilePtr {
                pd: 0,
                rn: 0,
                rm: 1,
                size: SveSize::B,
                rw: true,
            }
        );
        assert_eq!(
            d(0x25e3_3041),
            Op::SveWhilePtr {
                pd: 1,
                rn: 2,
                rm: 3,
                size: SveSize::D,
                rw: false,
            }
        );
        assert_eq!(
            d(0xc402_c020),
            Op::SveLdnt1Base {
                zt: 0,
                pg: 0,
                zn: 1,
                rm: 2,
                msize: SveSize::B,
                esize: SveSize::D,
                store: false,
                signed: false,
            }
        );
        assert_eq!(
            d(0x8402_8020),
            Op::SveLdnt1Base {
                zt: 0,
                pg: 0,
                zn: 1,
                rm: 2,
                msize: SveSize::B,
                esize: SveSize::S,
                store: false,
                signed: true,
            }
        );
        assert_eq!(
            d(0xc502_8020),
            Op::SveLdnt1Base {
                zt: 0,
                pg: 0,
                zn: 1,
                rm: 2,
                msize: SveSize::S,
                esize: SveSize::D,
                store: false,
                signed: true,
            }
        );
        assert_eq!(
            d(0xe542_2020),
            Op::SveLdnt1Base {
                zt: 0,
                pg: 0,
                zn: 1,
                rm: 2,
                msize: SveSize::S,
                esize: SveSize::S,
                store: true,
                signed: false,
            }
        );
    }

    #[test]
    fn sve2_complex_reversed_shift_and_estimate_encodings() {
        assert_eq!(
            d(0x4500_d820),
            Op::Sve2Cadd {
                zdn: 0,
                zm: 1,
                size: SveSize::B,
                rot: 90,
                saturating: false,
            }
        );
        assert_eq!(
            d(0x4501_d820),
            Op::Sve2Cadd {
                zdn: 0,
                zm: 1,
                size: SveSize::B,
                rot: 90,
                saturating: true,
            }
        );
        assert_eq!(
            d(0x4401_2400),
            Op::Sve2Cmla {
                zdn: 0,
                zn: 0,
                zm: 1,
                size: SveSize::B,
                rot: 90,
                index: None,
            }
        );
        assert_eq!(
            d(0x44a9_6400),
            Op::Sve2Cmla {
                zdn: 0,
                zn: 0,
                zm: 1,
                size: SveSize::H,
                rot: 90,
                index: Some(1),
            }
        );
        assert_eq!(
            d(0x4482_1420),
            Op::Sve2Cdot {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                rot: 90,
                index: None,
            }
        );
        assert_eq!(
            d(0x44ba_4c20),
            Op::Sve2Cdot {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                rot: 270,
                index: Some(3),
            }
        );
        assert_eq!(
            d(0x440c_8020),
            Op::Sve2PredShiftRev {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::B,
                op: Sve2ShiftRegOp::Sqshl,
            }
        );
        assert_eq!(
            d(0x4416_8020),
            Op::Sve2RevSub {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::B,
                op: Sve2RevSubOp::Shsubr,
            }
        );
        assert_eq!(
            d(0x450d_e020),
            Op::Sve2ShiftAcc {
                zda: 0,
                zn: 1,
                size: SveSize::B,
                shift: 3,
                rounding: false,
                unsigned: false,
            }
        );
        assert_eq!(
            d(0x450d_ec20),
            Op::Sve2ShiftAcc {
                zda: 0,
                zn: 1,
                size: SveSize::B,
                shift: 3,
                rounding: true,
                unsigned: true,
            }
        );
        assert_eq!(
            d(0x040d_81a0),
            Op::Sve2PredShiftRoundU {
                zdn: 0,
                pg: 0,
                size: SveSize::B,
                shift: 3,
            }
        );
        assert_eq!(
            d(0x4480_a020),
            Op::Sve2PredUnary {
                zdn: 0,
                pg: 0,
                zn: 1,
                size: SveSize::S,
                op: Sve2UnaryOp::Urecpe,
                merging: true,
            }
        );
        assert_eq!(
            d(0x640a_a020),
            Op::SveFpUnary {
                zdn: 0,
                pg: 0,
                zn: 1,
                size: SveSize::D,
                op: SveFpUnaryOp::CvtXnt,
                src_size: None,
                merging: true,
            }
        );
    }

    #[test]
    fn sve2_wide_extra_encodings() {
        // Words assembled with binutils 2.42 `-march=armv8-a+sve2`.
        assert_eq!(
            d(0x4542_4020),
            Op::Sve2WideWord {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                top: false,
                sub: false,
                unsigned: false,
            }
        );
        assert_eq!(
            d(0x4542_5420),
            Op::Sve2WideWord {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                top: true,
                sub: true,
                unsigned: false,
            }
        );
        assert_eq!(
            d(0x4542_c420),
            Op::Sve2AbsAcc {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                top: true,
                long: true,
                unsigned: false,
            }
        );
        assert_eq!(
            d(0x4502_fc20),
            Op::Sve2AbsAcc {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: false,
                long: false,
                unsigned: true,
            }
        );
        assert_eq!(
            d(0x4582_d020),
            Op::Sve2Sbc {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                top: false,
            }
        );
        assert_eq!(
            d(0x45c2_d420),
            Op::Sve2Sbc {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::D,
                top: true,
            }
        );
        assert_eq!(
            d(0x0422_6420),
            Op::Sve2Pmul {
                zd: 0,
                zn: 1,
                zm: 2
            }
        );
        assert_eq!(
            d(0x0422_6820),
            Op::Sve2MulHigh {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                unsigned: false,
            }
        );
        assert_eq!(
            d(0x04e2_6c20),
            Op::Sve2MulHigh {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::D,
                unsigned: true,
            }
        );
        assert_eq!(
            d(0x4502_9020),
            Op::Sve2EorBt {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: false,
            }
        );
        assert_eq!(
            d(0x4502_9420),
            Op::Sve2EorBt {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                top: true,
            }
        );
        assert_eq!(
            d(0x0522_2c20),
            Op::SveTbx {
                zd: 0,
                zn: 1,
                zm: 2,
                size: SveSize::B,
            }
        );
        assert_eq!(
            d(0x0560_1400),
            Op::SveExtConstruct {
                zd: 0,
                zn: 0,
                imm: 5,
            }
        );
        assert_eq!(
            d(0x052c_8020),
            Op::SveSplice {
                zdn: 0,
                pg: 0,
                zm: 1,
                size: SveSize::B,
            }
        );
    }

    #[test]
    fn sve2_indexed_widening_multiply_encodings() {
        // Words assembled with binutils 2.42 `-march=armv8-a+sve2`.
        assert_eq!(
            d(0x44a6_80a4),
            Op::Sve2WideIndexed {
                zda: 4,
                zn: 5,
                zm: 6,
                size: SveSize::H,
                top: false,
                index: 0,
                op: Sve2WideIndexedOp::Smlal,
            }
        );
        assert_eq!(
            d(0x44be_88a4),
            Op::Sve2WideIndexed {
                zda: 4,
                zn: 5,
                zm: 6,
                size: SveSize::H,
                top: false,
                index: 7,
                op: Sve2WideIndexedOp::Smlal,
            }
        );
        assert_eq!(
            d(0x44f6_8ca4),
            Op::Sve2WideIndexed {
                zda: 4,
                zn: 5,
                zm: 6,
                size: SveSize::S,
                top: true,
                index: 3,
                op: Sve2WideIndexedOp::Smlal,
            }
        );
        assert_eq!(
            d(0x44be_dca4),
            Op::Sve2WideIndexed {
                zda: 4,
                zn: 5,
                zm: 6,
                size: SveSize::H,
                top: true,
                index: 7,
                op: Sve2WideIndexedOp::Umull,
            }
        );
        assert_eq!(
            d(0x44a6_20a4),
            Op::Sve2WideIndexed {
                zda: 4,
                zn: 5,
                zm: 6,
                size: SveSize::H,
                top: false,
                index: 0,
                op: Sve2WideIndexedOp::Sqdmlal,
            }
        );
        assert_eq!(
            d(0x44be_3ca4),
            Op::Sve2WideIndexed {
                zda: 4,
                zn: 5,
                zm: 6,
                size: SveSize::H,
                top: true,
                index: 7,
                op: Sve2WideIndexedOp::Sqdmlsl,
            }
        );
    }

    #[test]
    fn sme_smstart_and_smstop() {
        // Words assembled with binutils 2.42 (-march=armv8-a+sme) and executed by qemu 8.2.2.
        assert_eq!(
            d(0xd503_437f),
            Op::SmeSvcr {
                sm: true,
                za: false,
                start: true
            }
        );
        assert_eq!(
            d(0xd503_457f),
            Op::SmeSvcr {
                sm: false,
                za: true,
                start: true
            }
        );
        assert_eq!(
            d(0xd503_477f),
            Op::SmeSvcr {
                sm: true,
                za: true,
                start: true
            }
        );
        assert_eq!(
            d(0xd503_427f),
            Op::SmeSvcr {
                sm: true,
                za: false,
                start: false
            }
        );
        assert_eq!(
            d(0xd503_447f),
            Op::SmeSvcr {
                sm: false,
                za: true,
                start: false
            }
        );
        assert_eq!(
            d(0xd503_467f),
            Op::SmeSvcr {
                sm: true,
                za: true,
                start: false
            }
        );
        // A field selector of zero is not an allocated MSR SVCR form.
        assert_eq!(d(0xd503_407f), Op::Unallocated);
    }

    #[test]
    fn sme_zero_masks() {
        assert_eq!(d(0xc008_00ff), Op::SmeZero { mask: 0xff });
        assert_eq!(d(0xc008_0011), Op::SmeZero { mask: 0x11 });
        assert_eq!(d(0xc008_0003), Op::SmeZero { mask: 0x03 });
        assert_eq!(d(0xc008_0055), Op::SmeZero { mask: 0x55 });
        // Imm8 is the whole mask field; every value decodes.
        assert_eq!(d(0xc008_00a5), Op::SmeZero { mask: 0xa5 });
    }

    #[test]
    fn sme_mova_tile_and_vector_forms() {
        assert_eq!(
            d(0xc000_0000),
            Op::SmeMova {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: false,
            }
        );
        // Selection registers are W12-W15 in bits 14:13.
        assert_eq!(
            d(0xc000_2000),
            Op::SmeMova {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 13,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: false,
            }
        );
        // .D has eight tiles; tile is the high bit of za_imm and off the low bit.
        assert_eq!(
            d(0xc0c0_0006),
            Op::SmeMova {
                size: SveSize::D,
                tile: 3,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: false,
            }
        );
        assert_eq!(
            d(0xc0c0_0009),
            Op::SmeMova {
                size: SveSize::D,
                tile: 4,
                off: 1,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: false,
            }
        );
        assert_eq!(
            d(0xc080_3caf),
            Op::SmeMova {
                size: SveSize::S,
                tile: 3,
                off: 3,
                ws: 13,
                vertical: false,
                pg: 7,
                zr: 5,
                to_vec: false,
            }
        );
        // Vertical slice (bit 15).
        assert_eq!(
            d(0xc080_8006),
            Op::SmeMova {
                size: SveSize::S,
                tile: 1,
                off: 2,
                ws: 12,
                vertical: true,
                pg: 0,
                zr: 0,
                to_vec: false,
            }
        );
        // Tile to vector has the fixed 00001 field in bits 21:17.
        assert_eq!(
            d(0xc002_0000),
            Op::SmeMova {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: true,
            }
        );
        assert_eq!(
            d(0xc002_7dff),
            Op::SmeMova {
                size: SveSize::B,
                tile: 0,
                off: 15,
                ws: 15,
                vertical: false,
                pg: 7,
                zr: 31,
                to_vec: true,
            }
        );
        assert_eq!(
            d(0xc082_2de5),
            Op::SmeMova {
                size: SveSize::S,
                tile: 3,
                off: 3,
                ws: 13,
                vertical: false,
                pg: 3,
                zr: 5,
                to_vec: true,
            }
        );
        assert_eq!(
            d(0xc042_8904),
            Op::SmeMova {
                size: SveSize::H,
                tile: 1,
                off: 0,
                ws: 12,
                vertical: true,
                pg: 2,
                zr: 4,
                to_vec: true,
            }
        );
        assert_eq!(
            d(0xc0c2_84a3),
            Op::SmeMova {
                size: SveSize::D,
                tile: 2,
                off: 1,
                ws: 12,
                vertical: true,
                pg: 1,
                zr: 3,
                to_vec: true,
            }
        );
        // Quadword MOVA is part of FEAT_SME (not SME2): the encoded immediate is the tile
        // number and the slice index comes from Ws.
        assert_eq!(
            d(0xc0c1_0000),
            Op::SmeMovaQ {
                tile: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: false,
            }
        );
        assert_eq!(
            d(0xc0c3_0000),
            Op::SmeMovaQ {
                tile: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                zr: 0,
                to_vec: true,
            }
        );
    }

    #[test]
    fn sme_ld1_st1_za_forms() {
        assert_eq!(
            d(0xe01f_0000),
            Op::SmeLdSt1 {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                rn: 0,
                rm: 31,
                store: false,
            }
        );
        assert_eq!(
            d(0xe002_7c2f),
            Op::SmeLdSt1 {
                size: SveSize::B,
                tile: 0,
                off: 15,
                ws: 15,
                vertical: false,
                pg: 7,
                rn: 1,
                rm: 2,
                store: false,
            }
        );
        assert_eq!(
            d(0xe045_2c8f),
            Op::SmeLdSt1 {
                size: SveSize::H,
                tile: 1,
                off: 7,
                ws: 13,
                vertical: false,
                pg: 3,
                rn: 4,
                rm: 5,
                store: false,
            }
        );
        assert_eq!(
            d(0xe087_54cf),
            Op::SmeLdSt1 {
                size: SveSize::S,
                tile: 3,
                off: 3,
                ws: 14,
                vertical: false,
                pg: 5,
                rn: 6,
                rm: 7,
                store: false,
            }
        );
        assert_eq!(
            d(0xe0c9_650f),
            Op::SmeLdSt1 {
                size: SveSize::D,
                tile: 7,
                off: 1,
                ws: 15,
                vertical: false,
                pg: 1,
                rn: 8,
                rm: 9,
                store: false,
            }
        );
        assert_eq!(
            d(0xe01f_8140),
            Op::SmeLdSt1 {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: true,
                pg: 0,
                rn: 10,
                rm: 31,
                store: false,
            }
        );
        assert_eq!(
            d(0xe03f_0000),
            Op::SmeLdSt1 {
                size: SveSize::B,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                rn: 0,
                rm: 31,
                store: true,
            }
        );
        assert_eq!(
            d(0xe065_2c8f),
            Op::SmeLdSt1 {
                size: SveSize::H,
                tile: 1,
                off: 7,
                ws: 13,
                vertical: false,
                pg: 3,
                rn: 4,
                rm: 5,
                store: true,
            }
        );
        assert_eq!(
            d(0xe0e9_650f),
            Op::SmeLdSt1 {
                size: SveSize::D,
                tile: 7,
                off: 1,
                ws: 15,
                vertical: false,
                pg: 1,
                rn: 8,
                rm: 9,
                store: true,
            }
        );
        // The quadword LD1Q/ST1Q forms are FEAT_SME, not SME2: bits 24:22 = 111 select
        // 128-bit elements.
        assert_eq!(
            d(0xe1c0_0000),
            Op::SmeLdStQ {
                tile: 0,
                ws: 12,
                vertical: false,
                pg: 0,
                rn: 0,
                rm: 0,
                store: false,
            }
        );
    }

    #[test]
    fn sme_ldr_str_za_and_quadword_forms() {
        // Words assembled with binutils 2.42 (-march=armv8-a+sme).
        assert_eq!(
            d(0xe100_2062),
            Op::SmeZaMem {
                store: false,
                rv: 13,
                rn: 3,
                imm: 2,
            }
        );
        assert_eq!(
            d(0xe120_0060),
            Op::SmeZaMem {
                store: true,
                rv: 12,
                rn: 3,
                imm: 0,
            }
        );
        assert_eq!(
            d(0xc0c1_2045),
            Op::SmeMovaQ {
                tile: 5,
                ws: 13,
                vertical: false,
                pg: 0,
                zr: 2,
                to_vec: false,
            }
        );
        assert_eq!(
            d(0xc0c3_a0a2),
            Op::SmeMovaQ {
                tile: 5,
                ws: 13,
                vertical: true,
                pg: 0,
                zr: 2,
                to_vec: true,
            }
        );
        assert_eq!(
            d(0xe1df_0005),
            Op::SmeLdStQ {
                tile: 5,
                ws: 12,
                vertical: false,
                pg: 0,
                rn: 0,
                rm: 31,
                store: false,
            }
        );
        assert_eq!(
            d(0xe1ff_8005),
            Op::SmeLdStQ {
                tile: 5,
                ws: 12,
                vertical: true,
                pg: 0,
                rn: 0,
                rm: 31,
                store: true,
            }
        );
        // The ordinary byte/halfword/word/doubleword tile-slice forms still decode.
        assert_eq!(
            d(0xe000_0000),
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
            }
        );
    }

    #[test]
    fn sme_addha_addva() {
        // Words assembled with binutils 2.42 (-march=armv9.2-a+sme2+sme-i16i64).
        assert_eq!(
            d(0xc090_2000),
            Op::SmeAddVec {
                va: false,
                size: SveSize::S,
                zad: 0,
                zn: 0,
                pn: 0,
                pm: 1,
            }
        );
        assert_eq!(
            d(0xc091_2000),
            Op::SmeAddVec {
                va: true,
                size: SveSize::S,
                zad: 0,
                zn: 0,
                pn: 0,
                pm: 1,
            }
        );
        assert_eq!(
            d(0xc0d0_8c42),
            Op::SmeAddVec {
                va: false,
                size: SveSize::D,
                zad: 2,
                zn: 2,
                pn: 3,
                pm: 4,
            }
        );
        assert_eq!(
            d(0xc0d1_8c42),
            Op::SmeAddVec {
                va: true,
                size: SveSize::D,
                zad: 2,
                zn: 2,
                pn: 3,
                pm: 4,
            }
        );
        // The 64-bit variant addresses eight ZA tiles (ZAda = ZA0-ZA7), so it uses three tile
        // bits and fixes only bits 4:3. Tiles 4-7 are the half that an over-tight mask misses.
        for (word, va, zad) in [
            (0xc0d0_2004u32, false, 4u8),
            (0xc0d0_8c45, false, 5),
            (0xc0d1_d467, true, 7),
        ] {
            assert_eq!(
                d(word),
                Op::SmeAddVec {
                    va,
                    size: SveSize::D,
                    zad,
                    zn: ((word >> 5) & 31) as u8,
                    pn: ((word >> 10) & 7) as u8,
                    pm: ((word >> 13) & 7) as u8,
                },
                "{word:#010x}"
            );
        }
    }

    #[test]
    fn sme_integer_outer_products() {
        // 32-bit ZA tile from 8-bit sources.
        assert_eq!(
            d(0xa082_2020),
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 0,
                zn: 1,
                zm: 2,
                pn: 0,
                pm: 1,
                unsigned_n: false,
                unsigned_m: false,
                sub: false,
            }
        );
        assert_eq!(
            d(0xa1a2_2020),
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 0,
                zn: 1,
                zm: 2,
                pn: 0,
                pm: 1,
                unsigned_n: true,
                unsigned_m: true,
                sub: false,
            }
        );
        assert_eq!(
            d(0xa084_6871),
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 1,
                zn: 3,
                zm: 4,
                pn: 2,
                pm: 3,
                unsigned_n: false,
                unsigned_m: false,
                sub: true,
            }
        );
        assert_eq!(
            d(0xa1a4_6871),
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 1,
                zn: 3,
                zm: 4,
                pn: 2,
                pm: 3,
                unsigned_n: true,
                unsigned_m: true,
                sub: true,
            }
        );
        // 64-bit ZA tile from 16-bit sources (FEAT_SME_I16I64).
        assert_eq!(
            d(0xa0c6_b0a2),
            Op::SmeOuterInt {
                size: SveSize::H,
                zad: 2,
                zn: 5,
                zm: 6,
                pn: 4,
                pm: 5,
                unsigned_n: false,
                unsigned_m: false,
                sub: false,
            }
        );
        assert_eq!(
            d(0xa1e8_f8f3),
            Op::SmeOuterInt {
                size: SveSize::H,
                zad: 3,
                zn: 7,
                zm: 8,
                pn: 6,
                pm: 7,
                unsigned_n: true,
                unsigned_m: true,
                sub: true,
            }
        );
        // SUMOPA/SUMOPS are signed Zn by unsigned Zm; USMOPA/USMOPS are the other mix.
        assert_eq!(
            d(0xa0a5_6881),
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 1,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                unsigned_n: false,
                unsigned_m: true,
                sub: false,
            }
        );
        assert_eq!(
            d(0xa0a7_b0d2),
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 2,
                zn: 6,
                zm: 7,
                pn: 4,
                pm: 5,
                unsigned_n: false,
                unsigned_m: true,
                sub: true,
            }
        );
        assert_eq!(
            d(0xa185_4483),
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 3,
                zn: 4,
                zm: 5,
                pn: 1,
                pm: 2,
                unsigned_n: true,
                unsigned_m: false,
                sub: false,
            }
        );
        assert_eq!(
            d(0xa181_2010),
            Op::SmeOuterInt {
                size: SveSize::B,
                zad: 0,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                unsigned_n: true,
                unsigned_m: false,
                sub: true,
            }
        );
        // The FEAT_SME_I16I64 64-bit ZA tile takes the same four signedness mixes.
        assert_eq!(
            d(0xa0e5_6885),
            Op::SmeOuterInt {
                size: SveSize::H,
                zad: 5,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                unsigned_n: false,
                unsigned_m: true,
                sub: false,
            }
        );
        assert_eq!(
            d(0xa0e1_2016),
            Op::SmeOuterInt {
                size: SveSize::H,
                zad: 6,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                unsigned_n: false,
                unsigned_m: true,
                sub: true,
            }
        );
        assert_eq!(
            d(0xa1c7_b0c7),
            Op::SmeOuterInt {
                size: SveSize::H,
                zad: 7,
                zn: 6,
                zm: 7,
                pn: 4,
                pm: 5,
                unsigned_n: true,
                unsigned_m: false,
                sub: false,
            }
        );
        assert_eq!(
            d(0xa1c3_6851),
            Op::SmeOuterInt {
                size: SveSize::H,
                zad: 1,
                zn: 2,
                zm: 3,
                pn: 2,
                pm: 3,
                unsigned_n: true,
                unsigned_m: false,
                sub: true,
            }
        );
    }

    #[test]
    fn sme_bf16_widening_outer_products() {
        // BFMOPA/BFMOPS <ZAda>.S, <Pn>/M, <Pm>/M, <Zn>.H, <Zm>.H (FEAT_SME).
        assert_eq!(
            d(0x8185_6881),
            Op::SmeOuterBf {
                zad: 1,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8187_b0d2),
            Op::SmeOuterBf {
                zad: 2,
                zn: 6,
                zm: 7,
                pn: 4,
                pm: 5,
                sub: true,
            }
        );
        assert_eq!(
            d(0x8181_2003),
            Op::SmeOuterBf {
                zad: 3,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                sub: false,
            }
        );
    }

    #[test]
    fn sme_floating_point_outer_products() {
        // FMOPA/FMOPS za0.s, p0/m, p1/m, z0.s, z1.s.
        assert_eq!(
            d(0x8081_2000),
            Op::SmeOuterFp {
                size: SveSize::S,
                zad: 0,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8081_2010),
            Op::SmeOuterFp {
                size: SveSize::S,
                zad: 0,
                zn: 0,
                zm: 1,
                pn: 0,
                pm: 1,
                sub: true,
            }
        );
        assert_eq!(
            d(0x809e_dfe3),
            Op::SmeOuterFp {
                size: SveSize::S,
                zad: 3,
                zn: 31,
                zm: 30,
                pn: 7,
                pm: 6,
                sub: false,
            }
        );
        assert_eq!(
            d(0x809c_97b2),
            Op::SmeOuterFp {
                size: SveSize::S,
                zad: 2,
                zn: 29,
                zm: 28,
                pn: 5,
                pm: 4,
                sub: true,
            }
        );
        // The FEAT_SME_F64F64 64-bit ZA form.
        assert_eq!(
            d(0x80c3_8c42),
            Op::SmeOuterFp {
                size: SveSize::D,
                zad: 2,
                zn: 2,
                zm: 3,
                pn: 3,
                pm: 4,
                sub: false,
            }
        );
        assert_eq!(
            d(0x80c3_8c52),
            Op::SmeOuterFp {
                size: SveSize::D,
                zad: 2,
                zn: 2,
                zm: 3,
                pn: 3,
                pm: 4,
                sub: true,
            }
        );
    }

    #[test]
    fn sme2_zt0_table_and_lookup_forms() {
        // LDR/STR ZT0, ZERO {ZT0}; the base register is encoded in bits 9:5.
        assert_eq!(
            d(0xe11f_8000),
            Op::SmeZt0Mem {
                store: false,
                rn: 0
            }
        );
        assert_eq!(
            d(0xe13f_83e0),
            Op::SmeZt0Mem {
                store: true,
                rn: 31
            }
        );
        assert_eq!(d(0xc048_0001), Op::SmeZt0Zero);
        // Scalar MOVT (debug-only): both directions and the off3 byte offset.
        assert_eq!(
            d(0xc04e_03e0),
            Op::SmeZt0MovtScalar {
                off: 0,
                rt: 0,
                to_gpr: false
            }
        );
        assert_eq!(
            d(0xc04e_73fe),
            Op::SmeZt0MovtScalar {
                off: 7,
                rt: 30,
                to_gpr: false
            }
        );
        assert_eq!(
            d(0xc04c_13e2),
            Op::SmeZt0MovtScalar {
                off: 1,
                rt: 2,
                to_gpr: true
            }
        );
        // MOVT ZT0{[<offs>, MUL VL]}, <Zt> (FEAT_SME_LUTv2): off2 in bits 13:12.
        assert_eq!(d(0xc04f_03e0), Op::SmeZt0MovtVector { off: 0, zt: 0 });
        assert_eq!(d(0xc04f_23e5), Op::SmeZt0MovtVector { off: 2, zt: 5 });

        // LUTI2 single: i4 at bits 17:14, element size at 13:12.
        assert_eq!(
            d(0xc0cc_0040),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 1,
                dstride: 1,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc0cf_c040),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 1,
                dstride: 1,
                two_source: false,
                imm: 15,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc0cd_d0e5),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::H,
                nreg: 1,
                dstride: 1,
                two_source: false,
                imm: 7,
                zd: 5,
                zn: 7
            }
        );
        // LUTI2 two registers: i3 at 17:15 (bit 15 overlaps the index LSB).
        assert_eq!(
            d(0xc08c_4040),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 2,
                dstride: 1,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc08f_c040),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 2,
                dstride: 1,
                two_source: false,
                imm: 7,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc08d_d0c4),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::H,
                nreg: 2,
                dstride: 1,
                two_source: false,
                imm: 3,
                zd: 4,
                zn: 6
            }
        );
        // LUTI2 four registers: i2 at 17:16.
        assert_eq!(
            d(0xc08c_8040),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 4,
                dstride: 1,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc08f_8040),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 4,
                dstride: 1,
                two_source: false,
                imm: 3,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc08d_a148),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::S,
                nreg: 4,
                dstride: 1,
                two_source: false,
                imm: 1,
                zd: 8,
                zn: 10
            }
        );
        // LUTI4 single: i3 at 16:14.
        assert_eq!(
            d(0xc0ca_0040),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 1,
                dstride: 1,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc0cb_c040),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 1,
                dstride: 1,
                two_source: false,
                imm: 7,
                zd: 0,
                zn: 2
            }
        );
        // LUTI4 two registers: i2 at 16:15.
        assert_eq!(
            d(0xc08a_4040),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 2,
                dstride: 1,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc08b_c040),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 2,
                dstride: 1,
                two_source: false,
                imm: 3,
                zd: 0,
                zn: 2
            }
        );
        // LUTI4 four registers, 16-bit and 32-bit: i1 at bit 16.
        assert_eq!(
            d(0xc08a_9040),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::H,
                nreg: 4,
                dstride: 1,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc08b_9040),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::H,
                nreg: 4,
                dstride: 1,
                two_source: false,
                imm: 1,
                zd: 0,
                zn: 2
            }
        );
        assert_eq!(
            d(0xc08b_a0c4),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::S,
                nreg: 4,
                dstride: 1,
                two_source: false,
                imm: 1,
                zd: 4,
                zn: 6
            }
        );
    }

    #[test]
    fn sme2_two_way_outer_products() {
        assert_eq!(
            d(0xa080_0008),
            Op::SmeOuterInt2 {
                zad: 0,
                zn: 0,
                zm: 0,
                pn: 0,
                pm: 0,
                unsigned: false,
                sub: false
            }
        );
        assert_eq!(
            d(0xa180_0008),
            Op::SmeOuterInt2 {
                zad: 0,
                zn: 0,
                zm: 0,
                pn: 0,
                pm: 0,
                unsigned: true,
                sub: false
            }
        );
        assert_eq!(
            d(0xa086_8cba),
            Op::SmeOuterInt2 {
                zad: 2,
                zn: 5,
                zm: 6,
                pn: 3,
                pm: 4,
                unsigned: false,
                sub: true
            }
        );
        assert_eq!(
            d(0xa19e_3ffb),
            Op::SmeOuterInt2 {
                zad: 3,
                zn: 31,
                zm: 30,
                pn: 7,
                pm: 1,
                unsigned: true,
                sub: true
            }
        );
    }

    #[test]
    fn sme2_multi_vector_arithmetic_decode() {
        // Words assembled with llvm-mc 19 from the Arm ARM 2025-12 encoding tables.
        // ADD (to vector, multiple and single vector): the destination group is also the
        // first source, so the tied group is printed twice.
        assert_eq!(
            d(0xc165_a314),
            Op::Sme2VecArith {
                op: Sme2VecOp::Add,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            }
        );
        assert_eq!(
            d(0xc1ad_ab04),
            Op::Sme2VecArith {
                op: Sme2VecOp::Add,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                multi: false,
                zdn: 4,
                zm: 13,
            }
        );
        assert_eq!(
            d(0xc1a1_ab00),
            Op::Sme2VecArith {
                op: Sme2VecOp::Add,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                multi: false,
                zdn: 0,
                zm: 1,
            }
        );

        // ADD/SUB (to array, one source group), two and four ZA vectors.
        assert_eq!(
            d(0xc1a0_1c10),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Add,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Group,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc1e1_7f97),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Add,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Group,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc1a4_3cc3),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::FAdd,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Group,
                rv: 9,
                off: 3,
                zn: 6,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc1e5_5d8a),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::FSub,
                size: SveSize::H,
                bf16: true,
                nreg: 4,
                form: Sme2ZaForm::Group,
                rv: 10,
                off: 2,
                zn: 12,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc1a1_1c18),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Group,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 0,
            }
        );

        // ADD/SUB (to array, multiple and single vector).
        assert_eq!(
            d(0xc122_1818),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Single,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc17d_7a7f),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Single,
                rv: 11,
                off: 7,
                zn: 19,
                zm: 13,
            }
        );

        // ADD/SUB (to array, multiple vectors).
        assert_eq!(
            d(0xc1b0_5a95),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Add,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Multi,
                rv: 10,
                off: 5,
                zn: 20,
                zm: 16,
            }
        );
        assert_eq!(
            d(0xc1a2_1818),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Multi,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1f9_7a9f),
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Multi,
                rv: 11,
                off: 7,
                zn: 20,
                zm: 24,
            }
        );

        // The integer halfword form (hi set with the integer add/sub selector) and a
        // four-register group whose low alignment bit is set are not allocated.
        assert_eq!(d(0xc1a4_1c10), Op::Unallocated);
        assert_eq!(d(0xc1a1_1c50), Op::Unallocated);
    }

    #[test]
    fn sme2_multi_vector_minmax_and_clamp_decode() {
        // Z-register min/max/shift forms, single-register and group sources.
        assert_eq!(
            d(0xc1a5_a014),
            Op::Sme2VecArith {
                op: Sme2VecOp::SMax,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            }
        );
        assert_eq!(
            d(0xc1e0_b820),
            Op::Sme2VecArith {
                op: Sme2VecOp::SMin,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                multi: true,
                zdn: 0,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc16a_b005),
            Op::Sme2VecArith {
                op: Sme2VecOp::UMax,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                multi: true,
                zdn: 4,
                zm: 10,
            }
        );
        assert_eq!(
            d(0xc165_a114),
            Op::Sme2VecArith {
                op: Sme2VecOp::FMax,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            }
        );
        assert_eq!(
            d(0xc125_a114),
            Op::Sme2VecArith {
                op: Sme2VecOp::FMax,
                size: SveSize::H,
                bf16: true,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            }
        );
        assert_eq!(
            d(0xc1a8_b921),
            Op::Sme2VecArith {
                op: Sme2VecOp::FMinNm,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                multi: true,
                zdn: 0,
                zm: 8,
            }
        );
        assert_eq!(
            d(0xc1a5_a414),
            Op::Sme2VecArith {
                op: Sme2VecOp::Sqdmulh,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            }
        );
        assert_eq!(
            d(0xc165_a234),
            Op::Sme2VecArith {
                op: Sme2VecOp::Srshl,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            }
        );
        assert_eq!(
            d(0xc1e8_ba25),
            Op::Sme2VecArith {
                op: Sme2VecOp::Urshl,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                multi: true,
                zdn: 4,
                zm: 8,
            }
        );

        // Clamp: signed and unsigned integer, floating-point and BF16 forms.
        assert_eq!(
            d(0xc168_c5b6),
            Op::Sme2Clamp {
                op: Sme2ClampOp::SClamp,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                zd: 22,
                zn: 13,
                zm: 8,
            }
        );
        assert_eq!(
            d(0xc1a6_cca1),
            Op::Sme2Clamp {
                op: Sme2ClampOp::UClamp,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                zd: 0,
                zn: 5,
                zm: 6,
            }
        );
        assert_eq!(
            d(0xc1e8_c9bc),
            Op::Sme2Clamp {
                op: Sme2ClampOp::FClamp,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                zd: 28,
                zn: 13,
                zm: 8,
            }
        );
        assert_eq!(
            d(0xc126_c8a0),
            Op::Sme2Clamp {
                op: Sme2ClampOp::FClamp,
                size: SveSize::H,
                bf16: true,
                nreg: 4,
                zd: 0,
                zn: 5,
                zm: 6,
            }
        );
    }

    #[test]
    fn sme2_multi_vector_conversion_decode() {
        // Words from the Arm ARM 2025-12 encoding tables, cross-checked with llvm-mc 19.
        // FCVT/FCVTN narrow two single-precision sources into one half-precision register,
        // with bit 5 selecting the interleaved form.
        assert_eq!(
            d(0xc120_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc120_e020),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtN,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        // BFCVT/BFCVTN are the same shape with the 0x60 operation byte.
        assert_eq!(
            d(0xc160_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::BfCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc160_e020),
            Op::Sme2Cvt {
                op: Sme2CvtOp::BfCvtN,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        // SQCVT/UQCVT/SQCVTU: two 32-bit sources narrowed to one 16-bit register.
        assert_eq!(
            d(0xc123_e3df),
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 31,
                zn: 30,
            }
        );
        assert_eq!(
            d(0xc123_e020),
            Op::Sme2Cvt {
                op: Sme2CvtOp::UqCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc163_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvtU,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        // The four-register narrows: bit 23 selects the 16-bit destination from 32-bit
        // sources (clear) or the 8-bit destination from 64-bit sources (set); bit 6 is the
        // interleaved SQCVTN/UQCVTN selector and bit 5 the unsigned selector.
        assert_eq!(
            d(0xc133_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvt,
                to: SveSize::B,
                from: SveSize::S,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc133_e040),
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvtN,
                to: SveSize::B,
                from: SveSize::S,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc133_e060),
            Op::Sme2Cvt {
                op: Sme2CvtOp::UqCvtN,
                to: SveSize::B,
                from: SveSize::S,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc173_e040),
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvtUN,
                to: SveSize::B,
                from: SveSize::S,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc1b3_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvt,
                to: SveSize::H,
                from: SveSize::D,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            }
        );
        // SCVTF/UCVTF, FCVTZS/FCVTZU and the FRINT variants: same-size groups of two or four.
        assert_eq!(
            d(0xc122_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::SCvtF,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc122_e020),
            Op::Sme2Cvt {
                op: Sme2CvtOp::UCvtF,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc121_e3de),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtZs,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 30,
                zn: 30,
            }
        );
        assert_eq!(
            d(0xc121_e020),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtZu,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc1ac_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintA,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc1a8_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintN,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc1a9_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintP,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc1aa_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintM,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc132_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::SCvtF,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 4,
                nsrc: 4,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc131_e020),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtZu,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 4,
                nsrc: 4,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc1bc_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintA,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 4,
                nsrc: 4,
                zd: 0,
                zn: 0,
            }
        );
        // The widening FCVT: one half-precision source into two single-precision registers,
        // with bit 0 clear (the FCVTL selector is a different instruction).
        assert_eq!(
            d(0xc1a0_e000),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtWiden,
                to: SveSize::S,
                from: SveSize::H,
                nreg: 2,
                nsrc: 1,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc1a0_e3fe),
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtWiden,
                to: SveSize::S,
                from: SveSize::H,
                nreg: 2,
                nsrc: 1,
                zd: 30,
                zn: 31,
            }
        );
        // The 8-bit (FP8) narrowing FCVT/BFCVT classes are outside this wave: their
        // operation bytes stay unallocated, and the FCVTL selector is not decoded either.
        assert_eq!(d(0xc124_e000), Op::Unallocated);
        assert_eq!(d(0xc164_e000), Op::Unallocated);
        assert_eq!(d(0xc1a0_e001), Op::Unallocated);
        // A group form with a misaligned four-register destination is not allocated.
        assert_eq!(d(0xc132_e002), Op::Unallocated);
    }

    #[test]
    fn sme2_za_multiply_accumulate_decode() {
        // Words from the Arm ARM 2025-12 encoding tables, cross-checked with llvm-mc 19.
        // FMLA/FMLS single-Zm forms: 110 precision is .S/.D, 111 is .H (size bit clear) or
        // the FEAT_SME_B16B16 BFMLA (size bit set); bit 3 is the subtracting selector.
        assert_eq!(
            d(0xc122_1800),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc122_1840),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 2,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc133_3803),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 4,
                multi: false,
                rv: 9,
                off: 3,
                zn: 0,
                zm: 3,
            }
        );
        assert_eq!(
            d(0xc162_1800),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::D,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc122_1808),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::S,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc122_1c00),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc122_1c08),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc162_1c00),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::BfMla,
                size: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc162_1c08),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::BfMls,
                size: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        // The "multiple vectors" shape consumes a Zm group as well: bit 23 is set, bit 16
        // selects VGx4 in that shape, and the group bases are divided by two (VGx2) or four.
        assert_eq!(
            d(0xc1a2_1800),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a1_1800),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc1a5_1800),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            }
        );
        assert_eq!(
            d(0xc1e2_1800),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::D,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a2_1008),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::H,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a2_1018),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::H,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1e2_1008),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::BfMla,
                size: SveSize::H,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        // An unaligned four-register Zn group is not allocated.
        assert_eq!(d(0xc132_1840), Op::Unallocated);
    }

    #[test]
    fn sme2_indexed_za_multiply_accumulate_decode() {
        // Words from the Arm ARM 2025-12 by-element FMLA/FMLS encoding tables, assembled with
        // llvm-mc 19. The three classes are selected by bits 23:22: 00 is .H/BF16 (bit 12
        // set, bits 5:4 the operation), 01 is .S (bits 5:3 = 000/010) and 11 is .D (bit 5
        // clear, bit 4 the subtract selector). Bit 15 selects VGx4 and bits 14:13 the
        // selection register.
        assert_eq!(
            d(0xc152_0400),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 2,
                rv: 8,
                off: 0,
                index: 1,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc156_2853),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::S,
                nreg: 2,
                rv: 9,
                off: 3,
                index: 2,
                zn: 2,
                zm: 6,
            }
        );
        assert_eq!(
            d(0xc158_cc85),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 4,
                rv: 10,
                off: 5,
                index: 3,
                zn: 4,
                zm: 8,
            }
        );
        assert_eq!(
            d(0xc112_180a),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::H,
                nreg: 2,
                rv: 8,
                off: 2,
                index: 5,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc116_7c99),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::H,
                nreg: 2,
                rv: 11,
                off: 1,
                index: 7,
                zn: 4,
                zm: 6,
            }
        );
        assert_eq!(
            d(0xc114_3068),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::BfMla,
                size: SveSize::H,
                nreg: 2,
                rv: 9,
                off: 0,
                index: 1,
                zn: 2,
                zm: 4,
            }
        );
        assert_eq!(
            d(0xc11a_dd37),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::BfMls,
                size: SveSize::H,
                nreg: 4,
                rv: 10,
                off: 7,
                index: 6,
                zn: 8,
                zm: 10,
            }
        );
        assert_eq!(
            d(0xc1d2_0401),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::D,
                nreg: 2,
                rv: 8,
                off: 1,
                index: 1,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1d6_e090),
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::D,
                nreg: 4,
                rv: 11,
                off: 0,
                index: 0,
                zn: 4,
                zm: 6,
            }
        );
        // A VGx4 group whose bit 6 is set is not an allocated encoding, the .D class has no
        // bit 5 (BFloat16) form, and the .S class only has the 000/010 operation codes. The
        // words with bit 5 set and bit 4 clear are now the FEAT_SME_F8F16 FP8-to-FP16 FDOT
        // by-element class, so a reserved .D probe needs both bits set.
        assert_eq!(d(0xc112_9468), Op::Unallocated);
        assert_eq!(d(0xc1d2_0431), Op::Unallocated);
        assert_eq!(d(0xc152_0028), Op::Unallocated);
    }

    #[test]
    fn sme2_f8f16_fp8_multiply_accumulate_decode() {
        // Words from the Arm ARM 2025-12 FEAT_SME_F8F16 FMLAL encoding tables, assembled
        // with llvm-mc 19 (-mattr=+all). The ZA.H destination is selected by bit 20 in the
        // one-vector shape, bit 2 in the two/four-vector shapes and bit 5 in the
        // multiple-vectors shape; the by-element one-vector shape uses the SMLAL space with
        // bit 12 clear, and the VGx2/VGx4 shapes use the FP class with bit 5 set.
        assert_eq!(
            d(0xc132_0c00),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc132_0c01),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 2,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc136_2c83),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 9,
                off: 6,
                zn: 4,
                zm: 6,
            }
        );
        // The two-register group.
        assert_eq!(
            d(0xc122_0804),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        // The multiple-vectors shape: the Zm group is one register per member.
        assert_eq!(
            d(0xc1a2_0821),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                indexed: false,
                index: 0,
                rv: 8,
                off: 2,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a5_0820),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: true,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            }
        );
        // The four-register group.
        assert_eq!(
            d(0xc136_2885),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: false,
                index: 0,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 6,
            }
        );
        // The by-element shapes take a four-bit index inside every 128-bit segment.
        assert_eq!(
            d(0xc1c2_0c08),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: true,
                index: 7,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc192_1c3c),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 15,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc196_98a5),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: true,
                index: 9,
                rv: 8,
                off: 2,
                zn: 4,
                zm: 6,
            }
        );
        // The FP8 FMLAL has no subtracting sibling and no other opcode in its class: an
        // FMLS-coded word, an FP16 group with the FP8 bit set and an indexed one-vector
        // word with the reserved bit 4 set stay unallocated.
        assert_eq!(d(0xc132_0c08), Op::Unallocated);
        assert_eq!(d(0xc192_1020), Op::Unallocated);
        assert_eq!(d(0xc1c2_0418), Op::Unallocated);
    }

    #[test]
    fn sme2_dot_product_decode() {
        // Words from the Arm ARM 2025-12 tables, cross-checked with clang 18.1.3.
        // 4-way .B to .S single-vector-group forms, two and four ZA vectors.
        assert_eq!(
            d(0xc122_1400),
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc132_1400),
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        // The multiple-vectors shape takes a Zm group; the fields hold base/2 or base/4.
        assert_eq!(
            d(0xc1a2_1400),
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a5_1400),
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            }
        );
        assert_eq!(
            d(0xc1a4_5455),
            Op::Sme2Dot {
                op: Sme2DotOp::U,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                rv: 10,
                off: 5,
                zn: 2,
                zm: 4,
            }
        );
        assert_eq!(
            d(0xc136_3493),
            Op::Sme2Dot {
                op: Sme2DotOp::U,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                rv: 9,
                off: 3,
                zn: 4,
                zm: 6,
            }
        );
        // Mixed signedness exists only in the 4-way 8-bit single-vector-group shape.
        assert_eq!(
            d(0xc122_1418),
            Op::Sme2Dot {
                op: Sme2DotOp::SU,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc122_1408),
            Op::Sme2Dot {
                op: Sme2DotOp::US,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        // 2-way .H to .S forms: bit 22 is set and bit 3 distinguishes the two-way class from
        // the 4-way H-to-D class.
        assert_eq!(
            d(0xc162_1408),
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc162_1418),
            Op::Sme2Dot {
                op: Sme2DotOp::U,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1e2_1408),
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        // 4-way .H to .D (FEAT_SME_I16I64).
        assert_eq!(
            d(0xc162_1400),
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc162_1410),
            Op::Sme2Dot {
                op: Sme2DotOp::U,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1e5_1400),
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            }
        );
        // USDOT also has a multiple-vectors form (there is no SUDOT multiple vectors).
        assert_eq!(
            d(0xc1a2_1408),
            Op::Sme2Dot {
                op: Sme2DotOp::US,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a5_1408),
            Op::Sme2Dot {
                op: Sme2DotOp::US,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            }
        );
        // FDOT (2-way, FP16 to FP32) and BFDOT: 100 operation prefix, class in bits 4:3
        // (single) or bits 5:4 (multiple vectors, with bit 3 zero).
        assert_eq!(
            d(0xc122_1000),
            Op::Sme2Dot {
                op: Sme2DotOp::F,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc132_1000),
            Op::Sme2Dot {
                op: Sme2DotOp::F,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a2_1000),
            Op::Sme2Dot {
                op: Sme2DotOp::F,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a5_1000),
            Op::Sme2Dot {
                op: Sme2DotOp::F,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            }
        );
        assert_eq!(
            d(0xc122_1010),
            Op::Sme2Dot {
                op: Sme2DotOp::Bf,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a2_1010),
            Op::Sme2Dot {
                op: Sme2DotOp::Bf,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        // FP8 FDOT: the .H destination is the 2-way form, the .S destination the 4-way one.
        assert_eq!(
            d(0xc122_1008),
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc132_1008),
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a2_1020),
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a5_1020),
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            }
        );
        assert_eq!(
            d(0xc122_1018),
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a2_1030),
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        // The 100 prefix with bit 22 set is not an FP dot form, and the FMLA multiple-vectors
        // .H class (bit 3 set) must keep decoding through the multiply-accumulate decoder.
        assert_eq!(d(0xc162_1000), Op::Unallocated);
        assert!(matches!(
            d(0xc1a2_1008),
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::H,
                ..
            }
        ));
        // An unaligned single-vector-group Zn base is not allocated.
        assert_eq!(d(0xc122_1420), Op::Unallocated);
    }

    #[test]
    fn sme2_indexed_dot_product_decode() {
        // Words assembled with clang 18.1.3 (-march=armv9.4-a+sme2+sme-i16i64); the Arm ARM
        // 2025-12 diagrams agree with the field placement.
        let rows = [
            // Horizontal 4-way .B to .S: 100 SDOT, 110 UDOT, 111 SUDOT, 101 USDOT.
            (
                0xc152_1020,
                Sme2DotOp::S,
                SveSize::S,
                SveSize::B,
                2,
                false,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc156_dd25,
                Sme2DotOp::S,
                SveSize::S,
                SveSize::B,
                4,
                false,
                10,
                5,
                8,
                6,
                3,
            ),
            (
                0xc156_34b2,
                Sme2DotOp::U,
                SveSize::S,
                SveSize::B,
                2,
                false,
                9,
                2,
                4,
                6,
                1,
            ),
            (
                0xc15e_f9bf,
                Sme2DotOp::SU,
                SveSize::S,
                SveSize::B,
                4,
                false,
                11,
                7,
                12,
                14,
                2,
            ),
            (
                0xc152_1c29,
                Sme2DotOp::US,
                SveSize::S,
                SveSize::B,
                2,
                false,
                8,
                1,
                0,
                2,
                3,
            ),
            // Horizontal 2-way .H to .S: 000 SDOT, 010 UDOT.
            (
                0xc152_1000,
                Sme2DotOp::S,
                SveSize::S,
                SveSize::H,
                2,
                false,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc156_b886,
                Sme2DotOp::S,
                SveSize::S,
                SveSize::H,
                4,
                false,
                9,
                6,
                4,
                6,
                2,
            ),
            (
                0xc152_1413,
                Sme2DotOp::U,
                SveSize::S,
                SveSize::H,
                2,
                false,
                8,
                3,
                0,
                2,
                1,
            ),
            (
                0xc15a_dd14,
                Sme2DotOp::U,
                SveSize::S,
                SveSize::H,
                4,
                false,
                10,
                4,
                8,
                10,
                3,
            ),
            // Horizontal 4-way .H to .D (FEAT_SME_I16I64): 001 SDOT, 011 UDOT.
            (
                0xc1d2_0008,
                Sme2DotOp::S,
                SveSize::D,
                SveSize::H,
                2,
                false,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc1d6_a48f,
                Sme2DotOp::S,
                SveSize::D,
                SveSize::H,
                4,
                false,
                9,
                7,
                4,
                6,
                1,
            ),
            (
                0xc1d2_041a,
                Sme2DotOp::U,
                SveSize::D,
                SveSize::H,
                2,
                false,
                8,
                2,
                0,
                2,
                1,
            ),
            // Vertical 4-way .B to .S SVDOT/UVDOT/SUVDOT/USVDOT: bit 12 clear, VGx4.
            (
                0xc152_8020,
                Sme2DotOp::S,
                SveSize::S,
                SveSize::B,
                4,
                true,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc156_a4b3,
                Sme2DotOp::U,
                SveSize::S,
                SveSize::B,
                4,
                true,
                9,
                3,
                4,
                6,
                1,
            ),
            (
                0xc15a_c93d,
                Sme2DotOp::SU,
                SveSize::S,
                SveSize::B,
                4,
                true,
                10,
                5,
                8,
                10,
                2,
            ),
            (
                0xc15e_edaf,
                Sme2DotOp::US,
                SveSize::S,
                SveSize::B,
                4,
                true,
                11,
                7,
                12,
                14,
                3,
            ),
            // Vertical 2-way .H to .S: VGx2 only.
            (
                0xc152_0020,
                Sme2DotOp::S,
                SveSize::S,
                SveSize::H,
                2,
                true,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc156_0cb2,
                Sme2DotOp::U,
                SveSize::S,
                SveSize::H,
                2,
                true,
                8,
                2,
                4,
                6,
                3,
            ),
            // Vertical 4-way .H to .D.
            (
                0xc1d2_8808,
                Sme2DotOp::S,
                SveSize::D,
                SveSize::H,
                4,
                true,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc1d6_ac9e,
                Sme2DotOp::U,
                SveSize::D,
                SveSize::H,
                4,
                true,
                9,
                6,
                4,
                6,
                1,
            ),
        ];
        for (word, op, dest, src, nreg, vertical, rv, off, zn, zm, index) in rows {
            assert_eq!(
                d(word),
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
                },
                "word {word:#010x}"
            );
        }
        // A VGx4 group whose bit 6 is set is not an allocated indexed encoding. The
        // 0xD word below is the FP8-to-FP32 FVDOTB class (bit 11 set, bit 5 clear, index 1),
        // not an indexed integer dot product; it is pinned in full by
        // `sme2_fvdot_fp8_decode`.
        assert_eq!(d(0xc152_8060), Op::Unallocated);
        assert_eq!(
            d(0xc1d2_0808),
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 1,
            }
        );
        // The by-element FMLA/FMLS class itself is allocated by the indexed
        // multiply-accumulate decoder; its sibling word without the FMLA opcode is now the
        // FVDOT class (pinned by `sme2_fvdot_decode`), and a word with FVDOT's reserved
        // bit 5 set stays unallocated.
        assert_eq!(d(0xc152_0028), Op::Unallocated);
        // The FDOT/BFDOT/FP8 by-element classes decode through the same Op; they are pinned
        // by `sme2_indexed_fp_dot_product_decode`.
        assert!(matches!(
            d(0xc152_1008),
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F,
                ..
            }
        ));
    }

    #[test]
    fn sme2_indexed_fp_dot_product_decode() {
        // Words assembled with llvm-mc 19 (-mattr=+sme2,+sme-f8f16,+sme-f8f32); the Arm ARM
        // 2025-12 diagrams agree with the field placement. The four classes are the 2-way
        // FP16-to-FP32 FDOT, BFDOT, the 2-way FP8-to-FP16 FDOT (index 0-7) and the 4-way
        // FP8-to-FP32 FDOT; VGx2 and VGx4, every index and non-zero register fields.
        let rows = [
            // FDOT (2-way, FP16 to FP32).
            (
                0xc152_1008,
                Sme2DotOp::F,
                SveSize::S,
                SveSize::H,
                2,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc15e_fd8f,
                Sme2DotOp::F,
                SveSize::S,
                SveSize::H,
                4,
                11,
                7,
                12,
                14,
                3,
            ),
            (
                0xc159_1a8e,
                Sme2DotOp::F,
                SveSize::S,
                SveSize::H,
                2,
                8,
                6,
                20,
                9,
                2,
            ),
            // BFDOT.
            (
                0xc152_1018,
                Sme2DotOp::Bf,
                SveSize::S,
                SveSize::H,
                2,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc156_349a,
                Sme2DotOp::Bf,
                SveSize::S,
                SveSize::H,
                2,
                9,
                2,
                4,
                6,
                1,
            ),
            (
                0xc15f_db9d,
                Sme2DotOp::Bf,
                SveSize::S,
                SveSize::H,
                4,
                10,
                5,
                28,
                15,
                2,
            ),
            // FDOT (2-way, FP8 to FP16): the three-bit index is bits 11:10 plus bit 3.
            (
                0xc1d2_0020,
                Sme2DotOp::F8,
                SveSize::H,
                SveSize::B,
                2,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc1df_2cab,
                Sme2DotOp::F8,
                SveSize::H,
                SveSize::B,
                2,
                9,
                3,
                4,
                15,
                7,
            ),
            (
                0xc1d2_4ba5,
                Sme2DotOp::F8,
                SveSize::H,
                SveSize::B,
                2,
                10,
                5,
                28,
                2,
                4,
            ),
            (
                0xc112_9040,
                Sme2DotOp::F8,
                SveSize::H,
                SveSize::B,
                4,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc11f_f9cf,
                Sme2DotOp::F8,
                SveSize::H,
                SveSize::B,
                4,
                11,
                7,
                12,
                15,
                5,
            ),
            (
                0xc112_964a,
                Sme2DotOp::F8,
                SveSize::H,
                SveSize::B,
                4,
                8,
                2,
                16,
                2,
                3,
            ),
            // FDOT (4-way, FP8 to FP32): the two-bit index is bits 11:10.
            (
                0xc152_0038,
                Sme2DotOp::F8,
                SveSize::S,
                SveSize::B,
                2,
                8,
                0,
                0,
                2,
                0,
            ),
            (
                0xc15f_4fbd,
                Sme2DotOp::F8,
                SveSize::S,
                SveSize::B,
                2,
                10,
                5,
                28,
                15,
                3,
            ),
            (
                0xc156_a889,
                Sme2DotOp::F8,
                SveSize::S,
                SveSize::B,
                4,
                9,
                1,
                4,
                6,
                2,
            ),
            (
                0xc15f_ed8f,
                Sme2DotOp::F8,
                SveSize::S,
                SveSize::B,
                4,
                11,
                7,
                12,
                15,
                3,
            ),
            (
                0xc152_860a,
                Sme2DotOp::F8,
                SveSize::S,
                SveSize::B,
                4,
                8,
                2,
                16,
                2,
                1,
            ),
        ];
        for (word, op, dest, src, nreg, rv, off, zn, zm, index) in rows {
            assert_eq!(
                d(word),
                Op::Sme2DotIndexed {
                    op,
                    dest,
                    src,
                    nreg,
                    vertical: false,
                    rv,
                    off,
                    zn,
                    zm,
                    index,
                },
                "word {word:#010x}"
            );
        }
        // Reserved field combinations stay unallocated: a VGx4 half/bf16 or FP8-to-FP32
        // group with bit 6 set and an FP8-to-FP16 VGx2 word with bit 4 set. (The remaining
        // bit-6-clear VGx4 patterns belong to the by-element FMLA/BFMLA .H class.)
        for word in [0xc150_9048u32, 0xc1d0_0030] {
            assert_eq!(d(word), Op::Unallocated, "reserved word {word:#010x}");
        }
    }

    #[test]
    fn sme2_remainder_stays_unallocated() {
        // The 64-bit destination 4-way form with the same operands is FEAT_SME_I16I64 and
        // still decodes through the SME1 path.
        assert!(matches!(
            d(0xa0c6_b0a2),
            Op::SmeOuterInt {
                size: SveSize::H,
                ..
            }
        ));

        // The FEAT_SME_LUTv2 four-register 8-bit form and the FEAT_SME2p1 strided groups
        // are now allocated.
        assert!(matches!(
            d(0xc08b_0040),
            Op::SmeLuti {
                two_source: true,
                nreg: 4,
                dstride: 1,
                ..
            }
        ));
        assert!(matches!(
            d(0xc09c_8000),
            Op::SmeLuti {
                nreg: 4,
                dstride: 4,
                ..
            }
        ));

        // The two-register multi-vector ADD from the 2025-12 table is allocated by the
        // SME2 arithmetic decoder.
        assert_eq!(
            d(0xc122_a300),
            Op::Sme2VecArith {
                op: Sme2VecOp::Add,
                size: SveSize::B,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 0,
                zm: 2,
            }
        );
        // An unallocated class inside the MOP4 quarter-tile group (bits 3:2 = 11) stays
        // unallocated.
        assert_eq!(d(0x8020_000c), Op::Unallocated);
        // The FEAT_SME_F8F16 FP8-to-FP16 FMLAL forms are now allocated; the full matrix is
        // pinned by `sme2_f8f16_fp8_multiply_accumulate_decode`. A word that carries the
        // FMLS opcode or the wrong reserved FP8 selector bits stays unallocated.
        assert!(matches!(
            d(0xc131_0c00),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                ..
            }
        ));
        assert_eq!(d(0xc132_0c08), Op::Unallocated);
        assert_eq!(d(0xc192_1020), Op::Unallocated);
        assert_eq!(d(0xc1c2_0418), Op::Unallocated);
        // A LUTI destination group must be aligned; an odd LUTI2 two-register start or a
        // four-register start that is not a multiple of four is not an allocated encoding.
        assert_eq!(d(0xc08c_4041), Op::Unallocated);
        assert_eq!(d(0xc08c_8041), Op::Unallocated);
    }

    #[test]
    fn sme2_base_instruction_families_all_decode() {
        // Every one of the 17 FEAT_SME2 base instruction families named by the advertisement
        // audit (docs/SME.md section 6) now has an allocated decode. This test is the
        // machine-checked half of that audit: it fails if any family regresses to
        // `Op::Unallocated`. The advertisement itself is still off (HWCAP2_SME2 clear and
        // ID_AA64SMFR0_EL1.SMEver 0) because the loader persona, the SMCR EZT0 reset and
        // the ID image live outside this crate; the section 4 checklist is that change.
        for (word, class) in [
            (0xc164_8040u32, "SEL (two registers)"),
            (0xc123_d040, "ZIP (two registers)"),
            (0xc123_d041, "UZP (two registers)"),
            (0xc165_e040, "SUNPK (two registers)"),
            (0xc165_e041, "UUNPK (two registers)"),
            (0xc1ed_d440, "SQRSHR (two registers)"),
            (0xc17d_dc80, "SQRSHRN"),
            (0xc1fd_d440, "SQRSHRU (two registers)"),
            (0xc17d_dcc0, "SQRSHRUN"),
            (0xc1ed_d460, "UQRSHR (two registers)"),
            (0xc17d_dca0, "UQRSHRN"),
            (0xc122_0014, "SUMLALL (multiple and single vector)"),
            (0xc122_0004, "USMLALL (multiple and single vector)"),
            (0xc152_0008, "FVDOT (2-way, FP16 to FP32)"),
            (0xc152_0018, "BFVDOT"),
            (0x8081_2008, "BMOPA"),
            (0x8081_2018, "BMOPS"),
        ] {
            assert_ne!(d(word), Op::Unallocated, "{class} ({word:#010x})");
        }
        // The optional FEAT_SME_F8F16/F8F32 vertical dot products do not gate
        // HWCAP2_SME2, but a future "complete SME2 optional FP" claim needs them.
        for (word, class) in [
            (0xc1d2_1020u32, "FVDOT (FP8 to FP16)"),
            (0xc1d2_0800, "FVDOTB (FP8 to FP32)"),
            (0xc1d2_0810, "FVDOTT (FP8 to FP32)"),
        ] {
            assert_ne!(d(word), Op::Unallocated, "{class} ({word:#010x})");
        }
    }

    #[test]
    fn sme2_bmop_decode() {
        // Words assembled with clang 18.1.3 (-march=armv9.2-a+sme2).
        assert_eq!(
            d(0x8081_2008),
            Op::Sme2Bmop {
                sub: false,
                zad: 0,
                pn: 0,
                pm: 1,
                zn: 0,
                zm: 1,
            }
        );
        assert_eq!(
            d(0x8081_2018),
            Op::Sme2Bmop {
                sub: true,
                zad: 0,
                pn: 0,
                pm: 1,
                zn: 0,
                zm: 1,
            }
        );
        assert_eq!(
            d(0x809e_dfeb),
            Op::Sme2Bmop {
                sub: false,
                zad: 3,
                pn: 7,
                pm: 6,
                zn: 31,
                zm: 30,
            }
        );
        assert_eq!(
            d(0x8094_959a),
            Op::Sme2Bmop {
                sub: true,
                zad: 2,
                pn: 5,
                pm: 4,
                zn: 12,
                zm: 20,
            }
        );
        // A word without the group's fixed bit 3 is an ordinary outer product encoding, not
        // a BMOP form.
        assert!(matches!(d(0x8081_2000), Op::SmeOuterFp { .. }));
    }

    #[test]
    fn sme2_fvdot_decode() {
        // Words assembled with clang 18.1.3 (-march=armv9.2-a+sme2). FVDOT/BFVDOT are the
        // `11000001 0101 Zm 0 Rv 0 i2 Zn 0 op 1 off3` class; bit 4 selects BFVDOT.
        assert_eq!(
            d(0xc152_0008),
            Op::Sme2Fvdot {
                bf16: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            }
        );
        assert_eq!(
            d(0xc156_288d),
            Op::Sme2Fvdot {
                bf16: false,
                rv: 9,
                off: 5,
                zn: 4,
                zm: 6,
                index: 2,
            }
        );
        assert_eq!(
            d(0xc15e_6f8f),
            Op::Sme2Fvdot {
                bf16: false,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 14,
                index: 3,
            }
        );
        assert_eq!(
            d(0xc152_0018),
            Op::Sme2Fvdot {
                bf16: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            }
        );
        assert_eq!(
            d(0xc15a_451e),
            Op::Sme2Fvdot {
                bf16: true,
                rv: 10,
                off: 6,
                zn: 8,
                zm: 10,
                index: 1,
            }
        );
        // The FP16 class requires bit 3 and forbids bit 5; the FP8 classes live in the
        // 0xD group and are pinned by `sme2_fvdot_fp8_decode`.
        assert_eq!(d(0xc152_0028), Op::Unallocated);
        assert_eq!(
            d(0xc1d2_1020),
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            }
        );
    }

    #[test]
    fn sme2_fvdot_fp8_decode() {
        // Words assembled with llvm-mc 19 (-mattr=+all); the Arm ARM 2025-12 diagrams
        // (pages 3719-3724) give the same fields. FVDOT (FP8 to FP16) is the 0xD class
        // with bit 12 set, bit 5 set and bit 4 clear; FVDOTB/FVDOTT clear bit 12, set
        // bit 11, clear bit 5, and use bit 4 as the bottom/top selector.
        assert_eq!(
            d(0xc1d2_1020),
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            }
        );
        assert_eq!(
            d(0xc1d6_34ac),
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 9,
                off: 4,
                zn: 4,
                zm: 6,
                index: 3,
            }
        );
        assert_eq!(
            d(0xc1de_7faf),
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 14,
                index: 7,
            }
        );
        assert_eq!(
            d(0xc1d4_586d),
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 10,
                off: 5,
                zn: 2,
                zm: 4,
                index: 5,
            }
        );
        assert_eq!(
            d(0xc1d2_0800),
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            }
        );
        assert_eq!(
            d(0xc1da_4905),
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: false,
                rv: 10,
                off: 5,
                zn: 8,
                zm: 10,
                index: 0,
            }
        );
        assert_eq!(
            d(0xc1d6_2c9e),
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: true,
                rv: 9,
                off: 6,
                zn: 4,
                zm: 6,
                index: 3,
            }
        );
        assert_eq!(
            d(0xc1de_6f97),
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: true,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 14,
                index: 2,
            }
        );
        // The FP8-to-FP16 class needs bit 5 set and bit 4 clear; the FP8-to-FP32 class
        // needs bit 11 set and bit 5 clear. A word with one of those fixed bits flipped
        // belongs to the surrounding class instead (or stays unallocated) and must not be
        // claimed as a vertical dot product.
        for word in [0xc1d2_1000u32, 0xc1d2_0820, 0xc1d2_0000] {
            assert!(
                !matches!(d(word), Op::Sme2FvdotFp8 { .. }),
                "{word:#010x} is not a vertical dot product"
            );
        }
    }

    #[test]
    fn sme2_sumlall_usmlall_decode() {
        // Words assembled with clang 18.1.3 (-march=armv9.2-a+sme2). The mixed-sign
        // long-long classes share the SMLALL encoding with bit 2 set (non-indexed) or bit 5
        // set (indexed groups), and bit 4 selects signed-Zn/unsigned-Zm (SUMLALL) from
        // unsigned-Zn/signed-Zm (USMLALL).
        assert_eq!(
            d(0xc122_0014),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::SuMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc136_0095),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::SuMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 4,
                zn: 4,
                zm: 6,
            }
        );
        assert_eq!(
            d(0xc112_0030),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::SuMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc112_0436),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::SuMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 7,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc122_0004),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc1a2_0004),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc112_0020),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc116_84a7),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: true,
                index: 7,
                rv: 8,
                off: 4,
                zn: 4,
                zm: 6,
            }
        );
        // The USMLALL one-ZA-vector shape (the only mixed class that allocates it).
        assert_eq!(
            d(0xc122_0404),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            }
        );
        assert_eq!(
            d(0xc126_0485),
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 4,
                zn: 4,
                zm: 6,
            }
        );
        // The mixed classes have no 16-to-64 form, no subtracting form and (for SUMLALL)
        // no one-ZA-vector or multiple-vectors shape.
        assert_eq!(d(0xc162_0014), Op::Unallocated);
        assert_eq!(d(0xc122_001c), Op::Unallocated);
        assert_eq!(d(0xc1a2_0014), Op::Unallocated);
        assert_eq!(d(0xc122_0414), Op::Unallocated);
    }

    #[test]
    fn sme2_sel_zip_uzp_decode() {
        // SEL words assembled with clang 18.1.3 (-march=armv9.2-a+sme2). The field
        // placement is the Arm ARM 2025-12 two-register class (bits 20:17 Zm, 12:10 PNv,
        // 9:6 Zn, 4:1 Zd) and four-register class (bits 20:18 Zm, 12:10 PNv, 9:7 Zn, 4:2 Zd).
        assert_eq!(
            d(0xc164_8040),
            Op::Sme2Sel {
                pn: 8,
                size: SveSize::H,
                nreg: 2,
                zd: 0,
                zn: 2,
                zm: 4,
            }
        );
        assert_eq!(
            d(0xc12c_9148),
            Op::Sme2Sel {
                pn: 12,
                size: SveSize::B,
                nreg: 2,
                zd: 8,
                zn: 10,
                zm: 12,
            }
        );
        assert_eq!(
            d(0xc169_8080),
            Op::Sme2Sel {
                pn: 8,
                size: SveSize::H,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 8,
            }
        );
        assert_eq!(
            d(0xc1ad_9d04),
            Op::Sme2Sel {
                pn: 15,
                size: SveSize::S,
                nreg: 4,
                zd: 4,
                zn: 8,
                zm: 12,
            }
        );
        // ZIP/UZP words assembled with the same toolchain; the two-register class is
        // `11000001 size 1 Zm 1101 quad Zn Zd op` and the four-register class
        // `11000001 size 1 1011 quad 111000 Zn 00 Zd op 0`.
        assert_eq!(
            d(0xc123_d040),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::B,
                quad: false,
                nreg: 2,
                zd: 0,
                zn: 2,
                zm: 3,
            }
        );
        assert_eq!(
            d(0xc167_d0c4),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::H,
                quad: false,
                nreg: 2,
                zd: 4,
                zn: 6,
                zm: 7,
            }
        );
        assert_eq!(
            d(0xc123_d440),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::B,
                quad: true,
                nreg: 2,
                zd: 0,
                zn: 2,
                zm: 3,
            }
        );
        assert_eq!(
            d(0xc167_d0c5),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Uzp,
                size: SveSize::H,
                quad: false,
                nreg: 2,
                zd: 4,
                zn: 6,
                zm: 7,
            }
        );
        assert_eq!(
            d(0xc136_e080),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::B,
                quad: false,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc1b6_e188),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::S,
                quad: false,
                nreg: 4,
                zd: 8,
                zn: 12,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc136_e082),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Uzp,
                size: SveSize::B,
                quad: false,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc137_e080),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::B,
                quad: true,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 0,
            }
        );
        assert_eq!(
            d(0xc127_d4c5),
            Op::Sme2Permute {
                op: Sme2PermuteOp::Uzp,
                size: SveSize::B,
                quad: true,
                nreg: 2,
                zd: 4,
                zn: 6,
                zm: 7,
            }
        );
        // SUNPK/UUNPK: the two-register class with one source register and the four-register
        // class with a two-register source group.
        assert_eq!(
            d(0xc165_e040),
            Op::Sme2Unpack {
                unsigned: false,
                size: SveSize::H,
                nreg: 2,
                zd: 0,
                zn: 2,
            }
        );
        assert_eq!(
            d(0xc1a5_e148),
            Op::Sme2Unpack {
                unsigned: false,
                size: SveSize::S,
                nreg: 2,
                zd: 8,
                zn: 10,
            }
        );
        assert_eq!(
            d(0xc165_e041),
            Op::Sme2Unpack {
                unsigned: true,
                size: SveSize::H,
                nreg: 2,
                zd: 0,
                zn: 2,
            }
        );
        assert_eq!(
            d(0xc175_e040),
            Op::Sme2Unpack {
                unsigned: false,
                size: SveSize::H,
                nreg: 4,
                zd: 0,
                zn: 2,
            }
        );
        assert_eq!(
            d(0xc1f5_e104),
            Op::Sme2Unpack {
                unsigned: false,
                size: SveSize::D,
                nreg: 4,
                zd: 4,
                zn: 8,
            }
        );
        assert_eq!(
            d(0xc1f5_e105),
            Op::Sme2Unpack {
                unsigned: true,
                size: SveSize::D,
                nreg: 4,
                zd: 4,
                zn: 8,
            }
        );
        // The saturating rounding shift-right-narrow classes: two registers (.S to .H),
        // four registers (.S to .B and .D to .H with two shift ranges) and the interleaved
        // N forms.
        assert_eq!(
            d(0xc1ed_d440),
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::S,
                nsrc: 2,
                interleaved: false,
                shift: 3,
                zd: 0,
                zn: 2,
            }
        );
        assert_eq!(
            d(0xc179_d905),
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::B,
                src: SveSize::S,
                nsrc: 4,
                interleaved: false,
                shift: 7,
                zd: 5,
                zn: 8,
            }
        );
        assert_eq!(
            d(0xc1b8_d906),
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::D,
                nsrc: 4,
                interleaved: false,
                shift: 40,
                zd: 6,
                zn: 8,
            }
        );
        assert_eq!(
            d(0xc1f7_d907),
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::D,
                nsrc: 4,
                interleaved: false,
                shift: 9,
                zd: 7,
                zn: 8,
            }
        );
        assert_eq!(
            d(0xc1e0_d568),
            Op::Sme2Rshr {
                op: Sme2RshrOp::Uq,
                size: SveSize::H,
                src: SveSize::S,
                nsrc: 2,
                interleaved: false,
                shift: 16,
                zd: 8,
                zn: 10,
            }
        );
        assert_eq!(
            d(0xc1fd_d58a),
            Op::Sme2Rshr {
                op: Sme2RshrOp::SqU,
                size: SveSize::H,
                src: SveSize::S,
                nsrc: 2,
                interleaved: false,
                shift: 3,
                zd: 10,
                zn: 12,
            }
        );
        assert_eq!(
            d(0xc17b_de0c),
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::B,
                src: SveSize::S,
                nsrc: 4,
                interleaved: true,
                shift: 5,
                zd: 12,
                zn: 16,
            }
        );
        assert_eq!(
            d(0xc17b_dead),
            Op::Sme2Rshr {
                op: Sme2RshrOp::Uq,
                size: SveSize::B,
                src: SveSize::S,
                nsrc: 4,
                interleaved: true,
                shift: 5,
                zd: 13,
                zn: 20,
            }
        );
        assert_eq!(
            d(0xc17b_df4e),
            Op::Sme2Rshr {
                op: Sme2RshrOp::SqU,
                size: SveSize::B,
                src: SveSize::S,
                nsrc: 4,
                interleaved: true,
                shift: 5,
                zd: 14,
                zn: 24,
            }
        );
        assert_eq!(
            d(0xc1b8_de0f),
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::D,
                nsrc: 4,
                interleaved: true,
                shift: 40,
                zd: 15,
                zn: 16,
            }
        );
        // Reserved: tsize = 00 and the SQRSHRU/N "unsigned source and unsigned destination"
        // combination.
        assert_eq!(d(0xc139_d905), Op::Unallocated);
        assert_eq!(d(0xc179_d965), Op::Unallocated);
        assert_eq!(d(0xc1f1_d568), Op::Unallocated);
        // The reserved size code 00 and the four-register fixed-zero bits stay unallocated.
        assert_eq!(d(0xc125_e040), Op::Unallocated);
        assert_eq!(d(0xc175_e060), Op::Unallocated);
        // Reserved encodings stay unallocated: SEL with a set reserved bit in either class,
        // the 128-bit ZIP/UZP forms with a non-zero size code, and a four-register permute
        // with bit 5 set.
        assert_eq!(d(0xc164_8060), Op::Unallocated);
        assert_eq!(d(0xc169_8082), Op::Unallocated);
        assert_eq!(d(0xc163_d440), Op::Unallocated);
        assert_eq!(d(0xc177_e080), Op::Unallocated);
        assert_eq!(d(0xc136_e0a0), Op::Unallocated);
    }

    #[test]
    fn sme2p1_multi_vector_mova_and_movaz() {
        // Words assembled with clang 18.1.3 (-march=armv9.4-a+sme2p1); the Arm ARM 2025-12
        // encoding tables agree with the field placement.
        assert_eq!(
            d(0xc006_0c00),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 8,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc006_2c24),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 0,
                off: 1,
                ws: 9,
                vertical: false,
                zr: 4,
            }
        );
        assert_eq!(
            d(0xc006_28e4),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 2,
                tile: 0,
                off: 7,
                ws: 9,
                vertical: false,
                zr: 4,
            }
        );
        assert_eq!(
            d(0xc004_0c00),
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 8,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc004_2887),
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 2,
                tile: 0,
                off: 7,
                ws: 9,
                vertical: false,
                zr: 4,
            }
        );
        assert_eq!(
            d(0xc006_0400),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::B,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc046_a0a0),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::H,
                nreg: 2,
                tile: 1,
                off: 2,
                ws: 13,
                vertical: true,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc086_4440),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::S,
                nreg: 4,
                tile: 2,
                off: 0,
                ws: 14,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc0c6_e4e0),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 7,
                off: 0,
                ws: 15,
                vertical: true,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc004_0400),
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::B,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc044_a005),
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::H,
                nreg: 2,
                tile: 1,
                off: 2,
                ws: 13,
                vertical: true,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc084_4402),
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::S,
                nreg: 4,
                tile: 2,
                off: 0,
                ws: 14,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc0c4_e407),
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 7,
                off: 0,
                ws: 15,
                vertical: true,
                zr: 0,
            }
        );

        // MOVAZ: array, tile multi and tile single (including the quadword form).
        assert_eq!(
            d(0xc006_0e00),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 8,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc006_0600),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: false,
                size: SveSize::B,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc002_02a0),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: false,
                size: SveSize::B,
                nreg: 1,
                tile: 0,
                off: 5,
                ws: 12,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc042_2340),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: false,
                size: SveSize::H,
                nreg: 1,
                tile: 1,
                off: 2,
                ws: 13,
                vertical: false,
                zr: 0,
            }
        );
        assert_eq!(
            d(0xc0c3_03e0),
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: true,
                size: SveSize::D,
                nreg: 1,
                tile: 15,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            }
        );
    }

    #[test]
    fn sme2p1_strided_luti_and_lutv2() {
        // Words assembled with clang 18.1.3 (-march=armv9.4-a+sme2p1); clang emits .inst
        // because its disassembler has no SME2p1 entries, but the encoder is the Arm table.
        assert_eq!(
            d(0xc09c_80e0),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 4,
                dstride: 4,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09d_80f0),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 4,
                dstride: 4,
                two_source: false,
                imm: 1,
                zd: 16,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09e_90e0),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::H,
                nreg: 4,
                dstride: 4,
                two_source: false,
                imm: 2,
                zd: 0,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09c_40e0),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 2,
                dstride: 8,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09f_c0f0),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 2,
                dstride: 8,
                two_source: false,
                imm: 7,
                zd: 16,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09c_d0e0),
            Op::SmeLuti {
                lut4: false,
                size: SveSize::H,
                nreg: 2,
                dstride: 8,
                two_source: false,
                imm: 1,
                zd: 0,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09a_90e0),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::H,
                nreg: 4,
                dstride: 4,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09b_90f0),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::H,
                nreg: 4,
                dstride: 4,
                two_source: false,
                imm: 1,
                zd: 16,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09a_40e0),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 2,
                dstride: 8,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09b_c0f0),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 2,
                dstride: 8,
                two_source: false,
                imm: 3,
                zd: 16,
                zn: 7,
            }
        );
        assert_eq!(
            d(0xc09a_d0e0),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::H,
                nreg: 2,
                dstride: 8,
                two_source: false,
                imm: 1,
                zd: 0,
                zn: 7,
            }
        );

        // FEAT_SME_LUTv2 four-register 8-bit forms (hand-encoded from the 2025-12 table).
        assert_eq!(
            d(0xc08b_0040),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 4,
                dstride: 1,
                two_source: true,
                imm: 0,
                zd: 0,
                zn: 2,
            }
        );
        assert_eq!(
            d(0xc09b_0040),
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 4,
                dstride: 4,
                two_source: true,
                imm: 0,
                zd: 0,
                zn: 2,
            }
        );
    }

    #[test]
    fn sme2p3_luti6_table_and_mop4() {
        // LUTI6 table single: 0xc0c84000 | (Zn << 5) | Zd.
        assert_eq!(
            d(0xc0c8_4000),
            Op::SmeLuti6Table {
                nreg: 1,
                dstride: 1,
                zd: 0,
                zn: 0,
            }
        );
        assert_eq!(
            d(0xc0c8_4125),
            Op::SmeLuti6Table {
                nreg: 1,
                dstride: 1,
                zd: 5,
                zn: 9,
            }
        );
        // LUTI6 table four consecutive: 0xc08a0000 | (Zn << 7) | ((Zd / 4) << 2).
        assert_eq!(
            d(0xc08a_0184),
            Op::SmeLuti6Table {
                nreg: 4,
                dstride: 1,
                zd: 4,
                zn: 3,
            }
        );
        // LUTI6 table four strided: 0xc09a0000 | (Zn << 7) | (D << 4) | Zd.
        assert_eq!(
            d(0xc09a_0113),
            Op::SmeLuti6Table {
                nreg: 4,
                dstride: 4,
                zd: 19,
                zn: 2,
            }
        );

        // MOP4 integer quarter-tile outer products. The encodings come from the Arm ARM
        // 2025-12 tables; no local assembler knows FEAT_SME_MOP4.
        assert_eq!(
            d(0x8000_4048),
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::S,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: false,
                unsigned_m: false,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8112_42da),
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::S,
                zad: 2,
                zn: 6,
                zm: 18,
                nreg_n: 2,
                nreg_m: 2,
                unsigned_n: true,
                unsigned_m: true,
                sub: true,
            }
        );
        assert_eq!(
            d(0x8020_4040),
            Op::SmeOuter4 {
                size: SveSize::B,
                dest_size: SveSize::S,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: false,
                unsigned_m: true,
                sub: false,
            }
        );
        assert_eq!(
            d(0xa0c0_0048),
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::D,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: false,
                unsigned_m: false,
                sub: false,
            }
        );
    }

    #[test]
    fn sme2_strided_memory_and_optional_fp_groups() {
        // Words assembled with clang 18.1.3 (-march=armv9.4-a+sme2, with +b16b16,
        // +sme-f16f16, +sme-f8f16 and +sme-f8f32 for the optional groups).
        assert_eq!(
            d(0xa040_0001),
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 8,
                rn: 0,
                msize: SveSize::B,
                nregs: 2,
                stride: 1,
                nontemporal: true,
                addr: SveAddr::MulVl(0),
                store: false,
            }
        );
        assert_eq!(
            d(0xa040_0423),
            Op::SveLdStConsecutive {
                zt: 2,
                pn: 9,
                rn: 1,
                msize: SveSize::B,
                nregs: 2,
                stride: 1,
                nontemporal: true,
                addr: SveAddr::MulVl(0),
                store: false,
            }
        );
        assert_eq!(
            d(0xa040_8845),
            Op::SveLdStConsecutive {
                zt: 4,
                pn: 10,
                rn: 2,
                msize: SveSize::B,
                nregs: 4,
                stride: 1,
                nontemporal: true,
                addr: SveAddr::MulVl(0),
                store: false,
            }
        );
        assert_eq!(
            d(0xa008_84f0),
            Op::SveLdStConsecutive {
                zt: 16,
                pn: 9,
                rn: 7,
                msize: SveSize::B,
                nregs: 4,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::Scalar { rm: 8 },
                store: false,
            }
        );
        assert_eq!(
            d(0xa104_5060),
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 12,
                rn: 3,
                msize: SveSize::S,
                nregs: 2,
                stride: 8,
                nontemporal: false,
                addr: SveAddr::Scalar { rm: 4 },
                store: false,
            }
        );
        assert_eq!(
            d(0xa14e_f8a0),
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 14,
                rn: 5,
                msize: SveSize::D,
                nregs: 4,
                stride: 4,
                nontemporal: false,
                addr: SveAddr::MulVl(-2),
                store: false,
            }
        );
        assert_eq!(
            d(0xa14f_1cd0),
            Op::SveLdStConsecutive {
                zt: 16,
                pn: 15,
                rn: 6,
                msize: SveSize::B,
                nregs: 2,
                stride: 8,
                nontemporal: false,
                addr: SveAddr::MulVl(-1),
                store: false,
            }
        );

        // Optional floating-point/bf16/FP8 outer products.
        assert_eq!(
            d(0x8183_2048),
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuterFpKind::F16F16,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8185_6899),
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuterFpKind::F16F16,
                zad: 1,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                sub: true,
            }
        );
        assert_eq!(
            d(0x81a3_2048),
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuterFpKind::Bf16B16,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x81a3_2040),
            Op::SmeOuterFp2 {
                dest: SveSize::S,
                src: SveSize::H,
                kind: SmeOuterFpKind::F16F32,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x80a3_2048),
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::B,
                kind: SmeOuterFpKind::F8F16,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x80a3_2040),
            Op::SmeOuterFp2 {
                dest: SveSize::S,
                src: SveSize::B,
                kind: SmeOuterFpKind::F8F32,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            }
        );

        // Optional FP/BF/FP8 quarter-tile MOP4 classes. The FP16/F32 and bf16/non-widening
        // words share their upper bits with the outer-product group but clear bit 13.
        assert_eq!(
            d(0x8000_0040),
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::S,
                kind: SmeOuter4FpKind::F32F32,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8012_0293),
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::S,
                kind: SmeOuter4FpKind::F32F32,
                zad: 3,
                zn: 4,
                zm: 18,
                nreg_n: 2,
                nreg_m: 2,
                sub: true,
            }
        );
        assert_eq!(
            d(0x80c0_000d),
            Op::SmeOuter4Fp {
                dest: SveSize::D,
                src: SveSize::D,
                kind: SmeOuter4FpKind::F64F64,
                zad: 5,
                zn: 0,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8100_0048),
            Op::SmeOuter4Fp {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuter4FpKind::F16F16,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8120_0048),
            Op::SmeOuter4Fp {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuter4FpKind::Bf16B16,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8120_0040),
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::H,
                kind: SmeOuter4FpKind::F16F32,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8100_0040),
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::H,
                kind: SmeOuter4FpKind::Bf16F32,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8020_0048),
            Op::SmeOuter4Fp {
                dest: SveSize::H,
                src: SveSize::B,
                kind: SmeOuter4FpKind::F8F16,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            }
        );
        assert_eq!(
            d(0x8020_0040),
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::B,
                kind: SmeOuter4FpKind::F8F32,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            }
        );
    }

    #[test]
    fn sve2p1_quad_permutes_and_faminmax() {
        use crate::{SveFpBinaryOp, SveQuadPermuteKind};

        // FAMAX/FAMIN fill the last two operation codes of the predicated FP binary group.
        // Words assembled with LLVM 18.1.3 (-march=armv9.4-a+sve2p1+faminmax); the Arm ARM
        // 2025-12 encoding diagram has size at 23:22, opc at 21:16 (001110/001111) and
        // 15:13 = 100, exactly as decoded.
        for (word, size, zdn, pg, zm, op) in [
            (
                0x654e_8020u32,
                SveSize::H,
                0u8,
                0u8,
                1u8,
                SveFpBinaryOp::AbsMax,
            ),
            (0x654f_8020, SveSize::H, 0, 0, 1, SveFpBinaryOp::AbsMin),
            (0x658e_8ce5, SveSize::S, 5, 3, 7, SveFpBinaryOp::AbsMax),
            (0x658f_8ce5, SveSize::S, 5, 3, 7, SveFpBinaryOp::AbsMin),
            (0x65ce_9fff, SveSize::D, 31, 7, 31, SveFpBinaryOp::AbsMax),
            (0x65cf_9fff, SveSize::D, 31, 7, 31, SveFpBinaryOp::AbsMin),
            (0x65ce_8020, SveSize::D, 0, 0, 1, SveFpBinaryOp::AbsMax),
        ] {
            assert_eq!(
                d(word),
                Op::SveFpBinary {
                    zdn,
                    pg,
                    zm,
                    size,
                    op,
                },
                "famax/famin {word:#010x}"
            );
        }
        // The size field is H/S/D only: 00 is UNDEFINED and must not become a floating-point
        // element size.
        assert_eq!(d(0x650e_8020), Op::Unallocated);
        assert_eq!(d(0x650f_8020), Op::Unallocated);

        // DUPQ: assembler words for every size and in-segment index.
        for (word, zd, zn, size, index) in [
            (0x0521_2420u32, 0u8, 1u8, SveSize::B, 0u8),
            (0x0523_2462, 2, 3, SveSize::B, 1),
            (0x0525_27fe, 30, 31, SveSize::B, 2),
            (0x0522_2420, 0, 1, SveSize::H, 0),
            (0x053e_2420, 0, 1, SveSize::H, 7),
            (0x0524_2420, 0, 1, SveSize::S, 0),
            (0x052c_2420, 0, 1, SveSize::S, 1),
            (0x0534_27fe, 30, 31, SveSize::S, 2),
            (0x0528_2420, 0, 1, SveSize::D, 0),
            (0x0538_2462, 2, 3, SveSize::D, 1),
        ] {
            assert_eq!(
                d(word),
                Op::SveDupQ {
                    zd,
                    zn,
                    size,
                    index,
                },
                "dupq {word:#010x}"
            );
        }
        // tsz == 0000 is architectural UNDEFINED.
        assert_eq!(d(0x0520_2420), Op::Unallocated);

        // EXTQ is .B only and takes a four-bit immediate.
        for (word, zdn, zm, imm) in [
            (0x0560_2420u32, 0u8, 1u8, 0u8),
            (0x0561_2420, 0, 1, 1),
            (0x0567_2507, 7, 8, 7),
            (0x056f_27ff, 31, 31, 15),
        ] {
            assert_eq!(d(word), Op::SveExtQ { zdn, zm, imm }, "extq {word:#010x}");
        }

        // ZIPQ1/ZIPQ2/UZPQ1/UZPQ2 at every element size.
        for (word, size, kind) in [
            (0x4402_e020u32, SveSize::B, SveQuadPermuteKind::Zip1),
            (0x4402_e420, SveSize::B, SveQuadPermuteKind::Zip2),
            (0x4402_e820, SveSize::B, SveQuadPermuteKind::Uzp1),
            (0x4402_ec20, SveSize::B, SveQuadPermuteKind::Uzp2),
            (0x4442_e020, SveSize::H, SveQuadPermuteKind::Zip1),
            (0x4482_e420, SveSize::S, SveQuadPermuteKind::Zip2),
            (0x44c2_e820, SveSize::D, SveQuadPermuteKind::Uzp1),
            (0x44c2_ec20, SveSize::D, SveQuadPermuteKind::Uzp2),
            (0x441f_e3ff, SveSize::B, SveQuadPermuteKind::Zip1),
            (0x441f_efff, SveSize::B, SveQuadPermuteKind::Uzp2),
        ] {
            let (zd, zn, zm) = match word {
                0x441f_e3ff | 0x441f_efff => (31u8, 31u8, 31u8),
                _ => (0u8, 1u8, 2u8),
            };
            assert_eq!(
                d(word),
                Op::SveQuadPermute {
                    zd,
                    zn,
                    zm,
                    size,
                    kind,
                },
                "quad permute {word:#010x}"
            );
        }
    }

    #[test]
    fn sve2p1_quad_reductions() {
        use crate::{SveFpQuadReduceOp, SveReduceOp};

        // Integer forms: ADDQV/ANDQV/EORQV/ORQV and the four min/max reductions. Words from
        // LLVM 18.1.3 (-march=armv9.4-a+sve2p1); the Arm ARM 2025-12 pins the same fields.
        for (word, size, vd, pg, zn, op) in [
            (0x0405_2020u32, SveSize::B, 0u8, 0u8, 1u8, SveReduceOp::SAdd),
            (0x0445_2020, SveSize::H, 0, 0, 1, SveReduceOp::SAdd),
            (0x0485_2020, SveSize::S, 0, 0, 1, SveReduceOp::SAdd),
            (0x04c5_3fff, SveSize::D, 31, 7, 31, SveReduceOp::SAdd),
            (0x041e_2020, SveSize::B, 0, 0, 1, SveReduceOp::And),
            (0x04de_3fff, SveSize::D, 31, 7, 31, SveReduceOp::And),
            (0x041d_2020, SveSize::B, 0, 0, 1, SveReduceOp::Eor),
            (0x041c_2020, SveSize::B, 0, 0, 1, SveReduceOp::Orr),
            (0x040c_2020, SveSize::B, 0, 0, 1, SveReduceOp::SMax),
            (0x040e_2020, SveSize::B, 0, 0, 1, SveReduceOp::SMin),
            (0x040d_2020, SveSize::B, 0, 0, 1, SveReduceOp::UMax),
            (0x040f_2020, SveSize::B, 0, 0, 1, SveReduceOp::UMin),
            (0x04ce_3fff, SveSize::D, 31, 7, 31, SveReduceOp::SMin),
        ] {
            assert_eq!(
                d(word),
                Op::SveQuadReduce {
                    vd,
                    pg,
                    zn,
                    size,
                    op,
                },
                "quad reduce {word:#010x}"
            );
        }

        // Floating-point forms.
        for (word, size, vd, pg, zn, op) in [
            (
                0x6450_a020u32,
                SveSize::H,
                0u8,
                0u8,
                1u8,
                SveFpQuadReduceOp::Add,
            ),
            (0x6490_a020, SveSize::S, 0, 0, 1, SveFpQuadReduceOp::Add),
            (0x64d0_a020, SveSize::D, 0, 0, 1, SveFpQuadReduceOp::Add),
            (0x6456_a020, SveSize::H, 0, 0, 1, SveFpQuadReduceOp::Max),
            (0x6457_a020, SveSize::H, 0, 0, 1, SveFpQuadReduceOp::Min),
            (0x6454_a020, SveSize::H, 0, 0, 1, SveFpQuadReduceOp::MaxNm),
            (0x6455_a020, SveSize::H, 0, 0, 1, SveFpQuadReduceOp::MinNm),
            (0x64d6_ace5, SveSize::D, 5, 3, 7, SveFpQuadReduceOp::Max),
            (0x64d0_bfff, SveSize::D, 31, 7, 31, SveFpQuadReduceOp::Add),
        ] {
            assert_eq!(
                d(word),
                Op::SveFpQuadReduce {
                    vd,
                    pg,
                    zn,
                    size,
                    op,
                },
                "fp quad reduce {word:#010x}"
            );
        }

        // Floating-point size 00 is unallocated.
        assert_eq!(d(0x6410_a020), Op::Unallocated);

        // The SVE reductions to scalar keep their old decoding: SADDV still claims opcode 0.
        assert_eq!(
            d(0x0400_2020),
            Op::SveReduce {
                vd: 0,
                pg: 0,
                zn: 1,
                size: SveSize::B,
                op: SveReduceOp::SAdd,
            }
        );
    }

    #[test]
    fn sve2p1_clamp_permute_narrow_and_bfmlsl() {
        // Words from LLVM 18.1.3 (-march=armv9.4-a+sve2p1); REVD and PSEL are from the
        // Arm ARM 2025-12 diagrams because LLVM 18 rejects those mnemonics.
        assert_eq!(
            d(0x4402_c020),
            Op::SveClamp {
                zdn: 0,
                zn: 1,
                zm: 2,
                size: SveSize::B,
                unsigned: false,
            }
        );
        assert_eq!(
            d(0x4442_c420),
            Op::SveClamp {
                zdn: 0,
                zn: 1,
                zm: 2,
                size: SveSize::H,
                unsigned: true,
            }
        );
        assert_eq!(
            d(0x64a2_2420),
            Op::SveFpClamp {
                zdn: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
            }
        );
        assert_eq!(
            d(0x052e_8020),
            Op::SveRevD {
                zd: 0,
                pg: 0,
                zn: 1,
                merging: true,
            }
        );
        assert_eq!(
            d(0x052e_9fff),
            Op::SveRevD {
                zd: 31,
                pg: 7,
                zn: 31,
                merging: true,
            }
        );
        // The FEAT_SVE2p2 zeroing form differs only in bit 13.
        assert_eq!(
            d(0x052e_a020),
            Op::SveRevD {
                zd: 0,
                pg: 0,
                zn: 1,
                merging: false,
            }
        );
        assert_eq!(
            d(0x052e_bfff),
            Op::SveRevD {
                zd: 31,
                pg: 7,
                zn: 31,
                merging: false,
            }
        );

        // SQCVTN/UQCVTN/SQCVTUN: same key, operation code in 12:10, even source in 9:6.
        assert_eq!(
            d(0x4531_4000),
            Op::Sve2Cvtn {
                zd: 0,
                zn: 0,
                size: SveSize::H,
                op: SveCvtnOp::Sqcvtn,
            }
        );
        assert_eq!(
            d(0x4531_4155),
            Op::Sve2Cvtn {
                zd: 21,
                zn: 10,
                size: SveSize::H,
                op: SveCvtnOp::Sqcvtn,
            }
        );
        assert_eq!(
            d(0x4531_4800),
            Op::Sve2Cvtn {
                zd: 0,
                zn: 0,
                size: SveSize::H,
                op: SveCvtnOp::Uqcvtn,
            }
        );
        assert_eq!(
            d(0x4531_5000),
            Op::Sve2Cvtn {
                zd: 0,
                zn: 0,
                size: SveSize::H,
                op: SveCvtnOp::Sqcvtun,
            }
        );

        assert_eq!(
            d(0x4440_f800),
            Op::SveTblQ {
                zd: 0,
                zn: 0,
                zm: 0,
                size: SveSize::H,
                merge: false,
            }
        );
        assert_eq!(
            d(0x0560_3400),
            Op::SveTblQ {
                zd: 0,
                zn: 0,
                zm: 0,
                size: SveSize::H,
                merge: true,
            }
        );

        // PSEL p0.s, p1.s, p2.s[w13, #2].
        assert_eq!(
            d(0x25b1_4440),
            Op::SvePsel {
                pd: 0,
                pn: 1,
                pm: 2,
                size: SveSize::S,
                rv: 1,
                imm: 2,
            }
        );

        assert_eq!(
            d(0x64e2_a020),
            Op::SveBfMlsl {
                zda: 0,
                zn: 1,
                zm: 2,
                top: false,
                index: None,
            }
        );
        assert_eq!(
            d(0x64e2_a420),
            Op::SveBfMlsl {
                zda: 0,
                zn: 1,
                zm: 2,
                top: true,
                index: None,
            }
        );
        assert_eq!(
            d(0x64e8_69b7),
            Op::SveBfMlsl {
                zda: 23,
                zn: 13,
                zm: 0,
                top: false,
                index: Some(3),
            }
        );

        // The pre-existing neighbours keep their old decoding.
        assert_eq!(
            d(0x0520_3020),
            Op::SveTbl {
                zd: 0,
                zn: 1,
                zm: 0,
                size: SveSize::B,
                count: 1,
            }
        );
        assert_eq!(
            d(0x4400_e020),
            Op::SveQuadPermute {
                zd: 0,
                zn: 1,
                zm: 0,
                size: SveSize::B,
                kind: SveQuadPermuteKind::Zip1,
            }
        );
    }

    #[test]
    fn sve2p1_pmov_and_pext() {
        assert_eq!(
            d(0x052a_3800),
            Op::SvePMovToPred {
                pd: 0,
                zn: 0,
                size: SveSize::B,
                index: 0,
            }
        );
        assert_eq!(
            d(0x052e_3bef),
            Op::SvePMovToPred {
                pd: 15,
                zn: 31,
                size: SveSize::H,
                index: 1,
            }
        );
        assert_eq!(
            d(0x056c_3945),
            Op::SvePMovToPred {
                pd: 5,
                zn: 10,
                size: SveSize::S,
                index: 2,
            }
        );
        assert_eq!(
            d(0x05ee_3bef),
            Op::SvePMovToPred {
                pd: 15,
                zn: 31,
                size: SveSize::D,
                index: 7,
            }
        );
        assert_eq!(
            d(0x052b_3800),
            Op::SvePMovToVec {
                zd: 0,
                pn: 0,
                size: SveSize::B,
                index: 0,
            }
        );
        assert_eq!(
            d(0x052d_3955),
            Op::SvePMovToVec {
                zd: 21,
                pn: 10,
                size: SveSize::H,
                index: 0,
            }
        );
        assert_eq!(
            d(0x056d_3955),
            Op::SvePMovToVec {
                zd: 21,
                pn: 10,
                size: SveSize::S,
                index: 2,
            }
        );
        assert_eq!(
            d(0x05ef_39ff),
            Op::SvePMovToVec {
                zd: 31,
                pn: 15,
                size: SveSize::D,
                index: 7,
            }
        );

        assert_eq!(
            d(0x2560_7010),
            Op::SvePext {
                pd: 0,
                pn: 8,
                size: SveSize::H,
                imm: 0,
                count: 1,
            }
        );
        assert_eq!(
            d(0x25e0_73ff),
            Op::SvePext {
                pd: 15,
                pn: 15,
                size: SveSize::D,
                imm: 3,
                count: 1,
            }
        );
        assert_eq!(
            d(0x2560_7410),
            Op::SvePext {
                pd: 0,
                pn: 8,
                size: SveSize::H,
                imm: 0,
                count: 2,
            }
        );
        assert_eq!(
            d(0x25e0_75ff),
            Op::SvePext {
                pd: 15,
                pn: 15,
                size: SveSize::D,
                imm: 1,
                count: 2,
            }
        );
    }

    #[test]
    fn sve2p1_predicate_counter_forms() {
        assert_eq!(
            d(0x2560_7810),
            Op::SvePtrueCounter {
                pd: 8,
                size: SveSize::H,
            }
        );
        assert_eq!(
            d(0x25e0_7817),
            Op::SvePtrueCounter {
                pd: 15,
                size: SveSize::D,
            }
        );
        assert_eq!(
            d(0x2560_8200),
            Op::SveCntpCounter {
                rd: 0,
                pn: 0,
                size: SveSize::H,
                width_log2: 1,
            }
        );
        assert_eq!(
            d(0x2560_8755),
            Op::SveCntpCounter {
                rd: 21,
                pn: 10,
                size: SveSize::H,
                width_log2: 2,
            }
        );

        assert_eq!(
            d(0x2560_5410),
            Op::SveWhilePair {
                pd: 0,
                rn: 0,
                rm: 0,
                size: SveSize::H,
                unsigned: false,
                or_equal: false,
                less: true,
            }
        );
        assert_eq!(
            d(0x257f_53ff),
            Op::SveWhilePair {
                pd: 14,
                rn: 31,
                rm: 31,
                size: SveSize::H,
                unsigned: false,
                or_equal: false,
                less: false,
            }
        );
        assert_eq!(
            d(0x2560_4410),
            Op::SveWhileCounter {
                pd: 8,
                rn: 0,
                rm: 0,
                size: SveSize::H,
                unsigned: false,
                or_equal: false,
                less: true,
                width_log2: 1,
            }
        );
        assert_eq!(
            d(0x2568_61bf),
            Op::SveWhileCounter {
                pd: 15,
                rn: 13,
                rm: 8,
                size: SveSize::H,
                unsigned: false,
                or_equal: false,
                less: false,
                width_log2: 2,
            }
        );

        // The original CNTP (bit 9 clear) keeps its decode.
        assert_eq!(
            d(0x2520_8020),
            Op::SveCntp {
                rd: 0,
                pg: 0,
                pn: 1,
                size: SveSize::B,
            }
        );
    }

    #[test]
    fn sve2p1_quad_structure_accesses() {
        assert_eq!(
            d(0xa490_e000),
            Op::SveLdStQuad {
                zt: 0,
                pg: 0,
                rn: 0,
                nregs: 2,
                addr: SveAddr::MulVl(0),
                store: false,
            }
        );
        assert_eq!(
            d(0xa535_9555),
            Op::SveLdStQuad {
                zt: 21,
                pg: 5,
                rn: 10,
                nregs: 3,
                addr: SveAddr::Scalar { rm: 21 },
                store: false,
            }
        );
        assert_eq!(
            d(0xa59f_ffff),
            Op::SveLdStQuad {
                zt: 31,
                pg: 7,
                rn: 31,
                nregs: 4,
                addr: SveAddr::MulVl(-1),
                store: false,
            }
        );
        assert_eq!(
            d(0xe440_0000),
            Op::SveLdStQuad {
                zt: 0,
                pg: 0,
                rn: 0,
                nregs: 2,
                addr: SveAddr::MulVl(0),
                store: true,
            }
        );
        assert_eq!(
            d(0xe4cf_1fff),
            Op::SveLdStQuad {
                zt: 31,
                pg: 7,
                rn: 31,
                nregs: 4,
                addr: SveAddr::MulVl(-1),
                store: true,
            }
        );

        // The ordinary structure forms are not stolen by the Q decoder.
        assert_eq!(
            d(0xa421_e483),
            Op::SveLdStMulti {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::B,
                nregs: 2,
                addr: SveAddr::MulVl(1),
                store: false,
            }
        );
        assert_eq!(
            d(0xe4d1_e483),
            Op::SveLdStMulti {
                zt: 3,
                pg: 1,
                rn: 4,
                msize: SveSize::H,
                nregs: 3,
                addr: SveAddr::MulVl(1),
                store: true,
            }
        );
    }

    #[test]
    fn sve2p1_consecutive_register_ld1_st1() {
        assert_eq!(
            d(0xa000_0000),
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 8,
                rn: 0,
                msize: SveSize::B,
                nregs: 2,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::Scalar { rm: 0 },
                store: false,
            }
        );
        assert_eq!(
            d(0xa015_1554),
            Op::SveLdStConsecutive {
                zt: 20,
                pn: 13,
                rn: 10,
                msize: SveSize::B,
                nregs: 2,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::Scalar { rm: 21 },
                store: false,
            }
        );
        assert_eq!(
            d(0xa040_8000),
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 8,
                rn: 0,
                msize: SveSize::B,
                nregs: 4,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::MulVl(0),
                store: false,
            }
        );
        assert_eq!(
            d(0xa060_0000),
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 8,
                rn: 0,
                msize: SveSize::B,
                nregs: 2,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::MulVl(0),
                store: true,
            }
        );
        assert_eq!(
            d(0xa020_0000),
            Op::SveLdStConsecutive {
                zt: 0,
                pn: 8,
                rn: 0,
                msize: SveSize::B,
                nregs: 2,
                stride: 1,
                nontemporal: false,
                addr: SveAddr::Scalar { rm: 0 },
                store: true,
            }
        );
    }

    #[test]
    fn sve2p1_two_way_dot_products() {
        assert_eq!(
            d(0x4402_c820),
            Op::Sve2p1Dot {
                zda: 0,
                zn: 1,
                zm: 2,
                kind: SveDotKind::Signed,
                index: None,
            }
        );
        assert_eq!(
            d(0x4402_cc20),
            Op::Sve2p1Dot {
                zda: 0,
                zn: 1,
                zm: 2,
                kind: SveDotKind::Unsigned,
                index: None,
            }
        );
        assert_eq!(
            d(0x448a_c820),
            Op::Sve2p1Dot {
                zda: 0,
                zn: 1,
                zm: 2,
                kind: SveDotKind::Signed,
                index: Some(1),
            }
        );
        assert_eq!(
            d(0x448a_cc20),
            Op::Sve2p1Dot {
                zda: 0,
                zn: 1,
                zm: 2,
                kind: SveDotKind::Unsigned,
                index: Some(1),
            }
        );
    }

    #[test]
    fn sve2p1_q_element_and_gather_forms() {
        assert_eq!(
            d(0xa510_2000),
            Op::SveLdStQuadElement {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::S,
                addr: SveAddr::MulVl(0),
                store: false,
            }
        );
        assert_eq!(
            d(0xa501_8000),
            Op::SveLdStQuadElement {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::S,
                addr: SveAddr::Scalar { rm: 1 },
                store: false,
            }
        );
        assert_eq!(
            d(0xa590_2000),
            Op::SveLdStQuadElement {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::D,
                addr: SveAddr::MulVl(0),
                store: false,
            }
        );
        assert_eq!(
            d(0xe500_e000),
            Op::SveLdStQuadElement {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::S,
                addr: SveAddr::MulVl(0),
                store: true,
            }
        );
        assert_eq!(
            d(0xe501_4000),
            Op::SveLdStQuadElement {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::S,
                addr: SveAddr::Scalar { rm: 1 },
                store: true,
            }
        );
        assert_eq!(
            d(0xe5c0_4000),
            Op::SveLdStQuadElement {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::D,
                addr: SveAddr::Scalar { rm: 0 },
                store: true,
            }
        );

        assert_eq!(
            d(0xc400_a000),
            Op::SveLdStGatherQ {
                zt: 0,
                pg: 0,
                zn: 0,
                rm: 0,
                store: false,
            }
        );
        assert_eq!(
            d(0xc41f_bfff),
            Op::SveLdStGatherQ {
                zt: 31,
                pg: 7,
                zn: 31,
                rm: 31,
                store: false,
            }
        );
        assert_eq!(
            d(0xe420_2000),
            Op::SveLdStGatherQ {
                zt: 0,
                pg: 0,
                zn: 0,
                rm: 0,
                store: true,
            }
        );
        assert_eq!(
            d(0xe43f_3fff),
            Op::SveLdStGatherQ {
                zt: 31,
                pg: 7,
                zn: 31,
                rm: 31,
                store: true,
            }
        );

        // The old LD1RQ decode no longer claims the LD1W .Q word.
        assert_ne!(
            d(0xa510_2000),
            Op::SveLd1r {
                zt: 0,
                pg: 0,
                rn: 0,
                msize: SveSize::S,
                imm: 0,
                quad: true,
            }
        );
    }

    #[test]
    fn sve2p1_pair_narrowing_shifts() {
        assert_eq!(
            d(0x45b0_2800),
            Op::Sve2CvtnShift {
                zd: 0,
                zn: 0,
                op: SveCvtnShiftOp::Sqshrn,
                shift: 16,
            }
        );
        assert_eq!(
            d(0x45b5_2955),
            Op::Sve2CvtnShift {
                zd: 21,
                zn: 10,
                op: SveCvtnShiftOp::Sqshrn,
                shift: 11,
            }
        );
        assert_eq!(
            d(0x45bf_2bdf),
            Op::Sve2CvtnShift {
                zd: 31,
                zn: 30,
                op: SveCvtnShiftOp::Sqshrn,
                shift: 1,
            }
        );
        assert_eq!(
            d(0x45b0_3800),
            Op::Sve2CvtnShift {
                zd: 0,
                zn: 0,
                op: SveCvtnShiftOp::Uqshrn,
                shift: 16,
            }
        );
        assert_eq!(
            d(0x45b0_0800),
            Op::Sve2CvtnShift {
                zd: 0,
                zn: 0,
                op: SveCvtnShiftOp::Sqshrun,
                shift: 16,
            }
        );
    }

    #[test]
    fn sve2p2_forms() {
        // Words from the Arm ARM 2025-12 encoding diagrams; LLVM 18/19 reject the
        // Z-register spellings and binutils 2.42 has no FEAT_SVE2p2.
        assert_eq!(
            d(0x6510_a020),
            Op::SveFpRoundInt {
                zd: 0,
                pg: 0,
                zn: 1,
                size: SveSize::S,
                intsize: 32,
                fpcr_rounding: false,
                merging: true,
            }
        );
        assert_eq!(
            d(0x6511_a020),
            Op::SveFpRoundInt {
                zd: 0,
                pg: 0,
                zn: 1,
                size: SveSize::S,
                intsize: 32,
                fpcr_rounding: true,
                merging: true,
            }
        );
        assert_eq!(
            d(0x6517_a020),
            Op::SveFpRoundInt {
                zd: 0,
                pg: 0,
                zn: 1,
                size: SveSize::D,
                intsize: 64,
                fpcr_rounding: true,
                merging: true,
            }
        );
        assert_eq!(
            d(0x641c_8020),
            Op::SveFpRoundInt {
                zd: 0,
                pg: 0,
                zn: 1,
                size: SveSize::S,
                intsize: 32,
                fpcr_rounding: false,
                merging: false,
            }
        );
        assert_eq!(
            d(0x641d_a020),
            Op::SveFpRoundInt {
                zd: 0,
                pg: 0,
                zn: 1,
                size: SveSize::S,
                intsize: 64,
                fpcr_rounding: true,
                merging: false,
            }
        );
        assert_eq!(
            d(0x2521_8020),
            Op::SveFindP {
                rd: 0,
                pg: 0,
                pn: 1,
                size: SveSize::B,
                last: false,
            }
        );
        assert_eq!(
            d(0x2522_8020),
            Op::SveFindP {
                rd: 0,
                pg: 0,
                pn: 1,
                size: SveSize::B,
                last: true,
            }
        );
        assert_eq!(
            d(0x25e1_bbff),
            Op::SveFindP {
                rd: 31,
                pg: 7,
                pn: 31,
                size: SveSize::D,
                last: false,
            }
        );
        // COMPACT .B/.H share the SVE1 .S/.D word with bit 23 as the class selector.
        assert_eq!(
            d(0x0521_8d25),
            Op::SveCompact {
                zd: 5,
                pg: 3,
                zn: 9,
                size: SveSize::B,
            }
        );
        assert_eq!(
            d(0x0561_8d25),
            Op::SveCompact {
                zd: 5,
                pg: 3,
                zn: 9,
                size: SveSize::H,
            }
        );
    }
    #[test]
    fn sve_aes_and_aes2_forms() {
        // Vector AESE/AESD: LLVM 18.1.3 (-mattr=+sve2-aes) and the Arm ARM agree.
        assert_eq!(
            d(0x4522_e020),
            Op::SveAes {
                zdn: 0,
                zm: 1,
                op: SveAesOp::Ese,
            }
        );
        assert_eq!(
            d(0x4522_e420),
            Op::SveAes {
                zdn: 0,
                zm: 1,
                op: SveAesOp::Dse,
            }
        );
        assert_eq!(
            d(0x4523_f840),
            Op::SveAesPmull {
                zd: 0,
                zn: 2,
                zm: 3,
                accumulate: false,
            }
        );
        assert_eq!(
            d(0x4528_fcc4),
            Op::SveAesPmull {
                zd: 4,
                zn: 6,
                zm: 8,
                accumulate: true,
            }
        );
        // Indexed two-register group: base register in bits 4:1.
        assert_eq!(
            d(0x4522_e840),
            Op::SveAes2 {
                zdn: 0,
                zm: 2,
                op: SveAesOp::Ese,
                index: 0,
                nreg: 2,
            }
        );
        assert_eq!(
            d(0x4523_ec40),
            Op::SveAes2 {
                zdn: 0,
                zm: 2,
                op: SveAesOp::Dmc,
                index: 0,
                nreg: 2,
            }
        );
        // Indexed four-register group: base register in bits 4:2 and index in 20:19.
        assert_eq!(
            d(0x453f_eca4),
            Op::SveAes2 {
                zdn: 4,
                zm: 5,
                op: SveAesOp::Dmc,
                index: 3,
                nreg: 4,
            }
        );
    }
    #[test]
    fn sve_bfmlal_forms() {
        assert_eq!(
            d(0x64e2_8020),
            Op::SveBfMla {
                zda: 0,
                zn: 1,
                zm: 2,
                top: false,
                index: None,
            }
        );
        assert_eq!(
            d(0x64e2_8420),
            Op::SveBfMla {
                zda: 0,
                zn: 1,
                zm: 2,
                top: true,
                index: None,
            }
        );
        assert_eq!(
            d(0x64e2_4820),
            Op::SveBfMla {
                zda: 0,
                zn: 1,
                zm: 2,
                top: false,
                index: Some(1),
            }
        );
    }
    #[test]
    fn sve_fp8_convert_forms() {
        assert_eq!(
            d(0x6508_3020),
            Op::SveFp8Up {
                zd: 0,
                zn: 1,
                kind: SveFp8UpKind::F1,
            }
        );
        assert_eq!(
            d(0x6508_3c20),
            Op::SveFp8Up {
                zd: 0,
                zn: 1,
                kind: SveFp8UpKind::Bf2,
            }
        );
        assert_eq!(
            d(0x650a_3040),
            Op::SveFp8Down {
                zd: 0,
                zn: 2,
                kind: SveFp8DownKind::Cvtn,
            }
        );
        assert_eq!(
            d(0x650a_3840),
            Op::SveFp8Down {
                zd: 0,
                zn: 2,
                kind: SveFp8DownKind::BfCvtn,
            }
        );
        assert_eq!(
            d(0x6422_8420),
            Op::SveFp8Dot {
                zda: 0,
                zn: 1,
                zm: 2,
                index: None,
            }
        );
        assert_eq!(
            d(0x642a_4c20),
            Op::SveFp8Dot {
                zda: 0,
                zn: 1,
                zm: 2,
                index: Some(3),
            }
        );
        assert_eq!(
            d(0x650a_3c40),
            Op::SveFp8Down {
                zd: 0,
                zn: 2,
                kind: SveFp8DownKind::CvtnT,
            }
        );
    }
    #[test]
    fn sme_decode_does_not_change_sve() {
        // 0x04a1_0000 stays an unpredicated SVE ADD after the SME decoder is appended.
        assert_eq!(
            d(0x04a1_0000),
            Op::SveArith {
                zd: 0,
                zn: 0,
                zm: 1,
                size: SveSize::S,
                sub: false,
            }
        );
    }
    #[test]
    fn sve2p2_integer_unary_zeroing_forms() {
        // CLS/CLZ/CNOT/NOT merge (FEAT_SVE) and their FEAT_SVE2p2 zeroing forms. The size
        // field is 10 (.S) in every word here.
        for (word, op, merging) in [
            (0x0498_ad25, Sve2UnaryOp::Cls, true),
            (0x0499_ad25, Sve2UnaryOp::Clz, true),
            (0x049b_ad25, Sve2UnaryOp::Cnot, true),
            (0x049e_ad25, Sve2UnaryOp::Not, true),
            (0x0488_ad25, Sve2UnaryOp::Cls, false),
            (0x0489_ad25, Sve2UnaryOp::Clz, false),
            (0x048b_ad25, Sve2UnaryOp::Cnot, false),
            (0x048e_ad25, Sve2UnaryOp::Not, false),
            (0x0486_ad25, Sve2UnaryOp::Abs, false),
            (0x0487_ad25, Sve2UnaryOp::Neg, false),
            (0x448a_ad25, Sve2UnaryOp::Sqabs, false),
            (0x448b_ad25, Sve2UnaryOp::Sqneg, false),
            (0x4482_ad25, Sve2UnaryOp::Urecpe, false),
            (0x4483_ad25, Sve2UnaryOp::Ursqrte, false),
        ] {
            assert_eq!(
                d(word),
                Op::Sve2PredUnary {
                    zdn: 5,
                    pg: 3,
                    zn: 9,
                    size: SveSize::S,
                    op,
                    merging,
                },
                "{word:08x}"
            );
        }
        // CNT zeroing keeps the byte/any-size encoding of its merging form.
        assert_eq!(
            d(0x040a_ad25),
            Op::SveCnt {
                zdn: 5,
                pg: 3,
                zm: 9,
                size: SveSize::B,
                merging: false,
            }
        );
        assert_eq!(
            d(0x048a_ad25),
            Op::SveCnt {
                zdn: 5,
                pg: 3,
                zm: 9,
                size: SveSize::S,
                merging: false,
            }
        );
        // RBIT is allocated for every element width.
        assert_eq!(
            d(0x05a7_8d25),
            Op::Sve2PredUnary {
                zdn: 5,
                pg: 3,
                zn: 9,
                size: SveSize::S,
                op: Sve2UnaryOp::Rbit,
                merging: true,
            }
        );
        assert_eq!(
            d(0x0527_a025),
            Op::Sve2PredUnary {
                zdn: 5,
                pg: 0,
                zn: 1,
                size: SveSize::B,
                op: Sve2UnaryOp::Rbit,
                merging: false,
            }
        );
        // URECPE/URSQRTE are single-precision only in both classes.
        assert_eq!(d(0x4402_ad25), Op::Unallocated);
        assert_eq!(d(0x4403_ad25), Op::Unallocated);

        // REVB/REVH/REVW merging and zeroing; the size field must be at least the unit.
        for (word, size, unit, merging) in [
            (0x05a4_8025, SveSize::S, SveSize::H, true),
            (0x05e5_8025, SveSize::D, SveSize::S, true),
            (0x05e6_8025, SveSize::D, SveSize::D, true),
            (0x05a4_a025, SveSize::S, SveSize::H, false),
            (0x05e5_a025, SveSize::D, SveSize::S, false),
            (0x05e6_a025, SveSize::D, SveSize::D, false),
        ] {
            assert_eq!(
                d(word),
                Op::SveRevElem {
                    zdn: 5,
                    pg: 0,
                    zm: 1,
                    size,
                    unit,
                    merging,
                },
                "{word:08x}"
            );
        }
        assert_eq!(d(0x0524_8025), Op::Unallocated);
        assert_eq!(d(0x0565_8025), Op::Unallocated);
        assert_eq!(d(0x05a6_8025), Op::Unallocated);
    }
    #[test]
    fn sve2p2_fp_unary_zeroing_forms() {
        // FABS/FNEG zeroing: same opcode group as the merging form with opcode bit 20 clear.
        assert_eq!(
            d(0x048c_ad25),
            Op::SveFpUnary {
                zdn: 5,
                pg: 3,
                zn: 9,
                size: SveSize::S,
                src_size: None,
                op: SveFpUnaryOp::Abs,
                merging: false,
            }
        );
        assert_eq!(
            d(0x048d_ad25),
            Op::SveFpUnary {
                zdn: 5,
                pg: 3,
                zn: 9,
                size: SveSize::S,
                src_size: None,
                op: SveFpUnaryOp::Neg,
                merging: false,
            }
        );
        // The FRINT zeroing class lives in the 0110 0100 00 0110 group.
        for (word, op) in [
            (0x6498_8d25, SveFpUnaryOp::RintN),
            (0x6498_ad25, SveFpUnaryOp::RintP),
            (0x6498_cd25, SveFpUnaryOp::RintM),
            (0x6498_ed25, SveFpUnaryOp::RintZ),
            (0x6499_8d25, SveFpUnaryOp::RintA),
            (0x6499_cd25, SveFpUnaryOp::RintX),
            (0x6499_ed25, SveFpUnaryOp::RintI),
        ] {
            assert_eq!(
                d(word),
                Op::SveFpUnary {
                    zdn: 5,
                    pg: 3,
                    zn: 9,
                    size: SveSize::S,
                    src_size: None,
                    op,
                    merging: false,
                },
                "{word:08x}"
            );
        }
        // FCVT zeroing covers all six source/destination pairs.
        for (word, op, size) in [
            (0x649a_8d25, SveFpUnaryOp::CvtHFromS, SveSize::S),
            (0x649a_ad25, SveFpUnaryOp::CvtSFromH, SveSize::S),
            (0x64da_8d25, SveFpUnaryOp::CvtHFromD, SveSize::D),
            (0x64da_ad25, SveFpUnaryOp::CvtDFromH, SveSize::D),
            (0x64da_cd25, SveFpUnaryOp::CvtSFromD, SveSize::D),
            (0x64da_ed25, SveFpUnaryOp::CvtDFromS, SveSize::D),
        ] {
            assert_eq!(
                d(word),
                Op::SveFpUnary {
                    zdn: 5,
                    pg: 3,
                    zn: 9,
                    size,
                    src_size: None,
                    op,
                    merging: false,
                },
                "{word:08x}"
            );
        }
        // Cross-size SCVTF/UCVTF merge and zero; src_size is carried only when it differs.
        assert_eq!(
            d(0x6554_ad25),
            Op::SveFpUnary {
                zdn: 5,
                pg: 3,
                zn: 9,
                size: SveSize::H,
                src_size: Some(SveSize::S),
                op: SveFpUnaryOp::Scvtf,
                merging: true,
            }
        );
        assert_eq!(
            d(0x64dd_ad25),
            Op::SveFpUnary {
                zdn: 5,
                pg: 3,
                zn: 9,
                size: SveSize::S,
                src_size: Some(SveSize::D),
                op: SveFpUnaryOp::Ucvtf,
                merging: false,
            }
        );
        // The equal-size pairs keep src_size empty.
        assert_eq!(
            d(0x645c_cd25),
            Op::SveFpUnary {
                zdn: 5,
                pg: 3,
                zn: 9,
                size: SveSize::H,
                src_size: None,
                op: SveFpUnaryOp::Scvtf,
                merging: false,
            }
        );
    }
    #[test]
    fn sve_fscale_decodes() {
        for (word, size) in [
            (0x6549_8d25, SveSize::H),
            (0x6589_8d25, SveSize::S),
            (0x65c9_8d25, SveSize::D),
        ] {
            assert_eq!(
                d(word),
                Op::SveFpScale {
                    zdn: 5,
                    pg: 3,
                    zm: 9,
                    size,
                },
                "{word:08x}"
            );
        }
        // The size field 00 is the BFSCALE encoding, not FSCALE.
        assert_eq!(d(0x6509_8d25), Op::Unallocated);
    }
    #[test]
    fn fp8_four_way_dot_and_multiply_add_decode() {
        assert_eq!(
            d(0x6462_8420),
            Op::SveFp8DotF32 {
                zda: 0,
                zn: 1,
                zm: 2,
                index: None,
            }
        );
        assert_eq!(
            d(0x6472_4420),
            Op::SveFp8DotF32 {
                zda: 0,
                zn: 1,
                zm: 2,
                index: Some(2),
            }
        );
        for (word, offset, index) in [
            (0x64a2_8820, 0, None),
            (0x64a2_9820, 1, None),
            (0x6422_5c20, 0, Some(3)),
            (0x64a2_5c20, 1, Some(3)),
        ] {
            assert_eq!(
                d(word),
                Op::SveFp8Mla {
                    zda: 0,
                    zn: 1,
                    zm: 2,
                    size: SveSize::H,
                    offset,
                    index,
                },
                "{word:08x}"
            );
        }
        for (word, offset) in [
            (0x6422_8820, 0),
            (0x6422_9820, 1),
            (0x6422_a820, 2),
            (0x6422_b820, 3),
        ] {
            assert_eq!(
                d(word),
                Op::SveFp8Mla {
                    zda: 0,
                    zn: 1,
                    zm: 2,
                    size: SveSize::S,
                    offset,
                    index: None,
                },
                "{word:08x}"
            );
        }
        assert_eq!(
            d(0x64fa_cc20),
            Op::SveFp8Mla {
                zda: 0,
                zn: 1,
                zm: 2,
                size: SveSize::S,
                offset: 3,
                index: Some(15),
            }
        );
    }

    #[test]
    fn sve2p2_expand_and_sve2p3_luti6() {
        // EXPAND, from the Arm ARM 2025-12 diagram (no assembler accepts it).
        for (word, size, pg, zn, zd) in [
            (0x0531_8020u32, SveSize::B, 0u8, 1u8, 0u8),
            (0x0571_8462, SveSize::H, 1, 3, 2),
            (0x05b1_88a4, SveSize::S, 2, 5, 4),
            (0x05f1_8ce6, SveSize::D, 3, 7, 6),
        ] {
            assert_eq!(d(word), Op::SveExpand { zd, pg, zn, size }, "{word:08x}");
        }
        // LUTI6 (FEAT_SVE2p3 in the 2025-12 architecture).
        assert_eq!(
            d(0x4524_ac40),
            Op::SveLuti6 {
                zd: 0,
                zn: 2,
                zm: 4,
                size: SveSize::B,
                index: None,
            }
        );
        assert_eq!(
            d(0x45e5_ac40),
            Op::SveLuti6 {
                zd: 0,
                zn: 2,
                zm: 5,
                size: SveSize::H,
                index: Some(1),
            }
        );
        // Bits 15:13 = 100 here: this is `fdivr z0.h, p0/m, z0.h, z1.h`, not FRECPX.
        assert!(matches!(
            d(0x654c_8020),
            Op::SveFpBinary {
                op: crate::SveFpBinaryOp::DivR,
                ..
            }
        ));
        // FRECPX merging (FEAT_SVE) and zeroing (FEAT_SVE2p2).
        assert_eq!(
            d(0x654c_a020),
            Op::SveFpUnary {
                zdn: 0,
                pg: 0,
                zn: 1,
                size: SveSize::H,
                src_size: None,
                op: SveFpUnaryOp::Recpx,
                merging: true,
            }
        );
        assert_eq!(
            d(0x645b_8020),
            Op::SveFpUnary {
                zdn: 0,
                pg: 0,
                zn: 1,
                size: SveSize::H,
                src_size: None,
                op: SveFpUnaryOp::Recpx,
                merging: false,
            }
        );
        // FCVTX/FCVTXNT and FLOGB zeroing.
        assert_eq!(
            d(0x641a_c020),
            Op::SveFpUnary {
                zdn: 0,
                pg: 0,
                zn: 1,
                size: SveSize::D,
                src_size: None,
                op: SveFpUnaryOp::CvtX,
                merging: false,
            }
        );
        assert_eq!(
            d(0x6402_a020),
            Op::SveFpUnary {
                zdn: 0,
                pg: 0,
                zn: 1,
                size: SveSize::D,
                src_size: None,
                op: SveFpUnaryOp::CvtXnt,
                merging: false,
            }
        );
        assert_eq!(
            d(0x641e_a020),
            Op::SveFpFlogb {
                zdn: 0,
                pg: 0,
                zn: 1,
                size: SveSize::H,
                merging: false,
            }
        );
        // The size-00 FLOGB zeroing encoding is UNDEFINED rather than the .B form.
        assert!(matches!(d(0x641e_8020), Op::Unallocated));
        // FCVTNB is the bits-11:10 = 01 class of the FP8 narrowing group.
        assert_eq!(
            d(0x650a_3440),
            Op::SveFp8Down {
                zd: 0,
                zn: 2,
                kind: SveFp8DownKind::CvtnB,
            }
        );
    }
    #[test]
    fn sve_compare_immediate_is_not_decoded_as_whilerw() {
        // CMPLE/CMPLT immediate reuse the WHILERW bits 15:10 but clear bit 21 and put imm5
        // in bits 20:16; CMPLE can additionally leave Rn = 31. Both used to decode as
        // WHILERW, so the predicate and NZCV came from the wrong instruction.
        assert_eq!(
            d(0x255D_33F3),
            Op::SveCmpImm {
                pd: 3,
                pg: 4,
                zn: 31,
                imm: -3,
                size: SveSize::H,
                kind: SveCmpKind::Le,
            }
        );
        assert_eq!(
            d(0x2556_3103),
            Op::SveCmpImm {
                pd: 3,
                pg: 4,
                zn: 8,
                imm: -10,
                size: SveSize::H,
                kind: SveCmpKind::Lt,
            }
        );
        // A real WHILERW keeps bit 21 set, including with the XZR operand (Rn = 31).
        assert!(matches!(
            d(0x2562_3030),
            Op::SveWhilePtr {
                pd: 0,
                rn: 1,
                rm: 2,
                size: SveSize::H,
                rw: true,
            }
        ));
        assert!(matches!(
            d(0x2562_33F0),
            Op::SveWhilePtr {
                pd: 0,
                rn: 31,
                rm: 2,
                size: SveSize::H,
                rw: true,
            }
        ));
    }

    #[test]
    fn rdvl_and_rdsvl_decode_the_signed_multiplier() {
        // rdvl x0, #1
        assert_eq!(
            d(0x04bf_5020),
            Op::SveRdVl {
                rd: 0,
                imm: 1,
                streaming: false,
            }
        );
        // rdvl x0, #0 is the form the SVE SIGILL probe uses.
        assert_eq!(
            d(0x04bf_5000),
            Op::SveRdVl {
                rd: 0,
                imm: 0,
                streaming: false,
            }
        );
        // rdvl x5, #-3
        assert_eq!(
            d(0x04bf_57a5),
            Op::SveRdVl {
                rd: 5,
                imm: -3,
                streaming: false,
            }
        );
        // rdvl x0, #-32 is the most negative multiplier.
        assert_eq!(
            d(0x04bf_5400),
            Op::SveRdVl {
                rd: 0,
                imm: -32,
                streaming: false,
            }
        );
        // rdsvl x7, #4 and the RDSVL #0 SME SIGILL probe.
        assert_eq!(
            d(0x04bf_5887),
            Op::SveRdVl {
                rd: 7,
                imm: 4,
                streaming: true,
            }
        );
        assert_eq!(
            d(0x04bf_5800),
            Op::SveRdVl {
                rd: 0,
                imm: 0,
                streaming: true,
            }
        );
    }

    #[test]
    fn lse128_decodes_the_atomic_pair_forms() {
        // swpp x1, x2, [x0] and its acquire/release forms.
        assert_eq!(
            d(0x1922_8001),
            Op::Atomic128 {
                rt: 1,
                rt2: 2,
                rn: 0,
                op: Atomic128Op::Swp,
                acquire: false,
                release: false,
            }
        );
        assert_eq!(
            d(0x19a2_8001),
            Op::Atomic128 {
                rt: 1,
                rt2: 2,
                rn: 0,
                op: Atomic128Op::Swp,
                acquire: true,
                release: false,
            }
        );
        assert_eq!(
            d(0x19e2_8001),
            Op::Atomic128 {
                rt: 1,
                rt2: 2,
                rn: 0,
                op: Atomic128Op::Swp,
                acquire: true,
                release: true,
            }
        );
        assert_eq!(
            d(0x1962_8001),
            Op::Atomic128 {
                rt: 1,
                rt2: 2,
                rn: 0,
                op: Atomic128Op::Swp,
                acquire: false,
                release: true,
            }
        );
        // ldclrp x1, x2, [x0] and ldsetp x1, x2, [x0].
        assert_eq!(
            d(0x1922_1001),
            Op::Atomic128 {
                rt: 1,
                rt2: 2,
                rn: 0,
                op: Atomic128Op::Clr,
                acquire: false,
                release: false,
            }
        );
        assert_eq!(
            d(0x1922_3001),
            Op::Atomic128 {
                rt: 1,
                rt2: 2,
                rn: 0,
                op: Atomic128Op::Set,
                acquire: false,
                release: false,
            }
        );
        // ldclrp x7, x8, [sp]
        assert_eq!(
            d(0x1928_13e7),
            Op::Atomic128 {
                rt: 7,
                rt2: 8,
                rn: 31,
                op: Atomic128Op::Clr,
                acquire: false,
                release: false,
            }
        );
        // Reserved opcode values, XZR in either register and an aliased pair are unallocated.
        assert_eq!(d(0x1922_0001), Op::Unallocated);
        assert_eq!(d(0x1922_5001), Op::Unallocated);
        assert_eq!(d(0x1922_801f), Op::Unallocated);
        assert_eq!(d(0x1921_8001), Op::Unallocated);
    }

    #[test]
    fn prefetch_hints_decode_as_nop() {
        // prfm pldl1keep, [x0]; prfm pldl1strm, [x2, x3]; prfum pldl1keep, [x8, #-4]
        assert_eq!(d(0xf980_0000), Op::Nop);
        assert_eq!(d(0xf8a3_6841), Op::Nop);
        assert_eq!(d(0xf89f_c100), Op::Nop);
        // prfm pldl1keep, 8 (literal)
        assert_eq!(d(0xd800_0040), Op::Nop);
        // A reserved `option` value is no longer an ordinary register-offset load/store. This
        // is STFADD H0, [X0] (FEAT_LSFE), which must stay unallocated for a system without it.
        assert_eq!(d(0x7c20_801f), Op::Unallocated);
        // An ordinary LDR still decodes with the LSL option (0b011).
        assert!(matches!(
            d(0x3862_6823),
            Op::LoadStore {
                rt: 3,
                size: 1,
                load: true,
                vector: false,
                ..
            }
        ));
    }
}
