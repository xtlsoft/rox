//! Disassembler, used by tracing, perf maps and test failure reports.

use core::fmt;

use crate::{
    AddSubOp, AesOp, Atomic128Op, AtomicOp, BarrierDomain, BitfieldOp, CacheOp, Cond, CondSelectOp,
    CountOp, Extend, ExtendType, FpBinaryOp, FpTernaryOp, FpToIntOp, FpUnaryOp, Inst, IntToFpOp,
    LogicalOp, MemAddr, MoveWideOp, Op, PmullSize, Sha1Op, Sha256Op, Shift, ShiftType, Sve2AddhnOp,
    Sve2IndexedIntOp, Sve2IntOp, Sve2MatMulOp, Sve2MinMaxOp, Sve2NarrowOp, Sve2RevSubOp,
    Sve2SatShiftImmOp, Sve2ShiftKind, Sve2ShiftRegOp, Sve2UnaryOp, Sve2WideIndexedOp,
    Sve2WideMlaOp, Sve2WideOp, Sve2XtnOp, SveAddr, SveCmpKind, SveCmpUKind, SveCmpWideCond,
    SveFmmlaKind, SveFp8DownKind, SveFpBinaryOp, SveFpCmpKind, SveFpFmaOp, SveFpIndexedOp,
    SveFpPairOp, SveFpReduceOp, SveFpUnaryOp, SveGatherMode, SveIndexOperand, SveLastDest,
    SveLogicalImmOp, SveLogicalOp, SvePairOp, SvePattern, SvePredLogicOp, SvePredOp,
    SvePredPermuteKind, SveReduceOp, SveRevOp, SveSatOp, SveSize, SysOp, SysReg,
};
use crate::{
    Sme2ClampOp, Sme2CvtOp, Sme2DotOp, Sme2PermuteOp, Sme2RshrOp, Sme2VecOp, Sme2WidenMacOp,
    Sme2ZaForm, Sme2ZaMlaOp, Sme2ZaOp,
};

/// Write a human-readable rendering of one instruction.
pub fn write_inst(inst: &Inst, out: &mut impl fmt::Write) -> fmt::Result {
    // Extension encodings that reuse an older Op print their own mnemonic in front of the
    // older Op's operands.
    if let Some(name) = alias_mnemonic(inst.word) {
        let mut body = AliasBuf::default();
        write_op(inst, &mut body)?;
        let text = body.as_str();
        let operands = text.split_once(' ').map_or("", |(_, rest)| rest);
        if name == "bc" {
            return write!(out, "bc{}", text.strip_prefix('b').unwrap_or(text));
        }
        return if operands.is_empty() || name.starts_with("ret") {
            write!(out, "{name}")
        } else {
            write!(out, "{name} {operands}")
        };
    }
    write_op(inst, out)
}

/// A small fixed buffer for re-rendering an aliased instruction without allocation.
struct AliasBuf {
    buf: [u8; 128],
    len: usize,
}

impl Default for AliasBuf {
    fn default() -> Self {
        AliasBuf {
            buf: [0; 128],
            len: 0,
        }
    }
}

impl AliasBuf {
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl fmt::Write for AliasBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let n = bytes.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
        Ok(())
    }
}

/// The mnemonic of an extension encoding that decode_ext maps onto an older Op.
fn alias_mnemonic(word: u32) -> Option<&'static str> {
    if (word & 0x3FFF_FC00) == 0x38BF_C000 {
        return Some(match word >> 30 {
            0 => "ldaprb",
            1 => "ldaprh",
            _ => "ldapr",
        });
    }
    if (word & 0x3F20_0000) == 0x1900_0000 {
        let opc = (word >> 22) & 3;
        let size = word >> 30;
        return match (word >> 10) & 3 {
            0 => Some(match (opc, size) {
                (0, 0) => "stlurb",
                (0, 1) => "stlurh",
                (0, _) => "stlur",
                (1, 0) => "ldapurb",
                (1, 1) => "ldapurh",
                (1, _) => "ldapur",
                (_, 0) => "ldapursb",
                (_, 1) => "ldapursh",
                _ => "ldapursw",
            }),
            2 => Some(match opc {
                0 => "stilp",
                1 => "ldiapp",
                2 => "stlr",
                _ => "ldapr",
            }),
            _ => None,
        };
    }
    if (word & 0x3F20_0C00) == 0x1D00_0800 {
        return Some(if (word >> 22) & 1 != 0 {
            "ldapur"
        } else {
            "stlur"
        });
    }
    if (word & 0xBFBF_FC00) == 0x0D01_8400 {
        return Some(if word & 0x0040_0000 != 0 {
            "ldap1"
        } else {
            "stl1"
        });
    }
    if (word & 0xFF20_0400) == 0xF820_0400 {
        return Some(if word & 0x0080_0000 != 0 {
            "ldrab"
        } else {
            "ldraa"
        });
    }
    if (word & 0xFFFF_8000) == 0xDAC1_0000 {
        const NAMES: [&str; 18] = [
            "pacia", "pacib", "pacda", "pacdb", "autia", "autib", "autda", "autdb", "paciza",
            "pacizb", "pacdza", "pacdzb", "autiza", "autizb", "autdza", "autdzb", "xpaci", "xpacd",
        ];
        return NAMES.get(((word >> 10) & 31) as usize).copied();
    }
    match word {
        0xD65F_0BFF => return Some("retaa"),
        0xD65F_0FFF => return Some("retab"),
        0xD503_30FF => return Some("sb"),
        _ => {}
    }
    match word & 0xFFFF_FC1F {
        0xD61F_081F => return Some("braaz"),
        0xD61F_0C1F => return Some("brabz"),
        0xD63F_081F => return Some("blraaz"),
        0xD63F_0C1F => return Some("blrabz"),
        _ => {}
    }
    match word & 0xFFFF_FC00 {
        0xD71F_0800 => return Some("braa"),
        0xD71F_0C00 => return Some("brab"),
        0xD73F_0800 => return Some("blraa"),
        0xD73F_0C00 => return Some("blrab"),
        _ => {}
    }
    if (word & 0xFF00_0010) == 0x5400_0010 {
        return Some("bc");
    }
    match word & 0xFFFF_FFE0 {
        0xD503_1000 => Some("wfet"),
        0xD503_1020 => Some("wfit"),
        0xD50B_7C20 => Some("dc cvap"),
        0xD50B_7D20 => Some("dc cvadp"),
        _ => None,
    }
}

fn write_op(inst: &Inst, out: &mut impl fmt::Write) -> fmt::Result {
    match inst.op {
        Op::Unallocated => write!(out, ".word 0x{:08x}", inst.word),
        Op::Nop => write!(out, "nop"),
        Op::Halt => write!(out, "halt"),
        Op::AddSubImm {
            rd,
            rn,
            imm,
            shift12,
            op,
            is_64,
        } => {
            let name = match op {
                AddSubOp::Add => "add",
                AddSubOp::Adds => "adds",
                AddSubOp::Sub => "sub",
                AddSubOp::Subs => "subs",
            };
            write!(out, "{name} {}, ", xreg(rd, is_64))?;
            write!(
                out,
                "{}",
                sp_or_zr(rn, is_64, matches!(op, AddSubOp::Add | AddSubOp::Sub))
            )?;
            if shift12 {
                write!(out, ", #{imm}, lsl #12")
            } else {
                write!(out, ", #{imm}")
            }
        }
        Op::AddSubReg {
            rd,
            rn,
            rm,
            shift,
            op,
            is_64,
        } => {
            let name = match op {
                AddSubOp::Add => "add",
                AddSubOp::Adds => "adds",
                AddSubOp::Sub => "sub",
                AddSubOp::Subs => "subs",
            };
            let rd_sp = matches!(op, AddSubOp::Add | AddSubOp::Sub);
            write!(
                out,
                "{name} {}, {}, {}",
                sp_or_zr(rd, is_64, rd_sp),
                xreg(rn, is_64),
                xreg(rm, is_64)
            )?;
            write_shift(out, shift)
        }
        Op::AddSubExtended {
            rd,
            rn,
            rm,
            extend,
            op,
            is_64,
        } => {
            let name = match op {
                AddSubOp::Add => "add",
                AddSubOp::Adds => "adds",
                AddSubOp::Sub => "sub",
                AddSubOp::Subs => "subs",
            };
            let rd_sp = matches!(op, AddSubOp::Add | AddSubOp::Sub);
            write!(
                out,
                "{name} {}, {}, {}",
                sp_or_zr(rd, is_64, rd_sp),
                sp_or_zr(rn, is_64, true),
                wreg(rm, is_64)
            )?;
            write_extend(out, extend)
        }
        Op::AddSubCarry {
            rd,
            rn,
            rm,
            op,
            is_64,
        } => {
            let name = match op {
                AddSubOp::Add => "adc",
                AddSubOp::Adds => "adcs",
                AddSubOp::Sub => "sbc",
                AddSubOp::Subs => "sbcs",
            };
            write!(
                out,
                "{name} {}, {}, {}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                xreg(rm, is_64)
            )
        }
        Op::LogicalImm {
            rd,
            rn,
            imm,
            op,
            is_64,
        } => {
            let name = match op {
                LogicalOp::And => "and",
                LogicalOp::Orr => "orr",
                LogicalOp::Eor => "eor",
                LogicalOp::AndS => "ands",
                LogicalOp::Bic => "bic",
                LogicalOp::Orn => "orn",
                LogicalOp::Eon => "eon",
                LogicalOp::Bics => "bics",
            };
            write!(
                out,
                "{name} {}, {}, #0x{:x}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                imm
            )
        }
        Op::LogicalReg {
            rd,
            rn,
            rm,
            shift,
            op,
            is_64,
        } => {
            let name = match op {
                LogicalOp::And => "and",
                LogicalOp::Orr => "orr",
                LogicalOp::Eor => "eor",
                LogicalOp::AndS => "ands",
                LogicalOp::Bic => "bic",
                LogicalOp::Orn => "orn",
                LogicalOp::Eon => "eon",
                LogicalOp::Bics => "bics",
            };
            write!(
                out,
                "{name} {}, {}, {}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                xreg(rm, is_64)
            )?;
            write_shift(out, shift)
        }
        Op::MoveWide {
            rd,
            imm16,
            shift,
            op,
            is_64,
        } => {
            let name = match op {
                MoveWideOp::MovN => "movn",
                MoveWideOp::MovZ => "movz",
                MoveWideOp::MovK => "movk",
            };
            write!(out, "{name} {}, #0x{imm16:x}", xreg(rd, is_64))?;
            if shift != 0 {
                write!(out, ", lsl #{shift}")?;
            }
            Ok(())
        }
        Op::Bitfield {
            rd,
            rn,
            lsb,
            width,
            op,
            is_64,
        } => {
            let name = match op {
                BitfieldOp::Sbfm => "sbfm",
                BitfieldOp::Bfm => "bfm",
                BitfieldOp::Ubfm => "ubfm",
            };
            write!(
                out,
                "{name} {}, {}, #{lsb}, #{}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                width - 1
            )
        }
        Op::Extract {
            rd,
            rn,
            rm,
            lsb,
            is_64,
        } => write!(
            out,
            "extr {}, {}, {}, #{lsb}",
            xreg(rd, is_64),
            xreg(rn, is_64),
            xreg(rm, is_64)
        ),
        Op::CondSelect {
            rd,
            rn,
            rm,
            cond,
            op,
            is_64,
        } => {
            let name = match op {
                CondSelectOp::Csel => "csel",
                CondSelectOp::Csinc => "csinc",
                CondSelectOp::Csinv => "csinv",
                CondSelectOp::Csneg => "csneg",
            };
            write!(
                out,
                "{name} {}, {}, {}, {}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                xreg(rm, is_64),
                cond_name(cond)
            )
        }
        Op::CondCompare {
            rn,
            rm,
            imm,
            cond,
            nzcv,
            is_imm,
            is_64,
        } => {
            write!(out, "ccmp {}, ", xreg(rn, is_64))?;
            if is_imm {
                write!(out, "#{imm}")?;
            } else {
                write!(out, "{}", xreg(rm, is_64))?;
            }
            write!(out, ", #{nzcv}, {}", cond_name(cond))
        }
        Op::PcRel { rd, target, page } => {
            if page {
                write!(out, "adrp {}, #0x{target:x}", xreg(rd, true))
            } else {
                write!(out, "adr {}, #0x{target:x}", xreg(rd, true))
            }
        }
        Op::Madd {
            rd,
            rn,
            rm,
            ra,
            sub,
            is_64,
        } => {
            let name = if sub { "msub" } else { "madd" };
            write!(
                out,
                "{name} {}, {}, {}, {}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                xreg(rm, is_64),
                xreg(ra, is_64)
            )
        }
        Op::MulLong {
            rd,
            rn,
            rm,
            ra,
            sub,
            signed,
        } => {
            // Ra == 31 with the add form is the assembler alias SMULL/UMULL. The subtract
            // form with Ra == XZR is still SMSUBL/UMSUBL, just with an explicit zero addend.
            if ra == 31 && !sub {
                let name = if signed { "smull" } else { "umull" };
                write!(
                    out,
                    "{name} {}, {}, {}",
                    xreg(rd, true),
                    wreg(rn, false),
                    wreg(rm, false)
                )
            } else {
                let name = match (signed, sub) {
                    (true, false) => "smaddl",
                    (true, true) => "smsubl",
                    (false, false) => "umaddl",
                    (false, true) => "umsubl",
                };
                write!(
                    out,
                    "{name} {}, {}, {}, {}",
                    xreg(rd, true),
                    wreg(rn, false),
                    wreg(rm, false),
                    xreg(ra, true)
                )
            }
        }
        Op::MulHigh {
            rd,
            rn,
            rm,
            signed,
            is_64,
        } => {
            let name = if signed { "smulh" } else { "umulh" };
            write!(
                out,
                "{name} {}, {}, {}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                xreg(rm, is_64)
            )
        }
        Op::Div {
            rd,
            rn,
            rm,
            signed,
            is_64,
        } => {
            let name = if signed { "sdiv" } else { "udiv" };
            write!(
                out,
                "{name} {}, {}, {}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                xreg(rm, is_64)
            )
        }
        Op::VarShift {
            rd,
            rn,
            rm,
            kind,
            is_64,
        } => {
            let name = match kind {
                ShiftType::Lsl => "lslv",
                ShiftType::Lsr => "lsrv",
                ShiftType::Asr => "asrv",
                ShiftType::Ror => "rorv",
            };
            write!(
                out,
                "{name} {}, {}, {}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                xreg(rm, is_64)
            )
        }
        Op::Count { rd, rn, op, is_64 } => {
            let name = match op {
                CountOp::Clz => "clz",
                CountOp::Cls => "cls",
                CountOp::Rbit => "rbit",
                CountOp::Rev16 => "rev16",
                CountOp::Rev32 => "rev32",
                CountOp::Rev64 => "rev64",
                CountOp::Ctz => "ctz",
                CountOp::Cnt => "cnt",
                CountOp::Abs => "abs",
            };
            write!(out, "{name} {}, {}", xreg(rd, is_64), xreg(rn, is_64))
        }
        Op::Crc32 {
            rd,
            rn,
            rm,
            size,
            crc32c,
            is_64,
        } => {
            let suffix = match size {
                1 => "b",
                2 => "h",
                4 => "w",
                _ => "x",
            };
            let name = if crc32c { "crc32c" } else { "crc32" };
            write!(
                out,
                "{name}{suffix} {}, {}, {}",
                xreg(rd, is_64),
                xreg(rn, is_64),
                xreg(rm, is_64)
            )
        }
        Op::Branch { target } => write!(out, "b #0x{target:x}"),
        Op::BranchLink { target } => write!(out, "bl #0x{target:x}"),
        Op::BranchReg { rn } => write!(out, "br {}", xreg(rn, true)),
        Op::BranchLinkReg { rn } => write!(out, "blr {}", xreg(rn, true)),
        Op::Ret { rn } => write!(out, "ret {}", xreg(rn, true)),
        Op::CondBranch { cond, target } => {
            write!(out, "b.{} #0x{target:x}", cond_name(cond))
        }
        Op::CompareBranch {
            rt,
            target,
            nonzero,
            is_64,
        } => {
            let name = if nonzero { "cbnz" } else { "cbz" };
            write!(out, "{name} {}, #0x{target:x}", xreg(rt, is_64))
        }
        Op::TestBranch {
            rt,
            bit,
            target,
            nonzero,
        } => {
            let name = if nonzero { "tbnz" } else { "tbz" };
            write!(out, "{name} {}, #{bit}, #0x{target:x}", xreg(rt, true))
        }
        Op::LoadStore {
            rt,
            addr,
            size,
            signed,
            load,
            reg64,
            vector,
        } => write_load_store(out, rt, addr, size, signed, load, reg64, vector),
        Op::LoadStorePair {
            rt,
            rt2,
            addr,
            size,
            load,
            signed,
            vector,
        } => write_pair(out, rt, rt2, addr, size, load, signed, vector),
        Op::LoadStoreExclusive {
            rt,
            rt2,
            rs,
            rn,
            size,
            load,
            pair,
            ..
        } => {
            let name = if load {
                if pair { "ldxp" } else { "ldxr" }
            } else if pair {
                "stxp"
            } else {
                "stxr"
            };
            write!(out, "{name} ")?;
            if load {
                write!(out, "{}, ", xreg(rt, size == 8))?;
                if pair {
                    write!(out, "{}, ", xreg(rt2, size == 8))?;
                }
            } else {
                write!(out, "{}, ", xreg(rs, true))?;
                write!(out, "{}, ", xreg(rt, size == 8))?;
                if pair {
                    write!(out, "{}, ", xreg(rt2, size == 8))?;
                }
            }
            write!(out, "[{}]", xreg_sp(rn))
        }
        Op::Atomic {
            rs,
            rt,
            rn,
            size,
            op,
            ..
        } => {
            let name = match op {
                AtomicOp::Add => "ldadd",
                AtomicOp::Clr => "ldclr",
                AtomicOp::Set => "ldset",
                AtomicOp::Eor => "ldeor",
                AtomicOp::SMax => "ldsmax",
                AtomicOp::SMin => "ldsmin",
                AtomicOp::UMax => "ldumax",
                AtomicOp::UMin => "ldumin",
                AtomicOp::Swp => "swp",
                AtomicOp::Cas => "cas",
                AtomicOp::Casp => "casp",
            };
            let suffix = match size {
                1 => "b",
                2 => "h",
                4 => "",
                8 => "",
                _ => "",
            };
            if op == AtomicOp::Casp {
                return write!(
                    out,
                    "casp {}, {}, {}, {}, [{}]",
                    xreg(rs, size == 8),
                    xreg((rs + 1) & 31, size == 8),
                    xreg(rt, size == 8),
                    xreg((rt + 1) & 31, size == 8),
                    xreg_sp(rn)
                );
            }
            write!(
                out,
                "{name}{suffix} {}, {}, [{}]",
                xreg(rs, size == 8),
                xreg(rt, size == 8),
                xreg_sp(rn)
            )
        }
        Op::Atomic128 {
            rt,
            rt2,
            rn,
            op,
            acquire,
            release,
        } => {
            let name = match op {
                Atomic128Op::Clr => "ldclrp",
                Atomic128Op::Set => "ldsetp",
                Atomic128Op::Swp => "swpp",
            };
            let suffix = match (acquire, release) {
                (true, true) => "al",
                (true, false) => "a",
                (false, true) => "l",
                (false, false) => "",
            };
            write!(out, "{name}{suffix} x{rt}, x{rt2}, [{}]", xreg_sp(rn))
        }
        Op::System { op } => write_system(out, op),
        Op::FpCompare {
            rn,
            rm,
            signal,
            zero,
        } => {
            let name = if signal { "fcmpe" } else { "fcmp" };
            let d = inst.word & (1 << 22) != 0;
            if zero {
                write!(out, "{name} {}{rn}, #0.0", if d { "d" } else { "s" })
            } else {
                write!(
                    out,
                    "{name} {}{rn}, {}{rm}",
                    if d { "d" } else { "s" },
                    if d { "d" } else { "s" }
                )
            }
        }
        Op::FpUnary {
            rd,
            rn,
            op,
            is_double,
        } => {
            let name = match op {
                FpUnaryOp::Abs => "fabs",
                FpUnaryOp::Neg => "fneg",
                FpUnaryOp::Sqrt => "fsqrt",
                FpUnaryOp::RoundN => "frintn",
                FpUnaryOp::RoundP => "frintp",
                FpUnaryOp::RoundM => "frintm",
                FpUnaryOp::RoundZ => "frintz",
                FpUnaryOp::RoundA => "frinta",
                FpUnaryOp::RoundX => "frintx",
                FpUnaryOp::RoundI => "frinti",
                FpUnaryOp::Recpe => "frecpe",
                FpUnaryOp::Rsqrte => "frsqrte",
                FpUnaryOp::Recpx => "frecpx",
            };
            write!(
                out,
                "{name} {}, {}",
                freg(rd, is_double),
                freg(rn, is_double)
            )
        }
        Op::FpBinary {
            rd,
            rn,
            rm,
            op,
            is_double,
        } => {
            let name = match op {
                FpBinaryOp::Add => "fadd",
                FpBinaryOp::Sub => "fsub",
                FpBinaryOp::Mul => "fmul",
                FpBinaryOp::Div => "fdiv",
                FpBinaryOp::Max => "fmax",
                FpBinaryOp::Min => "fmin",
                FpBinaryOp::MaxNm => "fmaxnm",
                FpBinaryOp::MinNm => "fminnm",
                FpBinaryOp::Recps => "frecps",
                FpBinaryOp::Rsqrts => "frsqrts",
                FpBinaryOp::Fmulx => "fmulx",
                FpBinaryOp::Faddp => "faddp",
                FpBinaryOp::Nmul => "fnmul",
            };
            write!(
                out,
                "{name} {}, {}, {}",
                freg(rd, is_double),
                freg(rn, is_double),
                freg(rm, is_double)
            )
        }
        Op::FpTernary {
            rd,
            rn,
            rm,
            ra,
            op,
            is_double,
        } => {
            let name = match op {
                FpTernaryOp::Madd => "fmadd",
                FpTernaryOp::Msub => "fmsub",
                FpTernaryOp::Nmadd => "fnmadd",
                FpTernaryOp::Nmsub => "fnmsub",
            };
            write!(
                out,
                "{name} {}, {}, {}, {}",
                freg(rd, is_double),
                freg(rn, is_double),
                freg(rm, is_double),
                freg(ra, is_double)
            )
        }
        Op::FpCondSelect {
            rd,
            rn,
            rm,
            cond,
            is_double,
        } => write!(
            out,
            "fcsel {}, {}, {}, {}",
            freg(rd, is_double),
            freg(rn, is_double),
            freg(rm, is_double),
            cond_name(cond)
        ),
        Op::FpToInt {
            rd,
            rn,
            unsigned,
            is_64,
            op,
            is_double,
        } => {
            let prefix = "fcvt";
            let suffix = match op {
                FpToIntOp::Z => "z",
                FpToIntOp::N => "n",
                FpToIntOp::M => "m",
                FpToIntOp::A => "a",
                FpToIntOp::P => "p",
            };
            let unsigned = if unsigned { "u" } else { "s" };
            write!(
                out,
                "{prefix}{suffix}{unsigned} {}, {}",
                xreg(rd, is_64),
                freg(rn, is_double)
            )
        }
        Op::IntToFp {
            rd,
            rn,
            unsigned: _,
            is_64,
            op,
            is_double,
        } => {
            let name = match op {
                IntToFpOp::S => "scvtf",
                IntToFpOp::U => "ucvtf",
            };
            write!(out, "{name} {}, {}", freg(rd, is_double), xreg(rn, is_64))
        }
        Op::FpConvert { rd, rn, .. } => write!(out, "fcvt {}, {}", freg(rd, true), freg(rn, true)),
        Op::FpMov { rd, rn, is_double } => {
            write!(out, "fmov {}, {}", freg(rd, is_double), freg(rn, is_double))
        }
        Op::FpMovGpr {
            rd,
            rn,
            to_gpr,
            is_64,
            is_double,
        } => {
            if to_gpr {
                write!(out, "fmov {}, {}", xreg(rd, is_64), freg(rn, is_double))
            } else {
                write!(out, "fmov {}, {}", freg(rd, is_double), xreg(rn, is_64))
            }
        }
        Op::Pmull {
            rd,
            rn,
            rm,
            size,
            upper,
        } => {
            let name = if upper { "pmull2" } else { "pmull" };
            match size {
                // binutils spells the source of the 8H form with B and 16B element types.
                PmullSize::D => {
                    let lanes = if upper { "2d" } else { "1d" };
                    write!(out, "{name} v{rd}.1q, v{rn}.{lanes}, v{rm}.{lanes}")
                }
                PmullSize::H => {
                    if upper {
                        write!(out, "{name} v{rd}.8h, v{rn}.16b, v{rm}.16b")
                    } else {
                        write!(out, "{name} v{rd}.8h, v{rn}.8b, v{rm}.8b")
                    }
                }
            }
        }
        Op::Aes { rd, rn, op } => {
            let name = match op {
                AesOp::Ese => "aese",
                AesOp::Dse => "aesd",
                AesOp::Mc => "aesmc",
                AesOp::Imc => "aesimc",
            };
            write!(out, "{name} v{rd}.16b, v{rn}.16b")
        }
        Op::Sha1 { rd, rn, rm, op } => match op {
            Sha1Op::C | Sha1Op::P | Sha1Op::M => {
                let name = match op {
                    Sha1Op::C => "sha1c",
                    Sha1Op::P => "sha1p",
                    _ => "sha1m",
                };
                write!(out, "{name} q{rd}, s{rn}, v{rm}.4s")
            }
            Sha1Op::Su0 => write!(out, "sha1su0 v{rd}.4s, v{rn}.4s, v{rm}.4s"),
            Sha1Op::H => write!(out, "sha1h s{rd}, s{rn}"),
            Sha1Op::Su1 => write!(out, "sha1su1 v{rd}.4s, v{rn}.4s"),
        },
        Op::Sha256 { rd, rn, rm, op } => match op {
            Sha256Op::H | Sha256Op::H2 => {
                let name = if op == Sha256Op::H {
                    "sha256h"
                } else {
                    "sha256h2"
                };
                write!(out, "{name} q{rd}, q{rn}, v{rm}.4s")
            }
            Sha256Op::Su0 => write!(out, "sha256su0 v{rd}.4s, v{rn}.4s"),
            Sha256Op::Su1 => write!(out, "sha256su1 v{rd}.4s, v{rn}.4s, v{rm}.4s"),
        },
        Op::Simd { word } => write!(out, ".word 0x{word:08x}"),
        Op::FpMovImm {
            rd,
            imm8,
            is_double,
        } => write!(
            out,
            "fmov {}, #{}",
            freg(rd, is_double),
            fp_imm_value(imm8, if is_double { SveSize::D } else { SveSize::S })
        ),

        // ----- SVE (VL fixed at 256 bits) -----
        Op::SvePredicate {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let name = match op {
                SvePredOp::Add => "add",
                SvePredOp::Sub => "sub",
                SvePredOp::And => "and",
                SvePredOp::Orr => "orr",
                SvePredOp::Eor => "eor",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::SveArith {
            zd,
            zn,
            zm,
            size,
            sub,
        } => {
            let name = if sub { "sub" } else { "add" };
            let t = size.suffix();
            write!(out, "{name} z{zd}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sve2Div {
            zdn,
            pg,
            zm,
            size,
            unsigned,
        } => {
            let name = if unsigned { "udiv" } else { "sdiv" };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::SveLogical { zd, zn, zm, op } => {
            // ORR Zd.D, Zn.D, Zn.D is the assembler's MOV alias.
            if op == SveLogicalOp::Orr && zm == zn {
                write!(out, "mov z{zd}.d, z{zn}.d")
            } else {
                write!(out, "{} z{zd}.d, z{zn}.d, z{zm}.d", op.name())
            }
        }
        Op::SveLogicalImm { zdn, imm, size, op } => {
            let mask = if size == SveSize::D {
                u64::MAX
            } else {
                (1u64 << size.bits()) - 1
            };
            let t = size.suffix();
            write!(
                out,
                "{} z{zdn}.{t}, z{zdn}.{t}, #0x{:x}",
                SveLogicalImmOp::name(op),
                imm & mask
            )
        }
        Op::SveSel {
            zdn,
            pg,
            zn,
            zm,
            size,
        } => {
            let t = size.suffix();
            write!(out, "sel z{zdn}.{t}, p{pg}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveMovPred { zdn, pg, zm, size } => {
            let t = size.suffix();
            write!(out, "mov z{zdn}.{t}, p{pg}/m, z{zm}.{t}")
        }
        Op::SveMovprfx { zdn, zm } => write!(out, "movprfx z{zdn}, z{zm}"),
        Op::SveMovprfxPred { zdn, pg, zm, size } => {
            let t = size.suffix();
            write!(out, "movprfx z{zdn}.{t}, p{pg}/z, z{zm}.{t}")
        }
        Op::SveMovprfxMerge { zdn, pg, zm, size } => {
            let t = size.suffix();
            write!(out, "movprfx z{zdn}.{t}, p{pg}/m, z{zm}.{t}")
        }
        Op::SveDupScalar { zdn, rn, size } => {
            let t = size.suffix();
            if size == SveSize::D {
                write!(out, "dup z{zdn}.{t}, x{rn}")
            } else {
                write!(out, "dup z{zdn}.{t}, w{rn}")
            }
        }
        Op::SveCnt {
            zdn,
            pg,
            zm,
            size,
            merging,
        } => {
            let t = size.suffix();
            let qualifier = if merging { "m" } else { "z" };
            write!(out, "cnt z{zdn}.{t}, p{pg}/{qualifier}, z{zm}.{t}")
        }
        Op::SveCountScalar {
            rd,
            size,
            pattern,
            mul,
        } => {
            let name = match size {
                SveSize::B => "cntb",
                SveSize::H => "cnth",
                SveSize::S => "cntw",
                SveSize::D => "cntd",
            };
            write!(out, "{name} x{rd}, ")?;
            write_pattern(out, pattern)?;
            if mul > 1 {
                write!(out, ", mul #{mul}")?;
            }
            Ok(())
        }
        Op::SveRdVl { rd, imm, streaming } => {
            let name = if streaming { "rdsvl" } else { "rdvl" };
            write!(out, "{name} x{rd}, #{imm}")
        }
        Op::SveIncDecScalar {
            rd,
            size,
            dec,
            pattern,
            mul,
        } => {
            let name = match (size, dec) {
                (SveSize::B, false) => "incb",
                (SveSize::H, false) => "inch",
                (SveSize::S, false) => "incw",
                (SveSize::D, false) => "incd",
                (SveSize::B, true) => "decb",
                (SveSize::H, true) => "dech",
                (SveSize::S, true) => "decw",
                (SveSize::D, true) => "decd",
            };
            write!(out, "{name} x{rd}, ")?;
            write_pattern(out, pattern)?;
            if mul > 1 {
                write!(out, ", mul #{mul}")?;
            }
            Ok(())
        }
        Op::SveIncDecVector {
            zdn,
            size,
            dec,
            pattern,
            mul,
        } => {
            let name = match (size, dec) {
                (SveSize::B, false) => "incb",
                (SveSize::H, false) => "inch",
                (SveSize::S, false) => "incw",
                (SveSize::D, false) => "incd",
                (SveSize::B, true) => "decb",
                (SveSize::H, true) => "dech",
                (SveSize::S, true) => "decw",
                (SveSize::D, true) => "decd",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}")?;
            if pattern != SvePattern::All || mul > 1 {
                if pattern == SvePattern::All {
                    write!(out, ", all")?;
                } else {
                    write!(out, ", ")?;
                    write_pattern(out, pattern)?;
                }
            }
            if mul > 1 {
                write!(out, ", mul #{mul}")?;
            }
            Ok(())
        }
        Op::SveIndex {
            zd,
            size,
            first,
            second,
        } => {
            let t = size.suffix();
            write!(out, "index z{zd}.{t}, ")?;
            write_index_operand(out, first, size)?;
            write!(out, ", ")?;
            write_index_operand(out, second, size)
        }
        Op::SveAddSubImm {
            zdn,
            imm,
            shift8,
            size,
            sub,
        } => {
            let name = if sub { "sub" } else { "add" };
            let value = (imm as u32) << if shift8 { 8 } else { 0 };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, z{zdn}.{t}, #{value}")
        }
        Op::SveWhile {
            pd,
            rn,
            rm,
            size,
            unsigned,
            or_equal,
            less,
            is_64,
        } => {
            let name = match (unsigned, or_equal, less) {
                (false, false, true) => "whilelt",
                (false, true, true) => "whilele",
                (true, false, true) => "whilelo",
                (true, true, true) => "whilels",
                (false, false, false) => "whilegt",
                (false, true, false) => "whilege",
                (true, false, false) => "whilehi",
                (true, true, false) => "whilehs",
            };
            let r = if is_64 { 'x' } else { 'w' };
            let t = size.suffix();
            write!(out, "{name} p{pd}.{t}, {r}{rn}, {r}{rm}")
        }
        Op::SvePtest { pg, pn, .. } => write!(out, "ptest p{pg}, p{pn}.b"),
        Op::SveRdffr { pd } => write!(out, "rdffr p{pd}.b"),
        Op::SveRdffrPred { pd, pg } => write!(out, "rdffr p{pd}.b, p{pg}/z"),
        Op::SveWrffr { pn } => write!(out, "wrffr p{pn}.b"),
        Op::SveSetffr => write!(out, "setffr"),
        Op::SvePtrue { pd, size, pattern } => {
            let t = size.suffix();
            write!(out, "ptrue p{pd}.{t}, ")?;
            write_pattern(out, pattern)
        }
        Op::SvePfalse { pd } => write!(out, "pfalse p{pd}.b"),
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
            let name = match (store, signed, msize) {
                (false, true, SveSize::B) => "ld1sb",
                (false, true, SveSize::H) => "ld1sh",
                (false, true, SveSize::S) => "ld1sw",
                (false, true, SveSize::D) => "ld1sb",
                (false, false, SveSize::B) => "ld1b",
                (false, false, SveSize::H) => "ld1h",
                (false, false, SveSize::S) => "ld1w",
                (false, false, SveSize::D) => "ld1d",
                (true, _, SveSize::B) => "st1b",
                (true, _, SveSize::H) => "st1h",
                (true, _, SveSize::S) => "st1w",
                (true, _, SveSize::D) => "st1d",
            };
            let t = esize.suffix();
            if store {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}, [x{rn}")?;
            } else {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}")?;
            }
            match addr {
                SveAddr::MulVl(0) => {}
                SveAddr::MulVl(imm) => write!(out, ", #{imm}, mul vl")?,
                SveAddr::Scalar { rm } => {
                    let shift = msize.log2_bytes();
                    if shift == 0 {
                        write!(out, ", x{rm}")?;
                    } else {
                        write!(out, ", x{rm}, lsl #{shift}")?;
                    }
                }
            }
            write!(out, "]")
        }
        Op::SveLdnt1 {
            zt,
            pg,
            rn,
            msize,
            addr,
            store,
        } => {
            let name = match (store, msize) {
                (false, SveSize::B) => "ldnt1b",
                (false, SveSize::H) => "ldnt1h",
                (false, SveSize::S) => "ldnt1w",
                (false, SveSize::D) => "ldnt1d",
                (true, SveSize::B) => "stnt1b",
                (true, SveSize::H) => "stnt1h",
                (true, SveSize::S) => "stnt1w",
                (true, SveSize::D) => "stnt1d",
            };
            let t = msize.suffix();
            if store {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}, [x{rn}")?;
            } else {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}")?;
            }
            match addr {
                SveAddr::MulVl(0) => {}
                SveAddr::MulVl(imm) => write!(out, ", #{imm}, mul vl")?,
                SveAddr::Scalar { rm } => {
                    let shift = msize.log2_bytes();
                    if shift == 0 {
                        write!(out, ", x{rm}")?;
                    } else {
                        write!(out, ", x{rm}, lsl #{shift}")?;
                    }
                }
            }
            write!(out, "]")
        }
        Op::SvePrf {
            prfop,
            pg,
            rn,
            msize,
            addr,
        } => {
            let name = match msize {
                SveSize::B => "prfb",
                SveSize::H => "prfh",
                SveSize::S => "prfw",
                SveSize::D => "prfd",
            };
            write!(out, "{name} ")?;
            write_prfop(out, prfop)?;
            write!(out, ", p{pg}, [x{rn}")?;
            match addr {
                SveAddr::MulVl(0) => {}
                SveAddr::MulVl(imm) => write!(out, ", #{imm}, mul vl")?,
                SveAddr::Scalar { rm } => {
                    let shift = msize.log2_bytes();
                    if shift == 0 {
                        write!(out, ", x{rm}")?;
                    } else {
                        write!(out, ", x{rm}, lsl #{shift}")?;
                    }
                }
            }
            write!(out, "]")
        }
        Op::Sve2PredBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let name = match op {
                Sve2IntOp::Smax => "smax",
                Sve2IntOp::Smin => "smin",
                Sve2IntOp::Umax => "umax",
                Sve2IntOp::Umin => "umin",
                Sve2IntOp::Mul => "mul",
                Sve2IntOp::Sabd => "sabd",
                Sve2IntOp::Uabd => "uabd",
                Sve2IntOp::Srhadd => "srhadd",
                Sve2IntOp::Shadd => "shadd",
                Sve2IntOp::Uhadd => "uhadd",
                Sve2IntOp::Shsub => "shsub",
                Sve2IntOp::Uhsub => "uhsub",
                Sve2IntOp::Urhadd => "urhadd",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::Sve2PredSat {
            zdn,
            pg,
            zm,
            size,
            unsigned,
            sub,
        } => {
            let name = match (unsigned, sub) {
                (false, false) => "sqadd",
                (true, false) => "uqadd",
                (false, true) => "sqsub",
                (true, true) => "uqsub",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::Sve2PredUnary {
            zdn,
            pg,
            zn,
            size,
            op,
            merging,
        } => {
            let name = match op {
                Sve2UnaryOp::Abs => "abs",
                Sve2UnaryOp::Neg => "neg",
                Sve2UnaryOp::Cls => "cls",
                Sve2UnaryOp::Clz => "clz",
                Sve2UnaryOp::Cnot => "cnot",
                Sve2UnaryOp::Not => "not",
                Sve2UnaryOp::Rbit => "rbit",
                Sve2UnaryOp::Sqabs => "sqabs",
                Sve2UnaryOp::Sqneg => "sqneg",
                Sve2UnaryOp::Urecpe => "urecpe",
                Sve2UnaryOp::Ursqrte => "ursqrte",
            };
            let t = size.suffix();
            let qualifier = if merging { "m" } else { "z" };
            write!(out, "{name} z{zdn}.{t}, p{pg}/{qualifier}, z{zn}.{t}")
        }
        Op::Sve2PredShift {
            zdn,
            pg,
            size,
            shift,
            kind,
        } => {
            let name = shift_name(kind);
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, #{shift}")
        }
        Op::Sve2ShiftImm {
            zd,
            zn,
            size,
            shift,
            kind,
        } => {
            let name = shift_name(kind);
            let t = size.suffix();
            write!(out, "{name} z{zd}.{t}, z{zn}.{t}, #{shift}")
        }
        Op::Sve2ShiftInsert {
            zd,
            zn,
            size,
            shift,
            left,
        } => {
            let name = if left { "sli" } else { "sri" };
            let t = size.suffix();
            write!(out, "{name} z{zd}.{t}, z{zn}.{t}, #{shift}")
        }
        Op::Sve2PredShiftRound {
            zdn,
            pg,
            size,
            shift,
        } => {
            let t = size.suffix();
            write!(out, "srshr z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, #{shift}")
        }
        Op::Sve2ShiftRoundAcc {
            zda,
            zn,
            size,
            shift,
        } => {
            let t = size.suffix();
            write!(out, "srsra z{zda}.{t}, z{zn}.{t}, #{shift}")
        }
        Op::Sve2MulH {
            zd,
            zn,
            zm,
            size,
            rounding,
        } => {
            let name = if rounding { "sqrdmulh" } else { "sqdmulh" };
            let t = size.suffix();
            write!(out, "{name} z{zd}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sve2PredShiftReg {
            zdn,
            pg,
            zm,
            size,
            kind,
        } => {
            let name = shift_name(kind);
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::SveCmp {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        } => {
            let name = match kind {
                SveCmpKind::Eq => "cmpeq",
                SveCmpKind::Ne => "cmpne",
                SveCmpKind::Gt => "cmpgt",
                SveCmpKind::Ge => "cmpge",
                SveCmpKind::Lt => "cmplt",
                SveCmpKind::Le => "cmple",
            };
            let t = size.suffix();
            write!(out, "{name} p{pd}.{t}, p{pg}/z, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveCmpImm {
            pd,
            pg,
            zn,
            imm,
            size,
            kind,
        } => {
            let name = match kind {
                SveCmpKind::Eq => "cmpeq",
                SveCmpKind::Ne => "cmpne",
                SveCmpKind::Gt => "cmpgt",
                SveCmpKind::Ge => "cmpge",
                SveCmpKind::Lt => "cmplt",
                SveCmpKind::Le => "cmple",
            };
            let t = size.suffix();
            write!(out, "{name} p{pd}.{t}, p{pg}/z, z{zn}.{t}, #{imm}")
        }
        Op::Sve2MinMaxImm { zdn, imm, size, op } => {
            let name = match op {
                Sve2MinMaxOp::Smax => "smax",
                Sve2MinMaxOp::Smin => "smin",
                Sve2MinMaxOp::Umax => "umax",
                Sve2MinMaxOp::Umin => "umin",
            };
            let t = size.suffix();
            // The signed forms print the immediate as a signed value; the unsigned forms are
            // zero-extended, matching how the assembler accepts them.
            match op {
                Sve2MinMaxOp::Smax | Sve2MinMaxOp::Smin => {
                    let value = imm as i8;
                    write!(out, "{name} z{zdn}.{t}, z{zdn}.{t}, #{value}")
                }
                Sve2MinMaxOp::Umax | Sve2MinMaxOp::Umin => {
                    write!(out, "{name} z{zdn}.{t}, z{zdn}.{t}, #{imm}")
                }
            }
        }
        Op::Sve2Mla {
            zdn,
            pg,
            zn,
            zm,
            size,
            sub,
        } => {
            let name = if sub { "mls" } else { "mla" };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sve2Mad {
            zdn,
            pg,
            zm,
            za,
            size,
        } => {
            let t = size.suffix();
            write!(out, "mad z{zdn}.{t}, p{pg}/m, z{zm}.{t}, z{za}.{t}")
        }
        Op::Sve2Wide {
            zd,
            zn,
            zm,
            size,
            top,
            op,
        } => {
            let name = match op {
                Sve2WideOp::Saddl => "saddl",
                Sve2WideOp::Uaddl => "uaddl",
                Sve2WideOp::Ssubl => "ssubl",
                Sve2WideOp::Usubl => "usubl",
                Sve2WideOp::Sabdl => "sabdl",
                Sve2WideOp::Uabdl => "uabdl",
                Sve2WideOp::Smull => "smull",
                Sve2WideOp::Umull => "umull",
                Sve2WideOp::Sqdmull => "sqdmull",
                Sve2WideOp::SaddlBt => "saddl",
                Sve2WideOp::SsublBt => "ssubl",
                Sve2WideOp::SsublTb => "ssubl",
            };
            let suffix = match op {
                Sve2WideOp::SaddlBt | Sve2WideOp::SsublBt => "bt",
                Sve2WideOp::SsublTb => "tb",
                _ if top => "t",
                _ => "b",
            };
            let (Some(dest), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let t = size.suffix();
            let d = dest.suffix();
            write!(out, "{name}{suffix} z{zd}.{d}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sve2WideAcc {
            zdn,
            zn,
            zm,
            size,
            top,
            sub,
        } => {
            let name = if sub { "sqdmlsl" } else { "sqdmlal" };
            let suffix = if top { 't' } else { 'b' };
            let (Some(dest), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let t = size.suffix();
            let d = dest.suffix();
            write!(out, "{name}{suffix} z{zdn}.{d}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sve2Pair {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let name = match op {
                SvePairOp::Add => "addp",
                SvePairOp::Smax => "smaxp",
                SvePairOp::Umax => "umaxp",
                SvePairOp::Smin => "sminp",
                SvePairOp::Umin => "uminp",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::SveFpPair {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let name = match op {
                SveFpPairOp::Add => "faddp",
                SveFpPairOp::Max => "fmaxp",
                SveFpPairOp::Min => "fminp",
                SveFpPairOp::MaxNum => "fmaxnmp",
                SveFpPairOp::MinNum => "fminnmp",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::Sve2MulVec { zd, zn, zm, size } => {
            let t = size.suffix();
            write!(out, "mul z{zd}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sve2Addhn {
            zd,
            zn,
            zm,
            size,
            top,
            op,
        } => {
            let name = match op {
                Sve2AddhnOp::Add => "addhn",
                Sve2AddhnOp::Radd => "raddhn",
                Sve2AddhnOp::Sub => "subhn",
                Sve2AddhnOp::Rsub => "rsubhn",
            };
            let half = if top { 't' } else { 'b' };
            let (Some(source), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let t = size.suffix();
            let s = source.suffix();
            write!(out, "{name}{half} z{zd}.{t}, z{zn}.{s}, z{zm}.{s}")
        }
        Op::Sve2PredSatAcc {
            zdn,
            pg,
            zm,
            size,
            unsigned,
        } => {
            let name = if unsigned { "usqadd" } else { "suqadd" };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::Sve2PredShiftSatImm {
            zdn,
            pg,
            size,
            shift,
            op,
        } => {
            let name = match op {
                Sve2SatShiftImmOp::Sqshl => "sqshl",
                Sve2SatShiftImmOp::Uqshl => "uqshl",
                Sve2SatShiftImmOp::Sqshlu => "sqshlu",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, #{shift}")
        }
        Op::Sve2PredShiftSatReg {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let name = match op {
                Sve2ShiftRegOp::Srshl => "srshl",
                Sve2ShiftRegOp::Urshl => "urshl",
                Sve2ShiftRegOp::Sqshl => "sqshl",
                Sve2ShiftRegOp::Uqshl => "uqshl",
                Sve2ShiftRegOp::Sqrshl => "sqrshl",
                Sve2ShiftRegOp::Uqrshl => "uqrshl",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::Sve2WideMla {
            zda,
            zn,
            zm,
            size,
            top,
            op,
        } => {
            let (Some(dest), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let t = size.suffix();
            let d = dest.suffix();
            match op {
                Sve2WideMlaOp::SqdmlalBt | Sve2WideMlaOp::SqdmlslBt => {
                    let name = if op == Sve2WideMlaOp::SqdmlslBt {
                        "sqdmlsl"
                    } else {
                        "sqdmlal"
                    };
                    write!(out, "{name}bt z{zda}.{d}, z{zn}.{t}, z{zm}.{t}")
                }
                _ => {
                    let name = match op {
                        Sve2WideMlaOp::Smlal => "smlal",
                        Sve2WideMlaOp::Umlal => "umlal",
                        Sve2WideMlaOp::Smlsl => "smlsl",
                        Sve2WideMlaOp::Umlsl => "umlsl",
                        Sve2WideMlaOp::SqdmlalBt | Sve2WideMlaOp::SqdmlslBt => unreachable!(),
                    };
                    let half = if top { 't' } else { 'b' };
                    write!(out, "{name}{half} z{zda}.{d}, z{zn}.{t}, z{zm}.{t}")
                }
            }
        }
        Op::Sve2WideIndexed {
            zda,
            zn,
            zm,
            size,
            top,
            index,
            op,
        } => {
            let (Some(dest), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let name = match op {
                Sve2WideIndexedOp::Smlal => "smlal",
                Sve2WideIndexedOp::Umlal => "umlal",
                Sve2WideIndexedOp::Smlsl => "smlsl",
                Sve2WideIndexedOp::Umlsl => "umlsl",
                Sve2WideIndexedOp::Smull => "smull",
                Sve2WideIndexedOp::Umull => "umull",
                Sve2WideIndexedOp::Sqdmull => "sqdmull",
                Sve2WideIndexedOp::Sqdmlal => "sqdmlal",
                Sve2WideIndexedOp::Sqdmlsl => "sqdmlsl",
            };
            let half = if top { 't' } else { 'b' };
            write!(
                out,
                "{name}{half} z{zda}.{d}, z{zn}.{t}, z{zm}.{t}[{index}]",
                t = size.suffix(),
                d = dest.suffix()
            )
        }
        Op::Sve2WideWord {
            zd,
            zn,
            zm,
            size,
            top,
            sub,
            unsigned,
        } => {
            let (Some(source), true) = (size.narrow(), size != SveSize::B) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let name = match (sub, unsigned) {
                (false, false) => "saddw",
                (true, false) => "ssubw",
                (false, true) => "uaddw",
                (true, true) => "usubw",
            };
            let half = if top { 't' } else { 'b' };
            write!(
                out,
                "{name}{half} z{zd}.{}, z{zn}.{}, z{zm}.{}",
                size.suffix(),
                size.suffix(),
                source.suffix()
            )
        }
        Op::Sve2AbsAcc {
            zda,
            zn,
            zm,
            size,
            top,
            long,
            unsigned,
        } => {
            let (src, dest) = if long {
                let Some(src) = size.narrow() else {
                    return write!(out, ".word 0x{:08x}", inst.word);
                };
                (src, size)
            } else {
                (size, size)
            };
            let name = if long {
                if unsigned { "uabal" } else { "sabal" }
            } else if unsigned {
                "uaba"
            } else {
                "saba"
            };
            if long {
                let half = if top { 't' } else { 'b' };
                write!(
                    out,
                    "{name}{half} z{zda}.{}, z{zn}.{}, z{zm}.{}",
                    dest.suffix(),
                    src.suffix(),
                    src.suffix()
                )
            } else {
                write!(
                    out,
                    "{name} z{zda}.{}, z{zn}.{}, z{zm}.{}",
                    dest.suffix(),
                    src.suffix(),
                    src.suffix()
                )
            }
        }
        Op::Sve2Sbc {
            zda,
            zn,
            zm,
            size,
            top,
        } => {
            let name = if top { "sbclt" } else { "sbclb" };
            write!(
                out,
                "{name} z{zda}.{}, z{zn}.{}, z{zm}.{}",
                size.suffix(),
                size.suffix(),
                size.suffix()
            )
        }
        Op::SveWhilePtr {
            pd,
            rn,
            rm,
            size,
            rw,
        } => {
            let name = if rw { "whilerw" } else { "whilewr" };
            write!(out, "{name} p{pd}.{}, x{rn}, x{rm}", size.suffix())
        }
        Op::SveLdnt1Base {
            zt,
            pg,
            zn,
            rm,
            msize,
            esize,
            store,
            signed,
        } => {
            let prefix = if store {
                "stnt1"
            } else if signed {
                "ldnt1s"
            } else {
                "ldnt1"
            };
            let m = match msize {
                SveSize::B => 'b',
                SveSize::H => 'h',
                SveSize::S => 'w',
                SveSize::D => 'd',
            };
            let t = esize.suffix();
            if store {
                write!(out, "{prefix}{m} {{z{zt}.{t}}}, p{pg}, [z{zn}.{t}, x{rm}]")
            } else {
                write!(
                    out,
                    "{prefix}{m} {{z{zt}.{t}}}, p{pg}/z, [z{zn}.{t}, x{rm}]"
                )
            }
        }
        Op::Sve2PredShiftRev {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let name = match op {
                Sve2ShiftRegOp::Srshl => "srshlr",
                Sve2ShiftRegOp::Urshl => "urshlr",
                Sve2ShiftRegOp::Sqshl => "sqshlr",
                Sve2ShiftRegOp::Uqshl => "uqshlr",
                Sve2ShiftRegOp::Sqrshl => "sqrshlr",
                Sve2ShiftRegOp::Uqrshl => "uqrshlr",
            };
            write!(
                out,
                "{name} z{zdn}.{}, p{pg}/m, z{zdn}.{}, z{zm}.{}",
                size.suffix(),
                size.suffix(),
                size.suffix()
            )
        }
        Op::Sve2RevSub {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let name = match op {
                Sve2RevSubOp::Shsubr => "shsubr",
                Sve2RevSubOp::Uhsubr => "uhsubr",
                Sve2RevSubOp::Sqsubr => "sqsubr",
                Sve2RevSubOp::Uqsubr => "uqsubr",
            };
            write!(
                out,
                "{name} z{zdn}.{}, p{pg}/m, z{zdn}.{}, z{zm}.{}",
                size.suffix(),
                size.suffix(),
                size.suffix()
            )
        }
        Op::Sve2ShiftAcc {
            zda,
            zn,
            size,
            shift,
            rounding,
            unsigned,
        } => {
            let name = if rounding {
                "ursra"
            } else if unsigned {
                "usra"
            } else {
                "ssra"
            };
            write!(
                out,
                "{name} z{zda}.{}, z{zn}.{}, #{shift}",
                size.suffix(),
                size.suffix()
            )
        }
        Op::Sve2PredShiftRoundU {
            zdn,
            pg,
            size,
            shift,
        } => write!(
            out,
            "urshr z{zdn}.{}, p{pg}/m, z{zdn}.{}, #{shift}",
            size.suffix(),
            size.suffix()
        ),
        Op::Sve2Cadd {
            zdn,
            zm,
            size,
            rot,
            saturating,
        } => {
            let name = if saturating { "sqcadd" } else { "cadd" };
            write!(
                out,
                "{name} z{zdn}.{}, z{zdn}.{}, z{zm}.{}, #{rot}",
                size.suffix(),
                size.suffix(),
                size.suffix()
            )
        }
        Op::Sve2Cmla {
            zdn,
            zn,
            zm,
            size,
            rot,
            index,
        } => {
            let t = size.suffix();
            if let Some(index) = index {
                write!(
                    out,
                    "cmla z{zdn}.{t}, z{zn}.{t}, z{zm}.{t}[{index}], #{rot}"
                )
            } else {
                write!(out, "cmla z{zdn}.{t}, z{zn}.{t}, z{zm}.{t}, #{rot}")
            }
        }
        Op::Sve2IndexedInt {
            zdn,
            zn,
            zm,
            size,
            index,
            op,
        } => {
            let name = match op {
                Sve2IndexedIntOp::Mul => "mul",
                Sve2IndexedIntOp::Mla => "mla",
                Sve2IndexedIntOp::Mls => "mls",
                Sve2IndexedIntOp::Sqdmulh => "sqdmulh",
                Sve2IndexedIntOp::Sqrdmulh => "sqrdmulh",
                Sve2IndexedIntOp::Sqrdmlah => "sqrdmlah",
                Sve2IndexedIntOp::Sqrdmlsh => "sqrdmlsh",
            };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, z{zn}.{t}, z{zm}.{t}[{index}]")
        }
        Op::Sve2Sqrdcmlah {
            zda,
            zn,
            zm,
            size,
            rot,
            index,
        } => {
            let t = size.suffix();
            if let Some(index) = index {
                write!(
                    out,
                    "sqrdcmlah z{zda}.{t}, z{zn}.{t}, z{zm}.{t}[{index}], #{rot}"
                )
            } else {
                write!(out, "sqrdcmlah z{zda}.{t}, z{zn}.{t}, z{zm}.{t}, #{rot}")
            }
        }
        Op::Sve2MatMul { zda, zn, zm, op } => {
            let name = match op {
                Sve2MatMulOp::Smmla => "smmla",
                Sve2MatMulOp::Ummla => "ummla",
                Sve2MatMulOp::Usmmla => "usmmla",
            };
            write!(out, "{name} z{zda}.s, z{zn}.b, z{zm}.b")
        }
        Op::Sve2Cdot {
            zda,
            zn,
            zm,
            size,
            rot,
            index,
        } => {
            let t = size.suffix();
            let source = match size {
                SveSize::S => 'b',
                _ => 'h',
            };
            if let Some(index) = index {
                write!(
                    out,
                    "cdot z{zda}.{t}, z{zn}.{source}, z{zm}.{source}[{index}], #{rot}"
                )
            } else {
                write!(
                    out,
                    "cdot z{zda}.{t}, z{zn}.{source}, z{zm}.{source}, #{rot}"
                )
            }
        }
        Op::Sve2Pmul { zd, zn, zm } => write!(out, "pmul z{zd}.b, z{zn}.b, z{zm}.b"),
        Op::Sve2MulHigh {
            zd,
            zn,
            zm,
            size,
            unsigned,
        } => {
            let name = if unsigned { "umulh" } else { "smulh" };
            write!(
                out,
                "{name} z{zd}.{}, z{zn}.{}, z{zm}.{}",
                size.suffix(),
                size.suffix(),
                size.suffix()
            )
        }
        Op::Sve2EorBt {
            zd,
            zn,
            zm,
            size,
            top,
        } => {
            let name = if top { "eortb" } else { "eorbt" };
            write!(
                out,
                "{name} z{zd}.{}, z{zn}.{}, z{zm}.{}",
                size.suffix(),
                size.suffix(),
                size.suffix()
            )
        }
        Op::SveTbx { zd, zn, zm, size } => write!(
            out,
            "tbx z{zd}.{}, z{zn}.{}, z{zm}.{}",
            size.suffix(),
            size.suffix(),
            size.suffix()
        ),
        Op::SveExtConstruct { zd, zn, imm } => {
            write!(
                out,
                "ext z{zd}.b, {{z{zn}.b-z{}.b}}, #{imm}",
                zn.wrapping_add(1) % 32
            )
        }
        Op::SveSplice { zdn, pg, zm, size } => write!(
            out,
            "splice z{zdn}.{}, p{pg}, z{zdn}.{}, z{zm}.{}",
            size.suffix(),
            size.suffix(),
            size.suffix()
        ),
        Op::Sve2Pmull {
            zd,
            zn,
            zm,
            size,
            top,
        } => {
            let (Some(dest), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let name = if top { "pmullt" } else { "pmullb" };
            let t = size.suffix();
            let d = dest.suffix();
            write!(out, "{name} z{zd}.{d}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sve2Xar {
            zdn,
            zm,
            size,
            shift,
        } => write!(
            out,
            "xar z{zdn}.{t}, z{zdn}.{t}, z{zm}.{t}, #{shift}",
            t = size.suffix()
        ),
        Op::Sve2ShiftLong {
            zd,
            zn,
            size,
            top,
            shift,
            unsigned,
        } => {
            let name = if unsigned { "ushll" } else { "sshll" };
            let suffix = if top { 't' } else { 'b' };
            let (Some(dest), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let t = size.suffix();
            let d = dest.suffix();
            write!(out, "{name}{suffix} z{zd}.{d}, z{zn}.{t}, #{shift}")
        }
        Op::Sve2ShiftNarrow {
            zd,
            zn,
            size,
            top,
            shift,
            op,
        } => {
            let name = match op {
                Sve2NarrowOp::Shrn => "shrn",
                Sve2NarrowOp::Sqshrn => "sqshrn",
                Sve2NarrowOp::Sqshrun => "sqshrun",
                Sve2NarrowOp::Uqshrn => "uqshrn",
                Sve2NarrowOp::Sqrshrn => "sqrshrn",
                Sve2NarrowOp::Uqrshrn => "uqrshrn",
                Sve2NarrowOp::Sqrshrun => "sqrshrun",
                Sve2NarrowOp::Rshrn => "rshrn",
            };
            let suffix = if top { 't' } else { 'b' };
            let (Some(src), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let t = size.suffix();
            let s = src.suffix();
            write!(out, "{name}{suffix} z{zd}.{t}, z{zn}.{s}, #{shift}")
        }
        Op::Sve2Xtn {
            zd,
            zn,
            size,
            top,
            op,
        } => {
            let name = match op {
                Sve2XtnOp::Sqxtn => "sqxtn",
                Sve2XtnOp::Sqxtun => "sqxtun",
                Sve2XtnOp::Uqxtn => "uqxtn",
            };
            let suffix = if top { 't' } else { 'b' };
            let (Some(src), true) = (size.widen(), size != SveSize::D) else {
                return write!(out, ".word 0x{:08x}", inst.word);
            };
            let t = size.suffix();
            let s = src.suffix();
            write!(out, "{name}{suffix} z{zd}.{t}, z{zn}.{s}")
        }
        Op::Sve2Extend {
            zdn,
            pg,
            zn,
            size,
            source,
            unsigned,
            merging,
        } => {
            let name = match (source, unsigned) {
                (SveSize::B, false) => "sxtb",
                (SveSize::B, true) => "uxtb",
                (SveSize::H, false) => "sxth",
                (SveSize::H, true) => "uxth",
                (SveSize::S, false) => "sxtw",
                (SveSize::S, true) => "uxtw",
                (SveSize::D, _) => return write!(out, ".word 0x{:08x}", inst.word),
            };
            let t = size.suffix();
            let qualifier = if merging { "m" } else { "z" };
            write!(out, "{name} z{zdn}.{t}, p{pg}/{qualifier}, z{zn}.{t}")
        }
        Op::SveTbl {
            zd,
            zn,
            zm,
            size,
            count,
        } => {
            let t = size.suffix();
            if count == 1 {
                write!(out, "tbl z{zd}.{t}, {{z{zn}.{t}}}, z{zm}.{t}")
            } else {
                let next = (u32::from(zn) + 1) % 32;
                write!(out, "tbl z{zd}.{t}, {{z{zn}.{t}-z{next}.{t}}}, z{zm}.{t}")
            }
        }

        Op::SvePermute {
            zd,
            zn,
            zm,
            size,
            kind,
        } => {
            let t = size.suffix();
            write!(out, "{} z{zd}.{t}, z{zn}.{t}, z{zm}.{t}", kind.mnemonic())
        }
        Op::SveDupQ {
            zd,
            zn,
            size,
            index,
        } => {
            let t = size.suffix();
            write!(out, "dupq z{zd}.{t}, z{zn}.{t}[{index}]")
        }
        Op::SveExtQ { zdn, zm, imm } => write!(out, "extq z{zdn}.b, z{zdn}.b, z{zm}.b, #{imm}"),
        Op::SveQuadPermute {
            zd,
            zn,
            zm,
            size,
            kind,
        } => {
            let t = size.suffix();
            write!(out, "{} z{zd}.{t}, z{zn}.{t}, z{zm}.{t}", kind.mnemonic())
        }
        Op::SveClamp {
            zdn,
            zn,
            zm,
            size,
            unsigned,
        } => {
            let name = if unsigned { "uclamp" } else { "sclamp" };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveFpClamp { zdn, zn, zm, size } => {
            let t = size.suffix();
            write!(out, "fclamp z{zdn}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveRevD {
            zd,
            pg,
            zn,
            merging,
        } => {
            let qualifier = if merging { "m" } else { "z" };
            write!(out, "revd z{zd}.q, p{pg}/{qualifier}, z{zn}.q")
        }
        Op::Sve2Cvtn { zd, zn, size, op } => {
            let next = (u32::from(zn) + 1) % 32;
            write!(
                out,
                "{} z{zd}.{}, {{z{zn}.{}, z{next}.{}}}",
                op.mnemonic(),
                size.suffix(),
                size.widen().unwrap_or(size).suffix(),
                size.widen().unwrap_or(size).suffix()
            )
        }
        Op::SvePMovToVec {
            zd,
            pn,
            size,
            index,
        } => {
            let t = size.suffix();
            if size == SveSize::B {
                write!(out, "pmov z{zd}, p{pn}.{t}")
            } else {
                write!(out, "pmov z{zd}[{index}], p{pn}.{t}")
            }
        }
        Op::SvePMovToPred {
            pd,
            zn,
            size,
            index,
        } => {
            let t = size.suffix();
            if size == SveSize::B {
                write!(out, "pmov p{pd}.{t}, z{zn}")
            } else {
                write!(out, "pmov p{pd}.{t}, z{zn}[{index}]")
            }
        }
        Op::SvePext {
            pd,
            pn,
            size,
            imm,
            count,
        } => {
            let t = size.suffix();
            if count == 1 {
                write!(out, "pext p{pd}.{t}, pn{pn}[{imm}]")
            } else {
                let second = (u32::from(pd) + 1) % 16;
                write!(out, "pext {{p{pd}.{t}, p{second}.{t}}}, pn{pn}[{imm}]")
            }
        }
        Op::SvePtrueCounter { pd, size } => {
            write!(out, "ptrue pn{pd}.{}", size.suffix())
        }
        Op::SveCntpCounter {
            rd,
            pn,
            size,
            width_log2,
        } => {
            let width = if width_log2 == 1 { "vlx2" } else { "vlx4" };
            write!(out, "cntp x{rd}, pn{pn}.{}, {width}", size.suffix())
        }
        Op::SveWhilePair {
            pd,
            rn,
            rm,
            size,
            unsigned,
            or_equal,
            less,
        } => {
            let name = match (unsigned, or_equal, less) {
                (false, false, true) => "whilelt",
                (false, true, true) => "whilele",
                (false, false, false) => "whilegt",
                (false, true, false) => "whilege",
                (true, false, true) => "whilelo",
                (true, true, true) => "whilels",
                (true, false, false) => "whilehi",
                (true, true, false) => "whilehs",
            };
            let t = size.suffix();
            let second = (u32::from(pd) + 1) % 16;
            write!(out, "{name} {{p{pd}.{t}, p{second}.{t}}}, x{rn}, x{rm}")
        }
        Op::SveWhileCounter {
            pd,
            rn,
            rm,
            size,
            unsigned,
            or_equal,
            less,
            width_log2,
        } => {
            let name = match (unsigned, or_equal, less) {
                (false, false, true) => "whilelt",
                (false, true, true) => "whilele",
                (false, false, false) => "whilegt",
                (false, true, false) => "whilege",
                (true, false, true) => "whilelo",
                (true, true, true) => "whilels",
                (true, false, false) => "whilehi",
                (true, true, false) => "whilehs",
            };
            let width = if width_log2 == 1 { "vlx2" } else { "vlx4" };
            write!(
                out,
                "{name} pn{pd}.{}, x{rn}, x{rm}, {width}",
                size.suffix()
            )
        }
        Op::Sve2CvtnShift { zd, zn, op, shift } => {
            let next = (u32::from(zn) + 1) % 32;
            write!(
                out,
                "{} z{zd}.h, {{z{zn}.s, z{next}.s}}, #{shift}",
                op.mnemonic()
            )
        }
        Op::SveTblQ {
            zd,
            zn,
            zm,
            size,
            merge,
        } => {
            let t = size.suffix();
            if merge {
                write!(out, "tbxq z{zd}.{t}, z{zn}.{t}, z{zm}.{t}")
            } else {
                write!(out, "tblq z{zd}.{t}, {{z{zn}.{t}}}, z{zm}.{t}")
            }
        }
        Op::SvePsel {
            pd,
            pn,
            pm,
            size,
            rv,
            imm,
        } => {
            let t = size.suffix();
            write!(
                out,
                "psel p{pd}.{t}, p{pn}.{t}, p{pm}.{t}[w{}, #{imm}]",
                12 + rv
            )
        }
        Op::SveAesPmull {
            zd,
            zn,
            zm,
            accumulate,
        } => {
            let name = if accumulate { "pmlal" } else { "pmull" };
            write!(out, "{name} {{z{zd}.q-z{}.q}}, z{zn}.d, z{zm}.d", zd + 1)
        }
        Op::SveAes { zdn, zm, op } => {
            write!(out, "{} z{zdn}.b, z{zdn}.b, z{zm}.b", op.mnemonic())
        }
        Op::SveAes2 {
            zdn,
            zm,
            op,
            index,
            nreg,
        } => {
            let end = zdn + nreg - 1;
            write!(
                out,
                "{} {{z{zdn}.b-z{end}.b}}, {{z{zdn}.b-z{end}.b}}, z{zm}.q[{index}]",
                op.mnemonic()
            )
        }
        Op::SveBfMla {
            zda,
            zn,
            zm,
            top,
            index,
        } => {
            let t = if top { "t" } else { "b" };
            match index {
                Some(index) => write!(out, "bfmlal{t} z{zda}.s, z{zn}.h, z{zm}.h[{index}]"),
                None => write!(out, "bfmlal{t} z{zda}.s, z{zn}.h, z{zm}.h"),
            }
        }
        Op::SveBfMlsl {
            zda,
            zn,
            zm,
            top,
            index,
        } => {
            let name = if top { "bfmlslt" } else { "bfmlslb" };
            match index {
                Some(index) => {
                    write!(out, "{name} z{zda}.s, z{zn}.h, z{zm}.h[{index}]")
                }
                None => write!(out, "{name} z{zda}.s, z{zn}.h, z{zm}.h"),
            }
        }
        Op::SvePPermute { pd, pn, pm, kind } => {
            write!(out, "{} p{pd}.b, p{pn}.b, p{pm}.b", kind.mnemonic())
        }
        Op::SveBitwise { zdn, zm, zk, op } => write!(
            out,
            "{} z{zdn}.d, z{zdn}.d, z{zm}.d, z{zk}.d",
            op.mnemonic()
        ),
        Op::SveRev { zd, zn, size } => {
            write!(out, "rev z{zd}.{}, z{zn}.{}", size.suffix(), size.suffix())
        }
        Op::SveRevElem {
            zdn,
            pg,
            zm,
            size,
            unit,
            merging,
        } => {
            let name = match unit {
                SveSize::H => "revb",
                SveSize::S => "revh",
                _ => "revw",
            };
            let qualifier = if merging { "m" } else { "z" };
            write!(
                out,
                "{name} z{zdn}.{}, p{pg}/{qualifier}, z{zm}.{}",
                size.suffix(),
                size.suffix()
            )
        }
        Op::SveLd1r {
            zt,
            pg,
            rn,
            msize,
            imm,
            quad,
        } => {
            let (name, unit) = if quad {
                match msize {
                    SveSize::B => ("ld1rqb", 16),
                    SveSize::H => ("ld1rqh", 16),
                    SveSize::S => ("ld1rqw", 16),
                    SveSize::D => ("ld1rqd", 16),
                }
            } else {
                match msize {
                    SveSize::B => ("ld1rb", 1),
                    SveSize::H => ("ld1rh", 2),
                    SveSize::S => ("ld1rw", 4),
                    SveSize::D => ("ld1rd", 8),
                }
            };
            let offset = if quad {
                i32::from(imm as i8) * unit
            } else {
                i32::from(imm) * unit
            };
            let t = msize.suffix();
            if offset == 0 {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}]")
            } else {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}, #{offset}]")
            }
        }
        Op::SveLdStMulti {
            zt,
            pg,
            rn,
            msize,
            nregs,
            addr,
            store,
        } => {
            let prefix = if store { "st" } else { "ld" };
            let t = msize.suffix();
            let last = (u32::from(zt) + u32::from(nregs) - 1) % 32;
            write!(out, "{prefix}{nregs}{t} ")?;
            if nregs == 1 {
                write!(out, "{{z{zt}.{t}}}")?;
            } else {
                write!(out, "{{z{zt}.{t}-z{last}.{t}}}")?;
            }
            if store {
                write!(out, ", p{pg}, [x{rn}")?;
            } else {
                write!(out, ", p{pg}/z, [x{rn}")?;
            }
            match addr {
                SveAddr::MulVl(0) => {}
                SveAddr::MulVl(imm) => {
                    write!(out, ", #{}, mul vl", i32::from(imm) * i32::from(nregs))?
                }
                SveAddr::Scalar { rm } => {
                    let shift = msize.log2_bytes();
                    if shift == 0 {
                        write!(out, ", x{rm}")?;
                    } else {
                        write!(out, ", x{rm}, lsl #{shift}")?;
                    }
                }
            }
            write!(out, "]")
        }
        Op::Sve2p1Dot {
            zda,
            zn,
            zm,
            kind,
            index,
        } => match index {
            Some(index) => write!(
                out,
                "{} z{zda}.s, z{zn}.h, z{zm}.h[{index}]",
                kind.mnemonic()
            ),
            None => write!(out, "{} z{zda}.s, z{zn}.h, z{zm}.h", kind.mnemonic()),
        },
        Op::SveLdStQuadElement {
            zt,
            pg,
            rn,
            msize,
            addr,
            store,
        } => {
            let m = match msize {
                SveSize::S => 'w',
                _ => 'd',
            };
            let prefix = if store { "st" } else { "ld" };
            write!(out, "{prefix}1{m} {{z{zt}.q}}")?;
            if store {
                write!(out, ", p{pg}, [x{rn}")?;
            } else {
                write!(out, ", p{pg}/z, [x{rn}")?;
            }
            match addr {
                SveAddr::MulVl(0) => {}
                SveAddr::MulVl(imm) => write!(out, ", #{}, mul vl", i32::from(imm))?,
                SveAddr::Scalar { rm } => write!(out, ", x{rm}, lsl #{}", msize.log2_bytes())?,
            }
            write!(out, "]")
        }
        Op::SveLdStGatherQ {
            zt,
            pg,
            zn,
            rm,
            store,
        } => {
            let prefix = if store { "st" } else { "ld" };
            write!(out, "{prefix}1q {{z{zt}.q}}")?;
            if store {
                write!(out, ", p{pg}, [z{zn}.d")?;
            } else {
                write!(out, ", p{pg}/z, [z{zn}.d")?;
            }
            if rm != 31 {
                write!(out, ", x{rm}")?;
            }
            write!(out, "]")
        }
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
            let prefix = match (store, nontemporal) {
                (false, false) => "ld1",
                (true, false) => "st1",
                (false, true) => "ldnt1",
                (true, true) => "stnt1",
            };
            let t = msize.suffix();
            let m = match msize {
                SveSize::B => 'b',
                SveSize::H => 'h',
                SveSize::S => 'w',
                SveSize::D => 'd',
            };
            write!(out, "{prefix}{m} ")?;
            if stride == 1 {
                let last = (u32::from(zt) + u32::from(nregs) - 1) % 32;
                if nregs == 2 {
                    write!(out, "{{z{zt}.{t}, z{last}.{t}}}")?;
                } else {
                    write!(out, "{{z{zt}.{t} - z{last}.{t}}}")?;
                }
            } else {
                write!(out, "{{")?;
                for r in 0..nregs {
                    if r != 0 {
                        write!(out, ", ")?;
                    }
                    write!(
                        out,
                        "z{}.{t}",
                        u32::from(zt) + u32::from(r) * u32::from(stride)
                    )?;
                }
                write!(out, "}}")?;
            }
            if store {
                write!(out, ", pn{pn}, [x{rn}")?;
            } else {
                write!(out, ", pn{pn}/z, [x{rn}")?;
            }
            match addr {
                SveAddr::MulVl(0) => {}
                SveAddr::MulVl(imm) => {
                    write!(out, ", #{}, mul vl", i32::from(imm) * i32::from(nregs))?
                }
                SveAddr::Scalar { rm } => {
                    let shift = msize.log2_bytes();
                    if shift == 0 {
                        write!(out, ", x{rm}")?;
                    } else {
                        write!(out, ", x{rm}, lsl #{shift}")?;
                    }
                }
            }
            write!(out, "]")
        }
        Op::SveLdStQuad {
            zt,
            pg,
            rn,
            nregs,
            addr,
            store,
        } => {
            let prefix = if store { "st" } else { "ld" };
            let last = (u32::from(zt) + u32::from(nregs) - 1) % 32;
            write!(out, "{prefix}{nregs}q ")?;
            if nregs == 2 {
                write!(out, "{{z{zt}.q, z{last}.q}}")?;
            } else {
                write!(out, "{{z{zt}.q - z{last}.q}}")?;
            }
            if store {
                write!(out, ", p{pg}, [x{rn}")?;
            } else {
                write!(out, ", p{pg}/z, [x{rn}")?;
            }
            match addr {
                SveAddr::MulVl(0) => {}
                SveAddr::MulVl(imm) => {
                    write!(out, ", #{}, mul vl", i32::from(imm) * i32::from(nregs))?
                }
                SveAddr::Scalar { rm } => write!(out, ", x{rm}, lsl #4")?,
            }
            write!(out, "]")
        }

        Op::SveFpIndexed {
            zd,
            zn,
            zm,
            index,
            size,
            op,
        } => {
            let name = match op {
                SveFpIndexedOp::Mla => "fmla",
                SveFpIndexedOp::Mls => "fmls",
                SveFpIndexedOp::Mul => "fmul",
            };
            let t = size.suffix();
            write!(out, "{name} z{zd}.{t}, z{zn}.{t}, z{zm}.{t}[{index}]")
        }
        Op::SveCmpU {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
        } => {
            let t = size.suffix();
            let name = cmpu_name(kind);
            write!(out, "{name} p{pd}.{t}, p{pg}/z, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveCmpUImm {
            pd,
            pg,
            zn,
            imm,
            size,
            kind,
        } => {
            let t = size.suffix();
            let name = cmpu_name(kind);
            write!(out, "{name} p{pd}.{t}, p{pg}/z, z{zn}.{t}, #{imm}")
        }
        Op::SveCmpWide {
            pd,
            pg,
            zn,
            zm,
            size,
            cond,
        } => {
            let t = size.suffix();
            let name = match cond {
                SveCmpWideCond::Eq => "cmpeq",
                SveCmpWideCond::Ne => "cmpne",
                SveCmpWideCond::Gt => "cmpgt",
                SveCmpWideCond::Ge => "cmpge",
                SveCmpWideCond::Lt => "cmplt",
                SveCmpWideCond::Le => "cmple",
                SveCmpWideCond::Hi => "cmphi",
                SveCmpWideCond::Hs => "cmphs",
                SveCmpWideCond::Lo => "cmplo",
                SveCmpWideCond::Ls => "cmpls",
            };
            write!(out, "{name} p{pd}.{t}, p{pg}/z, z{zn}.{t}, z{zm}.d")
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
        } => {
            let m = match msize {
                SveSize::B => "b",
                SveSize::H => "h",
                SveSize::S => "w",
                SveSize::D => "d",
            };
            let base = if store {
                "st1"
            } else if first_fault {
                "ldff1"
            } else {
                "ld1"
            };
            let s = if signed { "s" } else { "" };
            let t = esize.suffix();
            write!(out, "{base}{s}{m} {{z{zt}.{t}}}, p{pg}")?;
            if !store {
                write!(out, "/z")?;
            }
            let amount = msize.log2_bytes();
            match mode {
                SveGatherMode::VecImm => {
                    let offset = u32::from(imm) * msize.bytes();
                    if offset == 0 {
                        write!(out, ", [z{rn}.{t}]")
                    } else {
                        write!(out, ", [z{rn}.{t}, #{offset}]")
                    }
                }
                SveGatherMode::Off64 => {
                    write!(out, ", [x{rn}, z{zm}.d")?;
                    if scaled {
                        write!(out, ", lsl #{amount}")?;
                    }
                    write!(out, "]")
                }
                SveGatherMode::Uxtw | SveGatherMode::Sxtw => {
                    let ext = if mode == SveGatherMode::Sxtw {
                        "sxtw"
                    } else {
                        "uxtw"
                    };
                    write!(out, ", [x{rn}, z{zm}.{t}, {ext}")?;
                    if scaled {
                        write!(out, " #{amount}")?;
                    }
                    write!(out, "]")
                }
            }
        }
        Op::SveLast {
            rd,
            pg,
            zn,
            size,
            after,
            conditional,
            dest,
        } => {
            let name = match (conditional, after) {
                (true, true) => "clasta",
                (true, false) => "clastb",
                (false, true) => "lasta",
                (false, false) => "lastb",
            };
            let t = size.suffix();
            let gpr = if size == SveSize::D { 'x' } else { 'w' };
            let simd = match size {
                SveSize::B => 'b',
                SveSize::H => 'h',
                SveSize::S => 's',
                SveSize::D => 'd',
            };
            match (dest, conditional) {
                (SveLastDest::Vector, _) => {
                    write!(out, "{name} z{rd}.{t}, p{pg}, z{rd}.{t}, z{zn}.{t}")
                }
                (SveLastDest::Gpr, true) => {
                    write!(out, "{name} {gpr}{rd}, p{pg}, {gpr}{rd}, z{zn}.{t}")
                }
                (SveLastDest::Simd, true) => {
                    write!(out, "{name} {simd}{rd}, p{pg}, {simd}{rd}, z{zn}.{t}")
                }
                (SveLastDest::Gpr, false) => write!(out, "{name} {gpr}{rd}, p{pg}, z{zn}.{t}"),
                (SveLastDest::Simd, false) => write!(out, "{name} {simd}{rd}, p{pg}, z{zn}.{t}"),
            }
        }
        Op::SveCpyScalar {
            zd,
            pg,
            rn,
            size,
            simd,
        } => {
            let t = size.suffix();
            if simd {
                let v = match size {
                    SveSize::B => 'b',
                    SveSize::H => 'h',
                    SveSize::S => 's',
                    SveSize::D => 'd',
                };
                write!(out, "cpy z{zd}.{t}, p{pg}/m, {v}{rn}")
            } else {
                let x = size == SveSize::D;
                match (x, rn) {
                    (true, 31) => write!(out, "cpy z{zd}.{t}, p{pg}/m, sp"),
                    (false, 31) => write!(out, "cpy z{zd}.{t}, p{pg}/m, wsp"),
                    (true, _) => write!(out, "cpy z{zd}.{t}, p{pg}/m, x{rn}"),
                    (false, _) => write!(out, "cpy z{zd}.{t}, p{pg}/m, w{rn}"),
                }
            }
        }
        Op::SveUnpack {
            zd,
            zn,
            size,
            unsigned,
            high,
        } => {
            let name = match (unsigned, high) {
                (false, false) => "sunpklo",
                (false, true) => "sunpkhi",
                (true, false) => "uunpklo",
                (true, true) => "uunpkhi",
            };
            let half = size.narrow().unwrap_or(SveSize::B).suffix();
            write!(out, "{name} z{zd}.{}, z{zn}.{half}", size.suffix())
        }
        Op::SveSatArith {
            zd,
            zn,
            zm,
            size,
            op,
        } => {
            let t = size.suffix();
            write!(out, "{} z{zd}.{t}, z{zn}.{t}, z{zm}.{t}", sat_name(op))
        }
        Op::SveSatImm { zdn, imm, size, op } => {
            let t = size.suffix();
            write!(out, "{} z{zdn}.{t}, z{zdn}.{t}, #{imm}", sat_name(op))
        }
        Op::SvePredRev {
            zdn,
            pg,
            zm,
            za,
            size,
            op,
        } => {
            let t = size.suffix();
            let name = match op {
                SveRevOp::Bic => "bic",
                SveRevOp::Smulh => "smulh",
                SveRevOp::Umulh => "umulh",
                SveRevOp::AsrWide => {
                    return write!(out, "asr z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.d");
                }
                SveRevOp::LsrWide => {
                    return write!(out, "lsr z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.d");
                }
                SveRevOp::LslWide => {
                    return write!(out, "lsl z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.d");
                }
                SveRevOp::Subr => "subr",
                SveRevOp::Asrr => "asrr",
                SveRevOp::Lsrr => "lsrr",
                SveRevOp::Lslr => "lslr",
                SveRevOp::Sdivr => "sdivr",
                SveRevOp::Udivr => "udivr",
                SveRevOp::Msb => {
                    return write!(out, "msb z{zdn}.{t}, p{pg}/m, z{zm}.{t}, z{za}.{t}");
                }
            };
            write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::SvePredLogicExt {
            pd,
            pg,
            pn,
            pm,
            op,
            flags,
        } => {
            let name = match op {
                SvePredLogicOp::And => "and",
                SvePredLogicOp::Orr => "orr",
                SvePredLogicOp::Eor => "eor",
                SvePredLogicOp::Bic => "bic",
                SvePredLogicOp::Orn => "orn",
                SvePredLogicOp::Nor => "nor",
                SvePredLogicOp::Nand => "nand",
            };
            let s = if flags { "s" } else { "" };
            write!(out, "{name}{s} p{pd}.b, p{pg}/z, p{pn}.b, p{pm}.b")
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
            let name = match (unsigned, dec) {
                (false, false) => "sqinc",
                (false, true) => "sqdec",
                (true, false) => "uqinc",
                (true, true) => "uqdec",
            };
            let t = match size {
                SveSize::B => 'b',
                SveSize::H => 'h',
                SveSize::S => 'w',
                SveSize::D => 'd',
            };
            if vector {
                write!(out, "{name}{t} z{rd}.{}, ", size.suffix())?;
            } else if is_64 {
                write!(out, "{name}{t} x{rd}, ")?;
            } else if unsigned {
                write!(out, "{name}{t} w{rd}, ")?;
            } else {
                write!(out, "{name}{t} x{rd}, w{rd}, ")?;
            }
            write_pattern(out, pattern)?;
            if mul > 1 {
                write!(out, ", mul #{mul}")?;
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
            let t = size.suffix();
            write!(out, "adr z{zd}.{t}, [z{zn}.{t}, z{zm}.{t}")?;
            match extend {
                Some(signed) => {
                    write!(out, ", {}", if signed { "sxtw" } else { "uxtw" })?;
                    if shift != 0 {
                        write!(out, " #{shift}")?;
                    }
                }
                None if shift != 0 => write!(out, ", lsl #{shift}")?,
                None => {}
            }
            write!(out, "]")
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
        } => {
            let m = match msize {
                SveSize::B => "b",
                SveSize::H => "h",
                SveSize::S => "w",
                SveSize::D => "d",
            };
            let t = esize.suffix();
            if quad {
                write!(out, "ld1rq{m} {{z{zt}.{t}}}, p{pg}/z, [x{rn}, x{rm}")?;
                if msize != SveSize::B {
                    write!(out, ", lsl #{}", msize.log2_bytes())?;
                }
                return write!(out, "]");
            }
            let s = if signed { "s" } else { "" };
            let offset = u32::from(imm) * msize.bytes();
            if offset == 0 {
                write!(out, "ld1r{s}{m} {{z{zt}.{t}}}, p{pg}/z, [x{rn}]")
            } else {
                write!(out, "ld1r{s}{m} {{z{zt}.{t}}}, p{pg}/z, [x{rn}, #{offset}]")
            }
        }
        Op::SvePredPermute {
            pd,
            pn,
            pm,
            size,
            kind,
        } => {
            let t = size.suffix();
            let name = match kind {
                SvePredPermuteKind::Zip1 => "zip1",
                SvePredPermuteKind::Zip2 => "zip2",
                SvePredPermuteKind::Uzp1 => "uzp1",
                SvePredPermuteKind::Uzp2 => "uzp2",
                SvePredPermuteKind::Trn1 => "trn1",
                SvePredPermuteKind::Trn2 => "trn2",
                SvePredPermuteKind::Rev => return write!(out, "rev p{pd}.{t}, p{pn}.{t}"),
                SvePredPermuteKind::PunpkLo => return write!(out, "punpklo p{pd}.h, p{pn}.b"),
                SvePredPermuteKind::PunpkHi => return write!(out, "punpkhi p{pd}.h, p{pn}.b"),
            };
            write!(out, "{name} p{pd}.{t}, p{pn}.{t}, p{pm}.{t}")
        }
        Op::SveBrkFlags {
            pd,
            pg,
            pn,
            pm,
            before,
        } => match pm {
            None => {
                let name = if before { "brkbs" } else { "brkas" };
                write!(out, "{name} p{pd}.b, p{pg}/z, p{pn}.b")
            }
            Some(pm) => {
                let name = if before { "brkpbs" } else { "brkpas" };
                write!(out, "{name} p{pd}.b, p{pg}/z, p{pn}.b, p{pm}.b")
            }
        },
        Op::SveRdffrs { pd, pg } => write!(out, "rdffrs p{pd}.b, p{pg}/z"),
        Op::SveExt { zdn, zm, imm } => write!(out, "ext z{zdn}.b, z{zdn}.b, z{zm}.b, #{imm}"),
        Op::SveIncDecP {
            rd,
            pm,
            size,
            dec,
            sat,
            is_64,
            vector,
        } => {
            let name = match (sat, dec) {
                (None, false) => "incp",
                (None, true) => "decp",
                (Some(false), false) => "sqincp",
                (Some(false), true) => "sqdecp",
                (Some(true), false) => "uqincp",
                (Some(true), true) => "uqdecp",
            };
            let t = size.suffix();
            if vector {
                write!(out, "{name} z{rd}.{t}, p{pm}.{t}")
            } else if sat.is_none() || is_64 {
                write!(out, "{name} x{rd}, p{pm}.{t}")
            } else if sat == Some(true) {
                write!(out, "{name} w{rd}, p{pm}.{t}")
            } else {
                write!(out, "{name} x{rd}, p{pm}.{t}, w{rd}")
            }
        }

        Op::SveShiftWide {
            zd,
            zn,
            zm,
            size,
            op,
        } => {
            let t = size.suffix();
            let name = match op {
                SveRevOp::AsrWide => "asr",
                SveRevOp::LsrWide => "lsr",
                _ => "lsl",
            };
            write!(out, "{name} z{zd}.{t}, z{zn}.{t}, z{zm}.d")
        }
        Op::SveInsr {
            zdn,
            rm,
            size,
            simd,
        } => {
            let t = size.suffix();
            if simd {
                let v = match size {
                    SveSize::B => 'b',
                    SveSize::H => 'h',
                    SveSize::S => 's',
                    SveSize::D => 'd',
                };
                write!(out, "insr z{zdn}.{t}, {v}{rm}")
            } else if size == SveSize::D {
                write!(out, "insr z{zdn}.{t}, x{rm}")
            } else {
                write!(out, "insr z{zdn}.{t}, w{rm}")
            }
        }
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
        } => {
            let name = match (store, signed, msize) {
                (true, _, SveSize::B) => "st1b",
                (true, _, SveSize::H) => "st1h",
                (true, _, SveSize::S) => "st1w",
                (true, _, SveSize::D) => "st1d",
                (false, true, SveSize::B) => "ld1sb",
                (false, true, SveSize::H) => "ld1sh",
                (false, true, SveSize::S) => "ld1sw",
                (false, true, SveSize::D) => "ld1sb",
                (false, false, SveSize::B) => "ld1b",
                (false, false, SveSize::H) => "ld1h",
                (false, false, SveSize::S) => "ld1w",
                (false, false, SveSize::D) => "ld1d",
            };
            let t = esize.suffix();
            let it = if esize == SveSize::S { "s" } else { "d" };
            if store {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}, [x{rn}, z{zm}.{it}")?;
            } else {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}, z{zm}.{it}")?;
            }
            if esize == SveSize::S {
                if index_signed {
                    write!(out, ", sxtw]")
                } else {
                    write!(out, ", uxtw]")
                }
            } else {
                write!(out, "]")
            }
        }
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
        } => {
            let name = match (signed, msize) {
                (true, SveSize::B) => "ldff1sb",
                (true, SveSize::H) => "ldff1sh",
                (true, SveSize::S) => "ldff1sw",
                (false, SveSize::B) => "ldff1b",
                (false, SveSize::H) => "ldff1h",
                (false, SveSize::S) => "ldff1w",
                (false, SveSize::D) => "ldff1d",
                (true, SveSize::D) => "ldff1sb",
            };
            let name = if first_fault {
                name
            } else {
                match name {
                    "ldff1b" => "ldnf1b",
                    "ldff1h" => "ldnf1h",
                    "ldff1w" => "ldnf1w",
                    "ldff1d" => "ldnf1d",
                    "ldff1sb" => "ldnf1sb",
                    "ldff1sh" => "ldnf1sh",
                    _ => "ldnf1sw",
                }
            };
            let t = esize.suffix();
            if first_fault {
                let shift = msize.log2_bytes();
                if shift == 0 {
                    write!(out, "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}, x{rm}]")
                } else {
                    write!(
                        out,
                        "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}, x{rm}, lsl #{shift}]"
                    )
                }
            } else if imm == 0 {
                write!(out, "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}]")
            } else {
                write!(
                    out,
                    "{name} {{z{zt}.{t}}}, p{pg}/z, [x{rn}, #{imm}, mul vl]"
                )
            }
        }
        Op::SveDot {
            zda,
            zn,
            zm,
            size,
            kind,
            index,
        } => {
            let (t, tb) = if size == SveSize::S {
                ("s", "b")
            } else {
                ("d", "h")
            };
            let name = kind.mnemonic();
            if let Some(index) = index {
                write!(out, "{name} z{zda}.{t}, z{zn}.{tb}, z{zm}.{tb}[{index}]")
            } else {
                write!(out, "{name} z{zda}.{t}, z{zn}.{tb}, z{zm}.{tb}")
            }
        }
        Op::SveMatch {
            pd,
            pg,
            zn,
            zm,
            size,
            negate,
        } => {
            let name = if negate { "nmatch" } else { "match" };
            let t = size.suffix();
            write!(out, "{name} p{pd}.{t}, p{pg}/z, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveHistcnt {
            zd,
            pg,
            zn,
            zm,
            size,
        } => {
            let t = size.suffix();
            write!(out, "histcnt z{zd}.{t}, p{pg}/z, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveHistseg { zd, zn, zm } => {
            write!(out, "histseg z{zd}.b, z{zn}.b, z{zm}.b")
        }
        Op::SveCompact { zd, pg, zn, size } => {
            let t = size.suffix();
            write!(out, "compact z{zd}.{t}, p{pg}, z{zn}.{t}")
        }
        Op::SvePredLogic { pd, pg, pn, pm, op } => {
            // MOV and NOT are aliases: AND/ORR with Pn == Pm and EOR with Pm == Pg.
            if op == SvePredLogicOp::Eor && pm == pg {
                write!(out, "not p{pd}.b, p{pg}/z, p{pn}.b")
            } else if pn == pm && matches!(op, SvePredLogicOp::And | SvePredLogicOp::Orr) {
                if op == SvePredLogicOp::Orr && pg == pn {
                    write!(out, "mov p{pd}.b, p{pn}.b")
                } else {
                    write!(out, "mov p{pd}.b, p{pg}/z, p{pn}.b")
                }
            } else {
                let name = match op {
                    SvePredLogicOp::And => "and",
                    SvePredLogicOp::Orr => "orr",
                    SvePredLogicOp::Eor => "eor",
                    SvePredLogicOp::Bic => "bic",
                    SvePredLogicOp::Orn => "orn",
                    SvePredLogicOp::Nor => "nor",
                    SvePredLogicOp::Nand => "nand",
                };
                write!(out, "{name} p{pd}.b, p{pg}/z, p{pn}.b, p{pm}.b")
            }
        }
        Op::SvePredSel { pd, pg, pn, pm } => {
            write!(out, "sel p{pd}.b, p{pg}, p{pn}.b, p{pm}.b")
        }
        Op::SveCntp { rd, pg, pn, size } => {
            write!(out, "cntp x{rd}, p{pg}, p{pn}.{}", size.suffix())
        }
        Op::SveFindP {
            rd,
            pg,
            pn,
            size,
            last,
        } => {
            let name = if last { "lastp" } else { "firstp" };
            write!(out, "{name} x{rd}, p{pg}, p{pn}.{}", size.suffix())
        }
        Op::SveIncp { rd, pn, size } => write!(out, "incp x{rd}, p{pn}.{}", size.suffix()),
        Op::SvePfirst { pdn, pg } => write!(out, "pfirst p{pdn}.b, p{pg}, p{pdn}.b"),
        Op::SvePnext { pdn, pv, size } => {
            let t = size.suffix();
            write!(out, "pnext p{pdn}.{t}, p{pv}, p{pdn}.{t}")
        }
        Op::SveBrk {
            pd,
            pg,
            pn,
            merging,
            before,
        } => {
            let name = if before { "brkb" } else { "brka" };
            let qualifier = if merging { "m" } else { "z" };
            write!(out, "{name} p{pd}.b, p{pg}/{qualifier}, p{pn}.b")
        }
        Op::SveBrkProp {
            pd,
            pg,
            pn,
            pm,
            before,
        } => {
            let name = if before { "brkpb" } else { "brkpa" };
            write!(out, "{name} p{pd}.b, p{pg}/z, p{pn}.b, p{pm}.b")
        }
        Op::SveBrkn {
            pdm,
            pg,
            pn,
            setflags,
        } => {
            let name = if setflags { "brkns" } else { "brkn" };
            write!(out, "{name} p{pdm}.b, p{pg}/z, p{pn}.b, p{pdm}.b")
        }

        // ----- SVE floating point -----
        Op::SveFpBinary {
            zdn,
            pg,
            zm,
            size,
            op,
        } => {
            let t = size.suffix();
            write!(
                out,
                "{} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}",
                fp_binary_name(op)
            )
        }
        Op::SveFp8Dot { zda, zn, zm, index } => match index {
            Some(index) => write!(out, "fdot z{zda}.h, z{zn}.b, z{zm}.b[{index}]"),
            None => write!(out, "fdot z{zda}.h, z{zn}.b, z{zm}.b"),
        },
        Op::SveFp8DotF32 { zda, zn, zm, index } => match index {
            Some(index) => write!(out, "fdot z{zda}.s, z{zn}.b, z{zm}.b[{index}]"),
            None => write!(out, "fdot z{zda}.s, z{zn}.b, z{zm}.b"),
        },
        Op::SveFp8Mla {
            zda,
            zn,
            zm,
            size,
            offset,
            index,
        } => {
            let name = match (size, offset) {
                (SveSize::H, 0) => "fmlalb",
                (SveSize::H, _) => "fmlalt",
                (_, 0) => "fmlallbb",
                (_, 1) => "fmlallbt",
                (_, 2) => "fmlalltb",
                _ => "fmlalltt",
            };
            let t = size.suffix();
            match index {
                Some(index) => write!(out, "{name} z{zda}.{t}, z{zn}.b, z{zm}.b[{index}]"),
                None => write!(out, "{name} z{zda}.{t}, z{zn}.b, z{zm}.b"),
            }
        }
        Op::SveExpand { zd, pg, zn, size } => {
            let t = size.suffix();
            write!(out, "expand z{zd}.{t}, p{pg}, z{zn}.{t}")
        }
        Op::SveLuti6 {
            zd,
            zn,
            zm,
            size,
            index,
        } => {
            let t = size.suffix();
            let next = zn + 1;
            match index {
                Some(index) => write!(
                    out,
                    "luti6 z{zd}.{t}, {{z{zn}.{t}, z{next}.{t}}}, z{zm}[{index}]"
                ),
                None => write!(out, "luti6 z{zd}.{t}, {{z{zn}.{t}, z{next}.{t}}}, z{zm}"),
            }
        }
        Op::SveFp8Up { zd, zn, kind } => {
            write!(out, "{} z{zd}.h, z{zn}.b", kind.mnemonic())
        }
        Op::SveFp8Down { zd, zn, kind } => {
            let next = zn + 1;
            let t = if matches!(kind, SveFp8DownKind::CvtnT | SveFp8DownKind::CvtnB) {
                's'
            } else {
                'h'
            };
            write!(
                out,
                "{} z{zd}.b, {{z{zn}.{t}-z{next}.{t}}}",
                kind.mnemonic()
            )
        }
        Op::SveFpRoundInt {
            zd,
            pg,
            zn,
            size,
            intsize,
            fpcr_rounding,
            merging,
        } => {
            let name = match (intsize, fpcr_rounding) {
                (32, false) => "frint32z",
                (32, true) => "frint32x",
                (64, false) => "frint64z",
                _ => "frint64x",
            };
            let qualifier = if merging { "m" } else { "z" };
            write!(
                out,
                "{name} z{zd}.{}, p{pg}/{qualifier}, z{zn}.{}",
                size.suffix(),
                size.suffix()
            )
        }
        Op::SveFpUnary {
            zdn,
            pg,
            zn,
            size,
            src_size,
            op,
            merging,
        } => {
            let t = size.suffix();
            let qualifier = if merging { "m" } else { "z" };
            let (name, to, from) = match op {
                SveFpUnaryOp::Abs => ("fabs", t, t),
                SveFpUnaryOp::Neg => ("fneg", t, t),
                SveFpUnaryOp::Sqrt => ("fsqrt", t, t),
                SveFpUnaryOp::Recpx => ("frecpx", t, t),
                SveFpUnaryOp::RintN => ("frintn", t, t),
                SveFpUnaryOp::RintP => ("frintp", t, t),
                SveFpUnaryOp::RintM => ("frintm", t, t),
                SveFpUnaryOp::RintZ => ("frintz", t, t),
                SveFpUnaryOp::RintA => ("frinta", t, t),
                SveFpUnaryOp::RintX => ("frintx", t, t),
                SveFpUnaryOp::RintI => ("frinti", t, t),
                SveFpUnaryOp::CvtSFromD => ("fcvt", 's', 'd'),
                SveFpUnaryOp::CvtDFromS => ("fcvt", 'd', 's'),
                SveFpUnaryOp::CvtHFromS => ("fcvt", 'h', 's'),
                SveFpUnaryOp::CvtSFromH => ("fcvt", 's', 'h'),
                SveFpUnaryOp::CvtHFromD => ("fcvt", 'h', 'd'),
                SveFpUnaryOp::CvtDFromH => ("fcvt", 'd', 'h'),
                SveFpUnaryOp::Bfcvt => ("bfcvt", 'h', 's'),
                SveFpUnaryOp::Bfcvtnt => ("bfcvtnt", 'h', 's'),
                SveFpUnaryOp::CvtNtH => ("fcvtnt", 'h', 's'),
                SveFpUnaryOp::CvtLtS => ("fcvtlt", 's', 'h'),
                SveFpUnaryOp::CvtNtS => ("fcvtnt", 's', 'd'),
                SveFpUnaryOp::CvtLtD => ("fcvtlt", 'd', 's'),
                SveFpUnaryOp::CvtX => ("fcvtx", 's', 'd'),
                SveFpUnaryOp::CvtXnt => ("fcvtxnt", 's', 'd'),
                SveFpUnaryOp::CvtZs => ("fcvtzs", t, t),
                SveFpUnaryOp::CvtZu => ("fcvtzu", t, t),
                SveFpUnaryOp::Scvtf => ("scvtf", t, t),
                SveFpUnaryOp::Ucvtf => ("ucvtf", t, t),
            };
            let from = src_size.map_or(from, |size| size.suffix());
            write!(out, "{name} z{zdn}.{to}, p{pg}/{qualifier}, z{zn}.{from}")
        }
        Op::SveFpScale { zdn, pg, zm, size } => {
            let t = size.suffix();
            write!(out, "fscale z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}")
        }
        Op::SveBfBinary { zdn, pg, zm, op } => {
            let name = match op {
                SveFpBinaryOp::Add => "bfadd",
                SveFpBinaryOp::Sub => "bfsub",
                SveFpBinaryOp::Mul => "bfmul",
                SveFpBinaryOp::Max => "bfmax",
                SveFpBinaryOp::Min => "bfmin",
                SveFpBinaryOp::MaxNm => "bfmaxnm",
                SveFpBinaryOp::MinNm => "bfminnm",
                _ => return write!(out, ".word 0x{:08x}", inst.word),
            };
            write!(out, "{name} z{zdn}.h, p{pg}/m, z{zdn}.h, z{zm}.h")
        }
        Op::SveBfFma {
            zdn,
            pg,
            zm,
            za,
            op,
        } => {
            let name = match op {
                SveFpFmaOp::Mla => "bfmla",
                SveFpFmaOp::Mls => "bfmls",
                _ => return write!(out, ".word 0x{:08x}", inst.word),
            };
            write!(out, "{name} z{zdn}.h, p{pg}/m, z{za}.h, z{zm}.h")
        }
        Op::SveFpFma {
            zdn,
            pg,
            zm,
            za,
            size,
            op,
        } => {
            let t = size.suffix();
            let name = match op {
                SveFpFmaOp::Mla => "fmla",
                SveFpFmaOp::Mls => "fmls",
                SveFpFmaOp::Nmla => "fnmla",
                SveFpFmaOp::Nmls => "fnmls",
                SveFpFmaOp::Mad => "fmad",
                SveFpFmaOp::Msb => "fmsb",
                SveFpFmaOp::Nmad => "fnmad",
                SveFpFmaOp::Nmsb => "fnmsb",
            };
            if op.is_mla_family() {
                // FMLA/FMLS/FNMLA/FNMLS name the second multiplicand before the multiplier.
                write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{za}.{t}, z{zm}.{t}")
            } else {
                // FMAD/FMSB/FNMAD/FNMSB name the multiplier before the addend.
                write!(out, "{name} z{zdn}.{t}, p{pg}/m, z{zm}.{t}, z{za}.{t}")
            }
        }
        Op::SveFpArith {
            zd,
            zn,
            zm,
            size,
            op,
        } => {
            let t = size.suffix();
            write!(
                out,
                "{} z{zd}.{t}, z{zn}.{t}, z{zm}.{t}",
                fp_binary_name(op)
            )
        }
        Op::SveFpCompare {
            pd,
            pg,
            zn,
            zm,
            size,
            kind,
            zero,
        } => {
            let t = size.suffix();
            let name = match kind {
                SveFpCmpKind::Eq => "fcmeq",
                SveFpCmpKind::Ne => "fcmne",
                SveFpCmpKind::Gt => "fcmgt",
                SveFpCmpKind::Ge => "fcmge",
                SveFpCmpKind::Lt => "fcmlt",
                SveFpCmpKind::Le => "fcmle",
                SveFpCmpKind::AbsGe => "facge",
                SveFpCmpKind::AbsGt => "facgt",
                SveFpCmpKind::Uo => "fcmuo",
            };
            if zero {
                write!(out, "{name} p{pd}.{t}, p{pg}/z, z{zn}.{t}, #0.0")
            } else {
                write!(out, "{name} p{pd}.{t}, p{pg}/z, z{zn}.{t}, z{zm}.{t}")
            }
        }
        Op::SveFpCadd {
            zdn,
            pg,
            zm,
            size,
            rot270,
        } => {
            let t = size.suffix();
            let rot = if rot270 { 270 } else { 90 };
            write!(
                out,
                "fcadd z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, z{zm}.{t}, #{rot}"
            )
        }
        Op::SveFpCmla {
            zdn,
            pg,
            zn,
            zm,
            size,
            rot,
        } => {
            let t = size.suffix();
            write!(
                out,
                "fcmla z{zdn}.{t}, p{pg}/m, z{zn}.{t}, z{zm}.{t}, #{rot}"
            )
        }
        Op::SveFpFadda { zdn, pg, zm, size } => {
            let t = size.suffix();
            write!(out, "fadda {t}{zdn}, p{pg}, {t}{zdn}, z{zm}.{t}")
        }
        Op::SveFpFlogb {
            zdn,
            pg,
            zn,
            size,
            merging,
        } => {
            let t = size.suffix();
            let qualifier = if merging { "m" } else { "z" };
            write!(out, "flogb z{zdn}.{t}, p{pg}/{qualifier}, z{zn}.{t}")
        }
        Op::SveFpFtmad {
            zdn,
            zm,
            imm3,
            size,
        } => {
            let t = size.suffix();
            write!(out, "ftmad z{zdn}.{t}, z{zdn}.{t}, z{zm}.{t}, #{imm3}")
        }
        Op::SveFpFexpa { zd, zn, size } => {
            let t = size.suffix();
            write!(out, "fexpa z{zd}.{t}, z{zn}.{t}")
        }
        Op::SveFpFtssel { zd, zn, zm, size } => {
            let t = size.suffix();
            write!(out, "ftssel z{zd}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveFpFtsmul { zd, zn, zm, size } => {
            let t = size.suffix();
            write!(out, "ftsmul z{zd}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveFpCmlaElem {
            zdn,
            zn,
            zm,
            index,
            rot,
            size,
        } => {
            let t = size.suffix();
            write!(
                out,
                "fcmla z{zdn}.{t}, z{zn}.{t}, z{zm}.{t}[{index}], #{rot}"
            )
        }
        Op::Sve2Sqrdml {
            zdn,
            zn,
            zm,
            size,
            sub,
        } => {
            let name = if sub { "sqrdmlsh" } else { "sqrdmlah" };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sve2Adcl {
            zdn,
            zn,
            zm,
            size,
            top,
        } => {
            let name = if top { "adclt" } else { "adclb" };
            let t = size.suffix();
            write!(out, "{name} z{zdn}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveFpEstimate {
            zd,
            zn,
            size,
            rsqrt,
        } => {
            let name = if rsqrt { "frsqrte" } else { "frecpe" };
            let t = size.suffix();
            write!(out, "{name} z{zd}.{t}, z{zn}.{t}")
        }
        Op::SveFpStep {
            zd,
            zn,
            zm,
            size,
            rsqrt,
        } => {
            let name = if rsqrt { "frsqrts" } else { "frecps" };
            let t = size.suffix();
            write!(out, "{name} z{zd}.{t}, z{zn}.{t}, z{zm}.{t}")
        }
        Op::SveMulImm { zdn, imm, size } => {
            let t = size.suffix();
            write!(out, "mul z{zdn}.{t}, z{zdn}.{t}, #{imm}")
        }
        Op::SveAddVl {
            rd,
            rn,
            imm,
            pred,
            streaming,
        } => {
            let name = match (pred, streaming) {
                (false, false) => "addvl",
                (true, false) => "addpl",
                (false, true) => "addsvl",
                (true, true) => "addspl",
            };
            let reg = |out: &mut dyn fmt::Write, r: crate::Reg| {
                if r == 31 {
                    write!(out, "sp")
                } else {
                    write!(out, "x{r}")
                }
            };
            write!(out, "{name} ")?;
            reg(out, rd)?;
            write!(out, ", ")?;
            reg(out, rn)?;
            write!(out, ", #{imm}")
        }
        Op::SveLdrStr {
            rt,
            rn,
            imm,
            pred,
            store,
        } => {
            let name = if store { "str" } else { "ldr" };
            let reg = if pred { 'p' } else { 'z' };
            write!(out, "{name} {reg}{rt}, [")?;
            if rn == 31 {
                write!(out, "sp")?;
            } else {
                write!(out, "x{rn}")?;
            }
            if imm == 0 {
                write!(out, "]")
            } else {
                write!(out, ", #{imm}, mul vl]")
            }
        }
        Op::SveDupImm { zd, imm, size } => {
            write!(out, "dup z{zd}.{}, #{imm}", size.suffix())
        }
        Op::SveCpyImm {
            zd,
            pg,
            imm,
            size,
            merging,
        } => {
            let mode = if merging { 'm' } else { 'z' };
            write!(out, "cpy z{zd}.{}, p{pg}/{mode}, #{imm}", size.suffix())
        }
        Op::SveDupIndexed {
            zd,
            zn,
            esize_log2,
            index,
        } => {
            let t = ['b', 'h', 's', 'd', 'q'][usize::from(esize_log2.min(4))];
            write!(out, "dup z{zd}.{t}, z{zn}.{t}[{index}]")
        }
        Op::SveFpArithImm {
            zdn,
            pg,
            size,
            op,
            reversed,
            one,
        } => {
            let name = match (op, reversed) {
                (SveFpBinaryOp::Add, _) => "fadd",
                (SveFpBinaryOp::Sub, false) => "fsub",
                (SveFpBinaryOp::Sub, true) => "fsubr",
                (SveFpBinaryOp::Mul, _) => "fmul",
                (SveFpBinaryOp::MaxNm, _) => "fmaxnm",
                (SveFpBinaryOp::MinNm, _) => "fminnm",
                (SveFpBinaryOp::Max, _) => "fmax",
                _ => "fmin",
            };
            let t = size.suffix();
            write!(
                out,
                "{name} z{zdn}.{t}, p{pg}/m, z{zdn}.{t}, #{:?}",
                op.imm_constant(one)
            )
        }
        Op::SveFpDupImm { zd, imm8, size } => {
            let t = size.suffix();
            write!(out, "fdup z{zd}.{t}, #{}", fp_imm_value(imm8, size))
        }
        Op::SveFpCpyImm {
            zdn,
            pg,
            imm8,
            size,
        } => {
            let t = size.suffix();
            write!(
                out,
                "fcpy z{zdn}.{t}, p{pg}/m, #{}",
                fp_imm_value(imm8, size)
            )
        }
        Op::SveFpMlaLong {
            zda,
            zn,
            zm,
            top,
            index,
            sub,
        } => {
            let name = match (sub, top) {
                (false, false) => "fmlalb",
                (false, true) => "fmlalt",
                (true, false) => "fmlslb",
                (true, true) => "fmlslt",
            };
            if let Some(index) = index {
                write!(out, "{name} z{zda}.s, z{zn}.h, z{zm}.h[{index}]")
            } else {
                write!(out, "{name} z{zda}.s, z{zn}.h, z{zm}.h")
            }
        }
        Op::SveFpDot {
            zda,
            zn,
            zm,
            index,
            kind,
        } => {
            let name = kind.mnemonic();
            if let Some(index) = index {
                write!(out, "{name} z{zda}.s, z{zn}.h, z{zm}.h[{index}]")
            } else {
                write!(out, "{name} z{zda}.s, z{zn}.h, z{zm}.h")
            }
        }
        Op::SveBfmmla { zda, zn, zm } => {
            write!(out, "bfmmla z{zda}.s, z{zn}.h, z{zm}.h")
        }
        Op::SveFmmla { zda, zn, zm, kind } => match kind {
            SveFmmlaKind::F32 => write!(out, "fmmla z{zda}.s, z{zn}.s, z{zm}.s"),
            SveFmmlaKind::F64 => write!(out, "fmmla z{zda}.d, z{zn}.d, z{zm}.d"),
            SveFmmlaKind::F16ToF32 => write!(out, "fmmla z{zda}.s, z{zn}.h, z{zm}.h"),
        },
        Op::SveReduce {
            vd,
            pg,
            zn,
            size,
            op,
        } => {
            let t = size.suffix();
            let name = match op {
                SveReduceOp::SAdd => "saddv",
                SveReduceOp::UAdd => "uaddv",
                SveReduceOp::And => "andv",
                SveReduceOp::Orr => "orv",
                SveReduceOp::Eor => "eorv",
                SveReduceOp::SMax => "smaxv",
                SveReduceOp::SMin => "sminv",
                SveReduceOp::UMax => "umaxv",
                SveReduceOp::UMin => "uminv",
            };
            match op {
                SveReduceOp::SAdd | SveReduceOp::UAdd => {
                    write!(out, "{name} d{vd}, p{pg}, z{zn}.{t}")
                }
                _ => write!(out, "{name} {t}{vd}, p{pg}, z{zn}.{t}"),
            }
        }
        Op::SveFpReduce {
            vd,
            pg,
            zn,
            size,
            op,
        } => {
            let t = size.suffix();
            let name = match op {
                SveFpReduceOp::Max => "fmaxv",
                SveFpReduceOp::Min => "fminv",
                SveFpReduceOp::MaxNm => "fmaxnmv",
                SveFpReduceOp::MinNm => "fminnmv",
                SveFpReduceOp::Add => "faddv",
            };
            write!(out, "{name} {t}{vd}, p{pg}, z{zn}.{t}")
        }
        Op::SveQuadReduce {
            vd,
            pg,
            zn,
            size,
            op,
        } => {
            let name = match op {
                SveReduceOp::SAdd | SveReduceOp::UAdd => "addqv",
                SveReduceOp::And => "andqv",
                SveReduceOp::Orr => "orqv",
                SveReduceOp::Eor => "eorqv",
                SveReduceOp::SMax => "smaxqv",
                SveReduceOp::SMin => "sminqv",
                SveReduceOp::UMax => "umaxqv",
                SveReduceOp::UMin => "uminqv",
            };
            write!(
                out,
                "{name} v{vd}.{}, p{pg}, z{zn}.{}",
                quad_reduce_arrangement(size),
                size.suffix()
            )
        }
        Op::SveFpQuadReduce {
            vd,
            pg,
            zn,
            size,
            op,
        } => write!(
            out,
            "{} v{vd}.{}, p{pg}, z{zn}.{}",
            op.mnemonic(),
            quad_reduce_arrangement(size),
            size.suffix()
        ),
        Op::Sve2AddLongPair {
            zda,
            pg,
            zn,
            size,
            unsigned,
        } => {
            let name = if unsigned { "uadalp" } else { "sadalp" };
            let t = size.suffix();
            let tb = size.narrow().map_or('b', SveSize::suffix);
            write!(out, "{name} z{zda}.{t}, p{pg}/m, z{zn}.{tb}")
        }
        Op::SmeSvcr { sm, za, start } => {
            let name = if start { "smstart" } else { "smstop" };
            match (sm, za) {
                (true, false) => write!(out, "{name} sm"),
                (false, true) => write!(out, "{name} za"),
                _ => write!(out, "{name}"),
            }
        }
        Op::SmeZero { mask } => {
            write!(out, "zero ")?;
            write_sme_zero_mask(out, mask)
        }
        Op::SmeMova {
            size,
            tile,
            off,
            ws,
            vertical,
            pg,
            zr,
            to_vec,
        } => {
            let suffix = size.suffix();
            if to_vec {
                write!(out, "mova z{zr}.{suffix}, p{pg}/m, ")?;
                write_za_slice(out, size, tile, off, vertical)?;
                write!(out, "[w{ws}, {off}]")
            } else {
                write!(out, "mova ")?;
                write_za_slice(out, size, tile, off, vertical)?;
                write!(out, "[w{ws}, {off}], p{pg}/m, z{zr}.{suffix}")
            }
        }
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
        } => {
            let name = match (size, store) {
                (SveSize::B, false) => "ld1b",
                (SveSize::H, false) => "ld1h",
                (SveSize::S, false) => "ld1w",
                (SveSize::D, false) => "ld1d",
                (SveSize::B, true) => "st1b",
                (SveSize::H, true) => "st1h",
                (SveSize::S, true) => "st1w",
                (SveSize::D, true) => "st1d",
            };
            write!(out, "{name} {{")?;
            write_za_slice(out, size, tile, off, vertical)?;
            write!(out, "[w{ws}, {off}]}}, p{pg}")?;
            if !store {
                write!(out, "/z")?;
            }
            write!(out, ", [{}, {}", xreg(rn, true), xreg(rm, true))?;
            if size.bytes() > 1 {
                write!(out, ", lsl #{}", size.log2_bytes())?;
            }
            write!(out, "]")
        }
        Op::SmeMovaQ {
            tile,
            ws,
            vertical,
            pg,
            zr,
            to_vec,
        } => {
            let hv = if vertical { 'v' } else { 'h' };
            if to_vec {
                write!(out, "mova z{zr}.q, p{pg}/m, za{tile}{hv}.q[w{ws}, 0]")
            } else {
                write!(out, "mova za{tile}{hv}.q[w{ws}, 0], p{pg}/m, z{zr}.q")
            }
        }
        Op::SmeLdStQ {
            tile,
            ws,
            vertical,
            pg,
            rn,
            rm,
            store,
        } => {
            let hv = if vertical { 'v' } else { 'h' };
            let name = if store { "st1q" } else { "ld1q" };
            write!(out, "{name} {{za{tile}{hv}.q[w{ws}, 0]}}, p{pg}")?;
            if !store {
                write!(out, "/z")?;
            }
            write!(out, ", [{}, {}, lsl #4]", xreg(rn, true), xreg(rm, true))
        }
        Op::SmeZaMem { store, rv, rn, imm } => {
            let name = if store { "str" } else { "ldr" };
            write!(out, "{name} za[w{rv}, {imm}], [{}", xreg(rn, true))?;
            if imm != 0 {
                write!(out, ", #{imm}, mul vl")?;
            }
            write!(out, "]")
        }
        Op::SmeAddVec {
            va,
            size,
            zad,
            zn,
            pn,
            pm,
        } => {
            let name = if va { "addva" } else { "addha" };
            let t = size.suffix();
            write!(out, "{name} za{zad}.{t}, p{pn}/m, p{pm}/m, z{zn}.{t}")
        }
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
        } => {
            // The two signedness bits are independent: S/U selects Zn, then Zm.
            let name = match (unsigned_n, unsigned_m, sub) {
                (false, false, false) => "smopa",
                (false, false, true) => "smops",
                (true, true, false) => "umopa",
                (true, true, true) => "umops",
                (false, true, false) => "sumopa",
                (false, true, true) => "sumops",
                (true, false, false) => "usmopa",
                (true, false, true) => "usmops",
            };
            let (dest, src) = match size {
                SveSize::B => ('s', 'b'),
                _ => ('d', 'h'),
            };
            write!(
                out,
                "{name} za{zad}.{dest}, p{pn}/m, p{pm}/m, z{zn}.{src}, z{zm}.{src}"
            )
        }
        Op::SmeOuterFp {
            size,
            zad,
            zn,
            zm,
            pn,
            pm,
            sub,
        } => {
            let name = if sub { "fmops" } else { "fmopa" };
            let t = size.suffix();
            write!(
                out,
                "{name} za{zad}.{t}, p{pn}/m, p{pm}/m, z{zn}.{t}, z{zm}.{t}"
            )
        }
        Op::SmeOuterBf {
            zad,
            zn,
            zm,
            pn,
            pm,
            sub,
        } => {
            let name = if sub { "bfmops" } else { "bfmopa" };
            write!(out, "{name} za{zad}.s, p{pn}/m, p{pm}/m, z{zn}.h, z{zm}.h")
        }
        Op::SmeZt0Mem { store, rn } => {
            let name = if store { "str" } else { "ldr" };
            write!(out, "{name} zt0, [{}]", xreg_sp(rn))
        }
        Op::SmeZt0Zero => write!(out, "zero {{zt0}}"),
        Op::SmeZt0MovtScalar { off, rt, to_gpr } => {
            let byte = u16::from(off) * 8;
            if to_gpr {
                write!(out, "movt {}, zt0[{byte}]", xreg(rt, true))
            } else {
                write!(out, "movt zt0[{byte}], {}", xreg(rt, true))
            }
        }
        Op::SmeZt0MovtVector { off, zt } => {
            write!(out, "movt zt0[{off}, mul vl], z{zt}")
        }
        Op::SmeLuti {
            lut4,
            size,
            nreg,
            dstride,
            two_source,
            imm,
            zd,
            zn,
        } => {
            let name = if lut4 { "luti4" } else { "luti2" };
            let t = size.suffix();
            if nreg == 1 {
                write!(out, "{name} z{zd}.{t}, zt0, z{zn}[{imm}]")
            } else if two_source {
                let src_last = zn.wrapping_add(1);
                if dstride == 1 {
                    let last = zd + (nreg - 1);
                    write!(
                        out,
                        "{name} {{z{zd}.{t}-z{last}.{t}}}, zt0, {{z{zn}-z{src_last}}}"
                    )
                } else {
                    write!(out, "{name} {{")?;
                    write_z_list(out, zd, nreg, dstride, t)?;
                    write!(out, "}}, zt0, {{z{zn}-z{src_last}}}")
                }
            } else if dstride == 1 {
                let last = zd + (nreg - 1);
                write!(out, "{name} {{z{zd}.{t}-z{last}.{t}}}, zt0, z{zn}[{imm}]")
            } else {
                write!(out, "{name} {{")?;
                write_z_list(out, zd, nreg, dstride, t)?;
                write!(out, "}}, zt0, z{zn}[{imm}]")
            }
        }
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
        } => {
            let name = if zero { "movaz" } else { "mova" };
            if array {
                let group = if nreg == 4 { "vgx4" } else { "vgx2" };
                let last = zr + (nreg - 1);
                if to_vec {
                    write!(
                        out,
                        "{name} {{z{zr}.d-z{last}.d}}, za.d[w{ws}, {off}, {group}]"
                    )
                } else {
                    write!(
                        out,
                        "{name} za.d[w{ws}, {off}, {group}], {{z{zr}.d-z{last}.d}}"
                    )
                }
            } else {
                let t = if quad { 'q' } else { size.suffix() };
                let hv = if vertical { 'v' } else { 'h' };
                if nreg == 1 {
                    if to_vec {
                        write!(out, "{name} z{zr}.{t}, za{tile}{hv}.{t}[w{ws}, {off}]")
                    } else {
                        write!(out, "{name} za{tile}{hv}.{t}[w{ws}, {off}], z{zr}.{t}")
                    }
                } else {
                    let last_off = off + (nreg - 1);
                    let last = zr + (nreg - 1);
                    if to_vec {
                        write!(
                            out,
                            "{name} {{z{zr}.{t}-z{last}.{t}}}, za{tile}{hv}.{t}[w{ws}, {off}:{last_off}]"
                        )
                    } else {
                        write!(
                            out,
                            "{name} za{tile}{hv}.{t}[w{ws}, {off}:{last_off}], {{z{zr}.{t}-z{last}.{t}}}"
                        )
                    }
                }
            }
        }
        Op::SmeLuti6Table {
            nreg,
            dstride,
            zd,
            zn,
        } => {
            let src_last = zn.wrapping_add(2);
            if nreg == 1 {
                write!(out, "luti6 z{zd}.b, zt0, z{zn}")
            } else if dstride == 1 {
                let last = zd + 3;
                write!(
                    out,
                    "luti6 {{z{zd}.b-z{last}.b}}, zt0, {{z{zn}-z{src_last}}}"
                )
            } else {
                write!(out, "luti6 {{")?;
                write_z_list(out, zd, 4, 4, 'b')?;
                write!(out, "}}, zt0, {{z{zn}-z{src_last}}}")
            }
        }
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
        } => {
            let name = match (unsigned_n, unsigned_m, sub) {
                (false, false, false) => "smop4a",
                (false, false, true) => "smop4s",
                (true, true, false) => "umop4a",
                (true, true, true) => "umop4s",
                (false, true, false) => "sumop4a",
                (false, true, true) => "sumop4s",
                (true, false, false) => "usmop4a",
                (true, false, true) => "usmop4s",
            };
            let dst = dest_size.suffix();
            let src = size.suffix();
            write!(out, "{name} za{zad}.{dst}, ")?;
            write_z_group(out, zn, nreg_n, src)?;
            write!(out, ", ")?;
            write_z_group(out, zm, nreg_m, src)
        }
        Op::SmeOuterInt2 {
            zad,
            zn,
            zm,
            pn,
            pm,
            unsigned,
            sub,
        } => {
            let name = match (unsigned, sub) {
                (false, false) => "smopa",
                (false, true) => "smops",
                (true, false) => "umopa",
                (true, true) => "umops",
            };
            write!(out, "{name} za{zad}.s, p{pn}/m, p{pm}/m, z{zn}.h, z{zm}.h")
        }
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
        } => {
            use crate::SmeOuterFpKind;
            let name = match kind {
                SmeOuterFpKind::Bf16B16 => {
                    if sub {
                        "bfmops"
                    } else {
                        "bfmopa"
                    }
                }
                _ => {
                    if sub {
                        "fmops"
                    } else {
                        "fmopa"
                    }
                }
            };
            write!(
                out,
                "{name} za{zad}.{}, p{pn}/m, p{pm}/m, z{zn}.{}, z{zm}.{}",
                dest.suffix(),
                src.suffix(),
                src.suffix()
            )
        }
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
        } => {
            use crate::SmeOuter4FpKind;
            let name = match (kind, sub) {
                (SmeOuter4FpKind::Bf16B16 | SmeOuter4FpKind::Bf16F32, false) => "bfmop4a",
                (SmeOuter4FpKind::Bf16B16 | SmeOuter4FpKind::Bf16F32, true) => "bfmop4s",
                (_, false) => "fmop4a",
                (_, true) => "fmop4s",
            };
            let dst = dest.suffix();
            let srct = src.suffix();
            write!(out, "{name} za{zad}.{dst}, ")?;
            write_z_group(out, zn, nreg_n, srct)?;
            write!(out, ", ")?;
            write_z_group(out, zm, nreg_m, srct)
        }
        Op::Sme2VecArith {
            op,
            size,
            bf16,
            nreg,
            multi,
            zdn,
            zm,
        } => {
            let name = match (op, bf16) {
                (Sme2VecOp::Add, _) => "add",
                (Sme2VecOp::Sub, _) => "sub",
                (Sme2VecOp::SMax, _) => "smax",
                (Sme2VecOp::SMin, _) => "smin",
                (Sme2VecOp::UMax, _) => "umax",
                (Sme2VecOp::UMin, _) => "umin",
                (Sme2VecOp::FMax, false) => "fmax",
                (Sme2VecOp::FMin, false) => "fmin",
                (Sme2VecOp::FMaxNm, false) => "fmaxnm",
                (Sme2VecOp::FMinNm, false) => "fminnm",
                (Sme2VecOp::FMax, true) => "bfmax",
                (Sme2VecOp::FMin, true) => "bfmin",
                (Sme2VecOp::FMaxNm, true) => "bfmaxnm",
                (Sme2VecOp::FMinNm, true) => "bfminnm",
                (Sme2VecOp::Sqdmulh, _) => "sqdmulh",
                (Sme2VecOp::Srshl, _) => "srshl",
                (Sme2VecOp::Urshl, _) => "urshl",
            };
            let t = if bf16 { 'h' } else { size.suffix() };
            write!(out, "{name} ")?;
            write_sme2_group(out, zdn, nreg, t)?;
            write!(out, ", ")?;
            write_sme2_group(out, zdn, nreg, t)?;
            write!(out, ", ")?;
            if multi {
                write_sme2_group(out, zm, nreg, t)
            } else {
                write!(out, "z{zm}.{t}")
            }
        }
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
        } => {
            let name = match (op, bf16) {
                (Sme2ZaOp::Add, _) => "add",
                (Sme2ZaOp::Sub, _) => "sub",
                (Sme2ZaOp::FAdd, false) => "fadd",
                (Sme2ZaOp::FSub, false) => "fsub",
                (Sme2ZaOp::FAdd, true) => "bfadd",
                (Sme2ZaOp::FSub, true) => "bfsub",
            };
            let t = if bf16 { 'h' } else { size.suffix() };
            write!(out, "{name} za.{t}[w{rv}, {off}, vgx{nreg}], ")?;
            match form {
                Sme2ZaForm::Group | Sme2ZaForm::Indexed => write_sme2_group(out, zn, nreg, t),
                Sme2ZaForm::Single => {
                    write_sme2_group(out, zn, nreg, t)?;
                    write!(out, ", z{zm}.{t}")
                }
                Sme2ZaForm::Multi => {
                    write_sme2_group(out, zn, nreg, t)?;
                    write!(out, ", ")?;
                    write_sme2_group(out, zm, nreg, t)
                }
            }
        }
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
        } => {
            let name = match op {
                Sme2WidenMacOp::Smlal => "smlal",
                Sme2WidenMacOp::Smlsl => "smlsl",
                Sme2WidenMacOp::Umlal => "umlal",
                Sme2WidenMacOp::Umlsl => "umlsl",
                Sme2WidenMacOp::Smlall => "smlall",
                Sme2WidenMacOp::Smlsll => "smlsll",
                Sme2WidenMacOp::Umlall => "umlall",
                Sme2WidenMacOp::Umlsll => "umlsll",
                Sme2WidenMacOp::SuMlall => "sumlall",
                Sme2WidenMacOp::UsMlall => "usmlall",
                Sme2WidenMacOp::Fmlal => "fmlal",
                Sme2WidenMacOp::Fmlsl => "fmlsl",
                Sme2WidenMacOp::Bfmlal => "bfmlal",
                Sme2WidenMacOp::Bfmlsl => "bfmlsl",
                Sme2WidenMacOp::Fmlal8 => "fmlal",
            };
            let dt = dest.suffix();
            let st = src.suffix();
            let wide = op.wide();
            write!(out, "{name} za.{dt}[w{rv}, {off}:{}", off + wide - 1)?;
            if nreg > 1 {
                write!(out, ", vgx{nreg}")?;
            }
            write!(out, "], ")?;
            if nreg == 1 {
                write!(out, "z{zn}.{st}, ")?;
            } else {
                write_sme2_group(out, zn, nreg, st)?;
                write!(out, ", ")?;
            }
            if multi {
                write_sme2_group(out, zm, nreg, st)
            } else if indexed {
                write!(out, "z{zm}.{st}[{index}]")
            } else {
                write!(out, "z{zm}.{st}")
            }
        }
        Op::Sme2ZaMla {
            op,
            size,
            nreg,
            multi,
            rv,
            off,
            zn,
            zm,
        } => {
            let name = match op {
                Sme2ZaMlaOp::Fmla => "fmla",
                Sme2ZaMlaOp::Fmls => "fmls",
                Sme2ZaMlaOp::BfMla => "bfmla",
                Sme2ZaMlaOp::BfMls => "bfmls",
            };
            let t = size.suffix();
            write!(out, "{name} za.{t}[w{rv}, {off}, vgx{nreg}], ")?;
            write_sme2_group(out, zn, nreg, t)?;
            write!(out, ", ")?;
            if multi {
                write_sme2_group(out, zm, nreg, t)
            } else {
                write!(out, "z{zm}.{t}")
            }
        }
        Op::Sme2ZaMlaIndexed {
            op,
            size,
            nreg,
            rv,
            off,
            index,
            zn,
            zm,
        } => {
            let name = match op {
                Sme2ZaMlaOp::Fmla => "fmla",
                Sme2ZaMlaOp::Fmls => "fmls",
                Sme2ZaMlaOp::BfMla => "bfmla",
                Sme2ZaMlaOp::BfMls => "bfmls",
            };
            let t = size.suffix();
            write!(out, "{name} za.{t}[w{rv}, {off}, vgx{nreg}], ")?;
            write_sme2_group(out, zn, nreg, t)?;
            write!(out, ", z{zm}.{t}[{index}]")
        }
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
        } => {
            let name = match op {
                Sme2DotOp::S => "sdot",
                Sme2DotOp::U => "udot",
                Sme2DotOp::SU => "sudot",
                Sme2DotOp::US => "usdot",
                Sme2DotOp::F | Sme2DotOp::F8 => "fdot",
                Sme2DotOp::Bf => "bfdot",
            };
            let dt = dest.suffix();
            let st = src.suffix();
            write!(out, "{name} za.{dt}[w{rv}, {off}, vgx{nreg}], ")?;
            write_sme2_group(out, zn, nreg, st)?;
            write!(out, ", ")?;
            if multi {
                write_sme2_group(out, zm, nreg, st)
            } else {
                write!(out, "z{zm}.{st}")
            }
        }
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
        } => {
            let name = match (op, vertical) {
                (Sme2DotOp::S, false) => "sdot",
                (Sme2DotOp::U, false) => "udot",
                (Sme2DotOp::SU, false) => "sudot",
                (Sme2DotOp::US, false) => "usdot",
                (Sme2DotOp::S, true) => "svdot",
                (Sme2DotOp::U, true) => "uvdot",
                (Sme2DotOp::SU, true) => "suvdot",
                (Sme2DotOp::US, true) => "usvdot",
                (Sme2DotOp::F, false) | (Sme2DotOp::F8, false) => "fdot",
                (Sme2DotOp::Bf, false) => "bfdot",
                _ => "dot",
            };
            let dt = dest.suffix();
            let st = src.suffix();
            write!(out, "{name} za.{dt}[w{rv}, {off}, vgx{nreg}], ")?;
            write_sme2_group(out, zn, nreg, st)?;
            write!(out, ", z{zm}.{st}[{index}]")
        }
        Op::Sme2Cvt {
            op,
            to,
            from,
            nreg,
            nsrc,
            zd,
            zn,
        } => {
            let name = match op {
                Sme2CvtOp::FCvt | Sme2CvtOp::FCvtWiden => "fcvt",
                Sme2CvtOp::FCvtN => "fcvtn",
                Sme2CvtOp::BfCvt => "bfcvt",
                Sme2CvtOp::BfCvtN => "bfcvtn",
                Sme2CvtOp::SqCvt => "sqcvt",
                Sme2CvtOp::UqCvt => "uqcvt",
                Sme2CvtOp::SqCvtU => "sqcvtu",
                Sme2CvtOp::SqCvtN => "sqcvtn",
                Sme2CvtOp::UqCvtN => "uqcvtn",
                Sme2CvtOp::SqCvtUN => "sqcvtun",
                Sme2CvtOp::SCvtF => "scvtf",
                Sme2CvtOp::UCvtF => "ucvtf",
                Sme2CvtOp::FCvtZs => "fcvtzs",
                Sme2CvtOp::FCvtZu => "fcvtzu",
                Sme2CvtOp::FrintA => "frinta",
                Sme2CvtOp::FrintN => "frintn",
                Sme2CvtOp::FrintP => "frintp",
                Sme2CvtOp::FrintM => "frintm",
            };
            write!(out, "{name} ")?;
            if nreg == 1 {
                write!(out, "z{zd}.{}", to.suffix())?;
            } else {
                write_sme2_group(out, zd, nreg, to.suffix())?;
            }
            write!(out, ", ")?;
            if nsrc == 1 {
                write!(out, "z{zn}.{}", from.suffix())
            } else {
                write_sme2_group(out, zn, nsrc, from.suffix())
            }
        }
        Op::Sme2Clamp {
            op,
            size,
            bf16,
            nreg,
            zd,
            zn,
            zm,
        } => {
            let name = match (op, bf16) {
                (Sme2ClampOp::SClamp, _) => "sclamp",
                (Sme2ClampOp::UClamp, _) => "uclamp",
                (Sme2ClampOp::FClamp, false) => "fclamp",
                (Sme2ClampOp::FClamp, true) => "bfclamp",
            };
            let t = if bf16 { 'h' } else { size.suffix() };
            write!(out, "{name} ")?;
            write_sme2_group(out, zd, nreg, t)?;
            write!(out, ", z{zn}.{t}, z{zm}.{t}")
        }
        Op::Sme2Permute {
            op,
            size,
            quad,
            nreg,
            zd,
            zn,
            zm,
        } => {
            let name = match op {
                Sme2PermuteOp::Zip => "zip",
                Sme2PermuteOp::Uzp => "uzp",
            };
            let t = if quad { 'q' } else { size.suffix() };
            write!(out, "{name} ")?;
            write_sme2_group(out, zd, nreg, t)?;
            if nreg == 2 {
                write!(out, ", z{zn}.{t}, z{zm}.{t}")
            } else {
                write!(out, ", ")?;
                write_sme2_group(out, zn, 4, t)
            }
        }
        Op::Sme2Bmop {
            sub,
            zad,
            pn,
            pm,
            zn,
            zm,
        } => {
            let name = if sub { "bmops" } else { "bmopa" };
            write!(out, "{name} za{zad}.s, p{pn}/m, p{pm}/m, z{zn}.s, z{zm}.s")
        }
        Op::Sme2Fvdot {
            bf16,
            rv,
            off,
            zn,
            zm,
            index,
        } => {
            let name = if bf16 { "bfvdot" } else { "fvdot" };
            let t = "h";
            write!(
                out,
                "{name} za.s[w{rv}, {off}, vgx2], {{z{zn}.{t}, z{}.{t}}}, z{zm}.{t}[{index}]",
                (u32::from(zn) + 1) % 32
            )
        }
        Op::Sme2FvdotFp8 {
            dest,
            top,
            rv,
            off,
            zn,
            zm,
            index,
        } => {
            let next = (u32::from(zn) + 1) % 32;
            if dest == SveSize::H {
                write!(
                    out,
                    "fvdot za.h[w{rv}, {off}, vgx2], {{z{zn}.b, z{next}.b}}, z{zm}.b[{index}]"
                )
            } else {
                let name = if top { "fvdott" } else { "fvdotb" };
                write!(
                    out,
                    "{name} za.s[w{rv}, {off}, vgx4], {{z{zn}.b, z{next}.b}}, z{zm}.b[{index}]"
                )
            }
        }
        Op::Sme2Rshr {
            op,
            size,
            src,
            nsrc,
            interleaved,
            shift,
            zd,
            zn,
        } => {
            let name = match (op, interleaved) {
                (Sme2RshrOp::Sq, false) => "sqrshr",
                (Sme2RshrOp::Sq, true) => "sqrshrn",
                (Sme2RshrOp::SqU, false) => "sqrshru",
                (Sme2RshrOp::SqU, true) => "sqrshrun",
                (Sme2RshrOp::Uq, false) => "uqrshr",
                (Sme2RshrOp::Uq, true) => "uqrshrn",
            };
            write!(out, "{name} z{zd}.{}, ", size.suffix())?;
            write_sme2_group(out, zn, nsrc, src.suffix())?;
            write!(out, ", #{shift}")
        }
        Op::Sme2Unpack {
            unsigned,
            size,
            nreg,
            zd,
            zn,
        } => {
            let name = if unsigned { "uunpk" } else { "sunpk" };
            let t = size.suffix();
            let tb = match size {
                SveSize::H => 'b',
                SveSize::S => 'h',
                _ => 's',
            };
            write!(out, "{name} ")?;
            write_sme2_group(out, zd, nreg, t)?;
            if nreg == 2 {
                write!(out, ", z{zn}.{tb}")
            } else {
                write!(out, ", ")?;
                write_sme2_group(out, zn, 2, tb)
            }
        }
        Op::Sme2Sel {
            pn,
            size,
            nreg,
            zd,
            zn,
            zm,
        } => {
            let t = size.suffix();
            write!(out, "sel ")?;
            write_sme2_group(out, zd, nreg, t)?;
            write!(out, ", pn{pn}, ")?;
            write_sme2_group(out, zn, nreg, t)?;
            write!(out, ", ")?;
            write_sme2_group(out, zm, nreg, t)
        }
        Op::MinMax {
            rd,
            rn,
            rm,
            imm,
            use_imm,
            op,
            is_64,
        } => {
            write!(
                out,
                "{} {}, {}, ",
                op.mnemonic(),
                xreg(rd, is_64),
                xreg(rn, is_64)
            )?;
            if use_imm {
                write!(out, "#{imm}")
            } else {
                write!(out, "{}", xreg(rm, is_64))
            }
        }
        Op::Pacga { rd, rn, rm } => write!(
            out,
            "pacga {}, {}, {}",
            xreg(rd, true),
            xreg(rn, true),
            xreg_sp(rm)
        ),
        Op::Fjcvtzs { rd, rn } => write!(out, "fjcvtzs {}, d{rn}", xreg(rd, false)),
        Op::FlagM { op } => match op {
            crate::FlagMOp::Cfinv => write!(out, "cfinv"),
            crate::FlagMOp::Axflag => write!(out, "axflag"),
            crate::FlagMOp::Xaflag => write!(out, "xaflag"),
            crate::FlagMOp::Rmif { rn, shift, mask } => {
                write!(out, "rmif {}, #{shift}, #{mask}", xreg(rn, true))
            }
            crate::FlagMOp::Setf { rn, sixteen } => write!(
                out,
                "setf{} {}",
                if sixteen { 16 } else { 8 },
                xreg(rn, false)
            ),
        },
        Op::Mops {
            kind,
            stage,
            rd,
            rs,
            rn,
        } => {
            let stage = match stage {
                crate::MopsStage::Prologue => 'p',
                crate::MopsStage::Main => 'm',
                crate::MopsStage::Epilogue => 'e',
            };
            match kind {
                crate::MopsKind::Set => {
                    write!(out, "set{stage} [x{rd}]!, x{rn}!, {}", xreg(rs, true))
                }
                crate::MopsKind::Cpy => write!(out, "cpy{stage} [x{rd}]!, [x{rs}]!, x{rn}!"),
                crate::MopsKind::CpyF => write!(out, "cpyf{stage} [x{rd}]!, [x{rs}]!, x{rn}!"),
            }
        }
        Op::SveDupm { zd, imm, size } => {
            write!(out, "dupm z{zd}.{}, #{imm:#x}", size.suffix())
        }
        Op::MsrImm { field, imm } => match field {
            crate::PstateField::Ssbs => write!(out, "msr ssbs, #{imm}"),
            crate::PstateField::Dit => write!(out, "msr dit, #{imm}"),
        },
    }
}

/// Render one SME2 multi-vector source group in the architectural spelling: an explicit
/// two-register list or a four-register range.
fn write_sme2_group(out: &mut impl fmt::Write, first: u8, nreg: u8, suffix: char) -> fmt::Result {
    let last = (u32::from(first) + u32::from(nreg) - 1) % 32;
    if nreg == 2 {
        write!(out, "{{z{first}.{suffix}, z{last}.{suffix}}}")
    } else {
        write!(out, "{{z{first}.{suffix} - z{last}.{suffix}}}")
    }
}

/// Render a comma-separated explicit Z register list (used by the strided destination
/// groups, whose registers are not consecutive).
fn write_z_list(
    out: &mut impl fmt::Write,
    first: u8,
    nreg: u8,
    stride: u8,
    suffix: char,
) -> fmt::Result {
    for r in 0..nreg {
        if r != 0 {
            write!(out, ", ")?;
        }
        write!(out, "z{}.{suffix}", first + r * stride)?;
    }
    Ok(())
}

/// Render one source operand of a multi-vector instruction: a single register or a
/// consecutive two-register group.
fn write_z_group(out: &mut impl fmt::Write, first: u8, nreg: u8, suffix: char) -> fmt::Result {
    if nreg == 2 {
        write!(out, "{{z{first}.{suffix}-z{}.{suffix}}}", first + 1)
    } else {
        write!(out, "z{first}.{suffix}")
    }
}

/// Render `za<tile><h|v>.<size>` for a ZA tile slice (without the `[Ws, off]` operand).
fn write_za_slice(
    out: &mut impl fmt::Write,
    size: SveSize,
    tile: u8,
    _off: u8,
    vertical: bool,
) -> fmt::Result {
    let suffix = size.suffix();
    let hv = if vertical { 'v' } else { 'h' };
    write!(out, "za{tile}{hv}.{suffix}")
}

/// Mask of ZA rows selected by one tile at element size `size`.
fn sme_zero_tile_mask(size: SveSize, tile: u8) -> u8 {
    let n_tiles = 1u8 << size.log2_bytes();
    let mut mask = 0u8;
    let mut k = 0u8;
    while k < 8 / n_tiles {
        mask |= 1 << ((tile + k * n_tiles) % 8);
        k += 1;
    }
    mask
}

/// Render the `{...}` operand of `ZERO` from its 8-bit tile mask.
///
/// The canonical rendering prefers a single tile when one matches, then the element size with
/// the fewest tiles, which reproduces the spellings binutils 2.42 chooses
/// (`{za}`, `{za0.h}`, `{za0.s}`, `{za0.d, za1.d}`, ...).
fn write_sme_zero_mask(out: &mut impl fmt::Write, mask: u8) -> fmt::Result {
    if mask == 0xff {
        return write!(out, "{{za}}");
    }
    let mut best_size = 0u8;
    let mut best_count = u8::MAX;
    for esz in 0..4u32 {
        let size = match esz {
            0 => SveSize::B,
            1 => SveSize::H,
            2 => SveSize::S,
            _ => SveSize::D,
        };
        let n_tiles = 1u8 << esz;
        let mut covered = 0u8;
        let mut count = 0u8;
        let mut valid = true;
        for tile in 0..n_tiles {
            let tile_mask = sme_zero_tile_mask(size, tile);
            if mask & tile_mask == tile_mask {
                covered |= tile_mask;
                count += 1;
            } else if mask & tile_mask != 0 {
                valid = false;
                break;
            }
        }
        if valid && covered == mask && count < best_count {
            best_size = esz as u8;
            best_count = count;
        }
    }
    let size = match best_size {
        0 => SveSize::B,
        1 => SveSize::H,
        2 => SveSize::S,
        _ => SveSize::D,
    };
    let n_tiles = 1u8 << best_size;
    write!(out, "{{")?;
    let mut first = true;
    for tile in 0..n_tiles {
        let tile_mask = sme_zero_tile_mask(size, tile);
        if mask & tile_mask == tile_mask && tile_mask != 0 {
            if !first {
                write!(out, ", ")?;
            }
            first = false;
            write!(out, "za{tile}.{}", size.suffix())?;
        }
    }
    write!(out, "}}")
}

/// Render an SVE prefetch operation: the named combinations or a raw `#uimm4`.
fn write_prfop(out: &mut impl fmt::Write, prfop: u8) -> fmt::Result {
    let name = match prfop {
        0 => Some("pldl1keep"),
        1 => Some("pldl1strm"),
        2 => Some("pldl2keep"),
        3 => Some("pldl2strm"),
        4 => Some("pldl3keep"),
        5 => Some("pldl3strm"),
        8 => Some("pstl1keep"),
        9 => Some("pstl1strm"),
        10 => Some("pstl2keep"),
        11 => Some("pstl2strm"),
        12 => Some("pstl3keep"),
        13 => Some("pstl3strm"),
        _ => None,
    };
    match name {
        Some(name) => write!(out, "{name}"),
        None => write!(out, "#{prfop}"),
    }
}

/// Mnemonic for an SVE floating-point binary operation.
/// The 128-bit SIMD&FP arrangement suffix for a quadword reduction destination.
fn quad_reduce_arrangement(size: SveSize) -> &'static str {
    match size {
        SveSize::B => "16b",
        SveSize::H => "8h",
        SveSize::S => "4s",
        SveSize::D => "2d",
    }
}

fn fp_binary_name(op: SveFpBinaryOp) -> &'static str {
    match op {
        SveFpBinaryOp::Add => "fadd",
        SveFpBinaryOp::Sub => "fsub",
        SveFpBinaryOp::Mul => "fmul",
        SveFpBinaryOp::Div => "fdiv",
        SveFpBinaryOp::Max => "fmax",
        SveFpBinaryOp::Min => "fmin",
        SveFpBinaryOp::MaxNm => "fmaxnm",
        SveFpBinaryOp::MinNm => "fminnm",
        SveFpBinaryOp::Abd => "fabd",
        SveFpBinaryOp::Mulx => "fmulx",
        SveFpBinaryOp::AbsMax => "famax",
        SveFpBinaryOp::AbsMin => "famin",
        SveFpBinaryOp::SubR => "fsubr",
        SveFpBinaryOp::DivR => "fdivr",
    }
}

fn cmpu_name(kind: SveCmpUKind) -> &'static str {
    match kind {
        SveCmpUKind::Hs => "cmphs",
        SveCmpUKind::Hi => "cmphi",
        SveCmpUKind::Lo => "cmplo",
        SveCmpUKind::Ls => "cmpls",
    }
}

fn sat_name(op: SveSatOp) -> &'static str {
    match op {
        SveSatOp::Sqadd => "sqadd",
        SveSatOp::Uqadd => "uqadd",
        SveSatOp::Sqsub => "sqsub",
        SveSatOp::Uqsub => "uqsub",
        SveSatOp::Subr => "subr",
    }
}

/// Mnemonic for an in-place SVE shift kind.
fn shift_name(kind: Sve2ShiftKind) -> &'static str {
    match kind {
        Sve2ShiftKind::Lsl => "lsl",
        Sve2ShiftKind::Lsr => "lsr",
        Sve2ShiftKind::Asr => "asr",
    }
}

/// Render one `INDEX` addend.
fn write_index_operand(
    out: &mut impl fmt::Write,
    operand: SveIndexOperand,
    size: SveSize,
) -> fmt::Result {
    match operand {
        SveIndexOperand::Imm(value) => write!(out, "#{value}"),
        SveIndexOperand::Reg(reg) => {
            if size == SveSize::D {
                write!(out, "x{reg}")
            } else {
                write!(out, "w{reg}")
            }
        }
    }
}

/// Render an SVE named predicate constraint.
fn write_pattern(out: &mut impl fmt::Write, pattern: SvePattern) -> fmt::Result {
    match pattern {
        SvePattern::All => write!(out, "all"),
        SvePattern::Pow2 => write!(out, "pow2"),
        SvePattern::Vl(count) => write!(out, "vl{count}"),
        SvePattern::Mul4 => write!(out, "mul4"),
        SvePattern::Mul3 => write!(out, "mul3"),
        SvePattern::Imm(count) => write!(out, "#{count}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_load_store(
    out: &mut impl fmt::Write,
    rt: u8,
    addr: MemAddr,
    size: u8,
    signed: bool,
    load: bool,
    reg64: bool,
    vector: bool,
) -> fmt::Result {
    let name = match (vector, size, signed, load) {
        (true, 16, _, _) => "ldr/str q",
        (true, 8, _, true) => "ldr d",
        (true, 8, _, false) => "str d",
        (true, 4, _, true) => "ldr s",
        (true, 4, _, false) => "str s",
        (true, 2, _, true) => "ldr h",
        (true, 2, _, false) => "str h",
        (false, 8, _, true) => "ldr",
        (false, 8, _, false) => "str",
        (false, 4, true, _) => "ldrsw",
        (false, 4, _, true) => "ldr",
        (false, 4, _, false) => "str",
        (false, 2, true, _) => "ldrsh",
        (false, 2, _, true) => "ldrh",
        (false, 2, _, false) => "strh",
        (false, 1, true, _) => "ldrsb",
        (false, 1, _, true) => "ldrb",
        (false, 1, _, false) => "strb",
        _ => "ldst",
    };
    write!(out, "{name} ")?;
    if vector {
        write!(out, "q{rt}, ")?;
    } else {
        write!(out, "{}, ", xreg(rt, reg64 || size == 8))?;
    }
    write_mem(out, addr)
}

#[allow(clippy::too_many_arguments)]
fn write_pair(
    out: &mut impl fmt::Write,
    rt: u8,
    rt2: u8,
    addr: MemAddr,
    _size: u8,
    load: bool,
    signed: bool,
    vector: bool,
) -> fmt::Result {
    let name = if vector {
        if load { "ldp" } else { "stp" }
    } else if signed {
        "ldpsw"
    } else if load {
        "ldp"
    } else {
        "stp"
    };
    write!(out, "{name} {}, {}, ", xreg(rt, true), xreg(rt2, true))?;
    write_mem(out, addr)
}

fn write_mem(out: &mut impl fmt::Write, addr: MemAddr) -> fmt::Result {
    match addr {
        MemAddr::Offset { rn, imm } => write_base_off(out, rn, imm, "", ""),
        MemAddr::PreIndex { rn, imm } => write_base_off(out, rn, imm, "!", ""),
        MemAddr::PostIndex { rn, imm } => {
            write!(out, "[{}], ", xreg_sp(rn))?;
            write_imm(out, imm)
        }
        MemAddr::Register {
            rn,
            rm,
            extend,
            shift,
        } => {
            write!(out, "[{}, {}", xreg_sp(rn), xreg(rm, true))?;
            if let Some(extend) = extend {
                write!(out, ", {}", extend_name(extend.kind))?;
                if extend.amount != 0 {
                    write!(out, " #{}", extend.amount)?;
                }
            } else if shift != 0 {
                write!(out, ", lsl #{shift}")?;
            }
            write!(out, "]")
        }
        MemAddr::Literal { imm } => write!(out, "#0x{:x}", imm),
    }
}

fn write_base_off(
    out: &mut impl fmt::Write,
    rn: u8,
    imm: i64,
    close: &str,
    _suffix: &str,
) -> fmt::Result {
    write!(out, "[{}", xreg_sp(rn))?;
    if imm != 0 {
        write!(out, ", ")?;
        write_imm(out, imm)?;
    }
    write!(out, "]{close}")
}

fn write_imm(out: &mut impl fmt::Write, imm: i64) -> fmt::Result {
    if imm < 0 {
        write!(out, "#-0x{:x}", -imm)
    } else {
        write!(out, "#0x{:x}", imm)
    }
}

fn write_shift(out: &mut impl fmt::Write, shift: Shift) -> fmt::Result {
    if shift.amount == 0 && matches!(shift.kind, ShiftType::Lsl) {
        return Ok(());
    }
    let name = match shift.kind {
        ShiftType::Lsl => "lsl",
        ShiftType::Lsr => "lsr",
        ShiftType::Asr => "asr",
        ShiftType::Ror => "ror",
    };
    write!(out, ", {name} #{}", shift.amount)
}

fn write_extend(out: &mut impl fmt::Write, extend: Extend) -> fmt::Result {
    write!(out, ", {}", extend_name(extend.kind))?;
    if extend.amount != 0 {
        write!(out, " #{}", extend.amount)?;
    }
    Ok(())
}

fn extend_name(kind: ExtendType) -> &'static str {
    match kind {
        ExtendType::Uxtb => "uxtb",
        ExtendType::Uxth => "uxth",
        ExtendType::Uxtw => "uxtw",
        ExtendType::Uxtx => "uxtx",
        ExtendType::Sxtb => "sxtb",
        ExtendType::Sxth => "sxth",
        ExtendType::Sxtw => "sxtw",
        ExtendType::Sxtx => "sxtx",
    }
}

fn write_system(out: &mut impl fmt::Write, op: SysOp) -> fmt::Result {
    match op {
        SysOp::Nop => write!(out, "nop"),
        SysOp::Hint(n) => write!(out, "hint #{n}"),
        SysOp::Yield => write!(out, "yield"),
        SysOp::Wfe => write!(out, "wfe"),
        SysOp::Wfi => write!(out, "wfi"),
        SysOp::Sev => write!(out, "sev"),
        SysOp::Sevl => write!(out, "sevl"),
        SysOp::Dmb(domain) => write!(out, "dmb {}", barrier_name(domain)),
        SysOp::Dsb(domain) => write!(out, "dsb {}", barrier_name(domain)),
        SysOp::Isb => write!(out, "isb"),
        SysOp::Clrex => write!(out, "clrex"),
        SysOp::Mrs { rt, reg } => write!(out, "mrs {}, {}", xreg(rt, true), sysreg_name(reg)),
        SysOp::Msr { rt, reg } => write!(out, "msr {}, {}", sysreg_name(reg), xreg(rt, true)),
        SysOp::Svc(imm) => write!(out, "svc #{imm}"),
        SysOp::Hvc(imm) => write!(out, "hvc #{imm}"),
        SysOp::Smc(imm) => write!(out, "smc #{imm}"),
        SysOp::Brk(imm) => write!(out, "brk #{imm}"),
        SysOp::Hlt(imm) => write!(out, "hlt #{imm}"),
        SysOp::Cache { rt, op } => {
            let name = match op {
                CacheOp::IcIvau => "ic ivau",
                CacheOp::DcZva => "dc zva",
                CacheOp::DcIvac => "dc ivac",
                CacheOp::DcCivac => "dc civac",
                CacheOp::DcCisw => "dc cisw",
                CacheOp::DcCvac => "dc cvac",
                CacheOp::DcCsw => "dc csw",
                CacheOp::DcCvau => "dc cvau",
                CacheOp::DcIsw => "dc isw",
                CacheOp::IcIallu => "ic iallu",
                CacheOp::IcIalluis => "ic ialluis",
                CacheOp::IcIvalu => "ic ivau",
                CacheOp::TlbiVmalle1is => "tlbi vmalle1is",
                CacheOp::TlbiVae1is => "tlbi vae1is",
                CacheOp::TlbiAside1is => "tlbi aside1is",
                CacheOp::AtS1e1r => "at s1e1r",
                CacheOp::AtS1e1w => "at s1e1w",
                CacheOp::Unknown => "sys",
            };
            write!(out, "{name}, {}", xreg(rt, true))
        }
    }
}

fn barrier_name(domain: BarrierDomain) -> &'static str {
    match domain {
        BarrierDomain::Osh => "osh",
        BarrierDomain::OshSt => "oshst",
        BarrierDomain::OshLd => "oshld",
        BarrierDomain::Nsh => "nsh",
        BarrierDomain::NshSt => "nshst",
        BarrierDomain::NshLd => "nshld",
        BarrierDomain::Ish => "ish",
        BarrierDomain::IshSt => "ishst",
        BarrierDomain::IshLd => "ishld",
        BarrierDomain::Syt => "sy",
        BarrierDomain::St => "st",
        BarrierDomain::Ld => "ld",
    }
}

fn sysreg_name(reg: SysReg) -> &'static str {
    match reg {
        SysReg::NZCV => "nzcv",
        SysReg::DAIF => "daif",
        SysReg::FPCR => "fpcr",
        SysReg::FPSR => "fpsr",
        SysReg::TPIDR_EL0 => "tpidr_el0",
        SysReg::TPIDRRO_EL0 => "tpidrro_el0",
        SysReg::CNTFRQ_EL0 => "cntfrq_el0",
        SysReg::CNTVCT_EL0 => "cntvct_el0",
        SysReg::CNTPCT_EL0 => "cntpct_el0",
        SysReg::MIDR_EL1 => "midr_el1",
        SysReg::MPIDR_EL1 => "mpidr_el1",
        SysReg::CTR_EL0 => "ctr_el0",
        SysReg::DCZID_EL0 => "dczid_el0",
        SysReg::CURRENT_EL => "currentel",
        SysReg::SPSEL => "spsel",
        SysReg::SCTLR_EL1 => "sctlr_el1",
        SysReg::TTBR0_EL1 => "ttbr0_el1",
        SysReg::TCR_EL1 => "tcr_el1",
        SysReg::ZCR_EL1 => "zcr_el1",
        SysReg::SMCR_EL1 => "smcr_el1",
        SysReg::SMCR_EL2 => "smcr_el2",
        SysReg::SMCR_EL3 => "smcr_el3",
        SysReg::SVCR => "svcr",
        SysReg::ID_AA64SMFR0_EL1 => "id_aa64smfr0_el1",
        SysReg::ID_AA64PFR1_EL1 => "id_aa64pfr1_el1",
        _ => "sysreg",
    }
}

fn cond_name(cond: Cond) -> &'static str {
    match cond {
        Cond::Eq => "eq",
        Cond::Ne => "ne",
        Cond::Cs => "cs",
        Cond::Cc => "cc",
        Cond::Mi => "mi",
        Cond::Pl => "pl",
        Cond::Vs => "vs",
        Cond::Vc => "vc",
        Cond::Hi => "hi",
        Cond::Ls => "ls",
        Cond::Ge => "ge",
        Cond::Lt => "lt",
        Cond::Gt => "gt",
        Cond::Le => "le",
        Cond::Al => "al",
        Cond::Nv => "nv",
    }
}

/// Expand an Arm 8-bit floating-point immediate into its architectural value.
/// Exact binary16 to binary64 conversion for printing immediates (disasm has no softfloat
/// dependency).
fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = u64::from(bits & 0x8000) << 48;
    let exp = u64::from((bits >> 10) & 0x1f);
    let frac = u64::from(bits & 0x3ff);
    let magnitude = if exp == 0 {
        if frac == 0 {
            0
        } else {
            let msb = 63 - frac.leading_zeros() as u64;
            let biased = 1023 + msb - 24;
            (biased << 52) | ((frac << (52 - msb)) & 0x000f_ffff_ffff_ffff)
        }
    } else if exp == 0x1f {
        0x7ff0_0000_0000_0000 | (frac << 42)
    } else {
        ((exp + 1023 - 15) << 52) | (frac << 42)
    };
    f64::from_bits(sign | magnitude)
}

fn fp_imm_value(imm8: u8, size: SveSize) -> f64 {
    let sign = u64::from((imm8 >> 7) & 1);
    let b = u64::from((imm8 >> 6) & 1);
    // VFPExpandImm: sign : NOT(b) : Replicate(b, expbits-3) : imm8<5:4> : imm8<3:0> : zeros.
    let two = u64::from((imm8 >> 4) & 3);
    let low = u64::from(imm8 & 0xf);
    match size {
        SveSize::D => {
            let exp = ((b ^ 1) << 10) | (if b != 0 { 0xffu64 << 2 } else { 0 }) | two;
            f64::from_bits((sign << 63) | (exp << 52) | (low << 48))
        }
        SveSize::H => {
            let exp = ((b ^ 1) << 4) | (if b != 0 { 3u64 << 2 } else { 0 }) | two;
            let bits = ((sign << 15) | (exp << 10) | (low << 6)) as u16;
            f16_bits_to_f64(bits)
        }
        _ => {
            let exp = ((b ^ 1) << 7) | (if b != 0 { 0x1fu64 << 2 } else { 0 }) | two;
            f32::from_bits(((sign << 31) | (exp << 23) | (low << 19)) as u32) as f64
        }
    }
}

fn xreg(r: u8, is_64: bool) -> Xreg {
    Xreg {
        r,
        is_64,
        sp: false,
    }
}

fn sp_or_zr(r: u8, is_64: bool, allow_sp: bool) -> Xreg {
    Xreg {
        r,
        is_64,
        sp: allow_sp,
    }
}

fn xreg_sp(r: u8) -> Xreg {
    Xreg {
        r,
        is_64: true,
        sp: true,
    }
}

fn wreg(r: u8, _is_64: bool) -> Xreg {
    Xreg {
        r,
        is_64: false,
        sp: false,
    }
}

fn freg(r: u8, is_double: bool) -> Freg {
    Freg { r, is_double }
}

struct Xreg {
    r: u8,
    is_64: bool,
    sp: bool,
}

impl fmt::Display for Xreg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.r == 31 {
            if self.sp {
                f.write_str("sp")
            } else if self.is_64 {
                f.write_str("xzr")
            } else {
                f.write_str("wzr")
            }
        } else {
            write!(f, "{}{}", if self.is_64 { 'x' } else { 'w' }, self.r)
        }
    }
}

struct Freg {
    r: u8,
    is_double: bool,
}

impl fmt::Display for Freg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", if self.is_double { 'd' } else { 's' }, self.r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Persona;
    extern crate std;
    use std::string::String;

    #[test]
    fn renders_sve_aes_and_aes2_forms() {
        assert_eq!(render(0x4522_e020), "aese z0.b, z0.b, z1.b");
        assert_eq!(render(0x4522_e420), "aesd z0.b, z0.b, z1.b");
        assert_eq!(render(0x4523_f840), "pmull {z0.q-z1.q}, z2.d, z3.d");
        assert_eq!(render(0x4528_fcc4), "pmlal {z4.q-z5.q}, z6.d, z8.d");
        assert_eq!(
            render(0x4522_e840),
            "aese {z0.b-z1.b}, {z0.b-z1.b}, z2.q[0]"
        );
        assert_eq!(
            render(0x453f_eca4),
            "aesdimc {z4.b-z7.b}, {z4.b-z7.b}, z5.q[3]"
        );
    }
    #[test]
    fn renders_sve_bfmlal_forms() {
        assert_eq!(render(0x64e2_8020), "bfmlalb z0.s, z1.h, z2.h");
        assert_eq!(render(0x64e2_8420), "bfmlalt z0.s, z1.h, z2.h");
        assert_eq!(render(0x64e2_4820), "bfmlalb z0.s, z1.h, z2.h[1]");
    }

    #[test]
    fn renders_sve_fp8_converts() {
        assert_eq!(render(0x6508_3020), "f1cvt z0.h, z1.b");
        assert_eq!(render(0x6508_3420), "f2cvt z0.h, z1.b");
        assert_eq!(render(0x6508_3820), "bf1cvt z0.h, z1.b");
        assert_eq!(render(0x6508_3c20), "bf2cvt z0.h, z1.b");
        assert_eq!(render(0x650a_3040), "fcvtn z0.b, {z2.h-z3.h}");
        assert_eq!(render(0x650a_3840), "bfcvtn z0.b, {z2.h-z3.h}");
        assert_eq!(render(0x650a_3c40), "fcvtnt z0.b, {z2.s-z3.s}");
        assert_eq!(render(0x6422_8420), "fdot z0.h, z1.b, z2.b");
        assert_eq!(render(0x642a_4c20), "fdot z0.h, z1.b, z2.b[3]");
    }
    #[test]
    fn sve_unpredicated_logical_encoding_audit() {
        // One representative of every form of the FEAT_SVE unpredicated bitwise logical group.
        // The words were produced with binutils 2.42 (-march=armv8-a+sve) and cross-checked
        // against qemu 8.2.2 and LLVM 18.1.3; the group has no element size, so the assembler
        // canonicalises every spelling to the plain .D form.
        let table: &[(u32, &str)] = &[
            (0x0420_3000, "and z0.d, z0.d, z0.d"),
            (0x0422_3020, "and z0.d, z1.d, z2.d"),
            (0x0462_3020, "orr z0.d, z1.d, z2.d"),
            (0x0461_3020, "mov z0.d, z1.d"),
            (0x04a2_3020, "eor z0.d, z1.d, z2.d"),
            (0x04e2_3020, "bic z0.d, z1.d, z2.d"),
            (0x04ff_33ff, "bic z31.d, z31.d, z31.d"),
            // AND/ORR/EOR immediate, with the .B/.H/.S/.D patterns the field can produce.
            (0x0582_00e0, "and z0.d, z0.d, #0xff"),
            (0x0502_00e0, "orr z0.d, z0.d, #0xff"),
            (0x0542_00e0, "eor z0.d, z0.d, #0xff"),
            (0x0580_0780, "and z0.b, z0.b, #0x55"),
            (0x0580_04e0, "and z0.h, z0.h, #0xff"),
            (0x0580_00e0, "and z0.s, z0.s, #0xff"),
            (0x0580_44e0, "and z0.h, z0.h, #0xff00"),
            (0x0580_01e0, "and z0.s, z0.s, #0xffff"),
            (0x0583_ffc0, "and z0.d, z0.d, #0xfffffffffffffffe"),
            (0x0582_00ff, "and z31.d, z31.d, #0xff"),
            // The assembler's ORN/EON spellings are ORR/EOR with the inverted immediate.
            (0x0503_c6e0, "orr z0.d, z0.d, #0xffffffffffffff00"),
            (0x0543_c6e0, "eor z0.d, z0.d, #0xffffffffffffff00"),
        ];
        for &(word, text) in table {
            assert_eq!(render(word), text, "{word:#010x}");
        }
        // SVE CMPNE and the FEAT_SVE2 SDIV/UDIV forms the fuzzer found unallocated.
        assert_eq!(render(0x249f_ae16), "cmpne p6.s, p3/z, z16.s, z31.s");
        assert_eq!(render(0x0494_16a5), "sdiv z5.s, p5/m, z5.s, z21.s");
        assert_eq!(render(0x0495_07ca), "udiv z10.s, p1/m, z10.s, z30.s");
        assert_eq!(render(0x04d4_0020), "sdiv z0.d, p0/m, z0.d, z1.d");
        assert_eq!(render(0x04d5_0020), "udiv z0.d, p0/m, z0.d, z1.d");
        // The SVE2.1 quadword reductions keep their own operations even though they share the
        // 0x0400_2000 key; bit 21 is the separator and is now part of both masks.
        assert_eq!(render(0x0405_2020), "addqv v0.16b, p0, z1.b");
        assert_eq!(render(0x041e_2020), "andqv v0.16b, p0, z1.b");
        assert_eq!(render(0x0400_2020), "saddv d0, p0, z1.b");
    }

    #[test]
    fn sve2p2_fp8_aes2_bf16_full_surface_encoding_audit() {
        // One representative of every FEAT_SVE2p2/FP8/AES2/BF16 form added by this
        // wave. The words are derived from the Arm ARM 2025-12 encoding diagrams;
        // LLVM 18.1.3 supplies the FP8/BF16/vector-AES words, while the SVE2.2 and
        // AES2 multi-vector words have no assembler that accepts them.
        let table: &[(u32, &str)] = &[
            // FRINT32Z/FRINT32X/FRINT64Z/FRINT64X, merging and zeroing, S and D.
            (0x6510_a020, "frint32z"),
            (0x6511_a020, "frint32x"),
            (0x6514_a020, "frint64z"),
            (0x6515_a020, "frint64x"),
            (0x6512_a020, "frint32z"),
            (0x6513_a020, "frint32x"),
            (0x6516_a020, "frint64z"),
            (0x6517_a020, "frint64x"),
            (0x641c_8020, "frint32z"),
            (0x641c_a020, "frint32x"),
            (0x641d_8020, "frint64z"),
            (0x641d_a020, "frint64x"),
            (0x641c_c020, "frint32z"),
            (0x641c_e020, "frint32x"),
            (0x641d_c020, "frint64z"),
            (0x641d_e020, "frint64x"),
            // COMPACT .B/.H, FIRSTP/LASTP, REVD /Z.
            (0x0521_8020, "compact"),
            (0x0561_8020, "compact"),
            (0x2521_8020, "firstp"),
            (0x2561_8020, "firstp"),
            (0x25a1_8020, "firstp"),
            (0x25e1_8020, "firstp"),
            (0x2522_8020, "lastp"),
            (0x2562_8020, "lastp"),
            (0x25a2_8020, "lastp"),
            (0x25e2_8020, "lastp"),
            (0x052e_a020, "revd"),
            // FP8 conversions and the 2-way dot product.
            (0x6508_3020, "f1cvt"),
            (0x6508_3420, "f2cvt"),
            (0x6508_3820, "bf1cvt"),
            (0x6508_3c20, "bf2cvt"),
            (0x650a_3040, "fcvtn"),
            (0x650a_3840, "bfcvtn"),
            (0x650a_3c40, "fcvtnt"),
            (0x6422_8420, "fdot"),
            (0x642a_4c20, "fdot"),
            // FEAT_SVE_AES / AES2 vector and multi-vector rounds, and PMULL/PMLAL.
            (0x4522_e020, "aese"),
            (0x4522_e420, "aesd"),
            (0x4522_e840, "aese"),
            (0x4522_ec40, "aesd"),
            (0x4523_e840, "aesemc"),
            (0x4523_ec40, "aesdimc"),
            (0x4526_e880, "aese"),
            (0x4526_ec80, "aesd"),
            (0x4527_e880, "aesemc"),
            (0x4527_ec80, "aesdimc"),
            (0x4523_f840, "pmull"),
            (0x4523_fc44, "pmlal"),
            // FEAT_BF16 BFMLALB/T, vector and indexed.
            (0x64e2_8020, "bfmlalb"),
            (0x64e2_8420, "bfmlalt"),
            (0x64e2_4820, "bfmlalb"),
            (0x64ea_4c20, "bfmlalt"),
            // FEAT_SVE2p2 integer and bitwise unary zeroing forms.
            (0x0486_ad25, "abs"),
            (0x0487_ad25, "neg"),
            (0x0488_ad25, "cls"),
            (0x0489_ad25, "clz"),
            (0x048a_ad25, "cnt"),
            (0x048b_ad25, "cnot"),
            (0x048e_ad25, "not"),
            (0x448a_ad25, "sqabs"),
            (0x448b_ad25, "sqneg"),
            (0x4482_ad25, "urecpe"),
            (0x4483_ad25, "ursqrte"),
            (0x05a4_a025, "revb"),
            (0x05e5_a025, "revh"),
            (0x05e6_a025, "revw"),
            (0x05a7_a025, "rbit"),
            // FEAT_SVE2p2 floating-point unary zeroing forms.
            (0x048c_ad25, "fabs"),
            (0x048d_ad25, "fneg"),
            (0x6498_8d25, "frintn"),
            (0x6498_ad25, "frintp"),
            (0x6498_cd25, "frintm"),
            (0x6498_ed25, "frintz"),
            (0x6499_8d25, "frinta"),
            (0x6499_cd25, "frintx"),
            (0x6499_ed25, "frinti"),
            (0x649a_8125, "fcvt"),
            (0x649a_a125, "fcvt"),
            (0x645d_8125, "scvtf"),
            (0x64dc_a125, "ucvtf"),
            // FEAT_SVE FSCALE in all three element widths.
            (0x6549_8d25, "fscale"),
            (0x6589_8d25, "fscale"),
            (0x65c9_8d25, "fscale"),
            // FEAT_FP8DOT4 and FEAT_FP8FMA.
            (0x6462_8420, "fdot"),
            (0x6472_4420, "fdot"),
            (0x64a2_8820, "fmlalb"),
            (0x64a2_9820, "fmlalt"),
            (0x6422_5c20, "fmlalb"),
            (0x64a2_5c20, "fmlalt"),
            (0x6422_8820, "fmlallbb"),
            (0x6422_9820, "fmlallbt"),
            (0x6422_a820, "fmlalltb"),
            (0x6422_b820, "fmlalltt"),
            // The indexed FMLALL variants select a different first-source container byte
            // and carry a 4-bit second-source index; all four opcodes and both FMLAL
            // variants are pinned.
            (0x642a_5420, "fmlalb"),
            (0x64aa_5420, "fmlalt"),
            (0x643a_cc20, "fmlallbb"),
            (0x647a_cc20, "fmlallbt"),
            (0x64ba_cc20, "fmlalltb"),
            (0x64fa_cc20, "fmlalltt"),
            // SVE2.2 FRECPX/FCVTX/FCVTXNT/FLOGB zeroing and EXPAND; SVE2.3 LUTI6.
            (0x654c_a020, "frecpx"),
            (0x645b_8020, "frecpx"),
            (0x641a_c020, "fcvtx"),
            (0x6402_a020, "fcvtxnt"),
            (0x641e_a020, "flogb"),
            (0x0531_8020, "expand"),
            (0x4524_ac40, "luti6"),
            (0x45e5_ac40, "luti6"),
            // FEAT_FP8 FCVTNB.
            (0x650a_3440, "fcvtnb"),
        ];
        assert!(table.len() >= 108, "audit covers the whole new surface");
        for &(word, mnemonic) in table {
            let text = render(word);
            assert_eq!(
                text.split_whitespace().next().unwrap_or(""),
                mnemonic,
                "audit word {word:#010x}: {text}"
            );
        }
    }
    #[test]
    fn renders_sve2p2_forms() {
        assert_eq!(render(0x6510_a020), "frint32z z0.s, p0/m, z1.s");
        assert_eq!(render(0x6511_a020), "frint32x z0.s, p0/m, z1.s");
        assert_eq!(render(0x6514_a020), "frint64z z0.s, p0/m, z1.s");
        assert_eq!(render(0x6515_a020), "frint64x z0.s, p0/m, z1.s");
        assert_eq!(render(0x641c_8020), "frint32z z0.s, p0/z, z1.s");
        assert_eq!(render(0x641c_a020), "frint32x z0.s, p0/z, z1.s");
        assert_eq!(render(0x641d_8020), "frint64z z0.s, p0/z, z1.s");
        assert_eq!(render(0x641d_a020), "frint64x z0.s, p0/z, z1.s");
        assert_eq!(render(0x2521_8020), "firstp x0, p0, p1.b");
        assert_eq!(render(0x2522_8020), "lastp x0, p0, p1.b");
        assert_eq!(render(0x0521_8d25), "compact z5.b, p3, z9.b");
        assert_eq!(render(0x0561_8d25), "compact z5.h, p3, z9.h");
        assert_eq!(render(0x052e_8020), "revd z0.q, p0/m, z1.q");
        assert_eq!(render(0x052e_a020), "revd z0.q, p0/z, z1.q");
        assert_eq!(render(0x0531_8020), "expand z0.b, p0, z1.b");
        assert_eq!(render(0x0571_8462), "expand z2.h, p1, z3.h");
        assert_eq!(render(0x05b1_88a4), "expand z4.s, p2, z5.s");
        assert_eq!(render(0x05f1_8ce6), "expand z6.d, p3, z7.d");
        assert_eq!(render(0x4524_ac40), "luti6 z0.b, {z2.b, z3.b}, z4");
        assert_eq!(render(0x45e5_ac40), "luti6 z0.h, {z2.h, z3.h}, z5[1]");
        assert_eq!(render(0x654c_a020), "frecpx z0.h, p0/m, z1.h");
        assert_eq!(render(0x645b_8020), "frecpx z0.h, p0/z, z1.h");
        assert_eq!(render(0x641a_c020), "fcvtx z0.s, p0/z, z1.d");
        assert_eq!(render(0x6402_a020), "fcvtxnt z0.s, p0/z, z1.d");
        assert_eq!(render(0x641e_a020), "flogb z0.h, p0/z, z1.h");
        assert_eq!(render(0x650a_3440), "fcvtnb z0.b, {z2.s-z3.s}");
    }
    #[test]
    fn renders_sve2p2_zeroing_forms_and_fp8_mla() {
        assert_eq!(render(0x0486_ad25), "abs z5.s, p3/z, z9.s");
        assert_eq!(render(0x0488_ad25), "cls z5.s, p3/z, z9.s");
        assert_eq!(render(0x048a_ad25), "cnt z5.s, p3/z, z9.s");
        assert_eq!(render(0x05a4_a025), "revb z5.s, p0/z, z1.s");
        assert_eq!(render(0x05a7_a025), "rbit z5.s, p0/z, z1.s");
        assert_eq!(render(0x048c_ad25), "fabs z5.s, p3/z, z9.s");
        assert_eq!(render(0x6498_8d25), "frintn z5.s, p3/z, z9.s");
        assert_eq!(render(0x649a_8125), "fcvt z5.h, p0/z, z9.s");
        assert_eq!(render(0x645d_8125), "scvtf z5.h, p0/z, z9.s");
        assert_eq!(render(0x64dc_a125), "ucvtf z5.d, p0/z, z9.s");
        assert_eq!(render(0x6589_8d25), "fscale z5.s, p3/m, z5.s, z9.s");
        // SVE2.2 zeroing sign/zero extends and the remaining /Z conversions.
        assert_eq!(render(0x0440_a8c5), "sxtb z5.h, p2/z, z6.h");
        assert_eq!(render(0x0441_a8c5), "uxtb z5.h, p2/z, z6.h");
        assert_eq!(render(0x0482_a8c5), "sxth z5.s, p2/z, z6.s");
        assert_eq!(render(0x04c4_a8c5), "sxtw z5.d, p2/z, z6.d");
        assert_eq!(render(0x04c5_a8c5), "uxtw z5.d, p2/z, z6.d");
        assert_eq!(render(0x645b_a020), "fsqrt z0.h, p0/z, z1.h");
        assert_eq!(render(0x649a_c020), "bfcvt z0.h, p0/z, z1.s");
        assert_eq!(render(0x645e_c020), "fcvtzs z0.h, p0/z, z1.h");
        assert_eq!(render(0x645e_e020), "fcvtzu z0.h, p0/z, z1.h");
        assert_eq!(render(0x64de_8020), "fcvtzs z0.s, p0/z, z1.d");
        assert_eq!(render(0x64de_a020), "fcvtzu z0.s, p0/z, z1.d");
        assert_eq!(render(0x6480_a020), "fcvtnt z0.h, p0/z, z1.s");
        assert_eq!(render(0x6481_a020), "fcvtlt z0.s, p0/z, z1.h");
        assert_eq!(render(0x6482_a020), "bfcvtnt z0.h, p0/z, z1.s");
        // FEAT_SVE_B16B16 non-widening arithmetic.
        assert_eq!(render(0x6500_8020), "bfadd z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x6501_8062), "bfsub z2.h, p0/m, z2.h, z3.h");
        assert_eq!(render(0x6502_8020), "bfmul z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x6506_8020), "bfmax z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x6507_8020), "bfmin z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x6504_8020), "bfmaxnm z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x6505_8020), "bfminnm z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x6522_0020), "bfmla z0.h, p0/m, z1.h, z2.h");
        assert_eq!(render(0x6522_2020), "bfmls z0.h, p0/m, z1.h, z2.h");
        assert_eq!(render(0x6462_8420), "fdot z0.s, z1.b, z2.b");
        assert_eq!(render(0x6422_8820), "fmlallbb z0.s, z1.b, z2.b");
        assert_eq!(render(0x64fa_cc20), "fmlalltt z0.s, z1.b, z2.b[15]");
    }
    fn render(word: u32) -> String {
        let inst = crate::decode(word, 0x4000, &Persona::baseline());
        let mut s = String::new();
        write_inst(&inst, &mut s).unwrap();
        s
    }

    #[test]
    fn renders_common_instructions() {
        assert_eq!(render(0xd503201f), "nop");
        assert_eq!(render(0xd65f03c0), "ret x30");
        assert_eq!(render(0xd4000001), "svc #0");
        assert_eq!(render(0xaa0003e1), "orr x1, xzr, x0");
        assert_eq!(render(0x91000442), "add x2, x2, #1");
        assert_eq!(render(0xf94013f5), "ldr x21, [sp, #0x20]");
        assert_eq!(render(0xa9bd7bfd), "stp x29, x30, [sp, #-0x30]!");
        assert_eq!(render(0xa8c37bfd), "ldp x29, x30, [sp], #0x30");
        assert_eq!(render(0x9b227c02), "smull x2, w0, w2");
        assert_eq!(render(0x9b271021), "smaddl x1, w1, w7, x4");
        assert_eq!(render(0x9b269ca3), "smsubl x3, w5, w6, x7");
        assert_eq!(render(0x9bab7d49), "umull x9, w10, w11");
        assert_eq!(render(0x9bae3dac), "umaddl x12, w13, w14, x15");
        assert_eq!(render(0x9bb2ce30), "umsubl x16, w17, w18, x19");
        assert_eq!(render(0x9b26fca3), "smsubl x3, w5, w6, xzr");
    }

    #[test]
    fn renders_crypto_extensions() {
        // Same spellings as aarch64-linux-gnu-objdump 2.42.
        assert_eq!(render(0x4e284820), "aese v0.16b, v1.16b");
        assert_eq!(render(0x4e285862), "aesd v2.16b, v3.16b");
        assert_eq!(render(0x4e2868a4), "aesmc v4.16b, v5.16b");
        assert_eq!(render(0x4e2878e6), "aesimc v6.16b, v7.16b");
        assert_eq!(render(0x0ee2e020), "pmull v0.1q, v1.1d, v2.1d");
        assert_eq!(render(0x4ee5e083), "pmull2 v3.1q, v4.2d, v5.2d");
        assert_eq!(render(0x0e28e0e6), "pmull v6.8h, v7.8b, v8.8b");
        assert_eq!(render(0x4e2be149), "pmull2 v9.8h, v10.16b, v11.16b");
        assert_eq!(render(0x5e020020), "sha1c q0, s1, v2.4s");
        assert_eq!(render(0x5e051083), "sha1p q3, s4, v5.4s");
        assert_eq!(render(0x5e0820e6), "sha1m q6, s7, v8.4s");
        assert_eq!(render(0x5e0b3149), "sha1su0 v9.4s, v10.4s, v11.4s");
        assert_eq!(render(0x5e2809ac), "sha1h s12, s13");
        assert_eq!(render(0x5e2819ee), "sha1su1 v14.4s, v15.4s");
        assert_eq!(render(0x5e124230), "sha256h q16, q17, v18.4s");
        assert_eq!(render(0x5e155293), "sha256h2 q19, q20, v21.4s");
        assert_eq!(render(0x5e282af6), "sha256su0 v22.4s, v23.4s");
        assert_eq!(render(0x5e1a6338), "sha256su1 v24.4s, v25.4s, v26.4s");
        // The unsupported crypto extensions fall back to a raw word, never a mis-decoded NEON op.
        assert_eq!(render(0xce7d839b), ".word 0xce7d839b");
        assert_eq!(render(0xce6b8d49), ".word 0xce6b8d49");
    }

    #[test]
    fn renders_sve_subset() {
        assert_eq!(render(0x0400_0020), "add z0.b, p0/m, z0.b, z1.b");
        assert_eq!(render(0x04a1_0000), "add z0.s, z0.s, z1.s");
        assert_eq!(render(0x043d_40a0), "index z0.b, #5, #-3");
        assert_eq!(render(0x0422_4c21), "index z1.b, w1, w2");
        assert_eq!(render(0x047e_4462), "index z2.h, w3, #-2");
        assert_eq!(render(0x04a4_4863), "index z3.s, #3, w4");
        assert_eq!(render(0x04e1_4004), "index z4.d, #0, #1");
        assert_eq!(render(0x04f1_c3e5), "incd z5.d, all, mul #2");
        assert_eq!(render(0x04f0_c3e3), "incd z3.d");
        assert_eq!(render(0x04b0_c406), "decw z6.s, pow2");
        assert_eq!(render(0x0472_c007), "inch z7.h, pow2, mul #3");
        assert_eq!(render(0x04e9_04a0), "sub z0.d, z5.d, z9.d");
        assert_eq!(render(0x04c0_0ce6), "add z6.d, p3/m, z6.d, z7.d");
        assert_eq!(render(0x0401_0128), "sub z8.b, p0/m, z8.b, z9.b");
        assert_eq!(render(0x04da_0020), "and z0.d, p0/m, z0.d, z1.d");
        assert_eq!(render(0x0418_0462), "orr z2.b, p1/m, z2.b, z3.b");
        assert_eq!(render(0x0459_08a4), "eor z4.h, p2/m, z4.h, z5.h");
        assert_eq!(render(0x0520_c020), "mov z0.b, p0/m, z1.b");
        assert_eq!(render(0x0520_e020), "mov z0.b, p8/m, z1.b");
        assert_eq!(render(0x0420_bc20), "movprfx z0, z1");
        assert_eq!(render(0x04d0_2d25), "movprfx z5.d, p3/z, z9.d");
        assert_eq!(render(0x0411_2020), "movprfx z0.b, p0/m, z1.b");
        assert_eq!(render(0x2520_e020), ".word 0x2520e020");
        assert_eq!(render(0x0520_3820), "dup z0.b, w1");
        assert_eq!(render(0x05e0_38e6), "dup z6.d, x7");
        assert_eq!(render(0x041a_a020), "cnt z0.b, p0/m, z1.b");
        assert_eq!(render(0x0420_e3e0), "cntb x0, all");
        assert_eq!(render(0x04e2_e3e6), "cntd x6, all, mul #3");
        assert_eq!(render(0x0430_e7e4), "decb x4, all");
        assert_eq!(render(0x2520_c020), "add z0.b, z0.b, #1");
        assert_eq!(render(0x25e0_e020), "add z0.d, z0.d, #256");
        assert_eq!(render(0x2521_1400), "whilelt p0.b, x0, x1");
        assert_eq!(render(0x2563_1441), "whilelt p1.h, x2, x3");
        assert_eq!(render(0x25a3_0c41), "whilelo p1.s, w2, w3");
        assert_eq!(render(0x2550_c020), "ptest p0, p1.b");
        assert_eq!(render(0x2519_f000), "rdffr p0.b");
        assert_eq!(render(0x2518_f0e9), "rdffr p9.b, p7/z");
        assert_eq!(render(0x2528_9120), "wrffr p9.b");
        assert_eq!(render(0x252c_9000), "setffr");
        assert_eq!(render(0x2518_e3e0), "ptrue p0.b, all");
        assert_eq!(render(0x25d8_e047), "ptrue p7.d, vl2");
        assert_eq!(render(0x2518_e403), "pfalse p3.b");
        assert_eq!(render(0xa400_a020), "ld1b {z0.b}, p0/z, [x1]");
        assert_eq!(render(0xa40f_a024), "ld1b {z4.b}, p0/z, [x1, #-1, mul vl]");
        assert_eq!(render(0xa403_4122), "ld1b {z2.b}, p0/z, [x9, x3]");
        assert_eq!(render(0xa4a3_4120), "ld1h {z0.h}, p0/z, [x9, x3, lsl #1]");
        assert_eq!(render(0xa460_ad25), "ld1b {z5.d}, p3/z, [x9]");
        assert_eq!(render(0xe5e3_4120), "st1d {z0.d}, p0, [x9, x3, lsl #3]");
    }

    #[test]
    fn renders_sve2_subset() {
        assert_eq!(render(0x0488_1523), "smax z3.s, p5/m, z3.s, z9.s");
        assert_eq!(render(0x04ca_1523), "smin z3.d, p5/m, z3.d, z9.d");
        assert_eq!(render(0x0449_1523), "umax z3.h, p5/m, z3.h, z9.h");
        assert_eq!(render(0x040b_1523), "umin z3.b, p5/m, z3.b, z9.b");
        assert_eq!(render(0x0490_1523), "mul z3.s, p5/m, z3.s, z9.s");
        assert_eq!(render(0x040c_1523), "sabd z3.b, p5/m, z3.b, z9.b");
        assert_eq!(render(0x044d_1523), "uabd z3.h, p5/m, z3.h, z9.h");
        assert_eq!(render(0x4414_9523), "srhadd z3.b, p5/m, z3.b, z9.b");
        assert_eq!(render(0x4498_8a93), "sqadd z19.s, p2/m, z19.s, z20.s");
        assert_eq!(render(0x44d9_8ed5), "uqadd z21.d, p3/m, z21.d, z22.d");
        assert_eq!(render(0x0496_a149), "abs z9.s, p0/m, z10.s");
        assert_eq!(render(0x04d7_a58b), "neg z11.d, p1/m, z12.d");
        assert_eq!(render(0x0443_94e3), "lsl z3.s, p5/m, z3.s, #7");
        assert_eq!(render(0x0400_95e3), "asr z3.b, p5/m, z3.b, #1");
        assert_eq!(render(0x0401_95e3), "lsr z3.b, p5/m, z3.b, #1");
        assert_eq!(render(0x04a5_9fde), "lsl z30.d, z30.d, #5");
        assert_eq!(render(0x042e_97ff), "lsr z31.b, z31.b, #2");
        assert_eq!(render(0x047a_9000), "asr z0.s, z0.s, #6");
        assert_eq!(render(0x450c_f39c), "sri z28.b, z28.b, #4");
        assert_eq!(render(0x4547_f7bd), "sli z29.s, z29.s, #7");
        assert_eq!(render(0x441a_8020), "sqsub z0.b, p0/m, z0.b, z1.b");
        assert_eq!(render(0x44db_9d07), "uqsub z7.d, p7/m, z7.d, z8.d");
        assert_eq!(render(0x4410_8128), "shadd z8.b, p0/m, z8.b, z9.b");
        assert_eq!(render(0x44d1_9e0f), "uhadd z15.d, p7/m, z15.d, z16.d");
        assert_eq!(render(0x4408_a230), "sqabs z16.b, p0/m, z17.b");
        assert_eq!(render(0x44c9_bf17), "sqneg z23.d, p7/m, z24.d");
        assert_eq!(render(0x0425_7084), "sqdmulh z4.b, z4.b, z5.b");
        assert_eq!(render(0x04ec_756b), "sqrdmulh z11.d, z11.d, z12.d");
        assert_eq!(render(0x0410_8338), "asr z24.b, p0/m, z24.b, z25.b");
        assert_eq!(render(0x04d1_9c1f), "lsr z31.d, p7/m, z31.d, z0.d");
        assert_eq!(render(0x04d3_8c83), "lsl z3.d, p3/m, z3.d, z4.d");
        assert_eq!(render(0x2442_a421), "cmpeq p1.h, p1/z, z1.h, z2.h");
        assert_eq!(render(0x24c8_9cf7), "cmpgt p7.d, p7/z, z7.d, z8.d");
        assert_eq!(render(0x24cc_8d6b), "cmpge p11.d, p3/z, z11.d, z12.d");
        assert_eq!(render(0x24c0_8030), "cmpgt p0.d, p0/z, z1.d, z0.d");
        assert_eq!(render(0x0522_3020), "tbl z0.b, {z1.b}, z2.b");
        assert_eq!(render(0x0525_2862), "tbl z2.b, {z3.b-z4.b}, z5.b");
        assert_eq!(render(0x056d_296a), "tbl z10.h, {z11.h-z12.h}, z13.h");
    }

    #[test]
    fn renders_sve2_indexed_integer_sqrdcmlah_and_i8mm() {
        assert_eq!(render(0x4422_f820), "mul z0.h, z1.h, z2.h[0]");
        assert_eq!(render(0x44aa_f820), "mul z0.s, z1.s, z2.s[1]");
        assert_eq!(render(0x44e2_f820), "mul z0.d, z1.d, z2.d[0]");
        assert_eq!(render(0x447f_f8c5), "mul z5.h, z6.h, z7.h[7]");
        assert_eq!(render(0x4422_0820), "mla z0.h, z1.h, z2.h[0]");
        assert_eq!(render(0x44e2_0c20), "mls z0.d, z1.d, z2.d[0]");
        assert_eq!(render(0x4422_f020), "sqdmulh z0.h, z1.h, z2.h[0]");
        assert_eq!(render(0x44a2_f420), "sqrdmulh z0.s, z1.s, z2.s[0]");
        assert_eq!(render(0x4422_1020), "sqrdmlah z0.h, z1.h, z2.h[0]");
        assert_eq!(render(0x44e2_1420), "sqrdmlsh z0.d, z1.d, z2.d[0]");
        assert_eq!(render(0x4482_3420), "sqrdcmlah z0.s, z1.s, z2.s, #90");
        assert_eq!(render(0x4446_30a3), "sqrdcmlah z3.h, z5.h, z6.h, #0");
        assert_eq!(render(0x44a2_7420), "sqrdcmlah z0.h, z1.h, z2.h[0], #90");
        assert_eq!(render(0x44e2_7420), "sqrdcmlah z0.s, z1.s, z2.s[0], #90");
        assert_eq!(render(0x4502_9820), "smmla z0.s, z1.b, z2.b");
        assert_eq!(render(0x45c2_9820), "ummla z0.s, z1.b, z2.b");
        assert_eq!(render(0x4582_9820), "usmmla z0.s, z1.b, z2.b");
    }
    #[test]
    fn renders_sve2_long_and_compare_immediate() {
        // Compare with a signed immediate, including the compare-with-zero spellings.
        assert_eq!(render(0x2500_8440), "cmpeq p0.b, p1/z, z2.b, #0");
        assert_eq!(render(0x2550_94d3), "cmpne p3.h, p5/z, z6.h, #-16");
        assert_eq!(render(0x2580_0450), "cmpgt p0.s, p1/z, z2.s, #0");
        assert_eq!(render(0x25cf_0440), "cmpge p0.d, p1/z, z2.d, #15");
        assert_eq!(render(0x251b_2861), "cmplt p1.b, p2/z, z3.b, #-5");
        assert_eq!(render(0x2587_38f4), "cmple p4.s, p6/z, z7.s, #7");
        // Unpredicated min/max immediate, signed and unsigned.
        assert_eq!(render(0x2528_df63), "smax z3.b, z3.b, #-5");
        assert_eq!(render(0x256a_c0e3), "smin z3.h, z3.h, #7");
        assert_eq!(render(0x25a9_d903), "umax z3.s, z3.s, #200");
        assert_eq!(render(0x25eb_d003), "umin z3.d, z3.d, #128");
        // Halving subtract and multiply-add.
        assert_eq!(render(0x4412_8020), "shsub z0.b, p0/m, z0.b, z1.b");
        assert_eq!(render(0x4453_8462), "uhsub z2.h, p1/m, z2.h, z3.h");
        assert_eq!(render(0x4495_88a4), "urhadd z4.s, p2/m, z4.s, z5.s");
        assert_eq!(render(0x0482_4020), "mla z0.s, p0/m, z1.s, z2.s");
        assert_eq!(render(0x04c5_6483), "mls z3.d, p1/m, z4.d, z5.d");
        assert_eq!(render(0x0447_c906), "mad z6.h, p2/m, z7.h, z8.h");
        // Widening arithmetic and multiplies.
        assert_eq!(render(0x4542_0024), "saddlb z4.h, z1.b, z2.b");
        assert_eq!(render(0x4582_0424), "saddlt z4.s, z1.h, z2.h");
        assert_eq!(render(0x45c2_0824), "uaddlb z4.d, z1.s, z2.s");
        assert_eq!(render(0x4542_1824), "usublb z4.h, z1.b, z2.b");
        assert_eq!(render(0x4542_1424), "ssublt z4.h, z1.b, z2.b");
        assert_eq!(render(0x4542_3024), "sabdlb z4.h, z1.b, z2.b");
        assert_eq!(render(0x4582_3c24), "uabdlt z4.s, z1.h, z2.h");
        assert_eq!(render(0x4542_7024), "smullb z4.h, z1.b, z2.b");
        assert_eq!(render(0x4582_7424), "smullt z4.s, z1.h, z2.h");
        assert_eq!(render(0x45c2_7824), "umullb z4.d, z1.s, z2.s");
        assert_eq!(render(0x4542_7c24), "umullt z4.h, z1.b, z2.b");
        assert_eq!(render(0x4542_6024), "sqdmullb z4.h, z1.b, z2.b");
        assert_eq!(render(0x45c2_6424), "sqdmullt z4.d, z1.s, z2.s");
        assert_eq!(render(0x4442_6024), "sqdmlalb z4.h, z1.b, z2.b");
        assert_eq!(render(0x4482_6424), "sqdmlalt z4.s, z1.h, z2.h");
        assert_eq!(render(0x4442_6824), "sqdmlslb z4.h, z1.b, z2.b");
        assert_eq!(render(0x44c2_6c24), "sqdmlslt z4.d, z1.s, z2.s");
        // Shift left long.
        assert_eq!(render(0x450b_a024), "sshllb z4.h, z1.b, #3");
        assert_eq!(render(0x4510_a424), "sshllt z4.s, z1.h, #0");
        assert_eq!(render(0x455f_a824), "ushllb z4.d, z1.s, #31");
        assert_eq!(render(0x450f_ac24), "ushllt z4.h, z1.b, #7");
        // Narrowing shifts and extracts.
        assert_eq!(render(0x452d_1024), "shrnb z4.b, z1.h, #3");
        assert_eq!(render(0x4530_1424), "shrnt z4.h, z1.s, #16");
        assert_eq!(render(0x4528_2024), "sqshrnb z4.b, z1.h, #8");
        assert_eq!(render(0x457f_2424), "sqshrnt z4.s, z1.d, #1");
        assert_eq!(render(0x452d_0024), "sqshrunb z4.b, z1.h, #3");
        assert_eq!(render(0x4530_0424), "sqshrunt z4.h, z1.s, #16");
        assert_eq!(render(0x4528_3024), "uqshrnb z4.b, z1.h, #8");
        assert_eq!(render(0x4560_3424), "uqshrnt z4.s, z1.d, #32");
        assert_eq!(render(0x452d_2824), "sqrshrnb z4.b, z1.h, #3");
        assert_eq!(render(0x4530_2c24), "sqrshrnt z4.h, z1.s, #16");
        assert_eq!(render(0x4528_3824), "uqrshrnb z4.b, z1.h, #8");
        assert_eq!(render(0x457f_3c24), "uqrshrnt z4.s, z1.d, #1");
        assert_eq!(render(0x452d_0824), "sqrshrunb z4.b, z1.h, #3");
        assert_eq!(render(0x4530_0c24), "sqrshrunt z4.h, z1.s, #16");
        assert_eq!(render(0x4528_4024), "sqxtnb z4.b, z1.h");
        assert_eq!(render(0x4530_4424), "sqxtnt z4.h, z1.s");
        assert_eq!(render(0x4528_5024), "sqxtunb z4.b, z1.h");
        assert_eq!(render(0x4560_5424), "sqxtunt z4.s, z1.d");
        assert_eq!(render(0x4560_4824), "uqxtnb z4.s, z1.d");
        assert_eq!(render(0x4528_4c24), "uqxtnt z4.b, z1.h");
        // Sign/zero extension.
        assert_eq!(render(0x0450_a8c5), "sxtb z5.h, p2/m, z6.h");
        assert_eq!(render(0x0451_a8c5), "uxtb z5.h, p2/m, z6.h");
        assert_eq!(render(0x0492_a8c5), "sxth z5.s, p2/m, z6.s");
        assert_eq!(render(0x0493_a8c5), "uxth z5.s, p2/m, z6.s");
        assert_eq!(render(0x04d4_a8c5), "sxtw z5.d, p2/m, z6.d");
        assert_eq!(render(0x04d5_a8c5), "uxtw z5.d, p2/m, z6.d");
    }

    #[test]
    fn renders_sve2_permute_and_memory() {
        assert_eq!(render(0x0523_6020), "zip1 z0.b, z1.b, z3.b");
        assert_eq!(render(0x0522_4024), "zip1 p4.b, p1.b, p2.b");
        assert_eq!(render(0x0421_3c65), "bsl z5.d, z5.d, z1.d, z3.d");
        assert_eq!(render(0x0538_3820), "rev z0.b, z1.b");
        assert_eq!(render(0x0564_9025), "revb z5.h, p4/m, z1.h");
        assert_eq!(render(0xa5a1_a483), "ld1sb {z3.s}, p1/z, [x4, #1, mul vl]");
        assert_eq!(render(0xa401_2483), "ld1rqb {z3.b}, p1/z, [x4, #16]");
        assert_eq!(
            render(0xa421_e483),
            "ld2b {z3.b-z4.b}, p1/z, [x4, #2, mul vl]"
        );
        assert_eq!(
            render(0xe4d1_e483),
            "st3h {z3.h-z5.h}, p1, [x4, #3, mul vl]"
        );
        assert_eq!(render(0x8405_4483), "ld1b {z3.s}, p1/z, [x4, z5.s, uxtw]");
        assert_eq!(render(0xe545_8483), "st1w {z3.s}, p1, [x4, z5.s, uxtw]");
        assert_eq!(render(0xa465_6483), "ldff1b {z3.d}, p1/z, [x4, x5]");
        assert_eq!(render(0xa5f1_a483), "ldnf1d {z3.d}, p1/z, [x4, #1, mul vl]");
    }

    #[test]
    fn renders_sve_dot_products() {
        assert_eq!(render(0x448C_0125), "sdot z5.s, z9.b, z12.b");
        assert_eq!(render(0x448C_0525), "udot z5.s, z9.b, z12.b");
        assert_eq!(render(0x44CC_0525), "udot z5.d, z9.h, z12.h");
        assert_eq!(render(0x64A2_8020), "fmlalb z0.s, z1.h, z2.h");
        assert_eq!(render(0x64AA_4820), "fmlalb z0.s, z1.h, z2.h[3]");
        assert_eq!(render(0x64AC_A525), "fmlslt z5.s, z9.h, z12.h");
        assert_eq!(render(0x6422_8020), "fdot z0.s, z1.h, z2.h");
        assert_eq!(render(0x6438_4020), "fdot z0.s, z1.h, z0.h[3]");
        assert_eq!(render(0x6462_8020), "bfdot z0.s, z1.h, z2.h");
        assert_eq!(render(0x646A_4020), "bfdot z0.s, z1.h, z2.h[1]");
        assert_eq!(render(0x6462_E420), "bfmmla z0.s, z1.h, z2.h");
        assert_eq!(render(0x64A2_E420), "fmmla z0.s, z1.s, z2.s");
        assert_eq!(render(0x64E2_E420), "fmmla z0.d, z1.d, z2.d");
        assert_eq!(render(0x6422_E420), "fmmla z0.s, z1.h, z2.h");
        assert_eq!(render(0x64A2_6020), "fmlslb z0.s, z1.h, z2.h[0]");
        assert_eq!(render(0x44B2_0020), "sdot z0.s, z1.b, z2.b[2]");
        assert_eq!(render(0x44F2_0020), "sdot z0.d, z1.h, z2.h[1]");
        assert_eq!(render(0x44A2_1C20), "sudot z0.s, z1.b, z2.b[0]");
        assert_eq!(render(0x44B7_1925), "usdot z5.s, z9.b, z7.b[2]");
    }

    #[test]
    fn renders_sve2_match_hist_and_compact() {
        assert_eq!(render(0x4523_8440), "match p0.b, p1/z, z2.b, z3.b");
        assert_eq!(render(0x4523_8450), "nmatch p0.b, p1/z, z2.b, z3.b");
        assert_eq!(render(0x4569_94E3), "match p3.h, p5/z, z7.h, z9.h");
        assert_eq!(render(0x45AC_CD25), "histcnt z5.s, p3/z, z9.s, z12.s");
        assert_eq!(render(0x45EC_CD25), "histcnt z5.d, p3/z, z9.d, z12.d");
        assert_eq!(render(0x452C_A125), "histseg z5.b, z9.b, z12.b");
        assert_eq!(render(0x05A1_8D25), "compact z5.s, p3, z9.s");
        assert_eq!(render(0x05E1_8D25), "compact z5.d, p3, z9.d");
    }

    #[test]
    fn renders_sve_predicate_ops() {
        assert_eq!(render(0x2520_8C45), "cntp x5, p3, p2.b");
        assert_eq!(render(0x2560_BDC5), "cntp x5, p15, p14.h");
        assert_eq!(render(0x252C_8865), "incp x5, p3.b");
        assert_eq!(render(0x25EC_8927), "incp x7, p9.d");
        assert_eq!(render(0x2558_C0E5), "pfirst p5.b, p7, p5.b");
        assert_eq!(render(0x2559_C469), "pnext p9.h, p3, p9.h");
        assert_eq!(render(0x2503_C440), "brkpa p0.b, p1/z, p2.b, p3.b");
        assert_eq!(render(0x2503_C450), "brkpb p0.b, p1/z, p2.b, p3.b");
        assert_eq!(render(0x0400_2440), "saddv d0, p1, z2.b");
        assert_eq!(render(0x0441_2440), "uaddv d0, p1, z2.h");
        assert_eq!(render(0x04C8_2440), "smaxv d0, p1, z2.d");
        assert_eq!(render(0x04DA_2440), "andv d0, p1, z2.d");
        assert_eq!(render(0x6546_2440), "fmaxv h0, p1, z2.h");
        assert_eq!(render(0x65C5_2440), "fminnmv d0, p1, z2.d");
        assert_eq!(render(0x4484_A440), "sadalp z0.s, p1/m, z2.h");
        assert_eq!(
            render(0xA485_D183),
            "ldnt1h {z3.h}, p4/z, [x12, x5, lsl #1]"
        );
        assert_eq!(render(0xE412_E000), "stnt1b {z0.b}, p0, [x0, #2, mul vl]");
        assert_eq!(render(0xE585_7183), "stnt1d {z3.d}, p4, [x12, x5, lsl #3]");
        assert_eq!(render(0x85C5_2869), "prfh pstl1strm, p2, [x3, #5, mul vl]");
        assert_eq!(render(0x8504_C861), "prfw pldl1strm, p2, [x3, x4, lsl #2]");
        assert_eq!(render(0x8584_C868), "prfd pstl1keep, p2, [x3, x4, lsl #3]");
        assert_eq!(render(0x85C0_0000), "prfb pldl1keep, p0, [x0]");
        assert_eq!(render(0x44C5_AD25), "uadalp z5.d, p3/m, z9.s");
        assert_eq!(render(0x2518_4440), "brkn p0.b, p1/z, p2.b, p0.b");
        assert_eq!(render(0x2558_4444), "brkns p4.b, p1/z, p2.b, p4.b");
        assert_eq!(render(0x2510_4440), "brka p0.b, p1/z, p2.b");
        assert_eq!(render(0x2510_4450), "brka p0.b, p1/m, p2.b");
        assert_eq!(render(0x2590_4450), "brkb p0.b, p1/m, p2.b");
        assert_eq!(render(0x250C_4D25), "and p5.b, p3/z, p9.b, p12.b");
        assert_eq!(render(0x258C_4D25), "orr p5.b, p3/z, p9.b, p12.b");
        assert_eq!(render(0x250C_4F25), "eor p5.b, p3/z, p9.b, p12.b");
        assert_eq!(render(0x250C_4D35), "bic p5.b, p3/z, p9.b, p12.b");
        assert_eq!(render(0x258C_4D35), "orn p5.b, p3/z, p9.b, p12.b");
        assert_eq!(render(0x250C_4F35), "sel p5.b, p3, p9.b, p12.b");
        // Aliases: MOV (zeroing/plain) and NOT.
        assert_eq!(render(0x2509_4D25), "mov p5.b, p3/z, p9.b");
        assert_eq!(render(0x2589_6525), "mov p5.b, p9.b");
        assert_eq!(render(0x2509_6525), "mov p5.b, p9/z, p9.b");
        assert_eq!(render(0x2503_4F25), "not p5.b, p3/z, p9.b");
    }

    #[test]
    fn disassembler_never_panics_on_random_words() {
        let mut state = 0x0ddc_0ffe_e123_4567u64;
        let mut s = String::new();
        for _ in 0..100_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let word = state as u32;
            let inst = crate::decode(word, 0, &Persona::baseline());
            s.clear();
            write_inst(&inst, &mut s).unwrap();
        }
    }

    #[test]
    fn renders_sve2p1_quad_reductions() {
        assert_eq!(render(0x0405_2020), "addqv v0.16b, p0, z1.b");
        assert_eq!(render(0x0445_2020), "addqv v0.8h, p0, z1.h");
        assert_eq!(render(0x0485_2020), "addqv v0.4s, p0, z1.s");
        assert_eq!(render(0x04c5_3fff), "addqv v31.2d, p7, z31.d");
        assert_eq!(render(0x041e_2020), "andqv v0.16b, p0, z1.b");
        assert_eq!(render(0x041d_2020), "eorqv v0.16b, p0, z1.b");
        assert_eq!(render(0x041c_2020), "orqv v0.16b, p0, z1.b");
        assert_eq!(render(0x040c_2020), "smaxqv v0.16b, p0, z1.b");
        assert_eq!(render(0x040e_2020), "sminqv v0.16b, p0, z1.b");
        assert_eq!(render(0x040d_2020), "umaxqv v0.16b, p0, z1.b");
        assert_eq!(render(0x040f_2020), "uminqv v0.16b, p0, z1.b");
        assert_eq!(render(0x6450_a020), "faddqv v0.8h, p0, z1.h");
        assert_eq!(render(0x6490_a020), "faddqv v0.4s, p0, z1.s");
        assert_eq!(render(0x64d0_a020), "faddqv v0.2d, p0, z1.d");
        assert_eq!(render(0x6456_a020), "fmaxqv v0.8h, p0, z1.h");
        assert_eq!(render(0x6457_a020), "fminqv v0.8h, p0, z1.h");
        assert_eq!(render(0x6454_a020), "fmaxnmqv v0.8h, p0, z1.h");
        assert_eq!(render(0x6455_a020), "fminnmqv v0.8h, p0, z1.h");
        assert_eq!(render(0x64d6_ace5), "fmaxqv v5.2d, p3, z7.d");
    }

    #[test]
    fn renders_sve2p1_quad_and_faminmax() {
        // FAMAX/FAMIN, LLVM 18.1.3 (+faminmax) words.
        assert_eq!(render(0x654e_8020), "famax z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x654f_8020), "famin z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x658e_8ce5), "famax z5.s, p3/m, z5.s, z7.s");
        assert_eq!(render(0x658f_8ce5), "famin z5.s, p3/m, z5.s, z7.s");
        assert_eq!(render(0x65ce_9fff), "famax z31.d, p7/m, z31.d, z31.d");
        assert_eq!(render(0x65cf_9fff), "famin z31.d, p7/m, z31.d, z31.d");

        // DUPQ.
        assert_eq!(render(0x0521_2420), "dupq z0.b, z1.b[0]");
        assert_eq!(render(0x0525_27fe), "dupq z30.b, z31.b[2]");
        assert_eq!(render(0x053e_2420), "dupq z0.h, z1.h[7]");
        assert_eq!(render(0x052c_2420), "dupq z0.s, z1.s[1]");
        assert_eq!(render(0x0538_2462), "dupq z2.d, z3.d[1]");

        // EXTQ.
        assert_eq!(render(0x0560_2420), "extq z0.b, z0.b, z1.b, #0");
        assert_eq!(render(0x0567_2507), "extq z7.b, z7.b, z8.b, #7");
        assert_eq!(render(0x056f_27ff), "extq z31.b, z31.b, z31.b, #15");

        // Quadword permutes.
        assert_eq!(render(0x4402_e020), "zipq1 z0.b, z1.b, z2.b");
        assert_eq!(render(0x4442_e420), "zipq2 z0.h, z1.h, z2.h");
        assert_eq!(render(0x4482_e820), "uzpq1 z0.s, z1.s, z2.s");
        assert_eq!(render(0x44c2_ec20), "uzpq2 z0.d, z1.d, z2.d");
        assert_eq!(render(0x441f_e3ff), "zipq1 z31.b, z31.b, z31.b");
    }

    #[test]
    fn renders_sve2p1_clamp_permute_narrow_and_bfmlsl() {
        assert_eq!(render(0x4402_c020), "sclamp z0.b, z1.b, z2.b");
        assert_eq!(render(0x4442_c420), "uclamp z0.h, z1.h, z2.h");
        assert_eq!(render(0x64a2_2420), "fclamp z0.s, z1.s, z2.s");
        assert_eq!(render(0x052e_8020), "revd z0.q, p0/m, z1.q");
        assert_eq!(render(0x052e_9fff), "revd z31.q, p7/m, z31.q");
        assert_eq!(render(0x4531_4000), "sqcvtn z0.h, {z0.s, z1.s}");
        assert_eq!(render(0x4531_4155), "sqcvtn z21.h, {z10.s, z11.s}");
        assert_eq!(render(0x4531_4800), "uqcvtn z0.h, {z0.s, z1.s}");
        assert_eq!(render(0x4531_5000), "sqcvtun z0.h, {z0.s, z1.s}");
        assert_eq!(render(0x4440_f800), "tblq z0.h, {z0.h}, z0.h");
        assert_eq!(render(0x0560_3400), "tbxq z0.h, z0.h, z0.h");
        assert_eq!(render(0x25b1_4440), "psel p0.s, p1.s, p2.s[w13, #2]");
        assert_eq!(render(0x64e2_a020), "bfmlslb z0.s, z1.h, z2.h");
        assert_eq!(render(0x64e2_a420), "bfmlslt z0.s, z1.h, z2.h");
        assert_eq!(render(0x64e8_69b7), "bfmlslb z23.s, z13.h, z0.h[3]");
    }

    #[test]
    fn renders_sve2p1_pmov_and_pext() {
        assert_eq!(render(0x052a_3800), "pmov p0.b, z0");
        assert_eq!(render(0x052e_3bef), "pmov p15.h, z31[1]");
        assert_eq!(render(0x056c_3945), "pmov p5.s, z10[2]");
        assert_eq!(render(0x05ee_3bef), "pmov p15.d, z31[7]");
        assert_eq!(render(0x052b_3800), "pmov z0, p0.b");
        assert_eq!(render(0x052d_3955), "pmov z21[0], p10.h");
        assert_eq!(render(0x056d_3955), "pmov z21[2], p10.s");
        assert_eq!(render(0x05ef_39ff), "pmov z31[7], p15.d");
        assert_eq!(render(0x2560_7010), "pext p0.h, pn8[0]");
        assert_eq!(render(0x25e0_73ff), "pext p15.d, pn15[3]");
        assert_eq!(render(0x2560_7410), "pext {p0.h, p1.h}, pn8[0]");
        assert_eq!(render(0x25e0_75ff), "pext {p15.d, p0.d}, pn15[1]");
    }

    #[test]
    fn renders_sve2p1_predicate_counter_forms() {
        assert_eq!(render(0x2560_7810), "ptrue pn8.h");
        assert_eq!(render(0x25e0_7817), "ptrue pn15.d");
        assert_eq!(render(0x2560_8200), "cntp x0, pn0.h, vlx2");
        assert_eq!(render(0x2560_8755), "cntp x21, pn10.h, vlx4");
        assert_eq!(render(0x2560_5410), "whilelt {p0.h, p1.h}, x0, x0");
        assert_eq!(render(0x257f_53ff), "whilegt {p14.h, p15.h}, x31, x31");
        assert_eq!(render(0x2560_4410), "whilelt pn8.h, x0, x0, vlx2");
        assert_eq!(render(0x2568_61bf), "whilegt pn15.h, x13, x8, vlx4");
    }

    #[test]
    fn renders_sve2p1_quad_structure_accesses() {
        assert_eq!(render(0xa490_e000), "ld2q {z0.q, z1.q}, p0/z, [x0]");
        assert_eq!(
            render(0xa535_9555),
            "ld3q {z21.q - z23.q}, p5/z, [x10, x21, lsl #4]"
        );
        assert_eq!(
            render(0xa59f_ffff),
            "ld4q {z31.q - z2.q}, p7/z, [x31, #-4, mul vl]"
        );
        assert_eq!(render(0xe440_0000), "st2q {z0.q, z1.q}, p0, [x0]");
        assert_eq!(
            render(0xe4cf_1fff),
            "st4q {z31.q - z2.q}, p7, [x31, #-4, mul vl]"
        );
    }

    #[test]
    fn renders_sve2p1_consecutive_register_ld1_st1() {
        assert_eq!(render(0xa000_0000), "ld1b {z0.b, z1.b}, pn8/z, [x0, x0]");
        assert_eq!(
            render(0xa015_1554),
            "ld1b {z20.b, z21.b}, pn13/z, [x10, x21]"
        );
        assert_eq!(render(0xa040_8000), "ld1b {z0.b - z3.b}, pn8/z, [x0]");
        assert_eq!(render(0xa060_0000), "st1b {z0.b, z1.b}, pn8, [x0]");
        assert_eq!(render(0xa020_0000), "st1b {z0.b, z1.b}, pn8, [x0, x0]");
    }

    #[test]
    fn renders_sve2p1_two_way_dot_products() {
        assert_eq!(render(0x4402_c820), "sdot z0.s, z1.h, z2.h");
        assert_eq!(render(0x4402_cc20), "udot z0.s, z1.h, z2.h");
        assert_eq!(render(0x448a_c820), "sdot z0.s, z1.h, z2.h[1]");
        assert_eq!(render(0x448a_cc20), "udot z0.s, z1.h, z2.h[1]");
    }

    #[test]
    fn sve2p1_full_surface_encoding_audit() {
        // One representative word per FEAT_SVE2p1 class and element-size/register-count
        // variant, all from LLVM 18.1.3 or the Arm ARM 2025-12 diagrams. qemu 8.2.2
        // raises SIGILL for all of them, so the decoder table itself is the audit.
        let table: &[(u32, &str)] = &[
            (0x0521_2420, "dupq"),
            (0x053e_2420, "dupq"),
            (0x052c_2420, "dupq"),
            (0x0538_2462, "dupq"),
            (0x0560_2420, "extq"),
            (0x4400_e020, "zipq1"),
            (0x4442_e420, "zipq2"),
            (0x4482_e820, "uzpq1"),
            (0x44c2_ec20, "uzpq2"),
            (0x0405_2020, "addqv"),
            (0x041e_2020, "andqv"),
            (0x041d_2020, "eorqv"),
            (0x041c_2020, "orqv"),
            (0x040c_2020, "smaxqv"),
            (0x040e_2020, "sminqv"),
            (0x040d_2020, "umaxqv"),
            (0x040f_2020, "uminqv"),
            (0x6450_a020, "faddqv"),
            (0x6456_a020, "fmaxqv"),
            (0x6457_a020, "fminqv"),
            (0x6454_a020, "fmaxnmqv"),
            (0x6455_a020, "fminnmqv"),
            (0x4402_c020, "sclamp"),
            (0x4442_c420, "uclamp"),
            (0x64a2_2420, "fclamp"),
            (0x052e_8020, "revd"),
            (0x4531_4000, "sqcvtn"),
            (0x4531_4800, "uqcvtn"),
            (0x4531_5000, "sqcvtun"),
            (0x45b0_2800, "sqrshrn"),
            (0x45b0_3800, "uqrshrn"),
            (0x45b0_0800, "sqrshrun"),
            (0x4400_f800, "tblq"),
            (0x4440_f800, "tblq"),
            (0x0560_3400, "tbxq"),
            (0x05a0_3400, "tbxq"),
            (0x252c_4440, "psel"),
            (0x2538_4440, "psel"),
            (0x2570_4440, "psel"),
            (0x25e0_4440, "psel"),
            (0x64e2_a020, "bfmlslb"),
            (0x64e2_a420, "bfmlslt"),
            (0x64e8_69b7, "bfmlslb"),
            (0x052a_3800, "pmov"),
            (0x052c_3800, "pmov"),
            (0x0568_3800, "pmov"),
            (0x05a8_3800, "pmov"),
            (0x052b_3800, "pmov"),
            (0x052d_3955, "pmov"),
            (0x0569_3955, "pmov"),
            (0x05a9_39ff, "pmov"),
            (0x2560_7010, "pext"),
            (0x2560_7410, "pext"),
            (0x25e0_73ff, "pext"),
            (0x25e0_75ff, "pext"),
            (0x2560_7810, "ptrue"),
            (0x25e0_7817, "ptrue"),
            (0x2560_8200, "cntp"),
            (0x2560_8755, "cntp"),
            (0x2560_5410, "whilelt"),
            (0x257f_53ff, "whilegt"),
            (0x2560_4410, "whilelt"),
            (0x2568_61bf, "whilegt"),
            (0xa490_e000, "ld2q"),
            (0xa520_8000, "ld3q"),
            (0xa59f_ffff, "ld4q"),
            (0xe440_0000, "st2q"),
            (0xe4a0_0000, "st3q"),
            (0xe4cf_1fff, "st4q"),
            (0xa000_0000, "ld1b"),
            (0xa000_8000, "ld1b"),
            (0xa000_2000, "ld1h"),
            (0xa000_a000, "ld1h"),
            (0xa000_4000, "ld1w"),
            (0xa000_c000, "ld1w"),
            (0xa000_6000, "ld1d"),
            (0xa000_e000, "ld1d"),
            (0xa020_0000, "st1b"),
            (0xa020_8000, "st1b"),
            (0xa020_2000, "st1h"),
            (0xa020_a000, "st1h"),
            (0xa020_4000, "st1w"),
            (0xa020_c000, "st1w"),
            (0xa020_6000, "st1d"),
            (0xa020_e000, "st1d"),
            (0xa510_2000, "ld1w"),
            (0xa501_8000, "ld1w"),
            (0xa590_2000, "ld1d"),
            (0xe500_e000, "st1w"),
            (0xe501_4000, "st1w"),
            (0xe5c0_4000, "st1d"),
            (0xc400_a000, "ld1q"),
            (0xc41f_bfff, "ld1q"),
            (0xe420_2000, "st1q"),
            (0xe43f_3fff, "st1q"),
            (0x4402_c820, "sdot"),
            (0x4402_cc20, "udot"),
            (0x448a_c820, "sdot"),
            (0x448a_cc20, "udot"),
        ];
        assert!(table.len() >= 80, "audit covers the whole surface");
        for &(word, mnemonic) in table {
            let text = render(word);
            assert_eq!(
                text.split_whitespace().next().unwrap_or(""),
                mnemonic,
                "audit word {word:#010x}: {text}"
            );
        }
    }

    #[test]
    fn renders_sve2p1_q_element_and_gather_forms() {
        assert_eq!(render(0xa510_2000), "ld1w {z0.q}, p0/z, [x0]");
        assert_eq!(render(0xa511_2000), "ld1w {z0.q}, p0/z, [x0, #1, mul vl]");
        assert_eq!(render(0xa501_8000), "ld1w {z0.q}, p0/z, [x0, x1, lsl #2]");
        assert_eq!(render(0xa590_2000), "ld1d {z0.q}, p0/z, [x0]");
        assert_eq!(render(0xe500_e000), "st1w {z0.q}, p0, [x0]");
        assert_eq!(render(0xe501_4000), "st1w {z0.q}, p0, [x0, x1, lsl #2]");
        assert_eq!(render(0xc400_a000), "ld1q {z0.q}, p0/z, [z0.d, x0]");
        assert_eq!(render(0xc41f_bfff), "ld1q {z31.q}, p7/z, [z31.d]");
        assert_eq!(render(0xe420_2000), "st1q {z0.q}, p0, [z0.d, x0]");
        assert_eq!(render(0xe43f_3fff), "st1q {z31.q}, p7, [z31.d]");
    }

    #[test]
    fn renders_sve2p1_pair_narrowing_shifts() {
        assert_eq!(render(0x45b0_2800), "sqrshrn z0.h, {z0.s, z1.s}, #16");
        assert_eq!(render(0x45b5_2955), "sqrshrn z21.h, {z10.s, z11.s}, #11");
        assert_eq!(render(0x45bf_2bdf), "sqrshrn z31.h, {z30.s, z31.s}, #1");
        assert_eq!(render(0x45b0_3800), "uqrshrn z0.h, {z0.s, z1.s}, #16");
        assert_eq!(render(0x45b0_0800), "sqrshrun z0.h, {z0.s, z1.s}, #16");
    }

    #[test]
    fn renders_sve_floating_point() {
        // Predicated binary arithmetic.
        assert_eq!(render(0x6580_8020), "fadd z0.s, p0/m, z0.s, z1.s");
        assert_eq!(render(0x6581_8ca2), "fsub z2.s, p3/m, z2.s, z5.s");
        assert_eq!(render(0x6582_8440), "fmul z0.s, p1/m, z0.s, z2.s");
        assert_eq!(render(0x65cd_8860), "fdiv z0.d, p2/m, z0.d, z3.d");
        assert_eq!(render(0x6586_80c4), "fmax z4.s, p0/m, z4.s, z6.s");
        assert_eq!(render(0x65c7_84c4), "fmin z4.d, p1/m, z4.d, z6.d");
        assert_eq!(render(0x6584_80c4), "fmaxnm z4.s, p0/m, z4.s, z6.s");
        assert_eq!(render(0x65c5_80c4), "fminnm z4.d, p0/m, z4.d, z6.d");
        assert_eq!(render(0x6588_8440), "fabd z0.s, p1/m, z0.s, z2.s");
        assert_eq!(render(0x65ca_8c40), "fmulx z0.d, p3/m, z0.d, z2.d");
        // Predicated unary forms.
        assert_eq!(render(0x049c_a440), "fabs z0.s, p1/m, z2.s");
        assert_eq!(render(0x04dd_a440), "fneg z0.d, p1/m, z2.d");
        assert_eq!(render(0x658d_a440), "fsqrt z0.s, p1/m, z2.s");
        assert_eq!(render(0x6580_a440), "frintn z0.s, p1/m, z2.s");
        assert_eq!(render(0x65c1_a440), "frintp z0.d, p1/m, z2.d");
        assert_eq!(render(0x6582_b0a3), "frintm z3.s, p4/m, z5.s");
        assert_eq!(render(0x65c3_b0a3), "frintz z3.d, p4/m, z5.d");
        assert_eq!(render(0x6584_b0a3), "frinta z3.s, p4/m, z5.s");
        assert_eq!(render(0x65c6_b0a3), "frintx z3.d, p4/m, z5.d");
        assert_eq!(render(0x6587_b0a3), "frinti z3.s, p4/m, z5.s");
        assert_eq!(render(0x65ca_a440), "fcvt z0.s, p1/m, z2.d");
        assert_eq!(render(0x65cb_a440), "fcvt z0.d, p1/m, z2.s");
        assert_eq!(render(0x659c_a440), "fcvtzs z0.s, p1/m, z2.s");
        assert_eq!(render(0x65df_a440), "fcvtzu z0.d, p1/m, z2.d");
        assert_eq!(render(0x6594_a440), "scvtf z0.s, p1/m, z2.s");
        assert_eq!(render(0x65d7_a440), "ucvtf z0.d, p1/m, z2.d");
        // Fused multiply-add family.
        assert_eq!(render(0x65a1_0000), "fmla z0.s, p0/m, z0.s, z1.s");
        assert_eq!(render(0x65a1_2000), "fmls z0.s, p0/m, z0.s, z1.s");
        assert_eq!(render(0x65a1_4000), "fnmla z0.s, p0/m, z0.s, z1.s");
        assert_eq!(render(0x65a1_6000), "fnmls z0.s, p0/m, z0.s, z1.s");
        assert_eq!(render(0x65a3_0441), "fmla z1.s, p1/m, z2.s, z3.s");
        assert_eq!(render(0x65a3_8440), "fmad z0.s, p1/m, z2.s, z3.s");
        assert_eq!(render(0x65a3_a440), "fmsb z0.s, p1/m, z2.s, z3.s");
        assert_eq!(render(0x65e3_c440), "fnmad z0.d, p1/m, z2.d, z3.d");
        assert_eq!(render(0x65e3_e440), "fnmsb z0.d, p1/m, z2.d, z3.d");
        // Unpredicated arithmetic.
        assert_eq!(render(0x6582_0020), "fadd z0.s, z1.s, z2.s");
        assert_eq!(render(0x65c2_0420), "fsub z0.d, z1.d, z2.d");
        assert_eq!(render(0x6585_0883), "fmul z3.s, z4.s, z5.s");
        // Compares, register and zero forms.
        assert_eq!(render(0x6583_6440), "fcmeq p0.s, p1/z, z2.s, z3.s");
        assert_eq!(render(0x6583_6450), "fcmne p0.s, p1/z, z2.s, z3.s");
        assert_eq!(render(0x65c3_4450), "fcmgt p0.d, p1/z, z2.d, z3.d");
        assert_eq!(render(0x6583_4440), "fcmge p0.s, p1/z, z2.s, z3.s");
        assert_eq!(render(0x6582_4470), "fcmgt p0.s, p1/z, z3.s, z2.s");
        assert_eq!(render(0x65c2_4460), "fcmge p0.d, p1/z, z3.d, z2.d");
        assert_eq!(render(0x6583_c440), "fcmuo p0.s, p1/z, z2.s, z3.s");
        assert_eq!(render(0x6583_c450), "facge p0.s, p1/z, z2.s, z3.s");
        assert_eq!(render(0x65c3_e450), "facgt p0.d, p1/z, z2.d, z3.d");
        assert_eq!(render(0x6592_2440), "fcmeq p0.s, p1/z, z2.s, #0.0");
        assert_eq!(render(0x6593_2440), "fcmne p0.s, p1/z, z2.s, #0.0");
        assert_eq!(render(0x65d0_2450), "fcmgt p0.d, p1/z, z2.d, #0.0");
        assert_eq!(render(0x6590_2440), "fcmge p0.s, p1/z, z2.s, #0.0");
        assert_eq!(render(0x6591_2440), "fcmlt p0.s, p1/z, z2.s, #0.0");
        assert_eq!(render(0x65d1_2450), "fcmle p0.d, p1/z, z2.d, #0.0");
        // Complex forms.
        assert_eq!(render(0x6480_8440), "fcadd z0.s, p1/m, z0.s, z2.s, #90");
        assert_eq!(render(0x64c1_8440), "fcadd z0.d, p1/m, z0.d, z2.d, #270");
        assert_eq!(render(0x6482_0400), "fcmla z0.s, p1/m, z0.s, z2.s, #0");
        assert_eq!(render(0x6483_2441), "fcmla z1.s, p1/m, z2.s, z3.s, #90");
        assert_eq!(render(0x6481_5c63), "fcmla z3.s, p7/m, z3.s, z1.s, #180");
        assert_eq!(render(0x64c7_68a5), "fcmla z5.d, p2/m, z5.d, z7.d, #270");
        // Estimates, steps and immediates.
        assert_eq!(render(0x658e_3040), "frecpe z0.s, z2.s");
        assert_eq!(render(0x65cf_3040), "frsqrte z0.d, z2.d");
        assert_eq!(render(0x6582_1800), "frecps z0.s, z0.s, z2.s");
        assert_eq!(render(0x65c2_1c00), "frsqrts z0.d, z0.d, z2.d");
        assert_eq!(render(0x25b9_ce00), "fdup z0.s, #1");
        assert_eq!(render(0x25f9_d005), "fdup z5.d, #-2");
        assert_eq!(render(0x0591_ce00), "fcpy z0.s, p1/m, #1");
        assert_eq!(render(0x05d3_dc05), "fcpy z5.d, p3/m, #-0.5");
        // FP16 arithmetic now decodes, and the remaining FP group has renderings too.
        assert_eq!(render(0x6540_8020), "fadd z0.h, p0/m, z0.h, z1.h");
        assert_eq!(render(0x6588_a041), "fcvt z1.h, p0/m, z2.s");
        assert_eq!(render(0x6589_a483), "fcvt z3.s, p1/m, z4.h");
        assert_eq!(render(0x65c8_a041), "fcvt z1.h, p0/m, z2.d");
        assert_eq!(render(0x65c9_a041), "fcvt z1.d, p0/m, z2.h");
        assert_eq!(render(0x650a_b149), "fcvtx z9.s, p4/m, z10.d");
        assert_eq!(render(0x658a_b58b), "bfcvt z11.h, p5/m, z12.s");
        assert_eq!(render(0x648a_b9cd), "bfcvtnt z13.h, p6/m, z14.s");
        assert_eq!(render(0x6488_a041), "fcvtnt z1.h, p0/m, z2.s");
        assert_eq!(render(0x6489_a483), "fcvtlt z3.s, p1/m, z4.h");
        assert_eq!(render(0x64ca_a8c5), "fcvtnt z5.s, p2/m, z6.d");
        assert_eq!(render(0x64cb_ad07), "fcvtlt z7.d, p3/m, z8.s");
        assert_eq!(render(0x6558_2041), "fadda h1, p0, h1, z2.h");
        assert_eq!(render(0x6555_8041), "ftmad z1.h, z1.h, z2.h, #5");
        assert_eq!(render(0x0460_b841), "fexpa z1.h, z2.h");
        assert_eq!(render(0x0463_b041), "ftssel z1.h, z2.h, z3.h");
        assert_eq!(render(0x6543_0c41), "ftsmul z1.h, z2.h, z3.h");
        assert_eq!(render(0x651a_a041), "flogb z1.h, p0/m, z2.h");
        assert_eq!(render(0x64b5_1907), "fcmla z7.h, z8.h, z5.h[2], #180");
        assert_eq!(render(0x64e3_1441), "fcmla z1.s, z2.s, z3.s[0], #90");
        assert_eq!(render(0x4443_7041), "sqrdmlah z1.h, z2.h, z3.h");
        assert_eq!(render(0x448f_75cd), "sqrdmlsh z13.s, z14.s, z15.s");
        assert_eq!(render(0x4503_d041), "adclb z1.s, z2.s, z3.s");
        assert_eq!(render(0x454c_d56a), "adclt z10.d, z11.d, z12.d");
    }

    #[test]
    fn renders_sme2_multi_vector_minmax_and_clamp() {
        assert_eq!(
            render(0xc1a5_a014),
            "smax {z20.s, z21.s}, {z20.s, z21.s}, z5.s"
        );
        assert_eq!(
            render(0xc1e0_b820),
            "smin {z0.d - z3.d}, {z0.d - z3.d}, {z0.d - z3.d}"
        );
        assert_eq!(
            render(0xc16a_b005),
            "umax {z4.h, z5.h}, {z4.h, z5.h}, {z10.h, z11.h}"
        );
        assert_eq!(
            render(0xc165_a114),
            "fmax {z20.h, z21.h}, {z20.h, z21.h}, z5.h"
        );
        assert_eq!(
            render(0xc125_a114),
            "bfmax {z20.h, z21.h}, {z20.h, z21.h}, z5.h"
        );
        assert_eq!(
            render(0xc1a8_b921),
            "fminnm {z0.s - z3.s}, {z0.s - z3.s}, {z8.s - z11.s}"
        );
        assert_eq!(
            render(0xc1a5_a414),
            "sqdmulh {z20.s, z21.s}, {z20.s, z21.s}, z5.s"
        );
        assert_eq!(
            render(0xc165_a234),
            "srshl {z20.h, z21.h}, {z20.h, z21.h}, z5.h"
        );
        assert_eq!(
            render(0xc1e8_ba25),
            "urshl {z4.d - z7.d}, {z4.d - z7.d}, {z8.d - z11.d}"
        );
        assert_eq!(render(0xc168_c5b6), "sclamp {z22.h, z23.h}, z13.h, z8.h");
        assert_eq!(render(0xc1a6_cca1), "uclamp {z0.s - z3.s}, z5.s, z6.s");
        assert_eq!(render(0xc1e8_c9bc), "fclamp {z28.d - z31.d}, z13.d, z8.d");
        assert_eq!(render(0xc126_c8a0), "bfclamp {z0.h - z3.h}, z5.h, z6.h");
    }

    #[test]
    fn renders_sme2_sel_zip_uzp() {
        // Words assembled with clang 18.1.3 (-march=armv9.2-a+sme2); the spelling matches
        // the Arm ARM encoding lines.
        assert_eq!(
            render(0xc164_8040),
            "sel {z0.h, z1.h}, pn8, {z2.h, z3.h}, {z4.h, z5.h}"
        );
        assert_eq!(
            render(0xc1ad_9d04),
            "sel {z4.s - z7.s}, pn15, {z8.s - z11.s}, {z12.s - z15.s}"
        );
        assert_eq!(render(0xc123_d040), "zip {z0.b, z1.b}, z2.b, z3.b");
        assert_eq!(render(0xc123_d440), "zip {z0.q, z1.q}, z2.q, z3.q");
        assert_eq!(render(0xc1b6_e188), "zip {z8.s - z11.s}, {z12.s - z15.s}");
        assert_eq!(render(0xc167_d0c5), "uzp {z4.h, z5.h}, z6.h, z7.h");
        assert_eq!(render(0xc136_e082), "uzp {z0.b - z3.b}, {z4.b - z7.b}");
        assert_eq!(render(0xc165_e040), "sunpk {z0.h, z1.h}, z2.b");
        assert_eq!(render(0xc165_e041), "uunpk {z0.h, z1.h}, z2.b");
        assert_eq!(render(0xc1a5_e148), "sunpk {z8.s, z9.s}, z10.h");
        assert_eq!(render(0xc1f5_e104), "sunpk {z4.d - z7.d}, {z8.s, z9.s}");
        assert_eq!(render(0xc1ed_d440), "sqrshr z0.h, {z2.s, z3.s}, #3");
        assert_eq!(render(0xc179_d905), "sqrshr z5.b, {z8.s - z11.s}, #7");
        assert_eq!(render(0xc1f7_d907), "sqrshr z7.h, {z8.d - z11.d}, #9");
        assert_eq!(render(0xc1e0_d568), "uqrshr z8.h, {z10.s, z11.s}, #16");
        assert_eq!(render(0xc1fd_d58a), "sqrshru z10.h, {z12.s, z13.s}, #3");
        assert_eq!(render(0xc17b_de0c), "sqrshrn z12.b, {z16.s - z19.s}, #5");
        assert_eq!(render(0xc17b_dead), "uqrshrn z13.b, {z20.s - z23.s}, #5");
        assert_eq!(render(0xc17b_df4e), "sqrshrun z14.b, {z24.s - z27.s}, #5");
        assert_eq!(
            render(0xc122_0014),
            "sumlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(
            render(0xc136_0095),
            "sumlall za.s[w8, 4:7, vgx4], {z4.b - z7.b}, z6.b"
        );
        assert_eq!(
            render(0xc112_0436),
            "sumlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, z2.b[7]"
        );
        assert_eq!(
            render(0xc122_0004),
            "usmlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(render(0xc122_0404), "usmlall za.s[w8, 0:3], z0.b, z2.b");
        assert_eq!(
            render(0xc152_0008),
            "fvdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]"
        );
        assert_eq!(
            render(0xc156_288d),
            "fvdot za.s[w9, 5, vgx2], {z4.h, z5.h}, z6.h[2]"
        );
        assert_eq!(
            render(0xc15a_451e),
            "bfvdot za.s[w10, 6, vgx2], {z8.h, z9.h}, z10.h[1]"
        );
        assert_eq!(
            render(0xc1d2_1020),
            "fvdot za.h[w8, 0, vgx2], {z0.b, z1.b}, z2.b[0]"
        );
        assert_eq!(
            render(0xc1d6_34ac),
            "fvdot za.h[w9, 4, vgx2], {z4.b, z5.b}, z6.b[3]"
        );
        assert_eq!(
            render(0xc1de_7faf),
            "fvdot za.h[w11, 7, vgx2], {z28.b, z29.b}, z14.b[7]"
        );
        assert_eq!(
            render(0xc1d2_0800),
            "fvdotb za.s[w8, 0, vgx4], {z0.b, z1.b}, z2.b[0]"
        );
        assert_eq!(
            render(0xc1d6_2c9e),
            "fvdott za.s[w9, 6, vgx4], {z4.b, z5.b}, z6.b[3]"
        );
        assert_eq!(
            render(0xc1de_6f97),
            "fvdott za.s[w11, 7, vgx4], {z28.b, z29.b}, z14.b[2]"
        );
        assert_eq!(render(0x8081_2008), "bmopa za0.s, p0/m, p1/m, z0.s, z1.s");
        assert_eq!(render(0x8081_2018), "bmops za0.s, p0/m, p1/m, z0.s, z1.s");
        assert_eq!(render(0x809e_dfeb), "bmopa za3.s, p7/m, p6/m, z31.s, z30.s");
    }

    #[test]
    fn renders_sme2_multi_vector_arithmetic() {
        // Z-register ADD, two and four registers: the tied destination/first-source group is
        // printed twice, matching the Arm ARM encoding line.
        assert_eq!(
            render(0xc165_a314),
            "add {z20.h, z21.h}, {z20.h, z21.h}, z5.h"
        );
        assert_eq!(
            render(0xc1ad_ab04),
            "add {z4.s - z7.s}, {z4.s - z7.s}, z13.s"
        );
        assert_eq!(
            render(0xc1a1_ab00),
            "add {z0.s - z3.s}, {z0.s - z3.s}, z1.s"
        );
        // ADD/SUB to ZA array vectors: one source group, group plus single register, group
        // plus group.
        assert_eq!(render(0xc1a0_1c10), "add za.s[w8, 0, vgx2], {z0.s, z1.s}");
        assert_eq!(
            render(0xc1e1_7f97),
            "add za.d[w11, 7, vgx4], {z28.d - z31.d}"
        );
        assert_eq!(render(0xc1a1_1c18), "sub za.s[w8, 0, vgx4], {z0.s - z3.s}");
        assert_eq!(
            render(0xc122_1818),
            "sub za.s[w8, 0, vgx2], {z0.s, z1.s}, z2.s"
        );
        assert_eq!(
            render(0xc17d_7a7f),
            "sub za.d[w11, 7, vgx4], {z19.d - z22.d}, z13.d"
        );
        assert_eq!(
            render(0xc1b0_5a95),
            "add za.s[w10, 5, vgx2], {z20.s, z21.s}, {z16.s, z17.s}"
        );
        assert_eq!(
            render(0xc1f9_7a9f),
            "sub za.d[w11, 7, vgx4], {z20.d - z23.d}, {z24.d - z27.d}"
        );
        // Floating-point add/subtract, including the FEAT_SME_B16B16 forms.
        assert_eq!(render(0xc1a0_1c00), "fadd za.s[w8, 0, vgx2], {z0.s, z1.s}");
        assert_eq!(render(0xc1a4_3cc3), "fadd za.h[w9, 3, vgx2], {z6.h, z7.h}");
        assert_eq!(
            render(0xc1e5_1e05),
            "bfadd za.h[w8, 5, vgx4], {z16.h - z19.h}"
        );
        assert_eq!(
            render(0xc1e5_5d8a),
            "bfsub za.h[w10, 2, vgx4], {z12.h - z15.h}"
        );
        assert_eq!(
            render(0xc1e0_1fc9),
            "fsub za.d[w8, 1, vgx2], {z30.d, z31.d}"
        );
    }

    #[test]
    fn renders_sme2_multi_vector_conversion() {
        // Narrowing conversions: one destination register fed by a two- or four-register
        // source group, consecutive or interleaved.
        assert_eq!(render(0xc120_e000), "fcvt z0.h, {z0.s, z1.s}");
        assert_eq!(render(0xc120_e020), "fcvtn z0.h, {z0.s, z1.s}");
        assert_eq!(render(0xc160_e000), "bfcvt z0.h, {z0.s, z1.s}");
        assert_eq!(render(0xc160_e020), "bfcvtn z0.h, {z0.s, z1.s}");
        assert_eq!(render(0xc123_e3df), "sqcvt z31.h, {z30.s, z31.s}");
        assert_eq!(render(0xc123_e020), "uqcvt z0.h, {z0.s, z1.s}");
        assert_eq!(render(0xc163_e000), "sqcvtu z0.h, {z0.s, z1.s}");
        assert_eq!(render(0xc133_e000), "sqcvt z0.b, {z0.s - z3.s}");
        assert_eq!(render(0xc133_e040), "sqcvtn z0.b, {z0.s - z3.s}");
        assert_eq!(render(0xc133_e060), "uqcvtn z0.b, {z0.s - z3.s}");
        assert_eq!(render(0xc173_e040), "sqcvtun z0.b, {z0.s - z3.s}");
        assert_eq!(render(0xc1b3_e000), "sqcvt z0.h, {z0.d - z3.d}");
        // Same-size group conversions.
        assert_eq!(render(0xc122_e000), "scvtf {z0.s, z1.s}, {z0.s, z1.s}");
        assert_eq!(render(0xc122_e020), "ucvtf {z0.s, z1.s}, {z0.s, z1.s}");
        assert_eq!(render(0xc121_e3de), "fcvtzs {z30.s, z31.s}, {z30.s, z31.s}");
        assert_eq!(render(0xc121_e020), "fcvtzu {z0.s, z1.s}, {z0.s, z1.s}");
        assert_eq!(render(0xc1ac_e000), "frinta {z0.s, z1.s}, {z0.s, z1.s}");
        assert_eq!(render(0xc1a8_e000), "frintn {z0.s, z1.s}, {z0.s, z1.s}");
        assert_eq!(render(0xc1a9_e000), "frintp {z0.s, z1.s}, {z0.s, z1.s}");
        assert_eq!(render(0xc1aa_e000), "frintm {z0.s, z1.s}, {z0.s, z1.s}");
        assert_eq!(render(0xc132_e000), "scvtf {z0.s - z3.s}, {z0.s - z3.s}");
        assert_eq!(render(0xc131_e020), "fcvtzu {z0.s - z3.s}, {z0.s - z3.s}");
        assert_eq!(render(0xc1bc_e000), "frinta {z0.s - z3.s}, {z0.s - z3.s}");
        // Widening conversion.
        assert_eq!(render(0xc1a0_e000), "fcvt {z0.s, z1.s}, z0.h");
        assert_eq!(render(0xc1a0_e3fe), "fcvt {z30.s, z31.s}, z31.h");
    }

    #[test]
    fn renders_sme2_za_multiply_accumulate() {
        assert_eq!(
            render(0xc122_1800),
            "fmla za.s[w8, 0, vgx2], {z0.s, z1.s}, z2.s"
        );
        assert_eq!(
            render(0xc133_3803),
            "fmla za.s[w9, 3, vgx4], {z0.s - z3.s}, z3.s"
        );
        assert_eq!(
            render(0xc162_1800),
            "fmla za.d[w8, 0, vgx2], {z0.d, z1.d}, z2.d"
        );
        assert_eq!(
            render(0xc122_1808),
            "fmls za.s[w8, 0, vgx2], {z0.s, z1.s}, z2.s"
        );
        assert_eq!(
            render(0xc122_1c00),
            "fmla za.h[w8, 0, vgx2], {z0.h, z1.h}, z2.h"
        );
        assert_eq!(
            render(0xc122_1c08),
            "fmls za.h[w8, 0, vgx2], {z0.h, z1.h}, z2.h"
        );
        assert_eq!(
            render(0xc162_1c00),
            "bfmla za.h[w8, 0, vgx2], {z0.h, z1.h}, z2.h"
        );
        assert_eq!(
            render(0xc162_1c08),
            "bfmls za.h[w8, 0, vgx2], {z0.h, z1.h}, z2.h"
        );
        // The "multiple vectors" shape prints the Zm group as well.
        assert_eq!(
            render(0xc1a2_1800),
            "fmla za.s[w8, 0, vgx2], {z0.s, z1.s}, {z2.s, z3.s}"
        );
        assert_eq!(
            render(0xc1a5_1800),
            "fmla za.s[w8, 0, vgx4], {z0.s - z3.s}, {z4.s - z7.s}"
        );
        assert_eq!(
            render(0xc1a2_1008),
            "fmla za.h[w8, 0, vgx2], {z0.h, z1.h}, {z2.h, z3.h}"
        );
        assert_eq!(
            render(0xc1e2_1008),
            "bfmla za.h[w8, 0, vgx2], {z0.h, z1.h}, {z2.h, z3.h}"
        );
    }

    #[test]
    fn renders_sme2_indexed_za_multiply_accumulate() {
        assert_eq!(
            render(0xc152_0400),
            "fmla za.s[w8, 0, vgx2], {z0.s, z1.s}, z2.s[1]"
        );
        assert_eq!(
            render(0xc156_2853),
            "fmls za.s[w9, 3, vgx2], {z2.s, z3.s}, z6.s[2]"
        );
        assert_eq!(
            render(0xc158_cc85),
            "fmla za.s[w10, 5, vgx4], {z4.s - z7.s}, z8.s[3]"
        );
        assert_eq!(
            render(0xc112_180a),
            "fmla za.h[w8, 2, vgx2], {z0.h, z1.h}, z2.h[5]"
        );
        assert_eq!(
            render(0xc116_7c99),
            "fmls za.h[w11, 1, vgx2], {z4.h, z5.h}, z6.h[7]"
        );
        assert_eq!(
            render(0xc114_3068),
            "bfmla za.h[w9, 0, vgx2], {z2.h, z3.h}, z4.h[1]"
        );
        assert_eq!(
            render(0xc11a_dd37),
            "bfmls za.h[w10, 7, vgx4], {z8.h - z11.h}, z10.h[6]"
        );
        assert_eq!(
            render(0xc1d2_0401),
            "fmla za.d[w8, 1, vgx2], {z0.d, z1.d}, z2.d[1]"
        );
        assert_eq!(
            render(0xc1d6_e090),
            "fmls za.d[w11, 0, vgx4], {z4.d - z7.d}, z6.d[0]"
        );
    }

    #[test]
    fn renders_sme2_f8f16_multiply_accumulate() {
        assert_eq!(render(0xc132_0c00), "fmlal za.h[w8, 0:1], z0.b, z2.b");
        assert_eq!(render(0xc132_0c01), "fmlal za.h[w8, 2:3], z0.b, z2.b");
        assert_eq!(render(0xc136_2c83), "fmlal za.h[w9, 6:7], z4.b, z6.b");
        assert_eq!(
            render(0xc122_0804),
            "fmlal za.h[w8, 0:1, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(
            render(0xc1a2_0821),
            "fmlal za.h[w8, 2:3, vgx2], {z0.b, z1.b}, {z2.b, z3.b}"
        );
        assert_eq!(
            render(0xc1a5_0820),
            "fmlal za.h[w8, 0:1, vgx4], {z0.b - z3.b}, {z4.b - z7.b}"
        );
        assert_eq!(
            render(0xc136_2885),
            "fmlal za.h[w9, 2:3, vgx4], {z4.b - z7.b}, z6.b"
        );
        assert_eq!(render(0xc1c2_0c08), "fmlal za.h[w8, 0:1], z0.b, z2.b[7]");
        assert_eq!(
            render(0xc192_1c3c),
            "fmlal za.h[w8, 0:1, vgx2], {z0.b, z1.b}, z2.b[15]"
        );
        assert_eq!(
            render(0xc196_98a5),
            "fmlal za.h[w8, 2:3, vgx4], {z4.b - z7.b}, z6.b[9]"
        );
    }

    #[test]
    fn renders_sme2_dot_products() {
        assert_eq!(
            render(0xc122_1400),
            "sdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(
            render(0xc132_1400),
            "sdot za.s[w8, 0, vgx4], {z0.b - z3.b}, z2.b"
        );
        assert_eq!(
            render(0xc1a2_1400),
            "sdot za.s[w8, 0, vgx2], {z0.b, z1.b}, {z2.b, z3.b}"
        );
        assert_eq!(
            render(0xc1a5_1400),
            "sdot za.s[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}"
        );
        assert_eq!(
            render(0xc122_1410),
            "udot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(
            render(0xc1a2_1408),
            "usdot za.s[w8, 0, vgx2], {z0.b, z1.b}, {z2.b, z3.b}"
        );
        assert_eq!(
            render(0xc122_1418),
            "sudot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(
            render(0xc122_1408),
            "usdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(
            render(0xc1a4_5455),
            "udot za.s[w10, 5, vgx2], {z2.b, z3.b}, {z4.b, z5.b}"
        );
        // FP and BFloat16 dot products use the same operand shape and suffixes.
        assert_eq!(
            render(0xc122_1000),
            "fdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h"
        );
        assert_eq!(
            render(0xc1a2_1000),
            "fdot za.s[w8, 0, vgx2], {z0.h, z1.h}, {z2.h, z3.h}"
        );
        assert_eq!(
            render(0xc122_1010),
            "bfdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h"
        );
        assert_eq!(
            render(0xc1a5_1010),
            "bfdot za.s[w8, 0, vgx4], {z0.h - z3.h}, {z4.h - z7.h}"
        );
        assert_eq!(
            render(0xc122_1008),
            "fdot za.h[w8, 0, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(
            render(0xc1a2_1020),
            "fdot za.h[w8, 0, vgx2], {z0.b, z1.b}, {z2.b, z3.b}"
        );
        assert_eq!(
            render(0xc122_1018),
            "fdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b"
        );
        assert_eq!(
            render(0xc1a5_1030),
            "fdot za.s[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}"
        );
        // 2-way and H-to-D forms select their source suffix through bits 22 and 3.
        assert_eq!(
            render(0xc162_1408),
            "sdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h"
        );
        assert_eq!(
            render(0xc1e2_1408),
            "sdot za.s[w8, 0, vgx2], {z0.h, z1.h}, {z2.h, z3.h}"
        );
        assert_eq!(
            render(0xc162_1400),
            "sdot za.d[w8, 0, vgx2], {z0.h, z1.h}, z2.h"
        );
        assert_eq!(
            render(0xc1e5_1400),
            "sdot za.d[w8, 0, vgx4], {z0.h - z3.h}, {z4.h - z7.h}"
        );
    }

    #[test]
    fn renders_sme2_indexed_dot_products() {
        // The by-element integer dot products carry the architectural index in brackets and
        // use the same {z..} group spelling as the non-indexed forms.
        let rows = [
            (0xc152_1020, "sdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b[0]"),
            (
                0xc156_dd25,
                "sdot za.s[w10, 5, vgx4], {z8.b - z11.b}, z6.b[3]",
            ),
            (0xc156_34b2, "udot za.s[w9, 2, vgx2], {z4.b, z5.b}, z6.b[1]"),
            (
                0xc15e_f9bf,
                "sudot za.s[w11, 7, vgx4], {z12.b - z15.b}, z14.b[2]",
            ),
            (
                0xc152_1c29,
                "usdot za.s[w8, 1, vgx2], {z0.b, z1.b}, z2.b[3]",
            ),
            (0xc152_1000, "sdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]"),
            (
                0xc156_b886,
                "sdot za.s[w9, 6, vgx4], {z4.h - z7.h}, z6.h[2]",
            ),
            (0xc152_1413, "udot za.s[w8, 3, vgx2], {z0.h, z1.h}, z2.h[1]"),
            (
                0xc15a_dd14,
                "udot za.s[w10, 4, vgx4], {z8.h - z11.h}, z10.h[3]",
            ),
            (0xc1d2_0008, "sdot za.d[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]"),
            (
                0xc1d6_a48f,
                "sdot za.d[w9, 7, vgx4], {z4.h - z7.h}, z6.h[1]",
            ),
            (0xc1d2_041a, "udot za.d[w8, 2, vgx2], {z0.h, z1.h}, z2.h[1]"),
            (
                0xc152_8020,
                "svdot za.s[w8, 0, vgx4], {z0.b - z3.b}, z2.b[0]",
            ),
            (
                0xc156_a4b3,
                "uvdot za.s[w9, 3, vgx4], {z4.b - z7.b}, z6.b[1]",
            ),
            (
                0xc15a_c93d,
                "suvdot za.s[w10, 5, vgx4], {z8.b - z11.b}, z10.b[2]",
            ),
            (
                0xc15e_edaf,
                "usvdot za.s[w11, 7, vgx4], {z12.b - z15.b}, z14.b[3]",
            ),
            (
                0xc152_0020,
                "svdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]",
            ),
            (
                0xc156_0cb2,
                "uvdot za.s[w8, 2, vgx2], {z4.h, z5.h}, z6.h[3]",
            ),
            (
                0xc1d2_8808,
                "svdot za.d[w8, 0, vgx4], {z0.h - z3.h}, z2.h[0]",
            ),
            (
                0xc1d6_ac9e,
                "uvdot za.d[w9, 6, vgx4], {z4.h - z7.h}, z6.h[1]",
            ),
            // FDOT/BFDOT and the FP8 FDOT pair by indexed element.
            (0xc152_1008, "fdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]"),
            (
                0xc15e_fd8f,
                "fdot za.s[w11, 7, vgx4], {z12.h - z15.h}, z14.h[3]",
            ),
            (
                0xc156_349a,
                "bfdot za.s[w9, 2, vgx2], {z4.h, z5.h}, z6.h[1]",
            ),
            (0xc1d2_0020, "fdot za.h[w8, 0, vgx2], {z0.b, z1.b}, z2.b[0]"),
            (
                0xc1df_2cab,
                "fdot za.h[w9, 3, vgx2], {z4.b, z5.b}, z15.b[7]",
            ),
            (
                0xc11f_f9cf,
                "fdot za.h[w11, 7, vgx4], {z12.b - z15.b}, z15.b[5]",
            ),
            (0xc152_0038, "fdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b[0]"),
            (
                0xc15f_4fbd,
                "fdot za.s[w10, 5, vgx2], {z28.b, z29.b}, z15.b[3]",
            ),
            (
                0xc156_a889,
                "fdot za.s[w9, 1, vgx4], {z4.b - z7.b}, z6.b[2]",
            ),
        ];
        for (word, text) in rows {
            assert_eq!(render(word), text, "word {word:#010x}");
        }
    }

    #[test]
    fn renders_sme_foundation() {
        // SMSTART/SMSTOP use the assembler's alias spellings.
        assert_eq!(render(0xd503_437f), "smstart sm");
        assert_eq!(render(0xd503_457f), "smstart za");
        assert_eq!(render(0xd503_477f), "smstart");
        assert_eq!(render(0xd503_427f), "smstop sm");
        assert_eq!(render(0xd503_447f), "smstop za");
        assert_eq!(render(0xd503_467f), "smstop");
        // ZERO masks, including the whole-array spelling and tile decomposition.
        assert_eq!(render(0xc008_00ff), "zero {za}");
        assert_eq!(render(0xc008_0011), "zero {za0.s}");
        assert_eq!(render(0xc008_0055), "zero {za0.h}");
        assert_eq!(render(0xc008_00aa), "zero {za1.h}");
        assert_eq!(render(0xc008_0003), "zero {za0.d, za1.d}");
        // MOVA, vector to tile and tile to vector.
        assert_eq!(render(0xc000_0000), "mova za0h.b[w12, 0], p0/m, z0.b");
        assert_eq!(render(0xc0c0_0006), "mova za3h.d[w12, 0], p0/m, z0.d");
        assert_eq!(render(0xc0c0_0009), "mova za4h.d[w12, 1], p0/m, z0.d");
        assert_eq!(render(0xc080_3caf), "mova za3h.s[w13, 3], p7/m, z5.s");
        assert_eq!(render(0xc080_8006), "mova za1v.s[w12, 2], p0/m, z0.s");
        assert_eq!(render(0xc002_0000), "mova z0.b, p0/m, za0h.b[w12, 0]");
        assert_eq!(render(0xc002_7dff), "mova z31.b, p7/m, za0h.b[w15, 15]");
        assert_eq!(render(0xc082_2de5), "mova z5.s, p3/m, za3h.s[w13, 3]");
        assert_eq!(render(0xc042_8904), "mova z4.h, p2/m, za1v.h[w12, 0]");
        assert_eq!(render(0xc0c2_84a3), "mova z3.d, p1/m, za2v.d[w12, 1]");
        // LD1/ST1 ZA tile-slice forms.
        assert_eq!(
            render(0xe01f_0000),
            "ld1b {za0h.b[w12, 0]}, p0/z, [x0, xzr]"
        );
        assert_eq!(
            render(0xe045_2c8f),
            "ld1h {za1h.h[w13, 7]}, p3/z, [x4, x5, lsl #1]"
        );
        assert_eq!(
            render(0xe087_54cf),
            "ld1w {za3h.s[w14, 3]}, p5/z, [x6, x7, lsl #2]"
        );
        assert_eq!(
            render(0xe0c9_650f),
            "ld1d {za7h.d[w15, 1]}, p1/z, [x8, x9, lsl #3]"
        );
        assert_eq!(
            render(0xe01f_8140),
            "ld1b {za0v.b[w12, 0]}, p0/z, [x10, xzr]"
        );
        assert_eq!(render(0xe03f_0000), "st1b {za0h.b[w12, 0]}, p0, [x0, xzr]");
        assert_eq!(
            render(0xe065_2c8f),
            "st1h {za1h.h[w13, 7]}, p3, [x4, x5, lsl #1]"
        );
        assert_eq!(
            render(0xe0e9_650f),
            "st1d {za7h.d[w15, 1]}, p1, [x8, x9, lsl #3]"
        );
        // ADDHA/ADDVA, including the FEAT_SME_I16I64 64-bit form.
        assert_eq!(render(0xc090_2000), "addha za0.s, p0/m, p1/m, z0.s");
        assert_eq!(render(0xc091_2000), "addva za0.s, p0/m, p1/m, z0.s");
        assert_eq!(render(0xc0d0_8c42), "addha za2.d, p3/m, p4/m, z2.d");
        assert_eq!(render(0xc0d1_8c42), "addva za2.d, p3/m, p4/m, z2.d");
        // Integer outer products, 8-bit sources to a 32-bit tile and 16-bit sources to a
        // 64-bit tile.
        assert_eq!(render(0xa082_2020), "smopa za0.s, p0/m, p1/m, z1.b, z2.b");
        assert_eq!(render(0xa1a2_2020), "umopa za0.s, p0/m, p1/m, z1.b, z2.b");
        assert_eq!(render(0xa084_6871), "smops za1.s, p2/m, p3/m, z3.b, z4.b");
        assert_eq!(render(0xa1a4_6871), "umops za1.s, p2/m, p3/m, z3.b, z4.b");
        assert_eq!(render(0xa0c6_b0a2), "smopa za2.d, p4/m, p5/m, z5.h, z6.h");
        assert_eq!(render(0xa1e8_f8f3), "umops za3.d, p6/m, p7/m, z7.h, z8.h");
        // The mixed-signedness 4-way outer products, both widths.
        assert_eq!(render(0xa0a5_6881), "sumopa za1.s, p2/m, p3/m, z4.b, z5.b");
        assert_eq!(render(0xa0a7_b0d2), "sumops za2.s, p4/m, p5/m, z6.b, z7.b");
        assert_eq!(render(0xa185_4483), "usmopa za3.s, p1/m, p2/m, z4.b, z5.b");
        assert_eq!(render(0xa181_2010), "usmops za0.s, p0/m, p1/m, z0.b, z1.b");
        assert_eq!(render(0xa0e5_6885), "sumopa za5.d, p2/m, p3/m, z4.h, z5.h");
        assert_eq!(render(0xa0e1_2016), "sumops za6.d, p0/m, p1/m, z0.h, z1.h");
        assert_eq!(render(0xa1c7_b0c7), "usmopa za7.d, p4/m, p5/m, z6.h, z7.h");
        assert_eq!(render(0xa1c3_6851), "usmops za1.d, p2/m, p3/m, z2.h, z3.h");
        // The bf16 widening outer products (FEAT_SME).
        assert_eq!(render(0x8185_6881), "bfmopa za1.s, p2/m, p3/m, z4.h, z5.h");
        assert_eq!(render(0x8187_b0d2), "bfmops za2.s, p4/m, p5/m, z6.h, z7.h");
        // Floating-point outer products.
        assert_eq!(render(0x8081_2000), "fmopa za0.s, p0/m, p1/m, z0.s, z1.s");
        assert_eq!(render(0x8081_2010), "fmops za0.s, p0/m, p1/m, z0.s, z1.s");
        assert_eq!(render(0x809c_97b2), "fmops za2.s, p5/m, p4/m, z29.s, z28.s");
        assert_eq!(render(0x80c3_8c42), "fmopa za2.d, p3/m, p4/m, z2.d, z3.d");
        assert_eq!(render(0x80c3_8c52), "fmops za2.d, p3/m, p4/m, z2.d, z3.d");
        // LDR/STR ZA.
        assert_eq!(render(0xe100_2062), "ldr za[w13, 2], [x3, #2, mul vl]");
        assert_eq!(render(0xe120_0060), "str za[w12, 0], [x3]");
        assert_eq!(render(0xe100_63cf), "ldr za[w15, 15], [x30, #15, mul vl]");
        // MOVA and LD1Q/ST1Q quadword forms.
        assert_eq!(render(0xc0c1_2045), "mova za5h.q[w13, 0], p0/m, z2.q");
        assert_eq!(render(0xc0c3_a0a2), "mova z2.q, p0/m, za5v.q[w13, 0]");
        assert_eq!(
            render(0xe1df_0005),
            "ld1q {za5h.q[w12, 0]}, p0/z, [x0, xzr, lsl #4]"
        );
        assert_eq!(
            render(0xe1ff_8005),
            "st1q {za5v.q[w12, 0]}, p0, [x0, xzr, lsl #4]"
        );
        // SME2 ZT0 movement, table zero and the debug-only scalar MOVT forms.
        assert_eq!(render(0xe11f_8000), "ldr zt0, [x0]");
        assert_eq!(render(0xe13f_83e0), "str zt0, [sp]");
        assert_eq!(render(0xc048_0001), "zero {zt0}");
        assert_eq!(render(0xc04e_03e0), "movt zt0[0], x0");
        assert_eq!(render(0xc04e_73fe), "movt zt0[56], x30");
        assert_eq!(render(0xc04c_13e2), "movt x2, zt0[8]");
        assert_eq!(render(0xc04f_23e5), "movt zt0[2, mul vl], z5");
        // LUTI2/LUTI4 consecutive destination groups.
        assert_eq!(render(0xc0cc_0040), "luti2 z0.b, zt0, z2[0]");
        assert_eq!(render(0xc0cf_c040), "luti2 z0.b, zt0, z2[15]");
        assert_eq!(render(0xc08d_d0c4), "luti2 {z4.h-z5.h}, zt0, z6[3]");
        assert_eq!(render(0xc08d_a148), "luti2 {z8.s-z11.s}, zt0, z10[1]");
        assert_eq!(render(0xc0ca_0040), "luti4 z0.b, zt0, z2[0]");
        assert_eq!(render(0xc08b_c040), "luti4 {z0.b-z1.b}, zt0, z2[3]");
        assert_eq!(render(0xc08b_9040), "luti4 {z0.h-z3.h}, zt0, z2[1]");
        // SME2 two-way integer outer products.
        assert_eq!(render(0xa080_0008), "smopa za0.s, p0/m, p0/m, z0.h, z0.h");
        assert_eq!(render(0xa180_0008), "umopa za0.s, p0/m, p0/m, z0.h, z0.h");
        assert_eq!(render(0xa086_8cba), "smops za2.s, p3/m, p4/m, z5.h, z6.h");
        assert_eq!(render(0xa19e_3ffb), "umops za3.s, p7/m, p1/m, z31.h, z30.h");

        // FEAT_SME2p1 multi-vector MOVA/MOVAZ and strided LUTI, FEAT_SME2p3 LUTI6 table
        // and FEAT_SME_MOP4 quarter-tile outer products.
        assert_eq!(render(0xc006_0c00), "mova {z0.d-z3.d}, za.d[w8, 0, vgx4]");
        assert_eq!(render(0xc004_0c00), "mova za.d[w8, 0, vgx4], {z0.d-z3.d}");
        assert_eq!(render(0xc006_0e00), "movaz {z0.d-z3.d}, za.d[w8, 0, vgx4]");
        assert_eq!(render(0xc006_0400), "mova {z0.b-z3.b}, za0h.b[w12, 0:3]");
        assert_eq!(render(0xc002_02a0), "movaz z0.b, za0h.b[w12, 5]");
        assert_eq!(
            render(0xc09c_80e0),
            "luti2 {z0.b, z4.b, z8.b, z12.b}, zt0, z7[0]"
        );
        assert_eq!(render(0xc09c_40e0), "luti2 {z0.b, z8.b}, zt0, z7[0]");
        assert_eq!(render(0xc08b_0040), "luti4 {z0.b-z3.b}, zt0, {z2-z3}");
        assert_eq!(
            render(0xc09b_0040),
            "luti4 {z0.b, z4.b, z8.b, z12.b}, zt0, {z2-z3}"
        );
        assert_eq!(render(0xc0c8_4000), "luti6 z0.b, zt0, z0");
        assert_eq!(render(0xc08a_0184), "luti6 {z4.b-z7.b}, zt0, {z3-z5}");
        assert_eq!(
            render(0xc09a_0113),
            "luti6 {z19.b, z23.b, z27.b, z31.b}, zt0, {z2-z4}"
        );
        assert_eq!(render(0x8000_4048), "smop4a za0.s, z2.h, z16.h");
        assert_eq!(render(0x8100_4048), "umop4a za0.s, z2.h, z16.h");
        assert_eq!(render(0x8020_4040), "sumop4a za0.s, z2.b, z16.b");
        assert_eq!(render(0xa0c0_0048), "smop4a za0.d, z2.h, z16.h");

        // SME2 strided predicate-as-counter groups and the non-temporal contiguous forms.
        assert_eq!(
            render(0xa104_5060),
            "ld1w {z0.s, z8.s}, pn12/z, [x3, x4, lsl #2]"
        );
        assert_eq!(
            render(0xa14e_f8a0),
            "ld1d {z0.d, z4.d, z8.d, z12.d}, pn14/z, [x5, #-8, mul vl]"
        );
        assert_eq!(
            render(0xa14f_1cd0),
            "ld1b {z16.b, z24.b}, pn15/z, [x6, #-2, mul vl]"
        );
        assert_eq!(render(0xa060_0001), "stnt1b {z0.b, z1.b}, pn8, [x0]");
        assert_eq!(render(0xa040_8845), "ldnt1b {z4.b - z7.b}, pn10/z, [x2]");

        // Optional FP/BF/FP8 outer products and quarter-tile MOP4 classes.
        assert_eq!(render(0x8183_2048), "fmopa za0.h, p0/m, p1/m, z2.h, z3.h");
        assert_eq!(render(0x8185_6899), "fmops za1.h, p2/m, p3/m, z4.h, z5.h");
        assert_eq!(render(0x81a3_2048), "bfmopa za0.h, p0/m, p1/m, z2.h, z3.h");
        assert_eq!(render(0x81a3_2040), "fmopa za0.s, p0/m, p1/m, z2.h, z3.h");
        assert_eq!(render(0x80a3_2048), "fmopa za0.h, p0/m, p1/m, z2.b, z3.b");
        assert_eq!(render(0x80a3_2040), "fmopa za0.s, p0/m, p1/m, z2.b, z3.b");
        assert_eq!(render(0x8000_0040), "fmop4a za0.s, z2.s, z16.s");
        assert_eq!(
            render(0x8012_0293),
            "fmop4s za3.s, {z4.s-z5.s}, {z18.s-z19.s}"
        );
        assert_eq!(render(0x80c0_000d), "fmop4a za5.d, z0.d, z16.d");
        assert_eq!(render(0x8100_0048), "fmop4a za0.h, z2.h, z16.h");
        assert_eq!(render(0x8120_0048), "bfmop4a za0.h, z2.h, z16.h");
        assert_eq!(render(0x8120_0040), "fmop4a za0.s, z2.h, z16.h");
        assert_eq!(render(0x8100_0040), "bfmop4a za0.s, z2.h, z16.h");
        assert_eq!(render(0x8020_0048), "fmop4a za0.h, z2.b, z16.b");
        assert_eq!(render(0x8020_0040), "fmop4a za0.s, z2.b, z16.b");
    }
}
