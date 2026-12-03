//! Decoder for the Armv8.1-A..Armv9.4-A scalar extensions that current toolchains and distro
//! binaries use: FEAT_CSSC, FEAT_MOPS, FEAT_LRCPC/LRCPC2/LRCPC3, non-hint FEAT_PAuth,
//! FEAT_JSCVT, FEAT_FlagM/FlagM2, FEAT_HBC, FEAT_WFxT, FEAT_SB, FEAT_SSBS, FEAT_DIT,
//! FEAT_DPB/DPB2, FEAT_RNG (via MRS) and the FEAT_SHA512/SHA3/SM3/SM4 Advanced SIMD crypto.
//!
//! Every key here is exact, and [`decode_ext`] runs before the family decoders, so an
//! encoding listed here can never be misread by an older, looser family mask.
//!
//! Wherever an extension is a new spelling of an existing operation the decoder reuses the
//! existing [`Op`]: rox runs on a TSO host and implements PAC as the identity transform, so
//! - LDAPR/LDAPUR/STLUR/LDIAPP/STILP (and the LRCPC3 writeback forms) are ordinary
//!   [`Op::LoadStore`]/[`Op::LoadStorePair`] accesses (x86 loads are acquire, stores release);
//! - RETAA/BRAA/BLRAA and friends are [`Op::Ret`]/[`Op::BranchReg`]/[`Op::BranchLinkReg`]
//!   (authentication of an unsigned pointer always succeeds and strips nothing);
//! - PACIA/AUTIA/XPACI and the other register forms leave Xd unchanged: [`Op::Nop`];
//! - LDRAA/LDRAB are 64-bit [`Op::LoadStore`] with the scaled 10-bit offset;
//! - BC.cond is [`Op::CondBranch`]; SB and DC CVAP/CVADP are [`Op::Nop`];
//! - WFET/WFIT are WFE/WFI;
//! - LDAP1/STL1 are the matching LD1/ST1 single-lane .D forms.
//!
//! The SHA-512/SHA-3/SM3/SM4 words are returned as [`Op::Simd`] and executed from the word.

use crate::{Cond, FlagMOp, MemAddr, MinMaxOp, MopsKind, MopsStage, Op, PstateField, Reg, SysOp};

#[inline]
fn bits(word: u32, hi: u32, lo: u32) -> u32 {
    (word >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}

#[inline]
fn sx(value: u32, width: u32) -> i64 {
    let shift = 64 - width;
    (((value as u64) << shift) as i64) >> shift
}

#[inline]
fn r0(word: u32) -> Reg {
    (word & 31) as Reg
}

#[inline]
fn r5(word: u32) -> Reg {
    ((word >> 5) & 31) as Reg
}

#[inline]
fn r16(word: u32) -> Reg {
    ((word >> 16) & 31) as Reg
}

/// Whether `word` is one of the FEAT_SHA512/SHA3/SM3/SM4 Advanced SIMD crypto encodings.
pub const fn is_sha3_sm_word(word: u32) -> bool {
    // SHA512H/SHA512H2/SHA512SU1/RAX1.
    (word & 0xFFE0_F000) == 0xCE60_8000
        // SM3PARTW1/SM3PARTW2/SM4EKEY (opcode 11 is unallocated).
        || ((word & 0xFFE0_F000) == 0xCE60_C000 && (word & 0xC00) != 0xC00)
        // SHA512SU0, SM4E.
        || (word & 0xFFFF_F800) == 0xCEC0_8000
        // EOR3, BCAX, SM3SS1 (Ra in bits 14:10).
        || (word & 0xFFE0_8000) == 0xCE00_0000
        || (word & 0xFFE0_8000) == 0xCE20_0000
        || (word & 0xFFE0_8000) == 0xCE40_0000
        // XAR.
        || (word & 0xFFE0_0000) == 0xCE80_0000
        // SM3TT1A/SM3TT1B/SM3TT2A/SM3TT2B.
        || (word & 0xFFE0_C000) == 0xCE40_8000
}

/// Decode one of the extension encodings, or return None to let the family decoders run.
pub(crate) fn decode_ext(word: u32, addr: u64) -> Option<Op> {
    // Fast reject on the top-level op0 group: everything handled here lives in the
    // branch/system (x101), data-processing-register (x101), load/store (x1x0) and
    // data-processing-immediate (100x) groups or the crypto block (0xCE).
    let is_64 = word & 0x8000_0000 != 0;

    // ---------------------------------------------------------------- CSSC
    // ABS/CNT/CTZ: sf 1 0 11010110 00000 0010 op Rn Rd.
    match word & 0x7FFF_FC00 {
        0x5AC0_2000 => {
            return Some(Op::Count {
                rd: r0(word),
                rn: r5(word),
                op: crate::CountOp::Abs,
                is_64,
            });
        }
        0x5AC0_1C00 => {
            return Some(Op::Count {
                rd: r0(word),
                rn: r5(word),
                op: crate::CountOp::Cnt,
                is_64,
            });
        }
        0x5AC0_1800 => {
            return Some(Op::Count {
                rd: r0(word),
                rn: r5(word),
                op: crate::CountOp::Ctz,
                is_64,
            });
        }
        _ => {}
    }
    // SMAX/UMAX/SMIN/UMIN (register): sf 0 0 11010110 Rm 0110 op Rn Rd.
    if (word & 0x7FE0_F000) == 0x1AC0_6000 {
        let op = match bits(word, 11, 10) {
            0 => MinMaxOp::Smax,
            1 => MinMaxOp::Umax,
            2 => MinMaxOp::Smin,
            _ => MinMaxOp::Umin,
        };
        return Some(Op::MinMax {
            rd: r0(word),
            rn: r5(word),
            rm: r16(word),
            imm: 0,
            use_imm: false,
            op,
            is_64,
        });
    }
    // SMAX/UMAX/SMIN/UMIN (immediate): sf 0 0 1000111 00 opc imm8 Rn Rd.
    if (word & 0x7FF0_0000) == 0x11C0_0000 {
        let imm8 = bits(word, 17, 10);
        let op = match bits(word, 19, 18) {
            0 => MinMaxOp::Smax,
            1 => MinMaxOp::Umax,
            2 => MinMaxOp::Smin,
            _ => MinMaxOp::Umin,
        };
        let imm = if op.signed() {
            sx(imm8, 8)
        } else {
            i64::from(imm8)
        };
        return Some(Op::MinMax {
            rd: r0(word),
            rn: r5(word),
            rm: 31,
            imm,
            use_imm: true,
            op,
            is_64,
        });
    }

    // ---------------------------------------------------------------- PAuth
    // PACIA..AUTDZB, XPACI/XPACD: 1 1 0 11010110 00001 opcode Rn Rd. PAC is the identity, so
    // every one leaves Xd unchanged. The Z forms and XPAC require Rn = 11111.
    if (word & 0xFFFF_8000) == 0xDAC1_0000 {
        let opcode = bits(word, 14, 10);
        let z_form = (0b01000..=0b01111).contains(&opcode) || opcode >= 0b10000;
        if opcode > 0b10001 || (z_form && r5(word) != 31) {
            return Some(Op::Unallocated);
        }
        return Some(Op::Nop);
    }
    // PACGA: 1 0 0 11010110 Rm 001100 Rn Rd.
    if (word & 0xFFE0_FC00) == 0x9AC0_3000 {
        return Some(Op::Pacga {
            rd: r0(word),
            rn: r5(word),
            rm: r16(word),
        });
    }
    // RETAA/RETAB.
    if word == 0xD65F_0BFF || word == 0xD65F_0FFF {
        return Some(Op::Ret { rn: 30 });
    }
    // BRAAZ/BRABZ, BLRAAZ/BLRABZ: Rm = 11111.
    if (word & 0xFFFF_F81F) == 0xD61F_081F {
        return Some(Op::BranchReg { rn: r5(word) });
    }
    if (word & 0xFFFF_F81F) == 0xD63F_081F {
        return Some(Op::BranchLinkReg { rn: r5(word) });
    }
    // BRAA/BRAB, BLRAA/BLRAB: the modifier register is ignored.
    if (word & 0xFFFF_F800) == 0xD71F_0800 {
        return Some(Op::BranchReg { rn: r5(word) });
    }
    if (word & 0xFFFF_F800) == 0xD73F_0800 {
        return Some(Op::BranchLinkReg { rn: r5(word) });
    }
    // LDRAA/LDRAB: 1 1 111 0 00 M S 1 imm9 W 1 Rn Rt; offset = SignExtend(S:imm9) << 3.
    if (word & 0xFF20_0400) == 0xF820_0400 {
        let s = bits(word, 22, 22);
        let imm = sx((s << 9) | bits(word, 20, 12), 10) << 3;
        let rn = r5(word);
        let rt = r0(word);
        let writeback = word & 0x800 != 0;
        if writeback && rt == rn && rn != 31 {
            return Some(Op::Unallocated);
        }
        let addr = if writeback {
            MemAddr::PreIndex { rn, imm }
        } else {
            MemAddr::Offset { rn, imm }
        };
        return Some(Op::LoadStore {
            rt,
            addr,
            size: 8,
            signed: false,
            load: true,
            reg64: true,
            vector: false,
        });
    }

    // ---------------------------------------------------------------- RCPC / RCPC2 / RCPC3
    // LDAPR/LDAPRH/LDAPRB: size 111000 1 0 1 11111 1100 00 Rn Rt.
    if (word & 0x3FFF_FC00) == 0x38BF_C000 {
        let size = 1u8 << bits(word, 31, 30);
        return Some(Op::LoadStore {
            rt: r0(word),
            addr: MemAddr::Offset {
                rn: r5(word),
                imm: 0,
            },
            size,
            signed: false,
            load: true,
            reg64: size == 8,
            vector: false,
        });
    }
    // The 011001 space: LDAPUR/STLUR (bits 21 = 0, 11:10 = 00), LDIAPP/STILP and the LRCPC3
    // writeback LDAPR/STLR (bit 21 = 0, 11:10 = 10) and the MOPS CPYF*/SET* (11:10 = 01).
    if (word & 0x3F00_0000) == 0x1900_0000 && word & 0x0020_0000 == 0 {
        return decode_011001(word);
    }
    // MOPS CPY* (o0 = 1): 00 011101 op1 0 Rs op2 01 Rn Rd.
    if (word & 0xFF20_0C00) == 0x1D00_0400 {
        return decode_mops(word);
    }
    // LDAPUR/STLUR (SIMD&FP): size 011101 opc 0 imm9 10 Rn Rt.
    if (word & 0x3F20_0C00) == 0x1D00_0800 {
        let size_bits = bits(word, 31, 30);
        let opc = bits(word, 23, 22);
        let (size, load) = match (size_bits, opc) {
            (0, 0) => (1u8, false),
            (0, 1) => (1, true),
            (0, 2) => (16, false),
            (0, 3) => (16, true),
            (1, 0) => (2, false),
            (1, 1) => (2, true),
            (2, 0) => (4, false),
            (2, 1) => (4, true),
            (3, 0) => (8, false),
            (3, 1) => (8, true),
            _ => return Some(Op::Unallocated),
        };
        return Some(Op::LoadStore {
            rt: r0(word),
            addr: MemAddr::Offset {
                rn: r5(word),
                imm: sx(bits(word, 20, 12), 9),
            },
            size,
            signed: false,
            load,
            reg64: true,
            vector: true,
        });
    }
    // LDAP1/STL1 {Vt.D}[index], [Xn]: 0 Q 001101 0 L 0 00001 100 0 01 Rn Rt. These are the
    // LD1/ST1 single-lane .D encodings with Rm = 00001 in the no-writeback form.
    if (word & 0xBFBF_FC00) == 0x0D01_8400 {
        return Some(Op::Simd {
            word: word & !0x0001_0000,
        });
    }

    // ---------------------------------------------------------------- JSCVT
    if (word & 0xFFFF_FC00) == 0x1E7E_0000 {
        return Some(Op::Fjcvtzs {
            rd: r0(word),
            rn: r5(word),
        });
    }

    // ---------------------------------------------------------------- SHA3/SHA512/SM3/SM4
    if word & 0xFF00_0000 == 0xCE00_0000 && is_sha3_sm_word(word) {
        return Some(Op::Simd { word });
    }

    // ---------------------------------------------------------------- FlagM / FlagM2
    match word {
        0xD500_401F => return Some(Op::FlagM { op: FlagMOp::Cfinv }),
        0xD500_403F => {
            return Some(Op::FlagM {
                op: FlagMOp::Xaflag,
            });
        }
        0xD500_405F => {
            return Some(Op::FlagM {
                op: FlagMOp::Axflag,
            });
        }
        // SB: a speculation barrier has no architectural effect here.
        0xD503_30FF => return Some(Op::Nop),
        _ => {}
    }
    // RMIF: 1 0 1 11010000 imm6 00001 Rn 0 mask.
    if (word & 0xFFE0_7C10) == 0xBA00_0400 {
        return Some(Op::FlagM {
            op: FlagMOp::Rmif {
                rn: r5(word),
                shift: bits(word, 20, 15) as u8,
                mask: bits(word, 3, 0) as u8,
            },
        });
    }
    // SETF8/SETF16: 0 0 1 11010000 000000 sz 0010 Rn 0 1101.
    if (word & 0xFFFF_BC1F) == 0x3A00_080D {
        return Some(Op::FlagM {
            op: FlagMOp::Setf {
                rn: r5(word),
                sixteen: word & 0x4000 != 0,
            },
        });
    }

    // ---------------------------------------------------------------- hints and PSTATE
    // BC.cond (FEAT_HBC): the same branch as B.cond with a consistency hint.
    if (word & 0xFF00_0010) == 0x5400_0010 {
        let imm = sx(bits(word, 23, 5), 19) << 2;
        return Some(Op::CondBranch {
            cond: Cond::from_bits(bits(word, 3, 0) as u8),
            target: addr.wrapping_add(imm as u64),
        });
    }
    // WFET/WFIT Xt (FEAT_WFxT): the timeout only bounds the wait.
    if (word & 0xFFFF_FFE0) == 0xD503_1000 {
        return Some(Op::System { op: SysOp::Wfe });
    }
    if (word & 0xFFFF_FFE0) == 0xD503_1020 {
        return Some(Op::System { op: SysOp::Wfi });
    }
    // DC CVAP / DC CVADP (FEAT_DPB/DPB2): persistence cleans are no-ops for this model.
    if (word & 0xFFFF_FEE0) == 0xD50B_7C20 {
        return Some(Op::Nop);
    }
    // SVE DUPM Zd.T, #imm: 00000101 11 0000 imm13 Zd.
    if (word & 0xFFFC_0000) == 0x05C0_0000 {
        return Some(match crate::decode::sve_logical_imm_from_word(word) {
            Some((imm, size)) => Op::SveDupm {
                zd: r0(word),
                imm,
                size,
            },
            None => Op::Unallocated,
        });
    }
    // MSR SSBS, #imm / MSR DIT, #imm: d503 4 000x op2 11111.
    if (word & 0xFFFF_FEFF) == 0xD503_403F {
        return Some(Op::MsrImm {
            field: PstateField::Ssbs,
            imm: bits(word, 8, 8) as u8,
        });
    }
    if (word & 0xFFFF_FEFF) == 0xD503_405F {
        return Some(Op::MsrImm {
            field: PstateField::Dit,
            imm: bits(word, 8, 8) as u8,
        });
    }
    None
}

/// The `size 011001 opc 0 ...` space with bit 21 clear.
fn decode_011001(word: u32) -> Option<Op> {
    let size_bits = bits(word, 31, 30);
    let opc = bits(word, 23, 22);
    let rn = r5(word);
    let rt = r0(word);
    match bits(word, 11, 10) {
        // LDAPUR/STLUR (FEAT_LRCPC2).
        0b00 => {
            let (size, signed, load, reg64) = match (size_bits, opc) {
                (_, 0) => (1u8 << size_bits, false, false, size_bits == 3),
                (_, 1) => (1u8 << size_bits, false, true, size_bits == 3),
                (0..=2, 2) => (1u8 << size_bits, true, true, true),
                (0 | 1, 3) => (1u8 << size_bits, true, true, false),
                _ => return Some(Op::Unallocated),
            };
            Some(Op::LoadStore {
                rt,
                addr: MemAddr::Offset {
                    rn,
                    imm: sx(bits(word, 20, 12), 9),
                },
                size,
                signed,
                load,
                reg64,
                vector: false,
            })
        }
        // MOPS CPYF* / SET*.
        0b01 => decode_mops(word),
        // FEAT_LRCPC3: LDIAPP/STILP (opc 00/01) and LDAPR post-index / STLR pre-index.
        0b10 => {
            if size_bits < 2 {
                return Some(Op::Unallocated);
            }
            let size = 1u8 << size_bits;
            let load = opc & 1 != 0;
            match opc {
                0 | 1 => {
                    let rt2 = r16(word);
                    let writeback = match bits(word, 15, 12) {
                        0b0000 => true,
                        0b0001 => false,
                        _ => return Some(Op::Unallocated),
                    };
                    let total = i64::from(size) * 2;
                    let addr = match (writeback, load) {
                        (false, _) => MemAddr::Offset { rn, imm: 0 },
                        (true, true) => MemAddr::PostIndex { rn, imm: total },
                        (true, false) => MemAddr::PreIndex { rn, imm: -total },
                    };
                    if load && rt == rt2 {
                        return Some(Op::Unallocated);
                    }
                    Some(Op::LoadStorePair {
                        rt,
                        rt2,
                        addr,
                        size,
                        load,
                        signed: false,
                        vector: false,
                    })
                }
                _ => {
                    // opc 11: LDAPR post-index; opc 10: STLR pre-index. Rm and bits 15:12
                    // must be zero.
                    if bits(word, 20, 12) != 0 {
                        return Some(Op::Unallocated);
                    }
                    let load = opc == 3;
                    let addr = if load {
                        MemAddr::PostIndex {
                            rn,
                            imm: i64::from(size),
                        }
                    } else {
                        MemAddr::PreIndex {
                            rn,
                            imm: -i64::from(size),
                        }
                    };
                    Some(Op::LoadStore {
                        rt,
                        addr,
                        size,
                        signed: false,
                        load,
                        reg64: size == 8,
                        vector: false,
                    })
                }
            }
        }
        _ => None,
    }
}

/// FEAT_MOPS: sz 011 o0 01 op1 0 Rs op2 01 Rn Rd.
fn decode_mops(word: u32) -> Option<Op> {
    if bits(word, 31, 30) != 0 {
        return Some(Op::Unallocated);
    }
    let o0 = word & 0x0400_0000 != 0;
    let op1 = bits(word, 23, 22);
    let op2 = bits(word, 15, 12);
    let rd = r0(word);
    let rs = r16(word);
    let rn = r5(word);
    let (kind, stage) = if op1 == 3 {
        if o0 {
            // SETGP/SETGM/SETGE (FEAT_MTE) are not implemented.
            return Some(Op::Unallocated);
        }
        let stage = match op2 >> 2 {
            0 => MopsStage::Prologue,
            1 => MopsStage::Main,
            2 => MopsStage::Epilogue,
            _ => return Some(Op::Unallocated),
        };
        (MopsKind::Set, stage)
    } else {
        let stage = match op1 {
            0 => MopsStage::Prologue,
            1 => MopsStage::Main,
            _ => MopsStage::Epilogue,
        };
        (if o0 { MopsKind::Cpy } else { MopsKind::CpyF }, stage)
    };
    // The register constraints (Rd, Rs, Rn distinct; Rd and Rn not 31; Rs not 31 for a copy)
    // are CONSTRAINED UNPREDICTABLE, and rox takes the UNDEFINED choice.
    let bad = rd == 31
        || rn == 31
        || rd == rn
        || (kind != MopsKind::Set && (rs == 31 || rs == rd || rs == rn))
        || (kind == MopsKind::Set && (rs == rd || rs == rn) && rs != 31);
    if bad {
        return Some(Op::Unallocated);
    }
    Some(Op::Mops {
        kind,
        stage,
        rd,
        rs,
        rn,
    })
}

#[cfg(test)]
mod tests {
    use crate::{
        AtomicOp, CountOp, FlagMOp, MemAddr, MemOrder, MinMaxOp, MopsKind, MopsStage, Op, Persona,
        PstateField, SysOp, decode, disasm, mem_order,
    };
    extern crate std;
    use std::string::String;

    fn op(word: u32) -> Op {
        decode(word, 0x1000, &Persona::MAX).op
    }

    fn text(word: u32) -> String {
        let mut out = String::new();
        disasm::write_inst(&decode(word, 0x1000, &Persona::MAX), &mut out).unwrap();
        out
    }

    #[test]
    fn cssc() {
        let count = |w| match op(w) {
            Op::Count { op, is_64, .. } => (op, is_64),
            other => panic!("{w:#x}: {other:?}"),
        };
        assert_eq!(count(0xDAC0_2041), (CountOp::Abs, true));
        assert_eq!(count(0x5AC0_1C41), (CountOp::Cnt, false));
        assert_eq!(count(0xDAC0_1841), (CountOp::Ctz, true));
        assert!(matches!(
            op(0x9AC3_6841),
            Op::MinMax {
                rd: 1,
                rn: 2,
                rm: 3,
                use_imm: false,
                op: MinMaxOp::Smin,
                is_64: true,
                ..
            }
        ));
        // smax x1, x2, #-128 (previously misread as ADD with bit 23 set).
        assert!(matches!(
            op(0x91C2_0041),
            Op::MinMax {
                imm: -128,
                use_imm: true,
                op: MinMaxOp::Smax,
                ..
            }
        ));
        assert!(matches!(
            op(0x91C7_FC41),
            Op::MinMax {
                imm: 255,
                op: MinMaxOp::Umax,
                ..
            }
        ));
        assert_eq!(text(0x11C9_FC41), "smin w1, w2, #127");
        assert_eq!(text(0xDAC0_1841), "ctz x1, x2");
    }

    #[test]
    fn pauth_is_identity() {
        // pacia/autdb/xpaci/paciza: previously RBIT/CLS/... in the dp1src group.
        for w in [
            0xDAC1_0041u32,
            0xDAC1_1FE1,
            0xDAC1_43E5,
            0xDAC1_23E3,
            0xDAC1_3FE3,
        ] {
            assert_eq!(op(w), Op::Nop, "{w:#x}");
        }
        assert_eq!(op(0xDAC1_2041), Op::Unallocated); // paciza with Rn != 31
        assert_eq!(op(0xD65F_0BFF), Op::Ret { rn: 30 });
        assert_eq!(op(0xD71F_0C3F), Op::BranchReg { rn: 1 });
        assert_eq!(op(0xD63F_089F), Op::BranchLinkReg { rn: 4 });
        assert_eq!(op(0xD73F_0822), Op::BranchLinkReg { rn: 1 });
        assert!(matches!(
            op(0xF860_0420),
            Op::LoadStore {
                addr: MemAddr::Offset { rn: 1, imm: -4096 },
                size: 8,
                load: true,
                ..
            }
        ));
        assert!(matches!(
            op(0xF83F_FC20),
            Op::LoadStore {
                addr: MemAddr::PreIndex { rn: 1, imm: 4088 },
                ..
            }
        ));
        assert!(matches!(
            op(0x9AC2_3020),
            Op::Pacga {
                rd: 0,
                rn: 1,
                rm: 2
            }
        ));
        assert_eq!(text(0xD65F_0BFF), "retaa");
        assert_eq!(text(0xDAC1_0041), "pacia");
    }

    #[test]
    fn rcpc_forms_are_ordered_accesses() {
        // ldapr x0, [x1] was a NOP (PRFM register) and ldapr w0, [sp] an LDRSW before.
        assert!(matches!(
            op(0xF8BF_C020),
            Op::LoadStore {
                rt: 0,
                addr: MemAddr::Offset { rn: 1, imm: 0 },
                size: 8,
                load: true,
                ..
            }
        ));
        assert!(matches!(
            op(0xB8BF_C3E0),
            Op::LoadStore {
                addr: MemAddr::Offset { rn: 31, imm: 0 },
                size: 4,
                signed: false,
                ..
            }
        ));
        assert!(matches!(
            op(0xD950_0020),
            Op::LoadStore {
                addr: MemAddr::Offset { imm: -256, .. },
                size: 8,
                load: true,
                ..
            }
        ));
        assert!(matches!(
            op(0x1980_3020),
            Op::LoadStore {
                size: 1,
                signed: true,
                reg64: true,
                load: true,
                ..
            }
        ));
        assert!(matches!(
            op(0x19C0_3020),
            Op::LoadStore {
                size: 1,
                signed: true,
                reg64: false,
                ..
            }
        ));
        assert!(matches!(
            op(0xD91F_8020),
            Op::LoadStore {
                load: false,
                size: 8,
                ..
            }
        ));
        assert!(matches!(
            op(0xD941_0840),
            Op::LoadStorePair {
                rt: 0,
                rt2: 1,
                addr: MemAddr::PostIndex { rn: 2, imm: 16 },
                load: true,
                ..
            }
        ));
        assert!(matches!(
            op(0x9901_0840),
            Op::LoadStorePair {
                addr: MemAddr::PreIndex { imm: -8, .. },
                size: 4,
                load: false,
                ..
            }
        ));
        assert!(matches!(
            op(0xD9C0_0820),
            Op::LoadStore {
                addr: MemAddr::PostIndex { imm: 8, .. },
                load: true,
                ..
            }
        ));
        assert!(matches!(
            op(0xD980_0820),
            Op::LoadStore {
                addr: MemAddr::PreIndex { imm: -8, .. },
                load: false,
                ..
            }
        ));
        assert!(matches!(
            op(0x1DC1_0820),
            Op::LoadStore {
                size: 16,
                vector: true,
                load: true,
                addr: MemAddr::Offset { imm: 16, .. },
                ..
            }
        ));
        assert_eq!(op(0x4D41_8420), Op::Simd { word: 0x4D40_8420 });
        assert_eq!(text(0xF8BF_C020), "ldapr x0, [x1]");
        assert_eq!(mem_order(0xF8BF_C020), MemOrder::AcquirePc);
        assert_eq!(mem_order(0xD91F_8020), MemOrder::Release);
        assert_eq!(mem_order(0xD941_1840), MemOrder::AcquirePc);
        assert_eq!(mem_order(0x0D01_8420), MemOrder::Release);
        assert_eq!(mem_order(0xC8DF_FC20), MemOrder::Acquire); // ldar x0, [x1]
        assert_eq!(mem_order(0x889F_FE9D), MemOrder::Release); // stlr w29, [x20]
        assert_eq!(mem_order(0xF940_0020), MemOrder::Plain);
    }

    #[test]
    fn lse_eor_and_set_decode_from_their_own_opcodes() {
        // ldeor w21, w1, [x6] (opc 010) / ldsetl w30, w1, [x6] (opc 011)
        assert!(matches!(
            op(0xB835_20C1),
            Op::Atomic {
                op: AtomicOp::Eor,
                ..
            }
        ));
        assert!(matches!(
            op(0xB87E_30C1),
            Op::Atomic {
                op: AtomicOp::Set,
                release: true,
                ..
            }
        ));
        assert_eq!(text(0xB835_20C1), "ldeor w21, w1, [x6]");
    }

    #[test]
    fn casp_decodes_with_size_and_ordering() {
        // casp x0, x1, x2, x3, [x4] / caspal w0, w1, w2, w3, [x4]
        assert_eq!(
            op(0x4820_7C82),
            Op::Atomic {
                rs: 0,
                rt: 2,
                rn: 4,
                size: 8,
                op: AtomicOp::Casp,
                acquire: false,
                release: false,
            }
        );
        assert_eq!(
            op(0x0860_FC82),
            Op::Atomic {
                rs: 0,
                rt: 2,
                rn: 4,
                size: 4,
                op: AtomicOp::Casp,
                acquire: true,
                release: true,
            }
        );
        assert_eq!(text(0x4820_7C82), "casp x0, x1, x2, x3, [x4]");
        // An odd register pair is unallocated.
        assert_eq!(op(0x4821_7C82), Op::Unallocated);
    }

    #[test]
    fn exclusive_pairs_decode_for_every_rt2() {
        // ldaxp x1, x2, [x0] / stlxp w3, x0, x1, [x2]: only Rt2 = 3 decoded before.
        assert!(matches!(
            op(0xC87F_8801),
            Op::LoadStoreExclusive {
                rt: 1,
                rt2: 2,
                pair: true,
                load: true,
                acquire: true,
                ..
            }
        ));
        assert!(matches!(
            op(0xC823_8440),
            Op::LoadStoreExclusive {
                rs: 3,
                rt: 0,
                rt2: 1,
                pair: true,
                load: false,
                release: true,
                ..
            }
        ));
    }

    #[test]
    fn mops() {
        assert_eq!(
            op(0x1901_0440),
            Op::Mops {
                kind: MopsKind::CpyF,
                stage: MopsStage::Prologue,
                rd: 0,
                rs: 1,
                rn: 2
            }
        );
        assert_eq!(
            op(0x1D81_0440),
            Op::Mops {
                kind: MopsKind::Cpy,
                stage: MopsStage::Epilogue,
                rd: 0,
                rs: 1,
                rn: 2
            }
        );
        assert_eq!(
            op(0x1D01_4440),
            Op::Mops {
                kind: MopsKind::Cpy,
                stage: MopsStage::Prologue,
                rd: 0,
                rs: 1,
                rn: 2
            }
        );
        assert_eq!(
            op(0x19C2_4420),
            Op::Mops {
                kind: MopsKind::Set,
                stage: MopsStage::Main,
                rd: 0,
                rs: 2,
                rn: 1
            }
        );
        assert_eq!(
            op(0x19C2_9420),
            Op::Mops {
                kind: MopsKind::Set,
                stage: MopsStage::Epilogue,
                rd: 0,
                rs: 2,
                rn: 1
            }
        );
        assert_eq!(op(0x1DC2_0420), Op::Unallocated); // setgp (MTE)
        assert_eq!(op(0x1901_0400), Op::Unallocated); // cpyfp with Rd == Rs
        assert_eq!(text(0x19C2_0420), "setp [x0]!, x1!, x2");
    }

    #[test]
    fn flags_hints_and_pstate() {
        assert_eq!(op(0xD500_401F), Op::FlagM { op: FlagMOp::Cfinv });
        assert_eq!(
            op(0xD500_405F),
            Op::FlagM {
                op: FlagMOp::Axflag
            }
        );
        assert_eq!(
            op(0xD500_403F),
            Op::FlagM {
                op: FlagMOp::Xaflag
            }
        );
        assert_eq!(
            op(0xBA01_8425),
            Op::FlagM {
                op: FlagMOp::Rmif {
                    rn: 1,
                    shift: 3,
                    mask: 5
                }
            }
        );
        assert_eq!(
            op(0x3A00_484D),
            Op::FlagM {
                op: FlagMOp::Setf {
                    rn: 2,
                    sixteen: true
                }
            }
        );
        assert!(matches!(
            op(0x5400_0051),
            Op::CondBranch { target: 0x1008, .. }
        ));
        assert_eq!(text(0x5400_0051), "bc.ne #0x1008");
        assert_eq!(op(0xD503_1001), Op::System { op: SysOp::Wfe });
        assert_eq!(op(0xD503_1022), Op::System { op: SysOp::Wfi });
        assert_eq!(op(0xD503_30FF), Op::Nop);
        assert_eq!(op(0xD50B_7C21), Op::Nop);
        assert_eq!(op(0xD50B_7D22), Op::Nop);
        assert_eq!(
            op(0xD503_413F),
            Op::MsrImm {
                field: PstateField::Ssbs,
                imm: 1
            }
        );
        assert_eq!(
            op(0xD503_405F),
            Op::MsrImm {
                field: PstateField::Dit,
                imm: 0
            }
        );
        assert!(matches!(op(0x1E7E_0020), Op::Fjcvtzs { rd: 0, rn: 1 }));
    }

    #[test]
    fn sha3_sm_words_are_simd() {
        for w in [
            0xCE62_8020u32,
            0xCE62_8420,
            0xCEC0_8020,
            0xCE62_8820,
            0xCE02_0C20,
            0xCE22_0C20,
            0xCE62_8C20,
            0xCE82_3420,
            0xCE42_0C20,
            0xCE42_9020,
            0xCE42_A420,
            0xCE42_B820,
            0xCE42_8C20,
            0xCE62_C020,
            0xCE62_C420,
            0xCEC0_8420,
            0xCE62_C820,
        ] {
            assert_eq!(op(w), Op::Simd { word: w }, "{w:#x}");
        }
    }

    #[test]
    fn older_families_reject_extension_space() {
        // ADD imm with bit 23 set (ADDG) and PRFM/LDR register forms with bits 11:10 != 10.
        assert_eq!(op(0x9180_0400), Op::Unallocated);
        assert!(!matches!(op(0xF8A0_1420), Op::Nop));
    }

    #[test]
    fn id_registers_follow_the_persona() {
        let base = Persona::BASELINE.id_regs();
        assert_eq!((base.isar0 >> 60) & 0xf, 0, "baseline has no RNDR");
        assert_eq!(base.isar2, 0);
        let max = Persona::MAX.id_regs();
        assert_eq!((max.isar0 >> 60) & 0xf, 1);
        assert_eq!((max.isar0 >> 32) & 0xf, 1); // SHA3
        assert_eq!((max.isar0 >> 12) & 0xf, 2); // SHA512
        assert_eq!((max.isar1 >> 20) & 0xf, 3); // LRCPC3
        assert_eq!((max.isar2 >> 52) & 0xf, 1); // CSSC
        assert_eq!((max.isar2 >> 16) & 0xf, 1); // MOPS
        let n2 = Persona::NEOVERSE_N2.id_regs();
        assert_eq!((n2.isar1 >> 20) & 0xf, 2);
        assert_eq!(n2.isar2 & (0xf << 52), 0);
        assert_eq!((n2.zfr0) & 0xf, 1);
    }
}
