//! The 128-bit VEX-encoded subset: `vmovdqu`/`vmovdqa`, the integer adds, `vpxor`,
//! `vpcmpeq*`, `vpshufb` and `vzeroupper`.
//!
//! Only the 128-bit forms (`VEX.L = 0`) are implemented: the T1 templates use VEX.128 to avoid
//! the legacy-SSE false dependencies and the SSE/AVX transition penalty. Two-byte VEX (`C5`) is
//! used whenever the encoding allows it, three-byte VEX (`C4`) otherwise.

use crate::asm::Assembler;
use crate::encode::{Rm, plan_rm};
use crate::error::Error;
use crate::mem::Mem;
use crate::reg::{Reg, Size, Xmm};

/// VEX mandatory-prefix encoding for `66`.
const PP_66: u8 = 1;
/// VEX mandatory-prefix encoding for `F3`.
const PP_F3: u8 = 2;

/// VEX map for the `0F` escape.
const MAP_0F: u8 = 1;
/// VEX map for the `0F 38` escape.
const MAP_0F38: u8 = 2;

/// The register number of an XMM operand, for ModRM.
fn xmm_reg(x: Xmm) -> Reg {
    Reg::raw(x.num(), Size::D32)
}

impl Assembler {
    /// Emit one VEX-encoded instruction with a ModRM r/m operand.
    ///
    /// `vvvv` is the logical (not inverted) second source register; `0` for instructions that
    /// do not use it, which encodes as `1111b` in the VEX payload as the SDM requires.
    fn vex_op(
        &mut self,
        pp: u8,
        map: u8,
        opcode: u8,
        vvvv: u8,
        dst: Xmm,
        rm: Rm<'_>,
    ) -> Result<(), Error> {
        let plan = plan_rm(dst.num(), rm)?;
        let r = u8::from(dst.num() >= 8);
        let x = u8::from(plan.rex_x);
        let b = u8::from(plan.rex_b);
        let vvvv = (!vvvv) & 0x0F;
        if map == MAP_0F && x == 0 && b == 0 {
            // 2-byte VEX: map 0F, W=0, X=0, B=0.
            let payload = (u8::from(r == 0) << 7) | (vvvv << 3) | pp;
            self.raw(&[0xC5, payload])?;
        } else {
            let payload =
                (u8::from(r == 0) << 7) | (u8::from(x == 0) << 6) | (u8::from(b == 0) << 5) | map;
            self.raw(&[0xC4, payload, (vvvv << 3) | pp])?;
        }
        self.byte(opcode)?;
        self.raw(plan.bytes())
    }
}

impl Assembler {
    /// `vmovdqu dst, src`: 128-bit unaligned move between XMM registers.
    pub fn vmovdqu(&mut self, dst: Xmm, src: Xmm) -> Result<(), Error> {
        self.vex_op(PP_F3, MAP_0F, 0x6F, 0, dst, Rm::Reg(xmm_reg(src)))
    }

    /// `vmovdqu dst, [src]`: 128-bit unaligned load.
    pub fn vmovdqu_load(&mut self, dst: Xmm, src: &Mem) -> Result<(), Error> {
        self.vex_op(PP_F3, MAP_0F, 0x6F, 0, dst, Rm::Mem(src))
    }

    /// `vmovdqu [dst], src`: 128-bit unaligned store.
    pub fn vmovdqu_store(&mut self, dst: &Mem, src: Xmm) -> Result<(), Error> {
        self.vex_op(PP_F3, MAP_0F, 0x7F, 0, src, Rm::Mem(dst))
    }

    /// `vmovdqa dst, src`: 128-bit aligned move between XMM registers.
    pub fn vmovdqa(&mut self, dst: Xmm, src: Xmm) -> Result<(), Error> {
        self.vex_op(PP_66, MAP_0F, 0x6F, 0, dst, Rm::Reg(xmm_reg(src)))
    }

    /// `vmovdqa dst, [src]`: 128-bit aligned load.
    pub fn vmovdqa_load(&mut self, dst: Xmm, src: &Mem) -> Result<(), Error> {
        self.vex_op(PP_66, MAP_0F, 0x6F, 0, dst, Rm::Mem(src))
    }

    /// `vmovdqa [dst], src`: 128-bit aligned store.
    pub fn vmovdqa_store(&mut self, dst: &Mem, src: Xmm) -> Result<(), Error> {
        self.vex_op(PP_66, MAP_0F, 0x7F, 0, src, Rm::Mem(dst))
    }

    /// `vmovq dst, [src]`: 64-bit load into the low quadword, the rest of `dst` zeroed.
    pub fn vmovq_load(&mut self, dst: Xmm, src: &Mem) -> Result<(), Error> {
        self.vex_op(PP_F3, MAP_0F, 0x7E, 0, dst, Rm::Mem(src))
    }

    /// `vmovd dst, [src]`: 32-bit load into the low doubleword, the rest of `dst` zeroed.
    pub fn vmovd_load(&mut self, dst: Xmm, src: &Mem) -> Result<(), Error> {
        self.vex_op(PP_66, MAP_0F, 0x6E, 0, dst, Rm::Mem(src))
    }

    /// `vmovd [dst], src`: store the low doubleword of `src`.
    pub fn vmovd_store(&mut self, dst: &Mem, src: Xmm) -> Result<(), Error> {
        self.vex_op(PP_66, MAP_0F, 0x7E, 0, src, Rm::Mem(dst))
    }

    /// `vmovq [dst], src`: store the low quadword of `src`.
    pub fn vmovq_store(&mut self, dst: &Mem, src: Xmm) -> Result<(), Error> {
        self.vex_op(PP_66, MAP_0F, 0xD6, 0, src, Rm::Mem(dst))
    }

    /// `vzeroupper`: zero the upper halves of all YMM registers.
    ///
    /// This is the standard AVX/SSE transition fixup, emitted at template boundaries when the
    /// block used VEX instructions and returns to caller code that may use legacy SSE.
    pub fn vzeroupper(&mut self) -> Result<(), Error> {
        // VEX.128.0F.WIG 77 with no ModRM and vvvv = 1111b: C5 F8 77.
        self.raw(&[0xC5, 0xF8, 0x77])
    }
}

/// Generate the three-operand `VEX.NDS.128` wrappers.
macro_rules! vex_nds {
    ($(($name:ident, $mname:ident, $pp:expr, $map:expr, $op:expr)),* $(,)?) => {
        impl Assembler {
            $(
                #[doc = concat!("`", stringify!($name), " dst, src1, src2` on XMM registers.")]
                pub fn $name(&mut self, dst: Xmm, src1: Xmm, src2: Xmm) -> Result<(), Error> {
                    self.vex_op($pp, $map, $op, src1.num(), dst, Rm::Reg(xmm_reg(src2)))
                }

                #[doc = concat!("`", stringify!($mname), " dst, src1, [src2]` from memory.")]
                pub fn $mname(&mut self, dst: Xmm, src1: Xmm, src2: &Mem) -> Result<(), Error> {
                    self.vex_op($pp, $map, $op, src1.num(), dst, Rm::Mem(src2))
                }
            )*
        }
    };
}

vex_nds!(
    (vpaddb, vpaddb_m, PP_66, MAP_0F, 0xFC),
    (vpaddw, vpaddw_m, PP_66, MAP_0F, 0xFD),
    (vpaddd, vpaddd_m, PP_66, MAP_0F, 0xFE),
    (vpaddq, vpaddq_m, PP_66, MAP_0F, 0xD4),
    (vpxor, vpxor_m, PP_66, MAP_0F, 0xEF),
    (vpcmpeqb, vpcmpeqb_m, PP_66, MAP_0F, 0x74),
    (vpcmpeqw, vpcmpeqw_m, PP_66, MAP_0F, 0x75),
    (vpcmpeqd, vpcmpeqd_m, PP_66, MAP_0F, 0x76),
    (vpcmpeqq, vpcmpeqq_m, PP_66, MAP_0F38, 0x29),
    (vpshufb, vpshufb_m, PP_66, MAP_0F38, 0x00),
    (vpsrlvd, vpsrlvd_m, PP_66, MAP_0F38, 0x45),
    (vpsravd, vpsravd_m, PP_66, MAP_0F38, 0x46),
    (vpsllvd, vpsllvd_m, PP_66, MAP_0F38, 0x47),
);

/// The r/m operand of [Assembler::vex]: a vector register, a memory operand, or a 16/32-byte
/// constant at a label, reached RIP-relatively.
#[derive(Clone, Copy, Debug)]
pub enum VexRm<'a> {
    /// `xmm`/`ymm` register number (0..=15).
    Reg(u8),
    /// A memory operand.
    Mem(&'a Mem),
    /// `[rip + label]`.
    Label(crate::label::Label),
}

/// The fixed part of one VEX instruction: prefix, map, `W`, `L` and opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VexOp {
    /// Mandatory prefix: 0 none, 1 `66`, 2 `F3`, 3 `F2`.
    pub pp: u8,
    /// Opcode map: 1 `0F`, 2 `0F 38`, 3 `0F 3A`.
    pub map: u8,
    /// `VEX.W`.
    pub w: bool,
    /// `VEX.L`: 256-bit (`ymm`) operation.
    pub l: bool,
    /// The opcode byte.
    pub opcode: u8,
}

impl Assembler {
    /// Emit any VEX instruction: `reg` is ModRM.reg (a register or an opcode extension),
    /// `vvvv` the logical second source (0 when unused), `rm` the r/m operand and `imm` an
    /// optional trailing immediate byte.
    pub fn vex(
        &mut self,
        op: VexOp,
        reg: u8,
        vvvv: u8,
        rm: VexRm<'_>,
        imm: Option<u8>,
    ) -> Result<(), Error> {
        if reg > 15 || vvvv > 15 || op.pp > 3 || !(1..=3).contains(&op.map) {
            return Err(Error::BadRegister(reg.max(vvvv)));
        }
        let (rex_x, rex_b) = match rm {
            VexRm::Reg(r) => {
                if r > 15 {
                    return Err(Error::BadRegister(r));
                }
                (false, r >= 8)
            }
            VexRm::Mem(mem) => {
                let plan = plan_rm(reg & 7, Rm::Mem(mem))?;
                (plan.rex_x, plan.rex_b)
            }
            VexRm::Label(_) => (false, false),
        };
        let r = reg >= 8;
        let nvvvv = (!vvvv) & 0x0F;
        let l = u8::from(op.l);
        if op.map == MAP_0F && !rex_x && !rex_b && !op.w {
            self.raw(&[0xC5, (u8::from(!r) << 7) | (nvvvv << 3) | (l << 2) | op.pp])?;
        } else {
            self.raw(&[
                0xC4,
                (u8::from(!r) << 7) | (u8::from(!rex_x) << 6) | (u8::from(!rex_b) << 5) | op.map,
                (u8::from(op.w) << 7) | (nvvvv << 3) | (l << 2) | op.pp,
            ])?;
        }
        self.byte(op.opcode)?;
        match rm {
            VexRm::Reg(rr) => self.byte(0xC0 | ((reg & 7) << 3) | (rr & 7))?,
            VexRm::Mem(mem) => {
                let plan = plan_rm(reg & 7, Rm::Mem(mem))?;
                self.raw(plan.bytes())?;
            }
            VexRm::Label(label) => {
                // mod 00, rm 101: [rip + disp32]; the displacement is relative to the end of
                // the instruction, which the immediate (if any) follows.
                self.byte(((reg & 7) << 3) | 0x05)?;
                self.rel32(label, -i64::from(u8::from(imm.is_some())))?;
            }
        }
        if let Some(imm) = imm {
            self.byte(imm)?;
        }
        Ok(())
    }
}
