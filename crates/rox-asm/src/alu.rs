//! Integer ALU, unary, multiply/divide, shift, condition-code and stack emitters.
//!
//! These are inherent methods on [`Assembler`]; they live in their own module so that the core
//! (buffer, labels, fixups) stays small.

use crate::asm::Assembler;
use crate::cond::Cond;
use crate::encode::{Rm, immediate, same_size};
use crate::error::Error;
use crate::mem::Mem;
use crate::reg::{Reg, Size};

/// A two-operand integer ALU operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AluOp {
    /// Add.
    Add,
    /// Bitwise or.
    Or,
    /// Bitwise and.
    And,
    /// Subtract.
    Sub,
    /// Bitwise exclusive or.
    Xor,
    /// Compare (subtract without writing the result).
    Cmp,
    /// Add with carry (`dst + src + CF`).
    Adc,
    /// Subtract with borrow (`dst - src - CF`).
    Sbb,
}

impl AluOp {
    /// Opcode base: `base` is the r/m,r form, `base + 2` the r,r/m form, `base + 1`/`+3` the
    /// same two forms at 16/32/64 bits.
    const fn base(self) -> u8 {
        match self {
            AluOp::Add => 0x00,
            AluOp::Or => 0x08,
            AluOp::And => 0x20,
            AluOp::Sub => 0x28,
            AluOp::Xor => 0x30,
            AluOp::Cmp => 0x38,
            AluOp::Adc => 0x10,
            AluOp::Sbb => 0x18,
        }
    }

    /// The ModRM.reg opcode extension for the immediate forms (`80`/`81`/`83`).
    const fn ext(self) -> u8 {
        match self {
            AluOp::Add => 0,
            AluOp::Or => 1,
            AluOp::And => 4,
            AluOp::Sub => 5,
            AluOp::Xor => 6,
            AluOp::Cmp => 7,
            AluOp::Adc => 2,
            AluOp::Sbb => 3,
        }
    }
}

/// A shift or rotate operation (ModRM.reg extension of opcode group 2).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShiftOp {
    /// Rotate left.
    Rol,
    /// Rotate right.
    Ror,
    /// Rotate left through carry.
    Rcl,
    /// Rotate right through carry.
    Rcr,
    /// Shift left (`sal` is the same encoding).
    Shl,
    /// Logical shift right.
    Shr,
    /// Arithmetic shift right.
    Sar,
}

impl ShiftOp {
    /// The ModRM.reg opcode extension of this operation.
    const fn ext(self) -> u8 {
        match self {
            ShiftOp::Rol => 0,
            ShiftOp::Ror => 1,
            ShiftOp::Rcl => 2,
            ShiftOp::Rcr => 3,
            ShiftOp::Shl => 4,
            ShiftOp::Shr => 5,
            ShiftOp::Sar => 7,
        }
    }
}

/// How much to shift by.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShiftCount {
    /// Shift by one (`D0`/`D1`).
    One,
    /// Shift by an 8-bit immediate (`C0`/`C1`).
    Imm(u8),
    /// Shift by `cl` (`D2`/`D3`).
    Cl,
}

impl Assembler {
    /// The `lock` prefix (`F0`) for the next instruction, which must be a read-modify-write
    /// with a memory destination (`cmpxchg`, `xadd`, an ALU op, ...).
    pub fn lock(&mut self) -> Result<(), Error> {
        self.raw(&[0xF0])
    }

    /// `cmpxchg [dst], src`: compare `al/ax/eax/rax` (the width of `src`) with `[dst]`; store
    /// `src` when equal (ZF=1), otherwise load `[dst]` into the accumulator (ZF=0). Prefix with
    /// [`Assembler::lock`] for an atomic exchange.
    pub fn cmpxchg_mr(&mut self, dst: &Mem, src: Reg) -> Result<(), Error> {
        let opcode: &[u8] = if src.size() == Size::B8 {
            &[0x0F, 0xB0]
        } else {
            &[0x0F, 0xB1]
        };
        self.enc(src.size(), opcode, src.num(), Rm::Mem(dst), &[src])
    }

    /// `xadd [dst], src`: `src` receives the old `[dst]`, `[dst]` the sum.
    pub fn xadd_mr(&mut self, dst: &Mem, src: Reg) -> Result<(), Error> {
        let opcode: &[u8] = if src.size() == Size::B8 {
            &[0x0F, 0xC0]
        } else {
            &[0x0F, 0xC1]
        };
        self.enc(src.size(), opcode, src.num(), Rm::Mem(dst), &[src])
    }

    /// `xchg [dst], src` (implicitly locked).
    pub fn xchg_mr(&mut self, dst: &Mem, src: Reg) -> Result<(), Error> {
        let opcode: &[u8] = if src.size() == Size::B8 {
            &[0x86]
        } else {
            &[0x87]
        };
        self.enc(src.size(), opcode, src.num(), Rm::Mem(dst), &[src])
    }

    /// `cmpxchg16b [dst]`: compare `rdx:rax` with the 16 bytes at `dst` (which must be 16-byte
    /// aligned); store `rcx:rbx` when equal (ZF=1), otherwise load them into `rdx:rax`. Prefix
    /// with [`Assembler::lock`] for an atomic exchange.
    pub fn cmpxchg16b_m(&mut self, dst: &Mem) -> Result<(), Error> {
        self.enc(Size::Q64, &[0x0F, 0xC7], 1, Rm::Mem(dst), &[])
    }

    /// `op dst, src` with both operands in registers of the same width.
    pub fn alu_rr(&mut self, op: AluOp, dst: Reg, src: Reg) -> Result<(), Error> {
        let size = same_size(dst, src)?;
        let opcode = [op.base() + if size == Size::B8 { 0 } else { 1 }];
        self.enc(size, &opcode, src.num(), Rm::Reg(dst), &[dst, src])
    }

    /// `op dst, [src]`: the destination is the ModRM.reg operand.
    pub fn alu_rm(&mut self, op: AluOp, dst: Reg, src: &Mem) -> Result<(), Error> {
        let opcode = [op.base() + if dst.size() == Size::B8 { 2 } else { 3 }];
        self.enc(dst.size(), &opcode, dst.num(), Rm::Mem(src), &[dst])
    }

    /// `op [dst], src`: the destination is the memory operand and `src` the ModRM.reg.
    pub fn alu_mr(&mut self, op: AluOp, dst: &Mem, src: Reg) -> Result<(), Error> {
        let opcode = [op.base() + if src.size() == Size::B8 { 0 } else { 1 }];
        self.enc(src.size(), &opcode, src.num(), Rm::Mem(dst), &[src])
    }

    /// `op dst, imm`, using the shortest legal immediate form.
    ///
    /// For 16/32/64-bit destinations the sign-extended `83 /r ib` form is used when the
    /// immediate fits in `i8`; otherwise `81 /r` with a full-width immediate.
    pub fn alu_ri(&mut self, op: AluOp, dst: Reg, imm: i64) -> Result<(), Error> {
        let size = dst.size();
        if size == Size::B8 {
            let (bytes, len) = immediate(imm, Size::B8)?;
            self.enc_imm(size, &[0x80], op.ext(), Rm::Reg(dst), &[dst], bytes, len)
        } else if (-128..=127).contains(&imm) {
            self.enc_imm(
                size,
                &[0x83],
                op.ext(),
                Rm::Reg(dst),
                &[dst],
                imm.to_le_bytes(),
                1,
            )
        } else {
            let (bytes, len) = immediate(imm, size)?;
            self.enc_imm(size, &[0x81], op.ext(), Rm::Reg(dst), &[dst], bytes, len)
        }
    }

    /// `op [dst], imm`.
    pub fn alu_mi(&mut self, op: AluOp, dst: &Mem, imm: i64, size: Size) -> Result<(), Error> {
        if size == Size::B8 {
            let (bytes, len) = immediate(imm, Size::B8)?;
            self.enc_imm(size, &[0x80], op.ext(), Rm::Mem(dst), &[], bytes, len)
        } else if (-128..=127).contains(&imm) {
            self.enc_imm(
                size,
                &[0x83],
                op.ext(),
                Rm::Mem(dst),
                &[],
                imm.to_le_bytes(),
                1,
            )
        } else {
            let (bytes, len) = immediate(imm, size)?;
            self.enc_imm(size, &[0x81], op.ext(), Rm::Mem(dst), &[], bytes, len)
        }
    }

    /// `test a, b` with both operands in registers of the same width.
    ///
    /// `test` is commutative, so the operand order only decides which one is ModRM.reg.
    pub fn test_rr(&mut self, a: Reg, b: Reg) -> Result<(), Error> {
        let size = same_size(a, b)?;
        let opcode: &[u8] = if size == Size::B8 { &[0x84] } else { &[0x85] };
        self.enc(size, opcode, b.num(), Rm::Reg(a), &[a, b])
    }

    /// `test reg, [mem]`.
    pub fn test_rm(&mut self, a: Reg, b: &Mem) -> Result<(), Error> {
        let opcode: &[u8] = if a.size() == Size::B8 {
            &[0x84]
        } else {
            &[0x85]
        };
        self.enc(a.size(), opcode, a.num(), Rm::Mem(b), &[a])
    }

    /// `test [mem], reg`.
    pub fn test_mr(&mut self, a: &Mem, b: Reg) -> Result<(), Error> {
        let opcode: &[u8] = if b.size() == Size::B8 {
            &[0x84]
        } else {
            &[0x85]
        };
        self.enc(b.size(), opcode, b.num(), Rm::Mem(a), &[b])
    }

    /// `test dst, imm` (`F6`/`F7 /0`).
    pub fn test_ri(&mut self, dst: Reg, imm: i64) -> Result<(), Error> {
        let opcode: &[u8] = if dst.size() == Size::B8 {
            &[0xF6]
        } else {
            &[0xF7]
        };
        let (bytes, len) = immediate(imm, dst.size())?;
        self.enc_imm(dst.size(), opcode, 0, Rm::Reg(dst), &[dst], bytes, len)
    }

    /// `test [dst], imm` (`F6`/`F7 /0`).
    pub fn test_mi(&mut self, dst: &Mem, imm: i64, size: Size) -> Result<(), Error> {
        let opcode: &[u8] = if size == Size::B8 { &[0xF6] } else { &[0xF7] };
        let (bytes, len) = immediate(imm, size)?;
        self.enc_imm(size, opcode, 0, Rm::Mem(dst), &[], bytes, len)
    }
}

/// Generate the named ALU convenience wrappers (`add_rr`, `sub_ri`, `cmp_mi`, ...).
macro_rules! alu_named {
    ($(($rr:ident, $rm:ident, $mr:ident, $ri:ident, $mi:ident, $op:ident)),* $(,)?) => {
        impl Assembler {
            $(
                #[doc = concat!("`", stringify!($rr), "` is [`Assembler::alu_rr`] with `AluOp::", stringify!($op), "`.")]
                pub fn $rr(&mut self, dst: Reg, src: Reg) -> Result<(), Error> {
                    self.alu_rr(AluOp::$op, dst, src)
                }

                #[doc = concat!("`", stringify!($rm), "` is [`Assembler::alu_rm`] with `AluOp::", stringify!($op), "`.")]
                pub fn $rm(&mut self, dst: Reg, src: &Mem) -> Result<(), Error> {
                    self.alu_rm(AluOp::$op, dst, src)
                }

                #[doc = concat!("`", stringify!($mr), "` is [`Assembler::alu_mr`] with `AluOp::", stringify!($op), "`.")]
                pub fn $mr(&mut self, dst: &Mem, src: Reg) -> Result<(), Error> {
                    self.alu_mr(AluOp::$op, dst, src)
                }

                #[doc = concat!("`", stringify!($ri), "` is [`Assembler::alu_ri`] with `AluOp::", stringify!($op), "`.")]
                pub fn $ri(&mut self, dst: Reg, imm: i64) -> Result<(), Error> {
                    self.alu_ri(AluOp::$op, dst, imm)
                }

                #[doc = concat!("`", stringify!($mi), "` is [`Assembler::alu_mi`] with `AluOp::", stringify!($op), "`.")]
                pub fn $mi(&mut self, dst: &Mem, imm: i64, size: Size) -> Result<(), Error> {
                    self.alu_mi(AluOp::$op, dst, imm, size)
                }
            )*
        }
    };
}

alu_named!(
    (add_rr, add_rm, add_mr, add_ri, add_mi, Add),
    (or_rr, or_rm, or_mr, or_ri, or_mi, Or),
    (and_rr, and_rm, and_mr, and_ri, and_mi, And),
    (sub_rr, sub_rm, sub_mr, sub_ri, sub_mi, Sub),
    (xor_rr, xor_rm, xor_mr, xor_ri, xor_mi, Xor),
    (cmp_rr, cmp_rm, cmp_mr, cmp_ri, cmp_mi, Cmp),
);

/// Generate the unary wrappers (`inc_r`/`inc_m`, ...).
macro_rules! unary {
    ($(($r:ident, $m:ident, $op8:expr, $opw:expr, $ext:expr, $name:literal)),* $(,)?) => {
        impl Assembler {
            $(
                #[doc = concat!("`", $name, " dst` on a register.")]
                pub fn $r(&mut self, dst: Reg) -> Result<(), Error> {
                    let opcode: &[u8] = if dst.size() == Size::B8 { &[$op8] } else { &[$opw] };
                    self.enc(dst.size(), opcode, $ext, Rm::Reg(dst), &[dst])
                }

                #[doc = concat!("`", $name, " [dst]` at the given width.")]
                pub fn $m(&mut self, dst: &Mem, size: Size) -> Result<(), Error> {
                    let opcode: &[u8] = if size == Size::B8 { &[$op8] } else { &[$opw] };
                    self.enc(size, opcode, $ext, Rm::Mem(dst), &[])
                }
            )*
        }
    };
}

unary!(
    (inc_r, inc_m, 0xFE, 0xFF, 0, "inc"),
    (dec_r, dec_m, 0xFE, 0xFF, 1, "dec"),
    (not_r, not_m, 0xF6, 0xF7, 2, "not"),
    (neg_r, neg_m, 0xF6, 0xF7, 3, "neg"),
);

/// The two- and three-operand `imul` forms have no 8-bit encoding at all; only the implicit
/// `F6 /5` form does.
fn check_imul_size(size: Size) -> Result<(), Error> {
    if size == Size::B8 {
        Err(Error::Unsupported(
            "two- or three-operand imul with an 8-bit operand",
        ))
    } else {
        Ok(())
    }
}

impl Assembler {
    /// `imul dst, src`: two-operand multiply (`0F AF /r`).
    pub fn imul_rr(&mut self, dst: Reg, src: Reg) -> Result<(), Error> {
        let size = same_size(dst, src)?;
        check_imul_size(size)?;
        self.enc(size, &[0x0F, 0xAF], dst.num(), Rm::Reg(src), &[dst, src])
    }

    /// `imul dst, [src]`: two-operand multiply from memory.
    pub fn imul_rm(&mut self, dst: Reg, src: &Mem) -> Result<(), Error> {
        check_imul_size(dst.size())?;
        self.enc(dst.size(), &[0x0F, 0xAF], dst.num(), Rm::Mem(src), &[dst])
    }

    /// `imul dst, src, imm`: three-operand multiply by a constant.
    pub fn imul_rri(&mut self, dst: Reg, src: Reg, imm: i64) -> Result<(), Error> {
        let size = same_size(dst, src)?;
        check_imul_size(size)?;
        self.imul_imm(size, dst, Rm::Reg(src), &[dst, src], imm)
    }

    /// `imul dst, [src], imm`: three-operand multiply from memory.
    pub fn imul_rmi(&mut self, dst: Reg, src: &Mem, imm: i64) -> Result<(), Error> {
        check_imul_size(dst.size())?;
        self.imul_imm(dst.size(), dst, Rm::Mem(src), &[dst], imm)
    }

    fn imul_imm(
        &mut self,
        size: Size,
        dst: Reg,
        rm: Rm<'_>,
        operands: &[Reg],
        imm: i64,
    ) -> Result<(), Error> {
        if (-128..=127).contains(&imm) {
            self.enc_imm(size, &[0x6B], dst.num(), rm, operands, imm.to_le_bytes(), 1)
        } else {
            let (bytes, len) = immediate(imm, size)?;
            self.enc_imm(size, &[0x69], dst.num(), rm, operands, bytes, len)
        }
    }
}

/// Generate the one-operand `F6`/`F7` group wrappers.
macro_rules! one_operand {
    ($(($r:ident, $m:ident, $ext:expr, $name:literal)),* $(,)?) => {
        impl Assembler {
            $(
                #[doc = concat!("`", $name, " src`: the implicit-operand form, which reads and writes rdx:rax (or the 8/16/32-bit equivalents).")]
                pub fn $r(&mut self, src: Reg) -> Result<(), Error> {
                    let opcode: &[u8] = if src.size() == Size::B8 { &[0xF6] } else { &[0xF7] };
                    self.enc(src.size(), opcode, $ext, Rm::Reg(src), &[src])
                }

                #[doc = concat!("`", $name, " [src]` at the given width.")]
                pub fn $m(&mut self, src: &Mem, size: Size) -> Result<(), Error> {
                    let opcode: &[u8] = if size == Size::B8 { &[0xF6] } else { &[0xF7] };
                    self.enc(size, opcode, $ext, Rm::Mem(src), &[])
                }
            )*
        }
    };
}

one_operand!(
    (mul_r, mul_m, 4, "mul"),
    (imul_r, imul_m, 5, "imul"),
    (div_r, div_m, 6, "div"),
    (idiv_r, idiv_m, 7, "idiv"),
);

impl Assembler {
    /// `shift dst, count` on a register; the operation and the count form decide the opcode.
    pub fn shift_r(&mut self, op: ShiftOp, dst: Reg, count: ShiftCount) -> Result<(), Error> {
        self.shift_rm(op, Rm::Reg(dst), dst.size(), &[dst], count)
    }

    /// `shift [dst], count` at the given width.
    pub fn shift_m(
        &mut self,
        op: ShiftOp,
        dst: &Mem,
        size: Size,
        count: ShiftCount,
    ) -> Result<(), Error> {
        self.shift_rm(op, Rm::Mem(dst), size, &[], count)
    }

    fn shift_rm(
        &mut self,
        op: ShiftOp,
        rm: Rm<'_>,
        size: Size,
        operands: &[Reg],
        count: ShiftCount,
    ) -> Result<(), Error> {
        match count {
            ShiftCount::One => {
                let opcode: &[u8] = if size == Size::B8 { &[0xD0] } else { &[0xD1] };
                self.enc(size, opcode, op.ext(), rm, operands)
            }
            ShiftCount::Imm(imm) => {
                let opcode: &[u8] = if size == Size::B8 { &[0xC0] } else { &[0xC1] };
                let bytes = [imm, 0, 0, 0, 0, 0, 0, 0];
                self.enc_imm(size, opcode, op.ext(), rm, operands, bytes, 1)
            }
            ShiftCount::Cl => {
                let opcode: &[u8] = if size == Size::B8 { &[0xD2] } else { &[0xD3] };
                self.enc(size, opcode, op.ext(), rm, operands)
            }
        }
    }
}

/// Generate the named shift wrappers (`shl_r`, `shr_m`, ...).
macro_rules! shifts {
    ($(($r:ident, $m:ident, $op:ident, $name:literal)),* $(,)?) => {
        impl Assembler {
            $(
                #[doc = concat!("`", $name, " dst, count` on a register.")]
                pub fn $r(&mut self, dst: Reg, count: ShiftCount) -> Result<(), Error> {
                    self.shift_r(ShiftOp::$op, dst, count)
                }

                #[doc = concat!("`", $name, " [dst], count` at the given width.")]
                pub fn $m(
                    &mut self,
                    dst: &Mem,
                    size: Size,
                    count: ShiftCount,
                ) -> Result<(), Error> {
                    self.shift_m(ShiftOp::$op, dst, size, count)
                }
            )*
        }
    };
}

shifts!(
    (shl_r, shl_m, Shl, "shl"),
    (shr_r, shr_m, Shr, "shr"),
    (sar_r, sar_m, Sar, "sar"),
    (rol_r, rol_m, Rol, "rol"),
    (ror_r, ror_m, Ror, "ror"),
    (rcl_r, rcl_m, Rcl, "rcl"),
    (rcr_r, rcr_m, Rcr, "rcr"),
);

impl Assembler {
    /// `setcc dst`: set an 8-bit register from the condition flags.
    pub fn setcc(&mut self, cond: Cond, dst: Reg) -> Result<(), Error> {
        if dst.size() != Size::B8 {
            return Err(Error::UnexpectedSize {
                expected: Size::B8,
                found: dst.size(),
            });
        }
        self.enc(
            Size::B8,
            &[0x0F, 0x90 | cond.code()],
            0,
            Rm::Reg(dst),
            &[dst],
        )
    }

    /// `setcc [dst]`: set a byte in memory from the condition flags.
    pub fn setcc_m(&mut self, cond: Cond, dst: &Mem) -> Result<(), Error> {
        self.enc(Size::B8, &[0x0F, 0x90 | cond.code()], 0, Rm::Mem(dst), &[])
    }

    /// `cmovcc dst, src`: conditionally move between 16/32/64-bit registers.
    pub fn cmovcc(&mut self, cond: Cond, dst: Reg, src: Reg) -> Result<(), Error> {
        let size = same_size(dst, src)?;
        if size == Size::B8 {
            return Err(Error::UnexpectedSize {
                expected: Size::D32,
                found: size,
            });
        }
        self.enc(
            size,
            &[0x0F, 0x40 | cond.code()],
            dst.num(),
            Rm::Reg(src),
            &[dst, src],
        )
    }

    /// `cmovcc dst, [src]`: conditional move from memory.
    pub fn cmovcc_m(&mut self, cond: Cond, dst: Reg, src: &Mem) -> Result<(), Error> {
        if dst.size() == Size::B8 {
            return Err(Error::UnexpectedSize {
                expected: Size::D32,
                found: dst.size(),
            });
        }
        self.enc(
            dst.size(),
            &[0x0F, 0x40 | cond.code()],
            dst.num(),
            Rm::Mem(src),
            &[dst],
        )
    }
}

impl Assembler {
    /// `push`/`pop` r/m operand size to encoding size: 64-bit r/m stack operands use the
    /// default operand size, so they must not get REX.W.
    fn stack_size(size: Size) -> Result<Size, Error> {
        match size {
            Size::W16 => Ok(Size::W16),
            Size::Q64 => Ok(Size::D32),
            other => Err(Error::UnexpectedSize {
                expected: Size::Q64,
                found: other,
            }),
        }
    }

    /// `push r64` (or `push r16` with the operand-size prefix).
    pub fn push_r(&mut self, src: Reg) -> Result<(), Error> {
        match src.size() {
            Size::W16 => self.byte(0x66)?,
            Size::Q64 => {}
            other => {
                return Err(Error::UnexpectedSize {
                    expected: Size::Q64,
                    found: other,
                });
            }
        }
        if src.num() >= 8 {
            self.byte(0x41)?;
        }
        self.byte(0x50 | (src.num() & 7))
    }

    /// `pop r64` (or `pop r16` with the operand-size prefix).
    pub fn pop_r(&mut self, dst: Reg) -> Result<(), Error> {
        match dst.size() {
            Size::W16 => self.byte(0x66)?,
            Size::Q64 => {}
            other => {
                return Err(Error::UnexpectedSize {
                    expected: Size::Q64,
                    found: other,
                });
            }
        }
        if dst.num() >= 8 {
            self.byte(0x41)?;
        }
        self.byte(0x58 | (dst.num() & 7))
    }

    /// `push imm`: `6A ib` when the value fits in `i8`, otherwise `68 id`.
    pub fn push_imm(&mut self, imm: i64) -> Result<(), Error> {
        if (-128..=127).contains(&imm) {
            self.byte(0x6A)?;
            self.byte(imm as i8 as u8)
        } else if (i32::MIN as i64..=i32::MAX as i64).contains(&imm) {
            self.byte(0x68)?;
            self.extend(&(imm as i32).to_le_bytes())
        } else {
            Err(Error::ImmediateOutOfRange {
                value: imm,
                size: Size::Q64,
            })
        }
    }

    /// `push qword ptr [src]` / `push word ptr [src]`.
    pub fn push_m(&mut self, src: &Mem, size: Size) -> Result<(), Error> {
        self.enc(Self::stack_size(size)?, &[0xFF], 6, Rm::Mem(src), &[])
    }

    /// `pop qword ptr [dst]` / `pop word ptr [dst]`.
    pub fn pop_m(&mut self, dst: &Mem, size: Size) -> Result<(), Error> {
        self.enc(Self::stack_size(size)?, &[0x8F], 0, Rm::Mem(dst), &[])
    }
}

impl Assembler {
    /// `nop` (the canonical one-byte `90`).
    pub fn nop(&mut self) -> Result<(), Error> {
        self.byte(0x90)
    }

    /// `syscall`.
    pub fn syscall(&mut self) -> Result<(), Error> {
        self.raw(&[0x0F, 0x05])
    }

    /// `cpuid`.
    pub fn cpuid(&mut self) -> Result<(), Error> {
        self.raw(&[0x0F, 0xA2])
    }

    /// `rdtsc`.
    pub fn rdtsc(&mut self) -> Result<(), Error> {
        self.raw(&[0x0F, 0x31])
    }

    /// `endbr64`, for indirect-branch targets under CET/IBT.
    pub fn endbr64(&mut self) -> Result<(), Error> {
        self.raw(&[0xF3, 0x0F, 0x1E, 0xFA])
    }

    /// `ud2`: the architectural undefined-instruction trap.
    pub fn ud2(&mut self) -> Result<(), Error> {
        self.raw(&[0x0F, 0x0B])
    }

    /// `int3`: the one-byte breakpoint trap.
    pub fn int3(&mut self) -> Result<(), Error> {
        self.byte(0xCC)
    }
}
