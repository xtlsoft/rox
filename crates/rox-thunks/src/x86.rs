//! The host implementations, emitted inline into the translated block at the routine's entry.
//!
//! # Contract
//!
//! In: `r10` = x0, `r11` = x1, `rdx` = x2 (copies; the guest homes are untouched). Out, on the
//! fall-through: `rax` = the routine's x0 result, exactly as the guest code would leave it
//! (including the upper half of a 32-bit `int`). Clobbers `rax`, `rcx`, `rdx`, `r10`, `r11`,
//! `xmm0`..`xmm3` and EFLAGS. A jump to `slow` happens before any guest memory is written.
//!
//! Every guest access is a marked instruction ([Assembler::mark]): the caller attaches a
//! recovery stub to each, so a host fault leaves the block and the guest's own code runs the
//! routine from its first instruction, raising the precise fault (or none, when the host only
//! read further than the guest would).
//!
//! # Why a fault can always restart the guest routine
//!
//! Loads have no side effects, so a routine that only reads may fault anywhere. A routine that
//! writes first proves every page it will touch: one marked load per source page, and, when the
//! destination spans more than one page, one marked `lock or byte [page], 0` per destination
//! page (an atomic store of the value already there, so a concurrent writer loses nothing).
//! After the probes no access can fault unless another thread changes the mapping meanwhile,
//! which races with the guest's own accesses just the same. A single-page destination needs no
//! store probe: its first store is the first write of the routine.

use rox_asm::{
    AluOp, Assembler, Cond, Error, Label, Mem, Reg, ShiftCount, ShiftOp, Size, VexOp, VexRm,
};

use crate::{Conv, Routine, Thunk};

const RAX: Reg = Reg::RAX;
const RCX: Reg = Reg::RCX;
const RDX: Reg = Reg::RDX;
const R10: Reg = Reg::R10;
const R11: Reg = Reg::R11;

/// Copies and sets larger than this go to the guest code (the probe loop would be long, and
/// the guest's own loop is near native speed at that size anyway).
pub const LIMIT: i64 = 0x100_0000;

const PAGE: i64 = 4096;

const fn op(pp: u8, map: u8, w: bool, opcode: u8) -> VexOp {
    VexOp {
        pp,
        map,
        w,
        l: false,
        opcode,
    }
}

const LOADU: VexOp = op(2, 1, false, 0x6F);
const STOREU: VexOp = op(2, 1, false, 0x7F);
const PCMPEQB: VexOp = op(1, 1, false, 0x74);
const PMOVMSKB: VexOp = op(1, 1, false, 0xD7);
const PXOR: VexOp = op(1, 1, false, 0xEF);
const POR: VexOp = op(1, 1, false, 0xEB);
const MOVQ_X_R: VexOp = op(1, 1, true, 0x6E);
const PUNPCKLQDQ: VexOp = op(1, 1, false, 0x6C);
const PBROADCASTB: VexOp = op(1, 2, false, 0x78);

fn d(reg: Reg) -> Reg {
    reg.with_size(Size::D32)
}

fn at(base: Reg) -> Mem {
    Mem::base(base)
}

fn at_idx(base: Reg, index: Reg, disp: i32) -> Result<Mem, Error> {
    Ok(Mem::base(base).index(index, 1)?.disp(disp))
}

/// `vmovdqu xmm, [mem]`, marked.
fn load16(asm: &mut Assembler, xmm: u8, mem: &Mem) -> Result<(), Error> {
    asm.mark()?;
    asm.vex(LOADU, xmm, 0, VexRm::Mem(mem), None)
}

/// `vmovdqu [mem], xmm`, marked.
fn store16(asm: &mut Assembler, mem: &Mem, xmm: u8) -> Result<(), Error> {
    asm.mark()?;
    asm.vex(STOREU, xmm, 0, VexRm::Mem(mem), None)
}

/// `vpcmpeqb dst, a, [mem]`, marked.
fn cmpeq_mem(asm: &mut Assembler, dst: u8, a: u8, mem: &Mem) -> Result<(), Error> {
    asm.mark()?;
    asm.vex(PCMPEQB, dst, a, VexRm::Mem(mem), None)
}

fn cmpeq(asm: &mut Assembler, dst: u8, a: u8, b: u8) -> Result<(), Error> {
    asm.vex(PCMPEQB, dst, a, VexRm::Reg(b), None)
}

fn movmsk(asm: &mut Assembler, gpr: Reg, xmm: u8) -> Result<(), Error> {
    asm.vex(PMOVMSKB, gpr.num(), 0, VexRm::Reg(xmm), None)
}

fn zero(asm: &mut Assembler, xmm: u8) -> Result<(), Error> {
    asm.vex(PXOR, xmm, xmm, VexRm::Reg(xmm), None)
}

/// Broadcast the low byte of `gpr` (which it clobbers with the zero-extended byte) into `xmm`.
fn broadcast(asm: &mut Assembler, xmm: u8, gpr: Reg) -> Result<(), Error> {
    asm.movzx_rr(d(gpr), gpr.with_size(Size::B8))?;
    asm.vex(MOVQ_X_R, xmm, 0, VexRm::Reg(gpr.num()), None)?;
    asm.vex(PBROADCASTB, xmm, 0, VexRm::Reg(xmm), None)
}

/// `bsf dst32, src32`.
fn bsf(asm: &mut Assembler, dst: Reg, src: Reg) -> Result<(), Error> {
    let (dst, src) = (dst.num(), src.num());
    if dst >= 8 || src >= 8 {
        asm.raw(&[0x40 | (u8::from(dst >= 8) << 2) | u8::from(src >= 8)])?;
    }
    asm.raw(&[0x0F, 0xBC, 0xC0 | ((dst & 7) << 3) | (src & 7)])
}

/// Jump to `slow` unless `[base, base + len)` does not wrap (`len` != 0).
fn no_wrap(asm: &mut Assembler, base: Reg, len: Reg, slow: Label) -> Result<(), Error> {
    asm.mov_rr(RAX, base)?;
    asm.alu_rr(AluOp::Add, RAX, len)?;
    asm.jcc(Cond::B, slow)
}

/// Touch every page of `[base, base + len)` (`len` != 0, no wrap): a marked byte load, or,
/// with `write`, a marked `lock or byte [page], 0`. Uses `rax` and `rcx`.
fn probe(asm: &mut Assembler, base: Reg, len: Reg, write: bool) -> Result<(), Error> {
    // rcx = the page of the last byte; rax walks from base page by page.
    asm.lea(RCX, &at_idx(base, len, -1)?)?;
    asm.alu_ri(AluOp::And, RCX, -PAGE)?;
    asm.mov_rr(RAX, base)?;
    let top = asm.label();
    asm.bind(top)?;
    asm.mark()?;
    if write {
        asm.lock()?;
        asm.alu_mi(AluOp::Or, &at(RAX), 0, Size::B8)?;
    } else {
        asm.alu_mi(AluOp::Cmp, &at(RAX), 0, Size::B8)?;
    }
    asm.alu_ri(AluOp::And, RAX, -PAGE)?;
    asm.alu_ri(AluOp::Add, RAX, PAGE)?;
    asm.alu_rr(AluOp::Cmp, RAX, RCX)?;
    asm.jcc(Cond::Be, top)
}

/// Probe the destination pages for writing when `[base, base + len)` spans more than one.
fn probe_dst(asm: &mut Assembler, base: Reg, len: Reg) -> Result<(), Error> {
    let single = asm.label();
    asm.lea(RAX, &at_idx(base, len, -1)?)?;
    asm.alu_rr(AluOp::Xor, RAX, base)?;
    asm.alu_ri(AluOp::Cmp, RAX, PAGE)?;
    asm.jcc(Cond::B, single)?;
    probe(asm, base, len, true)?;
    asm.bind(single)
}

/// Emit `thunk`'s host implementation. See the module documentation for the contract.
pub fn emit(asm: &mut Assembler, thunk: &Thunk, slow: Label) -> Result<(), Error> {
    match thunk.routine {
        Routine::Memcpy => emit_copy(asm, thunk.conv, false, slow),
        Routine::Memmove => emit_copy(asm, thunk.conv, true, slow),
        Routine::Memset => emit_set(asm, slow),
        Routine::Memcmp => emit_memcmp(asm, thunk.conv),
        Routine::Strlen => emit_strlen(asm),
        Routine::Memchr => emit_memchr(asm),
        Routine::Strchr => emit_strchr(asm, false),
        Routine::Strchrnul => emit_strchr(asm, true),
        Routine::Strcmp => emit_strcmp(asm),
    }
}

/// memcpy / memmove (`r10` = dst, `r11` = src, `rdx` = n). The result is dst.
///
/// memcpy with overlapping buffers is undefined in C but deterministic in each guest
/// implementation, so it goes to the guest code. musl's memmove returns at once when dst ==
/// src; glibc's copies the bytes onto themselves (which faults on a read-only page), so that
/// case is the ordinary forward copy there.
fn emit_copy(asm: &mut Assembler, conv: Conv, memmove: bool, slow: Label) -> Result<(), Error> {
    let done = asm.label();
    asm.test_rr(RDX, RDX)?;
    asm.jcc(Cond::E, done)?;
    if memmove && conv == Conv::Musl {
        asm.alu_rr(AluOp::Cmp, R10, R11)?;
        asm.jcc(Cond::E, done)?;
    }
    asm.alu_ri(AluOp::Cmp, RDX, LIMIT)?;
    asm.jcc(Cond::A, slow)?;
    no_wrap(asm, R10, RDX, slow)?;
    no_wrap(asm, R11, RDX, slow)?;
    if !memmove {
        // Overlap: dst < src + n && src < dst + n.
        let apart = asm.label();
        asm.lea(RAX, &at_idx(R11, RDX, 0)?)?;
        asm.alu_rr(AluOp::Cmp, R10, RAX)?;
        asm.jcc(Cond::Ae, apart)?;
        asm.lea(RAX, &at_idx(R10, RDX, 0)?)?;
        asm.alu_rr(AluOp::Cmp, R11, RAX)?;
        asm.jcc(Cond::B, slow)?;
        asm.bind(apart)?;
    }
    probe(asm, R11, RDX, false)?;
    probe_dst(asm, R10, RDX)?;

    let le16 = asm.label();
    let big = asm.label();
    asm.alu_ri(AluOp::Cmp, RDX, 16)?;
    asm.jcc(Cond::Be, le16)?;
    asm.alu_ri(AluOp::Cmp, RDX, 32)?;
    asm.jcc(Cond::A, big)?;
    // 17..=32: both (possibly overlapping) halves are loaded before either is stored, which
    // is right for any overlap.
    load16(asm, 0, &at(R11))?;
    load16(asm, 1, &at_idx(R11, RDX, -16)?)?;
    store16(asm, &at(R10), 0)?;
    store16(asm, &at_idx(R10, RDX, -16)?, 1)?;
    asm.jmp(done)?;

    // n > 32.
    asm.bind(big)?;
    let backward = asm.label();
    if memmove {
        // dst - src < n (unsigned): dst starts inside the source, copy from the end.
        asm.mov_rr(RAX, R10)?;
        asm.alu_rr(AluOp::Sub, RAX, R11)?;
        asm.alu_rr(AluOp::Cmp, RAX, RDX)?;
        asm.jcc(Cond::B, backward)?;
    }
    // Forward: the last 32 source bytes are loaded first, then 32-byte chunks from the start
    // while a chunk starts below n - 32, then the saved tail. With dst below src no chunk reads
    // a byte an earlier store already reached.
    load16(asm, 2, &at_idx(R11, RDX, -32)?)?;
    load16(asm, 3, &at_idx(R11, RDX, -16)?)?;
    asm.lea(RAX, &Mem::base(RDX).disp(-32))?;
    asm.alu_rr(AluOp::Xor, d(RCX), d(RCX))?;
    let fwd = asm.label();
    asm.bind(fwd)?;
    load16(asm, 0, &at_idx(R11, RCX, 0)?)?;
    load16(asm, 1, &at_idx(R11, RCX, 16)?)?;
    store16(asm, &at_idx(R10, RCX, 0)?, 0)?;
    store16(asm, &at_idx(R10, RCX, 16)?, 1)?;
    asm.alu_ri(AluOp::Add, RCX, 32)?;
    asm.alu_rr(AluOp::Cmp, RCX, RAX)?;
    asm.jcc(Cond::B, fwd)?;
    store16(asm, &at_idx(R10, RDX, -32)?, 2)?;
    store16(asm, &at_idx(R10, RDX, -16)?, 3)?;
    asm.jmp(done)?;

    if memmove {
        // Backward: the first 32 source bytes are saved, then 32-byte chunks from n - 32 down
        // while the chunk starts above 32, then the saved head.
        asm.bind(backward)?;
        load16(asm, 2, &at(R11))?;
        load16(asm, 3, &Mem::base(R11).disp(16))?;
        asm.lea(RCX, &Mem::base(RDX).disp(-32))?;
        let bwd = asm.label();
        let bwd_out = asm.label();
        asm.bind(bwd)?;
        load16(asm, 0, &at_idx(R11, RCX, 0)?)?;
        load16(asm, 1, &at_idx(R11, RCX, 16)?)?;
        store16(asm, &at_idx(R10, RCX, 0)?, 0)?;
        store16(asm, &at_idx(R10, RCX, 16)?, 1)?;
        asm.alu_ri(AluOp::Cmp, RCX, 32)?;
        asm.jcc(Cond::Be, bwd_out)?;
        asm.alu_ri(AluOp::Sub, RCX, 32)?;
        asm.jmp(bwd)?;
        asm.bind(bwd_out)?;
        store16(asm, &at(R10), 2)?;
        store16(asm, &Mem::base(R10).disp(16), 3)?;
        asm.jmp(done)?;
    }

    // 1..=16: two overlapping scalar moves, both loaded first.
    asm.bind(le16)?;
    let lt8 = asm.label();
    let lt4 = asm.label();
    let lt2 = asm.label();
    asm.alu_ri(AluOp::Cmp, RDX, 8)?;
    asm.jcc(Cond::B, lt8)?;
    scalar_pair(asm, Size::Q64, -8)?;
    asm.jmp(done)?;
    asm.bind(lt8)?;
    asm.alu_ri(AluOp::Cmp, RDX, 4)?;
    asm.jcc(Cond::B, lt4)?;
    scalar_pair(asm, Size::D32, -4)?;
    asm.jmp(done)?;
    asm.bind(lt4)?;
    asm.alu_ri(AluOp::Cmp, RDX, 2)?;
    asm.jcc(Cond::B, lt2)?;
    scalar_pair(asm, Size::W16, -2)?;
    asm.jmp(done)?;
    asm.bind(lt2)?;
    asm.mark()?;
    asm.movzx_rm(d(RAX), &at(R11), Size::B8)?;
    asm.mark()?;
    asm.mov_mr(&at(R10), RAX.with_size(Size::B8))?;

    asm.bind(done)?;
    asm.mov_rr(RAX, R10)
}

/// Load `[r11]` and `[r11 + rdx + tail]` at `size`, then store both to `r10`.
fn scalar_pair(asm: &mut Assembler, size: Size, tail: i32) -> Result<(), Error> {
    let (a, b) = (RAX.with_size(size), RCX.with_size(size));
    let load = |asm: &mut Assembler, dst: Reg, mem: &Mem| -> Result<(), Error> {
        asm.mark()?;
        if size == Size::W16 {
            asm.movzx_rm(d(dst), mem, Size::W16)
        } else {
            asm.mov_rm(dst, mem)
        }
    };
    load(asm, a, &at(R11))?;
    load(asm, b, &at_idx(R11, RDX, tail)?)?;
    asm.mark()?;
    asm.mov_mr(&at(R10), a)?;
    asm.mark()?;
    asm.mov_mr(&at_idx(R10, RDX, tail)?, b)
}

/// memset (`r10` = dst, `r11` = byte, `rdx` = n). The result is dst.
fn emit_set(asm: &mut Assembler, slow: Label) -> Result<(), Error> {
    let done = asm.label();
    asm.test_rr(RDX, RDX)?;
    asm.jcc(Cond::E, done)?;
    asm.alu_ri(AluOp::Cmp, RDX, LIMIT)?;
    asm.jcc(Cond::A, slow)?;
    no_wrap(asm, R10, RDX, slow)?;
    probe_dst(asm, R10, RDX)?;
    // rcx = the byte in every lane of a quadword.
    asm.movzx_rr(d(RCX), R11.with_size(Size::B8))?;
    asm.mov_ri(RAX, 0x0101_0101_0101_0101)?;
    asm.imul_rr(RCX, RAX)?;
    let small = asm.label();
    let big = asm.label();
    asm.alu_ri(AluOp::Cmp, RDX, 16)?;
    asm.jcc(Cond::B, small)?;
    asm.vex(MOVQ_X_R, 0, 0, VexRm::Reg(RCX.num()), None)?;
    asm.vex(PUNPCKLQDQ, 0, 0, VexRm::Reg(0), None)?;
    asm.alu_ri(AluOp::Cmp, RDX, 32)?;
    asm.jcc(Cond::A, big)?;
    store16(asm, &at(R10), 0)?;
    store16(asm, &at_idx(R10, RDX, -16)?, 0)?;
    asm.jmp(done)?;
    asm.bind(big)?;
    asm.lea(R11, &Mem::base(RDX).disp(-32))?;
    asm.alu_rr(AluOp::Xor, d(RAX), d(RAX))?;
    let top = asm.label();
    asm.bind(top)?;
    store16(asm, &at_idx(R10, RAX, 0)?, 0)?;
    store16(asm, &at_idx(R10, RAX, 16)?, 0)?;
    asm.alu_ri(AluOp::Add, RAX, 32)?;
    asm.alu_rr(AluOp::Cmp, RAX, R11)?;
    asm.jcc(Cond::B, top)?;
    store16(asm, &at_idx(R10, RDX, -32)?, 0)?;
    store16(asm, &at_idx(R10, RDX, -16)?, 0)?;
    asm.jmp(done)?;

    asm.bind(small)?;
    let lt8 = asm.label();
    let lt4 = asm.label();
    let lt2 = asm.label();
    for (size, tail, next) in [
        (Size::Q64, -8, lt8),
        (Size::D32, -4, lt4),
        (Size::W16, -2, lt2),
    ] {
        asm.alu_ri(AluOp::Cmp, RDX, i64::from(-tail))?;
        asm.jcc(Cond::B, next)?;
        asm.mark()?;
        asm.mov_mr(&at(R10), RCX.with_size(size))?;
        asm.mark()?;
        asm.mov_mr(&at_idx(R10, RDX, tail)?, RCX.with_size(size))?;
        asm.jmp(done)?;
        asm.bind(next)?;
    }
    asm.mark()?;
    asm.mov_mr(&at(R10), RCX.with_size(Size::B8))?;
    asm.bind(done)?;
    asm.mov_rr(RAX, R10)
}

/// strlen (`r10` = s): aligned 16-byte chunks, which never touch a page the guest's scan does
/// not reach.
fn emit_strlen(asm: &mut Assembler) -> Result<(), Error> {
    let first = asm.label();
    let found = asm.label();
    let done = asm.label();
    zero(asm, 1)?;
    asm.mov_rr(RAX, R10)?;
    asm.alu_ri(AluOp::And, RAX, -16)?;
    asm.mov_rr(d(RCX), d(R10))?;
    asm.alu_ri(AluOp::And, d(RCX), 15)?;
    cmpeq_mem(asm, 0, 1, &at(RAX))?;
    movmsk(asm, d(RDX), 0)?;
    asm.shift_r(ShiftOp::Shr, d(RDX), ShiftCount::Cl)?;
    asm.test_rr(d(RDX), d(RDX))?;
    asm.jcc(Cond::Ne, first)?;
    let top = asm.label();
    asm.bind(top)?;
    asm.alu_ri(AluOp::Add, RAX, 16)?;
    cmpeq_mem(asm, 0, 1, &at(RAX))?;
    movmsk(asm, d(RDX), 0)?;
    asm.test_rr(d(RDX), d(RDX))?;
    asm.jcc(Cond::E, top)?;
    asm.bind(found)?;
    bsf(asm, d(RDX), d(RDX))?;
    asm.alu_rr(AluOp::Add, RAX, RDX)?;
    asm.alu_rr(AluOp::Sub, RAX, R10)?;
    asm.jmp(done)?;
    asm.bind(first)?;
    bsf(asm, d(RAX), d(RDX))?;
    asm.bind(done)
}

/// memchr (`r10` = s, `r11` = c, `rdx` = n): aligned chunks while bytes remain.
fn emit_memchr(asm: &mut Assembler) -> Result<(), Error> {
    let none = asm.label();
    let done = asm.label();
    let hit = asm.label();
    let miss_first = asm.label();
    asm.alu_rr(AluOp::Xor, d(RAX), d(RAX))?;
    asm.test_rr(RDX, RDX)?;
    asm.jcc(Cond::E, done)?;
    broadcast(asm, 1, R11)?;
    asm.mov_rr(RAX, R10)?;
    asm.alu_ri(AluOp::And, RAX, -16)?;
    asm.mov_rr(d(RCX), d(R10))?;
    asm.alu_ri(AluOp::And, d(RCX), 15)?;
    cmpeq_mem(asm, 0, 1, &at(RAX))?;
    movmsk(asm, d(R11), 0)?;
    asm.shift_r(ShiftOp::Shr, d(R11), ShiftCount::Cl)?;
    asm.test_rr(d(R11), d(R11))?;
    asm.jcc(Cond::E, miss_first)?;
    bsf(asm, d(R11), d(R11))?;
    asm.alu_rr(AluOp::Cmp, R11, RDX)?;
    asm.jcc(Cond::Ae, none)?;
    asm.lea(RAX, &at_idx(R10, R11, 0)?)?;
    asm.jmp(done)?;
    // rdx -= the 16 - offset bytes of the first chunk; nothing left means no match.
    asm.bind(miss_first)?;
    asm.neg_r(RCX)?;
    asm.alu_ri(AluOp::Add, RCX, 16)?;
    asm.alu_rr(AluOp::Cmp, RDX, RCX)?;
    asm.jcc(Cond::Be, none)?;
    asm.alu_rr(AluOp::Sub, RDX, RCX)?;
    let top = asm.label();
    asm.bind(top)?;
    asm.alu_ri(AluOp::Add, RAX, 16)?;
    cmpeq_mem(asm, 0, 1, &at(RAX))?;
    movmsk(asm, d(R11), 0)?;
    asm.test_rr(d(R11), d(R11))?;
    asm.jcc(Cond::Ne, hit)?;
    asm.alu_ri(AluOp::Cmp, RDX, 16)?;
    asm.jcc(Cond::Be, none)?;
    asm.alu_ri(AluOp::Sub, RDX, 16)?;
    asm.jmp(top)?;
    asm.bind(hit)?;
    bsf(asm, d(R11), d(R11))?;
    asm.alu_rr(AluOp::Cmp, R11, RDX)?;
    asm.jcc(Cond::Ae, none)?;
    asm.alu_rr(AluOp::Add, RAX, R11)?;
    asm.jmp(done)?;
    asm.bind(none)?;
    asm.alu_rr(AluOp::Xor, d(RAX), d(RAX))?;
    asm.bind(done)
}

/// strchr / strchrnul (`r10` = s, `r11` = c): aligned chunks, stop at c or the terminator.
fn emit_strchr(asm: &mut Assembler, nul: bool) -> Result<(), Error> {
    let first = asm.label();
    let found = asm.label();
    let done = asm.label();
    broadcast(asm, 1, R11)?;
    zero(asm, 2)?;
    asm.mov_rr(RAX, R10)?;
    asm.alu_ri(AluOp::And, RAX, -16)?;
    asm.mov_rr(d(RCX), d(R10))?;
    asm.alu_ri(AluOp::And, d(RCX), 15)?;
    // xmm3 = (chunk == c), xmm0 = (chunk == 0) | xmm3; r11 = the c mask, rdx = both.
    let chunk = |asm: &mut Assembler| -> Result<(), Error> {
        load16(asm, 0, &at(RAX))?;
        cmpeq(asm, 3, 0, 1)?;
        cmpeq(asm, 0, 0, 2)?;
        asm.vex(POR, 0, 0, VexRm::Reg(3), None)?;
        movmsk(asm, d(RDX), 0)?;
        movmsk(asm, d(R11), 3)
    };
    chunk(asm)?;
    asm.shift_r(ShiftOp::Shr, d(RDX), ShiftCount::Cl)?;
    asm.shift_r(ShiftOp::Shr, d(R11), ShiftCount::Cl)?;
    asm.test_rr(d(RDX), d(RDX))?;
    asm.jcc(Cond::Ne, first)?;
    let top = asm.label();
    asm.bind(top)?;
    asm.alu_ri(AluOp::Add, RAX, 16)?;
    chunk(asm)?;
    asm.test_rr(d(RDX), d(RDX))?;
    asm.jcc(Cond::E, top)?;
    asm.jmp(found)?;
    asm.bind(first)?;
    asm.mov_rr(RAX, R10)?;
    // rax = the chunk position of bit 0 of the masks; the match is bit bsf(rdx).
    asm.bind(found)?;
    bsf(asm, d(RCX), d(RDX))?;
    asm.alu_rr(AluOp::Add, RAX, RCX)?;
    if !nul {
        // The terminator came first (and c is not zero): no match.
        asm.shift_r(ShiftOp::Shr, d(R11), ShiftCount::Cl)?;
        asm.test_ri(d(R11), 1)?;
        asm.jcc(Cond::Ne, done)?;
        asm.alu_rr(AluOp::Xor, d(RAX), d(RAX))?;
    }
    asm.bind(done)
}

/// strcmp (`r10` = a, `r11` = b): 16 bytes at a time while neither load crosses a page,
/// one byte at a time near a page end. The result is musl's, `sub w0, w4, w3` on the first
/// differing (or terminating) bytes, zero-extended into x0.
fn emit_strcmp(asm: &mut Assembler) -> Result<(), Error> {
    let top = asm.label();
    let bytewise = asm.label();
    let found = asm.label();
    let result = asm.label();
    zero(asm, 2)?;
    asm.alu_rr(AluOp::Xor, d(RCX), d(RCX))?;
    asm.bind(top)?;
    for base in [R10, R11] {
        asm.lea(RAX, &at_idx(base, RCX, 0)?)?;
        asm.alu_ri(AluOp::And, d(RAX), PAGE - 1)?;
        asm.alu_ri(AluOp::Cmp, d(RAX), PAGE - 16)?;
        asm.jcc(Cond::A, bytewise)?;
    }
    load16(asm, 0, &at_idx(R10, RCX, 0)?)?;
    cmpeq_mem(asm, 1, 0, &at_idx(R11, RCX, 0)?)?;
    cmpeq(asm, 0, 0, 2)?;
    movmsk(asm, d(RAX), 1)?;
    movmsk(asm, d(RDX), 0)?;
    asm.alu_ri(AluOp::Xor, d(RAX), 0xFFFF)?;
    asm.alu_rr(AluOp::Or, d(RAX), d(RDX))?;
    asm.jcc(Cond::Ne, found)?;
    asm.alu_ri(AluOp::Add, RCX, 16)?;
    asm.jmp(top)?;
    asm.bind(found)?;
    bsf(asm, d(RAX), d(RAX))?;
    asm.alu_rr(AluOp::Add, RCX, RAX)?;
    asm.mark()?;
    asm.movzx_rm(d(RAX), &at_idx(R10, RCX, 0)?, Size::B8)?;
    asm.mark()?;
    asm.movzx_rm(d(RDX), &at_idx(R11, RCX, 0)?, Size::B8)?;
    asm.jmp(result)?;
    asm.bind(bytewise)?;
    asm.mark()?;
    asm.movzx_rm(d(RAX), &at_idx(R10, RCX, 0)?, Size::B8)?;
    asm.mark()?;
    asm.movzx_rm(d(RDX), &at_idx(R11, RCX, 0)?, Size::B8)?;
    asm.alu_rr(AluOp::Cmp, d(RAX), d(RDX))?;
    asm.jcc(Cond::Ne, result)?;
    asm.test_rr(d(RAX), d(RAX))?;
    asm.jcc(Cond::E, result)?;
    asm.alu_ri(AluOp::Add, RCX, 1)?;
    asm.jmp(top)?;
    asm.bind(result)?;
    asm.alu_rr(AluOp::Sub, d(RAX), d(RDX))
}

/// memcmp (`r10` = a, `r11` = b, `rdx` = n).
///
/// musl returns `a[i] - b[i]` at the first difference as a zero-extended `int`. glibc returns
/// the sign (1 or -1 as a zero-extended `int`) except for n == 1, and n == 3 when the first two
/// bytes are equal, where its last-byte path returns the difference.
fn emit_memcmp(asm: &mut Assembler, conv: Conv) -> Result<(), Error> {
    let wide = asm.label();
    let tail = asm.label();
    let diff16 = asm.label();
    let diff = asm.label();
    let equal = asm.label();
    let done = asm.label();
    asm.alu_rr(AluOp::Xor, d(RCX), d(RCX))?;
    asm.bind(wide)?;
    asm.mov_rr(RAX, RDX)?;
    asm.alu_rr(AluOp::Sub, RAX, RCX)?;
    asm.alu_ri(AluOp::Cmp, RAX, 16)?;
    asm.jcc(Cond::B, tail)?;
    load16(asm, 0, &at_idx(R10, RCX, 0)?)?;
    cmpeq_mem(asm, 0, 0, &at_idx(R11, RCX, 0)?)?;
    movmsk(asm, d(RAX), 0)?;
    asm.alu_ri(AluOp::Xor, d(RAX), 0xFFFF)?;
    asm.jcc(Cond::Ne, diff16)?;
    asm.alu_ri(AluOp::Add, RCX, 16)?;
    asm.jmp(wide)?;
    asm.bind(diff16)?;
    bsf(asm, d(RAX), d(RAX))?;
    asm.alu_rr(AluOp::Add, RCX, RAX)?;
    asm.jmp(diff)?;
    asm.bind(tail)?;
    asm.alu_rr(AluOp::Cmp, RCX, RDX)?;
    asm.jcc(Cond::Ae, equal)?;
    asm.mark()?;
    asm.movzx_rm(d(RAX), &at_idx(R10, RCX, 0)?, Size::B8)?;
    asm.mark()?;
    asm.alu_rm(AluOp::Cmp, RAX.with_size(Size::B8), &at_idx(R11, RCX, 0)?)?;
    asm.jcc(Cond::Ne, diff)?;
    asm.alu_ri(AluOp::Add, RCX, 1)?;
    asm.jmp(tail)?;

    // The first difference is at rcx.
    asm.bind(diff)?;
    let bytes = asm.label();
    if conv == Conv::Glibc {
        let sign = asm.label();
        asm.alu_ri(AluOp::Cmp, RDX, 1)?;
        asm.jcc(Cond::E, bytes)?;
        asm.alu_ri(AluOp::Cmp, RDX, 3)?;
        asm.jcc(Cond::Ne, sign)?;
        asm.alu_ri(AluOp::Cmp, RCX, 2)?;
        asm.jcc(Cond::E, bytes)?;
        asm.bind(sign)?;
        asm.mark()?;
        asm.movzx_rm(d(RAX), &at_idx(R10, RCX, 0)?, Size::B8)?;
        asm.mark()?;
        asm.movzx_rm(d(RDX), &at_idx(R11, RCX, 0)?, Size::B8)?;
        asm.alu_rr(AluOp::Cmp, d(RAX), d(RDX))?;
        asm.mov_ri(d(RAX), 1)?;
        asm.mov_ri(d(RDX), 0xFFFF_FFFF)?;
        asm.cmovcc(Cond::B, d(RAX), d(RDX))?;
        asm.jmp(done)?;
    }
    asm.bind(bytes)?;
    asm.mark()?;
    asm.movzx_rm(d(RAX), &at_idx(R10, RCX, 0)?, Size::B8)?;
    asm.mark()?;
    asm.movzx_rm(d(RDX), &at_idx(R11, RCX, 0)?, Size::B8)?;
    asm.alu_rr(AluOp::Sub, d(RAX), d(RDX))?;
    asm.jmp(done)?;
    asm.bind(equal)?;
    asm.alu_rr(AluOp::Xor, d(RAX), d(RAX))?;
    asm.bind(done)
}
