//! Inline fast paths for the FEAT_MOPS prologues (`CPYFP`, `CPYP`, `SETP`).
//!
//! rox is an option A implementation whose prologue performs the whole operation (see
//! `rox-interp`'s `ext` module), so a memcpy/memmove/memset built from the three-instruction
//! MOPS sequence is one prologue that does the work and a main and an epilogue that find
//! nothing left. This module is the prologue's hot path: host moves straight between the
//! guest buffers, with the interpreter helper as the fallback for everything it does not
//! reproduce exactly.
//!
//! # What takes the fast path
//!
//! * a set of up to [LIMIT] bytes;
//! * a copy of up to [LIMIT] bytes whose source and destination do not overlap at all;
//! * an overlapping copy when neither buffer crosses a page boundary and either it is at most
//!   32 bytes long or its destination starts at or below its source.
//!
//! A copy up to 32 bytes loads both (overlapping) halves before it stores either, which is
//! what T0's read-then-write of one chunk does, so it is right for any overlap. A longer one
//! loads its last 32 bytes, runs a 32-byte forward loop and stores the saved tail: with the
//! destination below the source no block is read after an earlier store reached it, so the
//! result is the move T0 performs. A set broadcasts the byte.
//!
//! # Faults
//!
//! Every guest access is a marked fault site: a host fault resumes in the block's recovery
//! stub, which leaves through the helper-fault exit, and the dispatcher re-executes the
//! prologue in T0. No guest register changes before the last access, so T0 starts from the
//! instruction's inputs; because the buffers do not overlap (and a set has no source), the
//! bytes the fast path already stored are exactly the bytes T0 stores again before it reaches
//! the faulting one, where it raises the precise fault with the option A registers.
//!
//! An overlapping copy would not survive that restart once part of it is stored, since the
//! stored bytes may be source bytes. It therefore requires the destination to sit in one page
//! and the source too: every load comes before the first store or touches a page a load has
//! already read, and every store after the first touches the page the first one wrote, so a
//! fault can only come before anything is stored (and T0 moves such a copy as one chunk).
//! Every other overlapping copy, and a long one that must run backward, takes the helper,
//! which records its progress in the registers as it goes.
//!
//! # Results
//!
//! Forward (always for `CPYFP`; for `CPYP` unless the destination starts inside the source):
//! Xd and Xs advance by the length. Backward: Xd and Xs keep their values. Xn becomes zero
//! either way, which the caller writes together with NZCV.
//!
//! # Registers
//!
//! In: `rax` = Xd, `rdx` = Xs (copy) or the data byte in `dl` (set, which clobbers `rdx`),
//! `rcx` = Xn. Out, on the
//! fall-through: `rax` and `rdx` hold the final Xd and Xs (copy only), `rcx` = Xn. Uses `r10`, `r11`,
//! `ymm0`, `ymm1` and EFLAGS, and ends with `vzeroupper`. A jump to `slow` leaves the three
//! inputs untouched.

use rox_asm::{AluOp, Assembler, Cond, Label, Mem, Reg, Size, VexOp, VexRm};

use crate::T1Error;

/// The largest operation the fast path takes. Larger ones (and the architectural size
/// saturation) are the helper's.
const LIMIT: i64 = 0x4000_0000;

const fn vex(pp: u8, map: u8, w: bool, l: bool, opcode: u8) -> VexOp {
    VexOp {
        pp,
        map,
        w,
        l,
        opcode,
    }
}

/// `vmovdqu reg, [mem]` at 128 or 256 bits.
fn load(asm: &mut Assembler, l: bool, reg: u8, mem: &Mem) -> Result<(), T1Error> {
    asm.vex(vex(2, 1, false, l, 0x6F), reg, 0, VexRm::Mem(mem), None)?;
    Ok(())
}

/// `vmovdqu [mem], reg` at 128 or 256 bits, as a marked guest access.
fn store(asm: &mut Assembler, l: bool, mem: &Mem, reg: u8) -> Result<(), T1Error> {
    asm.mark()?;
    asm.vex(vex(2, 1, false, l, 0x7F), reg, 0, VexRm::Mem(mem), None)?;
    Ok(())
}

fn width(size: i32) -> Size {
    match size {
        8 => Size::Q64,
        4 => Size::D32,
        2 => Size::W16,
        _ => Size::B8,
    }
}

/// The copy prologue: `CPYP` (`is_move`, the direction follows the overlap) or `CPYFP`
/// (always forward).
pub(crate) fn emit_copy(asm: &mut Assembler, is_move: bool, slow: Label) -> Result<(), T1Error> {
    let (d, s, n) = (Reg::RAX, Reg::RDX, Reg::RCX);
    let (t0, t1) = (Reg::R10, Reg::R11);
    asm.alu_ri(AluOp::Cmp, n, LIMIT)?;
    asm.jcc(Cond::A, slow)?;
    // Disjoint: neither start lies inside the other buffer (both distances, taken modulo
    // 2^64, are at least the length). Equal pointers with a nonzero length overlap.
    let overlap = asm.label();
    let short = asm.label();
    asm.mov_rr(t0, d)?;
    asm.alu_rr(AluOp::Sub, t0, s)?;
    asm.alu_rr(AluOp::Cmp, t0, n)?;
    asm.jcc(Cond::B, overlap)?;
    asm.mov_rr(t0, s)?;
    asm.alu_rr(AluOp::Sub, t0, d)?;
    asm.alu_rr(AluOp::Cmp, t0, n)?;
    asm.jcc(Cond::B, overlap)?;

    let done = asm.label();
    let big = asm.label();
    asm.alu_ri(AluOp::Cmp, n, 32)?;
    asm.jcc(Cond::A, big)?;
    asm.bind(short)?;
    // 16..=32 bytes: two 16-byte halves.
    let mut next = asm.label();
    asm.alu_ri(AluOp::Cmp, n.with_size(Size::D32), 16)?;
    asm.jcc(Cond::B, next)?;
    asm.mark()?;
    load(asm, false, 0, &Mem::base(s))?;
    asm.mark()?;
    load(asm, false, 1, &Mem::base(s).index(n, 1)?.disp(-16))?;
    store(asm, false, &Mem::base(d), 0)?;
    store(asm, false, &Mem::base(d).index(n, 1)?.disp(-16), 1)?;
    asm.jmp(done)?;
    for size in [8i32, 4, 2] {
        asm.bind(next)?;
        next = asm.label();
        asm.alu_ri(AluOp::Cmp, n.with_size(Size::D32), i64::from(size))?;
        asm.jcc(Cond::B, next)?;
        let w = width(size);
        asm.mark()?;
        asm.mov_rm(t0.with_size(w), &Mem::base(s))?;
        asm.mark()?;
        asm.mov_rm(t1.with_size(w), &Mem::base(s).index(n, 1)?.disp(-size))?;
        asm.mark()?;
        asm.mov_mr(&Mem::base(d), t0.with_size(w))?;
        asm.mark()?;
        asm.mov_mr(&Mem::base(d).index(n, 1)?.disp(-size), t1.with_size(w))?;
        asm.jmp(done)?;
    }
    // 0 or 1 byte.
    asm.bind(next)?;
    asm.test_rr(n.with_size(Size::D32), n.with_size(Size::D32))?;
    asm.jcc(Cond::E, done)?;
    asm.mark()?;
    asm.movzx_rm(t0.with_size(Size::D32), &Mem::base(s), Size::B8)?;
    asm.mark()?;
    asm.mov_mr(&Mem::base(d), t0.with_size(Size::B8))?;
    asm.jmp(done)?;

    // More than 32 bytes: the last 32 bytes are read first (a forward-overlapping loop may
    // store over them), then whole 32-byte blocks while one fits before the tail block, then
    // the saved (overlapping) tail.
    asm.bind(big)?;
    let top = asm.label();
    asm.lea(t1, &Mem::base_disp(n, -32))?;
    asm.mark()?;
    load(asm, true, 1, &Mem::base(s).index(t1, 1)?)?;
    asm.alu_rr(AluOp::Xor, t0.with_size(Size::D32), t0.with_size(Size::D32))?;
    asm.bind(top)?;
    asm.mark()?;
    load(asm, true, 0, &Mem::base(s).index(t0, 1)?)?;
    store(asm, true, &Mem::base(d).index(t0, 1)?, 0)?;
    asm.alu_ri(AluOp::Add, t0, 32)?;
    asm.alu_rr(AluOp::Cmp, t0, t1)?;
    asm.jcc(Cond::B, top)?;
    store(asm, true, &Mem::base(d).index(t1, 1)?, 1)?;
    asm.vzeroupper()?;
    asm.jmp(done)?;

    // Overlapping (so the length is at least one): page-local only, and a long one only
    // when the forward loop is the right direction.
    asm.bind(overlap)?;
    for buffer in [d, s] {
        asm.lea(t0, &Mem::base(buffer).index(n, 1)?.disp(-1))?;
        asm.alu_rr(AluOp::Xor, t0, buffer)?;
        asm.alu_ri(AluOp::Cmp, t0, 0xFFF)?;
        asm.jcc(Cond::A, slow)?;
    }
    asm.alu_ri(AluOp::Cmp, n, 32)?;
    asm.jcc(Cond::Be, short)?;
    asm.alu_rr(AluOp::Cmp, d, s)?;
    asm.jcc(Cond::A, slow)?;
    asm.jmp(big)?;

    asm.bind(done)?;
    let end = asm.label();
    if is_move {
        // Backward when the destination starts strictly inside the source: 0 < d - s < n.
        asm.mov_rr(t0, d)?;
        asm.alu_rr(AluOp::Sub, t0, s)?;
        asm.alu_ri(AluOp::Sub, t0, 1)?;
        asm.lea(t1, &Mem::base_disp(n, -1))?;
        asm.alu_rr(AluOp::Cmp, t0, t1)?;
        asm.jcc(Cond::B, end)?;
    }
    asm.alu_rr(AluOp::Add, d, n)?;
    asm.alu_rr(AluOp::Add, s, n)?;
    asm.bind(end)?;
    Ok(())
}

/// The set prologue.
pub(crate) fn emit_set(asm: &mut Assembler, slow: Label) -> Result<(), T1Error> {
    let (d, n) = (Reg::RAX, Reg::RCX);
    let (t0, t1) = (Reg::R10, Reg::R11);
    asm.alu_ri(AluOp::Cmp, n, LIMIT)?;
    asm.jcc(Cond::A, slow)?;
    // The byte in every lane of ymm0, and in every byte of r10.
    asm.movzx_rr(Reg::EDX, Reg::RDX.with_size(Size::B8))?;
    asm.mov_ri(t0, 0x0101_0101_0101_0101)?;
    asm.imul_rr(t0, Reg::RDX)?;
    // vmovq xmm0, r10; vpbroadcastq ymm0, xmm0
    asm.vex(vex(1, 1, true, false, 0x6E), 0, 0, VexRm::Reg(10), None)?;
    asm.vex(vex(1, 2, false, true, 0x59), 0, 0, VexRm::Reg(0), None)?;

    let done = asm.label();
    let big = asm.label();
    asm.alu_ri(AluOp::Cmp, n, 32)?;
    asm.jcc(Cond::A, big)?;
    let mut next = asm.label();
    asm.alu_ri(AluOp::Cmp, n.with_size(Size::D32), 16)?;
    asm.jcc(Cond::B, next)?;
    store(asm, false, &Mem::base(d), 0)?;
    store(asm, false, &Mem::base(d).index(n, 1)?.disp(-16), 0)?;
    asm.jmp(done)?;
    for size in [8i32, 4, 2] {
        asm.bind(next)?;
        next = asm.label();
        asm.alu_ri(AluOp::Cmp, n.with_size(Size::D32), i64::from(size))?;
        asm.jcc(Cond::B, next)?;
        let w = width(size);
        asm.mark()?;
        asm.mov_mr(&Mem::base(d), t0.with_size(w))?;
        asm.mark()?;
        asm.mov_mr(&Mem::base(d).index(n, 1)?.disp(-size), t0.with_size(w))?;
        asm.jmp(done)?;
    }
    asm.bind(next)?;
    asm.test_rr(n.with_size(Size::D32), n.with_size(Size::D32))?;
    asm.jcc(Cond::E, done)?;
    asm.mark()?;
    asm.mov_mr(&Mem::base(d), t0.with_size(Size::B8))?;
    asm.jmp(done)?;

    // More than 32 bytes: an unaligned first block, then 32-byte-aligned blocks (a store
    // that straddles a cache line costs two), 128 bytes a round while four fit before the
    // tail block and one at a time after that, then the (overlapping) last 32 bytes.
    asm.bind(big)?;
    let top = asm.label();
    let round = asm.label();
    let singles = asm.label();
    let tail = asm.label();
    asm.lea(t1, &Mem::base_disp(n, -32))?;
    store(asm, true, &Mem::base(d), 0)?;
    // r10 = the distance to the next 32-byte boundary (0 when already aligned: the first
    // block is then stored twice).
    asm.mov_rr(t0, d)?;
    asm.neg_r(t0)?;
    asm.alu_ri(AluOp::And, t0, 31)?;
    // rdx = the last index a four-block round may start at (negative when none fits).
    asm.lea(Reg::RDX, &Mem::base_disp(t1, -128))?;
    asm.alu_rr(AluOp::Cmp, t0, Reg::RDX)?;
    asm.jcc(Cond::G, singles)?;
    asm.bind(round)?;
    for block in 0..4 {
        store(asm, true, &Mem::base(d).index(t0, 1)?.disp(32 * block), 0)?;
    }
    asm.alu_ri(AluOp::Add, t0, 128)?;
    asm.alu_rr(AluOp::Cmp, t0, Reg::RDX)?;
    asm.jcc(Cond::Le, round)?;
    asm.bind(singles)?;
    asm.alu_rr(AluOp::Cmp, t0, t1)?;
    asm.jcc(Cond::Ae, tail)?;
    asm.bind(top)?;
    store(asm, true, &Mem::base(d).index(t0, 1)?, 0)?;
    asm.alu_ri(AluOp::Add, t0, 32)?;
    asm.alu_rr(AluOp::Cmp, t0, t1)?;
    asm.jcc(Cond::B, top)?;
    asm.bind(tail)?;
    store(asm, true, &Mem::base(d).index(t1, 1)?, 0)?;

    asm.bind(done)?;
    asm.vzeroupper()?;
    asm.alu_rr(AluOp::Add, d, n)?;
    Ok(())
}
