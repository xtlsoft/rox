//! Randomized tests: a thousand random operand combinations must never panic, and every
//! instruction the encoder reports as `Ok` must decode as a well-formed instruction whose length
//! is exactly the number of bytes emitted.

mod common;

use common::{Rng, decode_block};
use rox_asm::{AluOp, Assembler, Cond, Error, Label, Mem, Reg, ShiftCount, ShiftOp, Size, Xmm};

fn rand_size(rng: &mut Rng) -> Size {
    match rng.below(4) {
        0 => Size::B8,
        1 => Size::W16,
        2 => Size::D32,
        _ => Size::Q64,
    }
}

fn rand_reg(rng: &mut Rng, size: Size) -> Reg {
    let num = rng.below(16) as u8;
    Reg::new(num, size).unwrap_or(Reg::RAX)
}

/// A register of a random width (avoids nested `&mut` borrows of the generator).
fn rand_reg_any(rng: &mut Rng) -> Reg {
    let size = rand_size(rng);
    rand_reg(rng, size)
}

/// A 64- or 32-bit register, for `lea` destinations.
fn rand_reg_wide(rng: &mut Rng) -> Reg {
    let size = if rng.flip() { Size::Q64 } else { Size::D32 };
    rand_reg(rng, size)
}

fn rand_high_byte(rng: &mut Rng) -> Reg {
    match rng.below(4) {
        0 => Reg::AH,
        1 => Reg::CH,
        2 => Reg::DH,
        _ => Reg::BH,
    }
}

fn rand_disp(rng: &mut Rng) -> i32 {
    match rng.below(6) {
        0 => 0,
        1 => rng.below(256) as i32 - 128,
        2 => rng.below(4096) as i32 - 2048,
        3 => rng.next() as i32,
        4 => (rng.next() % 0x1_0000) as i32,
        _ => {
            if rng.flip() {
                1
            } else {
                -1
            }
        }
    }
}

fn rand_mem(rng: &mut Rng) -> Mem {
    match rng.below(10) {
        0 => Mem::rip_disp(rng.next() as i32),
        1 => Mem::abs(rng.next() as i32),
        2 => Mem::base(rand_reg(rng, Size::Q64)),
        _ => {
            let base = rand_reg(rng, Size::Q64);
            let mut m = Mem::base_disp(base, rand_disp(rng));
            if rng.flip() {
                let index = rand_reg(rng, Size::Q64);
                let scale = [1u8, 2, 4, 8][rng.below(4) as usize];
                // rsp as an index is not encodable; keep the operand valid by dropping it.
                if let Ok(indexed) = m.index(index, scale) {
                    m = indexed;
                }
            }
            m
        }
    }
}

fn rand_imm(rng: &mut Rng) -> i64 {
    match rng.below(8) {
        0 => 0,
        1 => rng.below(256) as i64,
        2 => rng.below(256) as i64 - 128,
        3 => rng.below(0x1_0000) as i64,
        4 => rng.next() as i32 as i64,
        5 => rng.next() as i64,
        6 => rng.below(0x1_0000_0000) as i64,
        _ => i32::MIN as i64,
    }
}

fn rand_xmm(rng: &mut Rng) -> Xmm {
    Xmm::new((rng.below(16)) as u8).unwrap_or(Xmm::X0)
}

/// Emit one random instruction; the error cases (bad sizes, out-of-range immediates, high-byte
/// conflicts, unencodable operands) are part of what must not panic.
fn random_instruction(rng: &mut Rng, a: &mut Assembler) -> Result<(), Error> {
    // Draw every random operand up front so that no two calls borrow the generator at once.
    let size = rand_size(rng);
    let r1 = rand_reg(rng, size);
    let r2 = rand_reg(rng, size);
    let m = rand_mem(rng);
    let imm = rand_imm(rng);
    let x1 = rand_xmm(rng);
    let x2 = rand_xmm(rng);
    let x3 = rand_xmm(rng);
    let alu = rand_alu(rng);
    let cond = rand_cond(rng);
    let shift = rand_shift(rng);
    let count = rand_count(rng);
    let ext_a = rand_reg_any(rng);
    let ext_b = rand_reg_any(rng);
    let lea_dst = rand_reg_wide(rng);
    let byte_a = rand_high_byte(rng);
    let byte_b = rand_high_byte(rng);
    let wide = rng.next();
    let vec_case = rng.below(8);
    match rng.below(40) {
        0 => a.mov_rr(r1, r2),
        1 => a.mov_ri(r1, imm),
        2 => a.mov_rm(r1, &m),
        3 => a.mov_mr(&m, r1),
        4 => a.mov_mi(&m, imm, size),
        5 => a.movabs(r1, wide),
        6 => a.movzx_rr(ext_a, ext_b),
        7 => a.movsx_rr(ext_a, ext_b),
        8 => a.movsxd_rr(ext_a.with_size(Size::Q64), ext_b.with_size(Size::D32)),
        9 => a.movsxd_rm(ext_a.with_size(Size::Q64), &m),
        10 => a.lea(lea_dst, &m),
        11 => a.alu_rr(alu, r1, r2),
        12 => a.alu_rm(alu, r1, &m),
        13 => a.alu_mr(alu, &m, r1),
        14 => a.alu_ri(alu, r1, imm),
        15 => a.alu_mi(alu, &m, imm, size),
        16 => a.test_rr(r1, r2),
        17 => a.test_rm(r1, &m),
        18 => a.test_ri(r1, imm),
        19 => a.test_mi(&m, imm, size),
        20 => a.inc_r(r1),
        21 => a.dec_m(&m, size),
        22 => a.neg_r(r1),
        23 => a.not_m(&m, size),
        24 => a.imul_rr(r1, r2),
        25 => a.imul_rri(r1, r2, imm),
        26 => a.imul_rmi(r1, &m, imm),
        27 => a.mul_r(r1),
        28 => a.div_m(&m, size),
        29 => a.idiv_r(r1),
        30 => a.shift_r(shift, r1, count),
        31 => a.shift_m(shift, &m, size, count),
        32 => a.setcc(cond, r1.with_size(Size::B8)),
        33 => a.setcc_m(cond, &m),
        34 => a.cmovcc(cond, r1, r2),
        35 => a.cmovcc_m(cond, r1, &m),
        36 => a.push_r(r1.with_size(Size::Q64)),
        37 => a.pop_m(&m, size),
        38 => a.mov_rr(byte_a, byte_b),
        _ => {
            // Mix in the vector subset, which shares the ModRM/SIB planner.
            match vec_case {
                0 => a.vmovdqu(x1, x2),
                1 => a.vmovdqu_load(x1, &m),
                2 => a.vmovdqu_store(&m, x1),
                3 => a.vmovdqa(x1, x2),
                4 => a.vpaddb(x1, x2, x3),
                5 => a.vpxor_m(x1, x2, &m),
                6 => a.vpshufb(x1, x2, x3),
                _ => a.vzeroupper(),
            }
        }
    }
}

fn rand_alu(rng: &mut Rng) -> AluOp {
    match rng.below(6) {
        0 => AluOp::Add,
        1 => AluOp::Or,
        2 => AluOp::And,
        3 => AluOp::Sub,
        4 => AluOp::Xor,
        _ => AluOp::Cmp,
    }
}

fn rand_shift(rng: &mut Rng) -> ShiftOp {
    match rng.below(7) {
        0 => ShiftOp::Rol,
        1 => ShiftOp::Ror,
        2 => ShiftOp::Rcl,
        3 => ShiftOp::Rcr,
        4 => ShiftOp::Shl,
        5 => ShiftOp::Shr,
        _ => ShiftOp::Sar,
    }
}

fn rand_count(rng: &mut Rng) -> ShiftCount {
    match rng.below(3) {
        0 => ShiftCount::One,
        1 => ShiftCount::Imm(rng.below(256) as u8),
        _ => ShiftCount::Cl,
    }
}

fn rand_cond(rng: &mut Rng) -> Cond {
    match rng.below(16) {
        0 => Cond::O,
        1 => Cond::No,
        2 => Cond::B,
        3 => Cond::Ae,
        4 => Cond::E,
        5 => Cond::Ne,
        6 => Cond::Be,
        7 => Cond::A,
        8 => Cond::S,
        9 => Cond::Ns,
        10 => Cond::P,
        11 => Cond::Np,
        12 => Cond::L,
        13 => Cond::Ge,
        14 => Cond::Le,
        _ => Cond::G,
    }
}

#[test]
fn thousand_random_instructions_never_panic_and_always_decode() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_0001);
    let mut encoded = 0usize;
    let mut rejected = 0usize;
    for iteration in 0..1000 {
        let mut a = Assembler::new();
        match random_instruction(&mut rng, &mut a) {
            Ok(()) => {
                encoded += 1;
                let code = a
                    .finish()
                    .unwrap_or_else(|e| panic!("finish failed on iteration {iteration}: {e}"));
                assert!(
                    !code.bytes().is_empty(),
                    "iteration {iteration} emitted nothing"
                );
                let instructions = decode_block(code.bytes());
                assert_eq!(
                    instructions.len(),
                    1,
                    "iteration {iteration} emitted {} bytes that decode as {} instructions",
                    code.len(),
                    instructions.len()
                );
            }
            Err(_) => rejected += 1,
        }
    }
    assert!(
        encoded > 800,
        "only {encoded}/1000 random instructions were encodable"
    );
    assert_eq!(encoded + rejected, 1000);
}

#[test]
fn thousand_random_blocks_with_labels_resolve() {
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_0002);
    for iteration in 0..200 {
        let mut a = Assembler::new();
        // Allocate a handful of labels up front, then reference them before and after binding.
        let count = 1 + rng.below(8) as usize;
        let labels: Vec<Label> = (0..count).map(|_| a.label()).collect();
        let mut emitted = 0usize;
        for step in 0..12 {
            match rng.below(6) {
                0 => {
                    let l = labels[rng.below(count as u64) as usize];
                    a.jmp(l).unwrap();
                    emitted += 1;
                }
                1 => {
                    let l = labels[rng.below(count as u64) as usize];
                    a.jcc(rand_cond(&mut rng), l).unwrap();
                    emitted += 1;
                }
                2 => {
                    let l = labels[rng.below(count as u64) as usize];
                    a.call(l).unwrap();
                    emitted += 1;
                }
                3 => {
                    let l = labels[step % count];
                    let _ = a.lea_label(Reg::RAX, l);
                    emitted += 1;
                }
                _ => {
                    a.nop().unwrap();
                    emitted += 1;
                }
            }
        }
        // Bind every label, interleaved with a few more branches.
        for (i, l) in labels.iter().enumerate() {
            if i % 2 == 0 && rng.flip() {
                a.jmp(*l).unwrap();
            }
            a.bind(*l).unwrap();
        }
        let code = a
            .finish()
            .unwrap_or_else(|e| panic!("iteration {iteration}: finish failed: {e}"));
        assert!(emitted > 0);
        let instructions = decode_block(code.bytes());
        let targets: Vec<u64> = labels
            .iter()
            .filter_map(|l| code.label_offset(*l).map(u64::from))
            .collect();
        assert_eq!(targets.len(), count);
        for inst in &instructions {
            if matches!(
                inst.flow_control(),
                iced_x86::FlowControl::UnconditionalBranch
                    | iced_x86::FlowControl::ConditionalBranch
                    | iced_x86::FlowControl::Call
            ) {
                let target = inst.near_branch_target();
                assert!(
                    targets.contains(&target),
                    "iteration {iteration}: branch at {:#x} targets {target:#x}, labels are {targets:?}",
                    inst.ip()
                );
            }
        }
    }
}

#[test]
fn random_memory_operands_round_trip_through_the_decoder() {
    let mut rng = Rng::new(0x1234_5678_9ABC_0003);
    for _ in 0..1000 {
        let m = rand_mem(&mut rng);
        let mut a = Assembler::new();
        if a.mov_rm(Reg::RAX, &m).is_ok() {
            let code = a.finish().unwrap();
            let inst = decode_block(code.bytes());
            assert_eq!(inst.len(), 1);
            let inst = &inst[0];
            if m.rip {
                // For RIP-relative operands the decoder reports the resolved address.
                assert_eq!(inst.memory_base(), iced_x86::Register::RIP);
                let expected = inst.ip() as i64 + inst.len() as i64 + m.disp as i64;
                assert_eq!(inst.memory_displacement64() as i64, expected);
            } else {
                assert_eq!(inst.memory_displacement64() as i64, m.disp as i64);
            }
        }
    }
}
