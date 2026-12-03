//! Byte-exact tests for the integer ALU, unary, multiply/divide, shift, condition-code and
//! stack families.

mod common;

use common::{assert_bytes, bytes, disasm};
use rox_asm::{AluOp, Assembler, Cond, Error, Mem, Reg, ShiftCount, ShiftOp, Size};

fn one(f: impl FnOnce(&mut Assembler)) -> Vec<u8> {
    let mut a = Assembler::new();
    f(&mut a);
    bytes(a)
}

#[test]
fn alu_register_register() {
    assert_bytes(
        &one(|a| a.add_rr(Reg::RAX, Reg::RCX).unwrap()),
        &[0x48, 0x01, 0xC8],
    );
    assert_bytes(
        &one(|a| a.add_rr(Reg::RCX, Reg::RAX).unwrap()),
        &[0x48, 0x01, 0xC1],
    );
    assert_bytes(
        &one(|a| a.add_rr(Reg::EAX, Reg::ECX).unwrap()),
        &[0x01, 0xC8],
    );
    assert_bytes(&one(|a| a.add_rr(Reg::AL, Reg::CL).unwrap()), &[0x00, 0xC8]);
    assert_bytes(
        &one(|a| a.alu_rr(AluOp::Or, Reg::R8, Reg::R15).unwrap()),
        &[0x4D, 0x09, 0xF8],
    );
    assert_bytes(
        &one(|a| a.alu_rr(AluOp::And, Reg::RAX, Reg::RCX).unwrap()),
        &[0x48, 0x21, 0xC8],
    );
    assert_bytes(
        &one(|a| a.sub_rr(Reg::RAX, Reg::RCX).unwrap()),
        &[0x48, 0x29, 0xC8],
    );
    assert_bytes(
        &one(|a| a.xor_rr(Reg::ECX, Reg::ECX).unwrap()),
        &[0x31, 0xC9],
    );
    assert_bytes(
        &one(|a| a.and_rr(Reg::R12D, Reg::R13D).unwrap()),
        &[0x45, 0x21, 0xEC],
    );
    assert_bytes(
        &one(|a| a.cmp_rr(Reg::RAX, Reg::RDX).unwrap()),
        &[0x48, 0x39, 0xD0],
    );
    assert_bytes(
        &one(|a| a.test_rr(Reg::RAX, Reg::RBX).unwrap()),
        &[0x48, 0x85, 0xD8],
    );
    assert_eq!(disasm(&[0x48, 0x01, 0xC8]), "addrax,rcx");
}

#[test]
fn alu_register_memory() {
    let m = Mem::base(Reg::RBX);
    assert_bytes(&one(|a| a.add_rm(Reg::EAX, &m).unwrap()), &[0x03, 0x03]);
    assert_bytes(&one(|a| a.add_mr(&m, Reg::EAX).unwrap()), &[0x01, 0x03]);
    assert_bytes(
        &one(|a| a.add_rm(Reg::RAX, &m).unwrap()),
        &[0x48, 0x03, 0x03],
    );
    assert_bytes(
        &one(|a| a.cmp_rm(Reg::R8, &Mem::base(Reg::R9)).unwrap()),
        &[0x4D, 0x3B, 0x01],
    );
    assert_bytes(
        &one(|a| a.test_rm(Reg::RAX, &m).unwrap()),
        &[0x48, 0x85, 0x03],
    );
    assert_bytes(&one(|a| a.test_mr(&m, Reg::ECX).unwrap()), &[0x85, 0x0B]);
}

#[test]
fn alu_immediates() {
    assert_bytes(
        &one(|a| a.add_ri(Reg::RAX, 1).unwrap()),
        &[0x48, 0x83, 0xC0, 0x01],
    );
    assert_bytes(
        &one(|a| a.add_ri(Reg::RAX, 0x1000).unwrap()),
        &[0x48, 0x81, 0xC0, 0x00, 0x10, 0x00, 0x00],
    );
    assert_bytes(
        &one(|a| a.add_ri(Reg::EAX, -1).unwrap()),
        &[0x83, 0xC0, 0xFF],
    );
    assert_bytes(
        &one(|a| a.add_ri(Reg::EAX, 0x7FFF_FFFF).unwrap()),
        &[0x81, 0xC0, 0xFF, 0xFF, 0xFF, 0x7F],
    );
    assert_bytes(&one(|a| a.add_ri(Reg::AL, 5).unwrap()), &[0x80, 0xC0, 0x05]);
    assert_bytes(
        &one(|a| a.sub_ri(Reg::EAX, 0x1000).unwrap()),
        &[0x81, 0xE8, 0x00, 0x10, 0x00, 0x00],
    );
    assert_bytes(
        &one(|a| a.and_ri(Reg::RAX, 0xFF).unwrap()),
        &[0x48, 0x81, 0xE0, 0xFF, 0x00, 0x00, 0x00],
    );
    assert_bytes(
        &one(|a| a.or_ri(Reg::R9, 4).unwrap()),
        &[0x49, 0x83, 0xC9, 0x04],
    );
    assert_bytes(
        &one(|a| a.xor_ri(Reg::R10, -1).unwrap()),
        &[0x49, 0x83, 0xF2, 0xFF],
    );
    assert_bytes(
        &one(|a| a.cmp_ri(Reg::EAX, 5).unwrap()),
        &[0x83, 0xF8, 0x05],
    );
    assert_bytes(
        &one(|a| a.cmp_ri(Reg::RAX, 10).unwrap()),
        &[0x48, 0x83, 0xF8, 0x0A],
    );
    assert_bytes(
        &one(|a| a.test_ri(Reg::EAX, 5).unwrap()),
        &[0xF7, 0xC0, 0x05, 0x00, 0x00, 0x00],
    );
    assert_bytes(
        &one(|a| a.test_ri(Reg::AL, 1).unwrap()),
        &[0xF6, 0xC0, 0x01],
    );
}

#[test]
fn alu_memory_immediates() {
    let m = Mem::base(Reg::RAX);
    assert_bytes(
        &one(|a| a.add_mi(&m, 1, Size::B8).unwrap()),
        &[0x80, 0x00, 0x01],
    );
    assert_bytes(
        &one(|a| a.add_mi(&m, 0x1000, Size::Q64).unwrap()),
        &[0x48, 0x81, 0x00, 0x00, 0x10, 0x00, 0x00],
    );
    assert_bytes(
        &one(|a| a.cmp_mi(&m, 0, Size::Q64).unwrap()),
        &[0x48, 0x83, 0x38, 0x00],
    );
    assert_bytes(
        &one(|a| a.test_mi(&m, 1, Size::B8).unwrap()),
        &[0xF6, 0x00, 0x01],
    );
    // imm32 does not fit a 32-bit destination encoding? it does; but 2^32 does not fit 64-bit.
    let mut a = Assembler::new();
    assert_eq!(
        a.add_ri(Reg::RAX, 0x1_0000_0000).unwrap_err(),
        Error::ImmediateOutOfRange {
            value: 0x1_0000_0000,
            size: Size::Q64
        }
    );
}

#[test]
fn unary_operations() {
    assert_bytes(&one(|a| a.inc_r(Reg::RAX).unwrap()), &[0x48, 0xFF, 0xC0]);
    assert_bytes(&one(|a| a.inc_r(Reg::R8).unwrap()), &[0x49, 0xFF, 0xC0]);
    assert_bytes(
        &one(|a| a.inc_m(&Mem::base(Reg::RAX), Size::B8).unwrap()),
        &[0xFE, 0x00],
    );
    assert_bytes(
        &one(|a| a.inc_m(&Mem::base(Reg::RAX), Size::D32).unwrap()),
        &[0xFF, 0x00],
    );
    assert_bytes(&one(|a| a.dec_r(Reg::EAX).unwrap()), &[0xFF, 0xC8]);
    assert_bytes(
        &one(|a| a.dec_m(&Mem::base(Reg::RAX), Size::W16).unwrap()),
        &[0x66, 0xFF, 0x08],
    );
    assert_bytes(&one(|a| a.neg_r(Reg::RCX).unwrap()), &[0x48, 0xF7, 0xD9]);
    assert_bytes(
        &one(|a| a.neg_m(&Mem::base(Reg::RAX), Size::B8).unwrap()),
        &[0xF6, 0x18],
    );
    assert_bytes(&one(|a| a.not_r(Reg::EAX).unwrap()), &[0xF7, 0xD0]);
    assert_bytes(
        &one(|a| a.not_m(&Mem::base(Reg::RAX), Size::Q64).unwrap()),
        &[0x48, 0xF7, 0x10],
    );
    assert_eq!(disasm(&[0x48, 0xFF, 0xC0]), "incrax");
}

#[test]
fn multiply_and_divide() {
    assert_bytes(
        &one(|a| a.imul_rr(Reg::RAX, Reg::RCX).unwrap()),
        &[0x48, 0x0F, 0xAF, 0xC1],
    );
    assert_bytes(
        &one(|a| a.imul_rr(Reg::R8D, Reg::R9D).unwrap()),
        &[0x45, 0x0F, 0xAF, 0xC1],
    );
    assert_bytes(
        &one(|a| a.imul_rri(Reg::RAX, Reg::RCX, 3).unwrap()),
        &[0x48, 0x6B, 0xC1, 0x03],
    );
    assert_bytes(
        &one(|a| a.imul_rri(Reg::EAX, Reg::ECX, 1000).unwrap()),
        &[0x69, 0xC1, 0xE8, 0x03, 0x00, 0x00],
    );
    assert_bytes(
        &one(|a| a.imul_rmi(Reg::RAX, &Mem::base(Reg::RBX), 4).unwrap()),
        &[0x48, 0x6B, 0x03, 0x04],
    );
    assert_bytes(&one(|a| a.imul_r(Reg::RDX).unwrap()), &[0x48, 0xF7, 0xEA]);
    assert_bytes(&one(|a| a.mul_r(Reg::RBX).unwrap()), &[0x48, 0xF7, 0xE3]);
    assert_bytes(&one(|a| a.div_r(Reg::RCX).unwrap()), &[0x48, 0xF7, 0xF1]);
    assert_bytes(&one(|a| a.idiv_r(Reg::RBX).unwrap()), &[0x48, 0xF7, 0xFB]);
    assert_bytes(
        &one(|a| a.div_m(&Mem::base(Reg::RAX), Size::B8).unwrap()),
        &[0xF6, 0x30],
    );
    assert_bytes(
        &one(|a| a.mul_m(&Mem::base(Reg::R13), Size::D32).unwrap()),
        &[0x41, 0xF7, 0x65, 0x00],
    );
}

#[test]
fn shifts_and_rotates() {
    assert_bytes(
        &one(|a| a.shl_r(Reg::RAX, ShiftCount::One).unwrap()),
        &[0x48, 0xD1, 0xE0],
    );
    assert_bytes(
        &one(|a| a.shl_r(Reg::RAX, ShiftCount::Imm(3)).unwrap()),
        &[0x48, 0xC1, 0xE0, 0x03],
    );
    assert_bytes(
        &one(|a| a.shl_r(Reg::RAX, ShiftCount::Cl).unwrap()),
        &[0x48, 0xD3, 0xE0],
    );
    assert_bytes(
        &one(|a| a.shr_r(Reg::EAX, ShiftCount::Imm(5)).unwrap()),
        &[0xC1, 0xE8, 0x05],
    );
    assert_bytes(
        &one(|a| a.sar_r(Reg::R8, ShiftCount::One).unwrap()),
        &[0x49, 0xD1, 0xF8],
    );
    assert_bytes(
        &one(|a| a.sar_r(Reg::RAX, ShiftCount::Cl).unwrap()),
        &[0x48, 0xD3, 0xF8],
    );
    assert_bytes(
        &one(|a| a.rol_r(Reg::RCX, ShiftCount::Imm(4)).unwrap()),
        &[0x48, 0xC1, 0xC1, 0x04],
    );
    assert_bytes(
        &one(|a| a.ror_r(Reg::AL, ShiftCount::One).unwrap()),
        &[0xD0, 0xC8],
    );
    assert_bytes(
        &one(|a| a.rcl_r(Reg::RDX, ShiftCount::Imm(2)).unwrap()),
        &[0x48, 0xC1, 0xD2, 0x02],
    );
    assert_bytes(
        &one(|a| {
            a.rcr_m(&Mem::base(Reg::RAX), Size::B8, ShiftCount::One)
                .unwrap()
        }),
        &[0xD0, 0x18],
    );
    assert_bytes(
        &one(|a| {
            a.shl_m(&Mem::base(Reg::RAX), Size::Q64, ShiftCount::Cl)
                .unwrap()
        }),
        &[0x48, 0xD3, 0x20],
    );
    assert_bytes(
        &one(|a| {
            a.shift_r(ShiftOp::Shr, Reg::R9, ShiftCount::Imm(1))
                .unwrap()
        }),
        &[0x49, 0xC1, 0xE9, 0x01],
    );
}

#[test]
fn condition_codes() {
    assert_bytes(
        &one(|a| a.setcc(Cond::E, Reg::AL).unwrap()),
        &[0x0F, 0x94, 0xC0],
    );
    assert_bytes(
        &one(|a| a.setcc(Cond::Ne, Reg::CL).unwrap()),
        &[0x0F, 0x95, 0xC1],
    );
    assert_bytes(
        &one(|a| a.setcc(Cond::L, Reg::R8B).unwrap()),
        &[0x41, 0x0F, 0x9C, 0xC0],
    );
    assert_bytes(
        &one(|a| a.setcc(Cond::G, Reg::R9B).unwrap()),
        &[0x41, 0x0F, 0x9F, 0xC1],
    );
    assert_bytes(
        &one(|a| a.setcc_m(Cond::Ne, &Mem::base(Reg::RAX)).unwrap()),
        &[0x0F, 0x95, 0x00],
    );
    assert_bytes(
        &one(|a| a.cmovcc(Cond::Ge, Reg::RAX, Reg::RCX).unwrap()),
        &[0x48, 0x0F, 0x4D, 0xC1],
    );
    assert_bytes(
        &one(|a| a.cmovcc(Cond::Ne, Reg::R8, Reg::R9).unwrap()),
        &[0x4D, 0x0F, 0x45, 0xC1],
    );
    assert_bytes(
        &one(|a| a.cmovcc_m(Cond::E, Reg::EAX, &Mem::base(Reg::RAX)).unwrap()),
        &[0x0F, 0x44, 0x00],
    );
    let mut a = Assembler::new();
    assert!(a.setcc(Cond::E, Reg::EAX).is_err());
    let mut a = Assembler::new();
    assert!(a.cmovcc(Cond::E, Reg::AL, Reg::CL).is_err());
}

#[test]
fn stack_and_misc() {
    assert_bytes(&one(|a| a.push_r(Reg::RAX).unwrap()), &[0x50]);
    assert_bytes(&one(|a| a.push_r(Reg::R15).unwrap()), &[0x41, 0x57]);
    assert_bytes(&one(|a| a.pop_r(Reg::RBP).unwrap()), &[0x5D]);
    assert_bytes(&one(|a| a.pop_r(Reg::R12).unwrap()), &[0x41, 0x5C]);
    assert_bytes(&one(|a| a.push_imm(5).unwrap()), &[0x6A, 0x05]);
    assert_bytes(&one(|a| a.push_imm(-1).unwrap()), &[0x6A, 0xFF]);
    assert_bytes(
        &one(|a| a.push_imm(0x1000).unwrap()),
        &[0x68, 0x00, 0x10, 0x00, 0x00],
    );
    assert_bytes(
        &one(|a| a.push_m(&Mem::base(Reg::RAX), Size::Q64).unwrap()),
        &[0xFF, 0x30],
    );
    assert_bytes(
        &one(|a| a.pop_m(&Mem::base(Reg::RAX), Size::Q64).unwrap()),
        &[0x8F, 0x00],
    );
    assert_bytes(
        &one(|a| a.push_m(&Mem::base(Reg::RAX), Size::W16).unwrap()),
        &[0x66, 0xFF, 0x30],
    );
    assert_bytes(&one(|a| a.ret().unwrap()), &[0xC3]);
    assert_bytes(&one(|a| a.ret_imm(8).unwrap()), &[0xC2, 0x08, 0x00]);
    assert_bytes(&one(|a| a.nop().unwrap()), &[0x90]);
    assert_bytes(&one(|a| a.syscall().unwrap()), &[0x0F, 0x05]);
    assert_bytes(&one(|a| a.cpuid().unwrap()), &[0x0F, 0xA2]);
    assert_bytes(&one(|a| a.rdtsc().unwrap()), &[0x0F, 0x31]);
    assert_bytes(&one(|a| a.endbr64().unwrap()), &[0xF3, 0x0F, 0x1E, 0xFA]);
    assert_bytes(&one(|a| a.ud2().unwrap()), &[0x0F, 0x0B]);
    assert_bytes(&one(|a| a.int3().unwrap()), &[0xCC]);
    let mut a = Assembler::new();
    assert!(a.push_imm(0x1_0000_0000).is_err());
    let mut a = Assembler::new();
    assert!(a.push_r(Reg::EAX).is_err());
}

#[test]
fn indirect_branches() {
    assert_bytes(&one(|a| a.jmp_r(Reg::RAX).unwrap()), &[0xFF, 0xE0]);
    assert_bytes(&one(|a| a.jmp_r(Reg::R11).unwrap()), &[0x41, 0xFF, 0xE3]);
    assert_bytes(
        &one(|a| a.jmp_m(&Mem::base(Reg::RAX)).unwrap()),
        &[0xFF, 0x20],
    );
    assert_bytes(
        &one(|a| a.jmp_m(&Mem::base(Reg::R13).disp(8)).unwrap()),
        &[0x41, 0xFF, 0x65, 0x08],
    );
    assert_bytes(&one(|a| a.call_r(Reg::R11).unwrap()), &[0x41, 0xFF, 0xD3]);
    assert_bytes(
        &one(|a| a.call_m(&Mem::base(Reg::R12)).unwrap()),
        &[0x41, 0xFF, 0x14, 0x24],
    );
    assert_bytes(
        &one(|a| a.call_m(&Mem::rip_disp(0x40)).unwrap()),
        &[0xFF, 0x15, 0x40, 0x00, 0x00, 0x00],
    );
    let mut a = Assembler::new();
    assert!(a.jmp_r(Reg::EAX).is_err());
}
