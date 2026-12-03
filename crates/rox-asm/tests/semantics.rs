//! Mnemonic-level cross-checks: every family the encoder implements is decoded back and compared
//! with the instruction that was asked for. This catches operand-direction and opcode-extension
//! mistakes that a byte-for-byte table cannot, because the table could be wrong in the same way
//! as the encoder.

mod common;

use common::{assert_bytes, bytes, decode_one, mnemonic};
use rox_asm::{AluOp, Assembler, Cond, Mem, Reg, ShiftCount, Size, Xmm};

fn one(f: impl FnOnce(&mut Assembler)) -> Vec<u8> {
    let mut a = Assembler::new();
    f(&mut a);
    bytes(a)
}

#[test]
fn mnemonics_of_every_family() {
    let m = Mem::base(Reg::RBX).disp(8);
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("mov", one(|a| a.mov_rr(Reg::RAX, Reg::RCX).unwrap())),
        ("mov", one(|a| a.mov_ri(Reg::RAX, 1).unwrap())),
        ("mov", one(|a| a.mov_rm(Reg::R8, &m).unwrap())),
        ("mov", one(|a| a.mov_mr(&m, Reg::R8).unwrap())),
        ("mov", one(|a| a.mov_mi(&m, 1, Size::Q64).unwrap())),
        ("lea", one(|a| a.lea(Reg::RAX, &m).unwrap())),
        ("movzx", one(|a| a.movzx_rr(Reg::EAX, Reg::CL).unwrap())),
        ("movsx", one(|a| a.movsx_rr(Reg::RAX, Reg::CX).unwrap())),
        ("movsxd", one(|a| a.movsxd_rr(Reg::RAX, Reg::ECX).unwrap())),
        ("add", one(|a| a.add_rr(Reg::RAX, Reg::RCX).unwrap())),
        ("add", one(|a| a.add_mi(&m, 1, Size::Q64).unwrap())),
        ("or", one(|a| a.or_ri(Reg::RAX, 1).unwrap())),
        ("and", one(|a| a.and_rm(Reg::RAX, &m).unwrap())),
        ("sub", one(|a| a.sub_mr(&m, Reg::RAX).unwrap())),
        ("xor", one(|a| a.xor_rr(Reg::ECX, Reg::ECX).unwrap())),
        ("cmp", one(|a| a.cmp_ri(Reg::RAX, 10).unwrap())),
        ("test", one(|a| a.test_rr(Reg::RAX, Reg::RBX).unwrap())),
        ("test", one(|a| a.test_mi(&m, 1, Size::Q64).unwrap())),
        ("inc", one(|a| a.inc_r(Reg::RAX).unwrap())),
        ("dec", one(|a| a.dec_m(&m, Size::B8).unwrap())),
        ("neg", one(|a| a.neg_r(Reg::RCX).unwrap())),
        ("not", one(|a| a.not_r(Reg::EAX).unwrap())),
        ("imul", one(|a| a.imul_rr(Reg::RAX, Reg::RCX).unwrap())),
        ("imul", one(|a| a.imul_rri(Reg::RAX, Reg::RCX, 3).unwrap())),
        ("imul", one(|a| a.imul_r(Reg::RDX).unwrap())),
        ("mul", one(|a| a.mul_r(Reg::RBX).unwrap())),
        ("div", one(|a| a.div_r(Reg::RCX).unwrap())),
        ("idiv", one(|a| a.idiv_r(Reg::RBX).unwrap())),
        (
            "shl",
            one(|a| a.shl_r(Reg::RAX, ShiftCount::Imm(3)).unwrap()),
        ),
        ("shr", one(|a| a.shr_r(Reg::EAX, ShiftCount::One).unwrap())),
        ("sar", one(|a| a.sar_r(Reg::RAX, ShiftCount::Cl).unwrap())),
        (
            "rol",
            one(|a| a.rol_r(Reg::RCX, ShiftCount::Imm(4)).unwrap()),
        ),
        ("ror", one(|a| a.ror_r(Reg::AL, ShiftCount::One).unwrap())),
        (
            "rcl",
            one(|a| a.rcl_r(Reg::RDX, ShiftCount::Imm(2)).unwrap()),
        ),
        (
            "rcr",
            one(|a| a.rcr_r(Reg::RDX, ShiftCount::Imm(2)).unwrap()),
        ),
        ("sete", one(|a| a.setcc(Cond::E, Reg::AL).unwrap())),
        ("setne", one(|a| a.setcc(Cond::Ne, Reg::CL).unwrap())),
        ("setl", one(|a| a.setcc(Cond::L, Reg::R8B).unwrap())),
        (
            "cmovge",
            one(|a| a.cmovcc(Cond::Ge, Reg::RAX, Reg::RCX).unwrap()),
        ),
        ("cmove", one(|a| a.cmovcc_m(Cond::E, Reg::EAX, &m).unwrap())),
        ("push", one(|a| a.push_r(Reg::RAX).unwrap())),
        ("pop", one(|a| a.pop_r(Reg::R15).unwrap())),
        ("push", one(|a| a.push_imm(5).unwrap())),
        ("push", one(|a| a.push_m(&m, Size::Q64).unwrap())),
        ("pop", one(|a| a.pop_m(&m, Size::Q64).unwrap())),
        ("ret", one(|a| a.ret().unwrap())),
        ("ret", one(|a| a.ret_imm(8).unwrap())),
        ("nop", one(|a| a.nop().unwrap())),
        ("syscall", one(|a| a.syscall().unwrap())),
        ("cpuid", one(|a| a.cpuid().unwrap())),
        ("rdtsc", one(|a| a.rdtsc().unwrap())),
        ("endbr64", one(|a| a.endbr64().unwrap())),
        ("ud2", one(|a| a.ud2().unwrap())),
        ("int3", one(|a| a.int3().unwrap())),
        ("jmp", one(|a| a.jmp_r(Reg::RAX).unwrap())),
        ("jmp", one(|a| a.jmp_m(&m).unwrap())),
        ("call", one(|a| a.call_r(Reg::R11).unwrap())),
        ("call", one(|a| a.call_m(&m).unwrap())),
        (
            "mov",
            one(|a| a.movabs(Reg::RAX, 0x1122_3344_5566_7788).unwrap()),
        ),
        ("vmovdqu", one(|a| a.vmovdqu(Xmm::X0, Xmm::X1).unwrap())),
        ("vmovdqa", one(|a| a.vmovdqa(Xmm::X0, Xmm::X1).unwrap())),
        (
            "vpaddb",
            one(|a| a.vpaddb(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpaddw",
            one(|a| a.vpaddw(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpaddd",
            one(|a| a.vpaddd(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpaddq",
            one(|a| a.vpaddq(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpxor",
            one(|a| a.vpxor(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpcmpeqb",
            one(|a| a.vpcmpeqb(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpcmpeqw",
            one(|a| a.vpcmpeqw(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpcmpeqd",
            one(|a| a.vpcmpeqd(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpcmpeqq",
            one(|a| a.vpcmpeqq(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        (
            "vpshufb",
            one(|a| a.vpshufb(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        ),
        ("vzeroupper", one(|a| a.vzeroupper().unwrap())),
    ];
    for (expected, encoded) in cases {
        assert_eq!(
            mnemonic(&encoded),
            expected,
            "wrong mnemonic for {}",
            common::hex(&encoded)
        );
    }
}

#[test]
fn operand_direction_is_not_swapped() {
    // add rax, rcx must write rax: ModRM.reg is the source, r/m the destination.
    let encoded = one(|a| a.add_rr(Reg::RAX, Reg::RCX).unwrap());
    assert_bytes(&encoded, &[0x48, 0x01, 0xC8]);
    let inst = decode_one(&encoded);
    assert_eq!(inst.op0_register(), iced_x86::Register::RAX);
    assert_eq!(inst.op1_register(), iced_x86::Register::RCX);

    // mov [rbx], r8 stores r8: 4C 89 03.
    let m = Mem::base(Reg::RBX);
    let encoded = one(|a| a.mov_mr(&m, Reg::R8).unwrap());
    assert_bytes(&encoded, &[0x4C, 0x89, 0x03]);
    let inst = decode_one(&encoded);
    assert_eq!(inst.memory_base(), iced_x86::Register::RBX);
    assert_eq!(inst.op1_register(), iced_x86::Register::R8);

    // cmp is a pure read: the destination operand must not be written by the encoding logic.
    let encoded = one(|a| a.alu_mi(AluOp::Cmp, &m, 1, Size::Q64).unwrap());
    assert_bytes(&encoded, &[0x48, 0x83, 0x3B, 0x01]);
}

#[test]
fn imul_rejects_eight_bit_operands() {
    // There is no two- or three-operand 8-bit imul encoding; the implicit F6 /5 form exists.
    let mut a = Assembler::new();
    assert!(a.imul_rr(Reg::AL, Reg::CL).is_err());
    let mut a = Assembler::new();
    assert!(a.imul_rri(Reg::AL, Reg::CL, 2).is_err());
    let mut a = Assembler::new();
    assert!(a.imul_rmi(Reg::AL, &Mem::base(Reg::RBX), 2).is_err());
    // The implicit one-operand form does exist for 8-bit operands (F6 /5).
    assert_eq!(mnemonic(&one(|a| a.imul_r(Reg::AL).unwrap())), "imul");
    assert_eq!(
        mnemonic(&one(|a| a.imul_m(&Mem::base(Reg::RBX), Size::B8).unwrap())),
        "imul"
    );
}
