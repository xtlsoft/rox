//! Byte-exact tests for the data-movement family, cross-checked with an independent decoder.

mod common;

use common::{assert_bytes, bytes, decode_one, disasm};
use rox_asm::{Assembler, Error, Mem, Reg, Size};

#[test]
fn mov_register_to_register() {
    let cases: &[(&str, Reg, Reg, &[u8])] = &[
        ("mov rax, rcx", Reg::RAX, Reg::RCX, &[0x48, 0x89, 0xC8]),
        ("mov rcx, rax", Reg::RCX, Reg::RAX, &[0x48, 0x89, 0xC1]),
        ("mov rax, rax", Reg::RAX, Reg::RAX, &[0x48, 0x89, 0xC0]),
        ("mov eax, ecx", Reg::EAX, Reg::ECX, &[0x89, 0xC8]),
        ("mov ax, cx", Reg::AX, Reg::CX, &[0x66, 0x89, 0xC8]),
        ("mov al, cl", Reg::AL, Reg::CL, &[0x88, 0xC8]),
        ("mov r8, r15", Reg::R8, Reg::R15, &[0x4D, 0x89, 0xF8]),
        ("mov r15, r8", Reg::R15, Reg::R8, &[0x4D, 0x89, 0xC7]),
        ("mov r8d, r15d", Reg::R8D, Reg::R15D, &[0x45, 0x89, 0xF8]),
        ("mov spl, al", Reg::SPL, Reg::AL, &[0x40, 0x88, 0xC4]),
        ("mov ah, al", Reg::AH, Reg::AL, &[0x88, 0xC4]),
        ("mov r15b, r8b", Reg::R15B, Reg::R8B, &[0x45, 0x88, 0xC7]),
    ];
    for (text, dst, src, expected) in cases {
        let mut a = Assembler::new();
        a.mov_rr(*dst, *src)
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_bytes(&bytes(a), expected);
    }
    assert_eq!(disasm(&[0x4D, 0x89, 0xF8]), "movr8,r15");
    assert_eq!(disasm(&[0x88, 0xC4]), "movah,al");
}

#[test]
fn mov_register_immediate() {
    // 64-bit values that fit in u32 use the zero-extending 32-bit form (5 bytes).
    let cases: &[(Reg, i64, &[u8])] = &[
        (Reg::RAX, 1, &[0xB8, 0x01, 0x00, 0x00, 0x00]),
        (Reg::RAX, 0x7FFF_FFFF, &[0xB8, 0xFF, 0xFF, 0xFF, 0x7F]),
        (Reg::R8, 1, &[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]),
        // Negative values that fit in i32 use the sign-extending REX.W C7 form.
        (Reg::RAX, -1, &[0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]),
        (Reg::R15, -2, &[0x49, 0xC7, 0xC7, 0xFE, 0xFF, 0xFF, 0xFF]),
        // Anything wider is a full imm64.
        (
            Reg::RAX,
            0x1_0000_0000,
            &[0x48, 0xB8, 0, 0, 0, 0, 1, 0, 0, 0],
        ),
        (
            Reg::RAX,
            0x1122_3344_5566_7788,
            &[0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11],
        ),
        (Reg::EAX, -1, &[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]),
        (Reg::AX, 0x1234, &[0x66, 0xB8, 0x34, 0x12]),
        (Reg::AL, 0x7F, &[0xB0, 0x7F]),
        (Reg::SPL, 1, &[0x40, 0xB4, 0x01]),
        (Reg::AH, 1, &[0xB4, 0x01]),
        (Reg::R15B, 0xFF, &[0x41, 0xB7, 0xFF]),
    ];
    for (dst, imm, expected) in cases {
        let mut a = Assembler::new();
        a.mov_ri(*dst, *imm).unwrap();
        assert_bytes(&bytes(a), expected);
    }
    // The sign-extended imm32 form really does mean -1 in the 64-bit register.
    let inst = decode_one(&[0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(inst.immediate32() as i32, -1);
    assert!(disasm(&[0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]).starts_with("movrax,"));
}

#[test]
fn mov_immediate_out_of_range_is_an_error() {
    let mut a = Assembler::new();
    assert_eq!(
        a.mov_ri(Reg::EAX, 0x1_0000_0000).unwrap_err(),
        Error::ImmediateOutOfRange {
            value: 0x1_0000_0000,
            size: Size::D32
        }
    );
    let mut a = Assembler::new();
    assert_eq!(
        a.mov_mi(&Mem::base(Reg::RAX), 0x1_0000_0000, Size::Q64)
            .unwrap_err(),
        Error::ImmediateOutOfRange {
            value: 0x1_0000_0000,
            size: Size::Q64
        }
    );
}

#[test]
fn mov_register_memory_both_directions() {
    let m = Mem::base(Reg::RBX).disp(8);
    let mut a = Assembler::new();
    a.mov_rm(Reg::RAX, &m).unwrap();
    assert_bytes(&bytes(a), &[0x48, 0x8B, 0x43, 0x08]);
    let mut a = Assembler::new();
    a.mov_mr(&m, Reg::RAX).unwrap();
    assert_bytes(&bytes(a), &[0x48, 0x89, 0x43, 0x08]);
    let mut a = Assembler::new();
    a.mov_rm(Reg::R8B, &Mem::base(Reg::R9)).unwrap();
    assert_bytes(&bytes(a), &[0x45, 0x8A, 0x01]);
    let mut a = Assembler::new();
    a.mov_mr(&Mem::base(Reg::R9), Reg::R8B).unwrap();
    assert_bytes(&bytes(a), &[0x45, 0x88, 0x01]);
    let mut a = Assembler::new();
    a.mov_mr(&Mem::base(Reg::RAX), Reg::SIL).unwrap();
    assert_bytes(&bytes(a), &[0x40, 0x88, 0x30]);
    assert_eq!(disasm(&[0x48, 0x8B, 0x43, 0x08]), "movrax,[rbx+8]");
}

#[test]
fn mov_memory_immediate() {
    let m = Mem::base(Reg::RAX);
    let mut a = Assembler::new();
    a.mov_mi(&m, 1, Size::Q64).unwrap();
    assert_bytes(&bytes(a), &[0x48, 0xC7, 0x00, 0x01, 0x00, 0x00, 0x00]);
    let mut a = Assembler::new();
    a.mov_mi(&m, 0x1000, Size::D32).unwrap();
    assert_bytes(&bytes(a), &[0xC7, 0x00, 0x00, 0x10, 0x00, 0x00]);
    let mut a = Assembler::new();
    a.mov_mi(&m, 0x1234, Size::W16).unwrap();
    assert_bytes(&bytes(a), &[0x66, 0xC7, 0x00, 0x34, 0x12]);
    let mut a = Assembler::new();
    a.mov_mi(&m, 0x7F, Size::B8).unwrap();
    assert_bytes(&bytes(a), &[0xC6, 0x00, 0x7F]);
    let mut a = Assembler::new();
    a.mov_mi(&Mem::base(Reg::R13).disp(0x1000), -1, Size::Q64)
        .unwrap();
    assert_bytes(
        &bytes(a),
        &[
            0x49, 0xC7, 0x85, 0x00, 0x10, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
        ],
    );
}

#[test]
fn movabs_always_uses_imm64() {
    let mut a = Assembler::new();
    a.movabs(Reg::RAX, 0x1122_3344_5566_7788).unwrap();
    assert_bytes(
        &bytes(a),
        &[0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11],
    );
    let mut a = Assembler::new();
    a.movabs(Reg::R8, 0).unwrap();
    assert_bytes(&bytes(a), &[0x49, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0]);
    let mut a = Assembler::new();
    assert!(a.movabs(Reg::EAX, 0).is_err());
}

#[test]
fn lea_forms() {
    let mut a = Assembler::new();
    a.lea(
        Reg::RAX,
        &Mem::base_index(Reg::RBX, Reg::RCX, 2).unwrap().disp(4),
    )
    .unwrap();
    assert_bytes(&bytes(a), &[0x48, 0x8D, 0x44, 0x4B, 0x04]);
    let mut a = Assembler::new();
    a.lea(Reg::EAX, &Mem::rip()).unwrap();
    assert_bytes(&bytes(a), &[0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]);
    let mut a = Assembler::new();
    a.lea(Reg::R8, &Mem::base(Reg::RAX)).unwrap();
    assert_bytes(&bytes(a), &[0x4C, 0x8D, 0x00]);
    let mut a = Assembler::new();
    assert_eq!(
        a.lea(Reg::AL, &Mem::base(Reg::RAX)).unwrap_err(),
        Error::UnexpectedSize {
            expected: Size::D32,
            found: Size::B8
        }
    );
    assert_eq!(
        disasm(&[0x48, 0x8D, 0x44, 0x4B, 0x04]),
        "learax,[rbx+rcx*2+4]"
    );
}

#[test]
fn zero_and_sign_extension() {
    let mut a = Assembler::new();
    a.movzx_rr(Reg::EAX, Reg::CL).unwrap();
    assert_bytes(&bytes(a), &[0x0F, 0xB6, 0xC1]);
    let mut a = Assembler::new();
    a.movzx_rr(Reg::RAX, Reg::CL).unwrap();
    assert_bytes(&bytes(a), &[0x48, 0x0F, 0xB6, 0xC1]);
    let mut a = Assembler::new();
    a.movzx_rr(Reg::R8D, Reg::R9B).unwrap();
    assert_bytes(&bytes(a), &[0x45, 0x0F, 0xB6, 0xC1]);
    let mut a = Assembler::new();
    a.movzx_rr(Reg::RAX, Reg::AX).unwrap();
    assert_bytes(&bytes(a), &[0x48, 0x0F, 0xB7, 0xC0]);
    let mut a = Assembler::new();
    a.movzx_rm(Reg::EAX, &Mem::base(Reg::RAX), Size::W16)
        .unwrap();
    assert_bytes(&bytes(a), &[0x0F, 0xB7, 0x00]);
    let mut a = Assembler::new();
    a.movzx_rr(Reg::AX, Reg::CL).unwrap();
    assert_bytes(&bytes(a), &[0x66, 0x0F, 0xB6, 0xC1]);
    let mut a = Assembler::new();
    a.movsx_rr(Reg::EAX, Reg::CL).unwrap();
    assert_bytes(&bytes(a), &[0x0F, 0xBE, 0xC1]);
    let mut a = Assembler::new();
    a.movsx_rr(Reg::R8, Reg::R9W).unwrap();
    assert_bytes(&bytes(a), &[0x4D, 0x0F, 0xBF, 0xC1]);
    let mut a = Assembler::new();
    a.movsx_rm(Reg::RAX, &Mem::base(Reg::RAX), Size::B8)
        .unwrap();
    assert_bytes(&bytes(a), &[0x48, 0x0F, 0xBE, 0x00]);
    let mut a = Assembler::new();
    a.movsxd_rr(Reg::RAX, Reg::ECX).unwrap();
    assert_bytes(&bytes(a), &[0x48, 0x63, 0xC1]);
    let mut a = Assembler::new();
    a.movsxd_rm(Reg::R8, &Mem::base(Reg::RAX)).unwrap();
    assert_bytes(&bytes(a), &[0x4C, 0x63, 0x00]);
}

#[test]
fn operand_width_mismatches_are_errors() {
    let mut a = Assembler::new();
    assert_eq!(
        a.mov_rr(Reg::RAX, Reg::ECX).unwrap_err(),
        Error::SizeMismatch {
            dst: Size::Q64,
            src: Size::D32
        }
    );
    let mut a = Assembler::new();
    assert_eq!(
        a.movzx_rr(Reg::EAX, Reg::ECX).unwrap_err(),
        Error::Unsupported("sign/zero extension from a source wider than 16 bits")
    );
    let mut a = Assembler::new();
    assert!(a.movsxd_rr(Reg::RAX, Reg::RCX).is_err());
}

#[test]
fn high_byte_registers_cannot_take_a_rex_prefix() {
    // ah with a 64-bit operand is a width mismatch, not a REX problem.
    let mut a = Assembler::new();
    assert!(a.mov_rr(Reg::RAX, Reg::AH).is_err());
    // ah alone needs no REX prefix.
    let mut a = Assembler::new();
    assert!(a.mov_ri(Reg::AH, 0).is_ok());
    // r8b needs REX, so mixing it with ah in one instruction must fail.
    let mut a = Assembler::new();
    assert_eq!(
        a.mov_rr(Reg::R8B, Reg::AH).unwrap_err(),
        Error::HighByteWithRex
    );
    let mut a = Assembler::new();
    assert!(a.mov_mr(&Mem::base(Reg::RAX), Reg::AH).is_ok());
    let mut a = Assembler::new();
    assert_eq!(
        a.mov_mr(&Mem::base(Reg::R8), Reg::AH).unwrap_err(),
        Error::HighByteWithRex
    );
}

#[test]
fn every_emitted_instruction_decodes() {
    let mut a = Assembler::new();
    a.mov_rr(Reg::RAX, Reg::RCX).unwrap();
    a.mov_ri(Reg::R8, 7).unwrap();
    a.mov_rm(Reg::R9, &Mem::base(Reg::R12).disp(0x20)).unwrap();
    a.mov_mr(&Mem::base(Reg::R13), Reg::R10).unwrap();
    a.mov_mi(&Mem::base(Reg::RAX), -1, Size::Q64).unwrap();
    a.lea(Reg::RDX, &Mem::base_index(Reg::RSP, Reg::RBP, 8).unwrap())
        .unwrap();
    a.movzx_rr(Reg::RAX, Reg::SIL).unwrap();
    a.movsx_rr(Reg::RAX, Reg::DIL).unwrap();
    a.movsxd_rr(Reg::RAX, Reg::R11D).unwrap();
    let code = a.finish().unwrap();
    // Walk the block one instruction at a time.
    let mut rest = code.bytes();
    let mut count = 0;
    while !rest.is_empty() {
        let inst = decode_one_prefix(rest);
        rest = &rest[inst..];
        count += 1;
    }
    assert_eq!(count, 9);
}

/// Decode one instruction from a prefix of `bytes`, returning its length.
fn decode_one_prefix(bytes: &[u8]) -> usize {
    use iced_x86::{Decoder, DecoderOptions};
    let mut decoder = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE);
    let inst = decoder.decode();
    assert!(!inst.is_invalid(), "invalid instruction in block");
    inst.len()
}
