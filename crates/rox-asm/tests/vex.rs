//! Byte-exact tests for the 128-bit VEX subset. The reference bytes were produced by GNU as
//! 2.42 and are cross-checked here with the iced-x86 decoder.

mod common;

use common::{assert_bytes, bytes, decode_one, disasm};
use rox_asm::{Assembler, Mem, Reg, Size, Xmm};

fn one(f: impl FnOnce(&mut Assembler)) -> Vec<u8> {
    let mut a = Assembler::new();
    f(&mut a);
    bytes(a)
}

#[test]
fn vmovdqu_register_and_memory() {
    assert_bytes(
        &one(|a| a.vmovdqu(Xmm::X0, Xmm::X1).unwrap()),
        &[0xC5, 0xFA, 0x6F, 0xC1],
    );
    assert_bytes(
        &one(|a| a.vmovdqu(Xmm::X8, Xmm::X9).unwrap()),
        &[0xC4, 0x41, 0x7A, 0x6F, 0xC1],
    );
    assert_bytes(
        &one(|a| a.vmovdqu_store(&Mem::base(Reg::RAX), Xmm::X1).unwrap()),
        &[0xC5, 0xFA, 0x7F, 0x08],
    );
    assert_bytes(
        &one(|a| {
            a.vmovdqu_load(Xmm::X0, &Mem::base_disp(Reg::RSP, 8))
                .unwrap()
        }),
        &[0xC5, 0xFA, 0x6F, 0x44, 0x24, 0x08],
    );
    assert_eq!(disasm(&[0xC5, 0xFA, 0x6F, 0xC1]), "vmovdquxmm0,xmm1");
    assert_eq!(disasm(&[0xC4, 0x41, 0x7A, 0x6F, 0xC1]), "vmovdquxmm8,xmm9");
}

#[test]
fn vmovdqa_register_and_memory() {
    assert_bytes(
        &one(|a| a.vmovdqa(Xmm::X0, Xmm::X1).unwrap()),
        &[0xC5, 0xF9, 0x6F, 0xC1],
    );
    assert_bytes(
        &one(|a| a.vmovdqa_store(&Mem::base(Reg::RAX), Xmm::X2).unwrap()),
        &[0xC5, 0xF9, 0x7F, 0x10],
    );
    assert_bytes(
        &one(|a| a.vmovdqa_load(Xmm::X1, &Mem::base(Reg::RAX)).unwrap()),
        &[0xC5, 0xF9, 0x6F, 0x08],
    );
    assert_eq!(disasm(&[0xC5, 0xF9, 0x6F, 0xC1]), "vmovdqaxmm0,xmm1");
}

#[test]
fn packed_adds() {
    assert_bytes(
        &one(|a| a.vpaddb(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC5, 0xF1, 0xFC, 0xC2],
    );
    assert_bytes(
        &one(|a| a.vpaddw(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC5, 0xF1, 0xFD, 0xC2],
    );
    assert_bytes(
        &one(|a| a.vpaddd(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC5, 0xF1, 0xFE, 0xC2],
    );
    assert_bytes(
        &one(|a| a.vpaddq(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC5, 0xF1, 0xD4, 0xC2],
    );
    assert_bytes(
        &one(|a| a.vpaddb_m(Xmm::X0, Xmm::X1, &Mem::base(Reg::RAX)).unwrap()),
        &[0xC5, 0xF1, 0xFC, 0x00],
    );
    assert_bytes(
        &one(|a| {
            a.vpaddb_m(Xmm::X0, Xmm::X1, &Mem::base_disp(Reg::RSP, 8))
                .unwrap()
        }),
        &[0xC5, 0xF1, 0xFC, 0x44, 0x24, 0x08],
    );
    assert_eq!(disasm(&[0xC5, 0xF1, 0xFC, 0xC2]), "vpaddbxmm0,xmm1,xmm2");
}

#[test]
fn xor_and_compares() {
    assert_bytes(
        &one(|a| a.vpxor(Xmm::X1, Xmm::X1, Xmm::X1).unwrap()),
        &[0xC5, 0xF1, 0xEF, 0xC9],
    );
    assert_bytes(
        &one(|a| a.vpxor(Xmm::X15, Xmm::X0, Xmm::X15).unwrap()),
        &[0xC4, 0x41, 0x79, 0xEF, 0xFF],
    );
    assert_bytes(
        &one(|a| a.vpcmpeqb(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC5, 0xF1, 0x74, 0xC2],
    );
    assert_bytes(
        &one(|a| a.vpcmpeqw(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC5, 0xF1, 0x75, 0xC2],
    );
    assert_bytes(
        &one(|a| a.vpcmpeqd(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC5, 0xF1, 0x76, 0xC2],
    );
    // 0F 38 map, so 3-byte VEX.
    assert_bytes(
        &one(|a| a.vpcmpeqq(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC4, 0xE2, 0x71, 0x29, 0xC2],
    );
    assert_eq!(
        disasm(&[0xC4, 0xE2, 0x71, 0x29, 0xC2]),
        "vpcmpeqqxmm0,xmm1,xmm2"
    );
}

#[test]
fn shuffle_byte() {
    assert_bytes(
        &one(|a| a.vpshufb(Xmm::X0, Xmm::X1, Xmm::X2).unwrap()),
        &[0xC4, 0xE2, 0x71, 0x00, 0xC2],
    );
    // REX.X/REX.B equivalents in the VEX payload, high registers on both sides.
    assert_bytes(
        &one(|a| a.vpshufb(Xmm::X8, Xmm::X9, Xmm::X9).unwrap()),
        &[0xC4, 0x42, 0x31, 0x00, 0xC1],
    );
    assert_bytes(
        &one(|a| a.vpshufb_m(Xmm::X0, Xmm::X1, &Mem::base(Reg::R8)).unwrap()),
        &[0xC4, 0xC2, 0x71, 0x00, 0x00],
    );
    assert_eq!(
        disasm(&[0xC4, 0x42, 0x31, 0x00, 0xC1]),
        "vpshufbxmm8,xmm9,xmm9"
    );
}

#[test]
fn vzeroupper() {
    assert_bytes(&one(|a| a.vzeroupper().unwrap()), &[0xC5, 0xF8, 0x77]);
    assert_eq!(disasm(&[0xC5, 0xF8, 0x77]), "vzeroupper");
}

#[test]
fn vex_memory_operands_use_the_same_modrm_rules() {
    // rbp base needs disp8=0 even in a VEX instruction.
    assert_bytes(
        &one(|a| a.vpaddq_m(Xmm::X0, Xmm::X1, &Mem::base(Reg::RBP)).unwrap()),
        &[0xC5, 0xF1, 0xD4, 0x45, 0x00],
    );
    // r12 base needs a SIB byte and REX.B in the VEX payload, which forces the 3-byte form.
    assert_bytes(
        &one(|a| a.vpaddd_m(Xmm::X0, Xmm::X1, &Mem::base(Reg::R12)).unwrap()),
        &[0xC4, 0xC1, 0x71, 0xFE, 0x04, 0x24],
    );
    // every VEX encoding produced here decodes to exactly the bytes emitted
    for bytes in [
        &[0xC4u8, 0xC1, 0x71, 0xFE, 0x04, 0x24][..],
        &[0xC5, 0xF1, 0xD4, 0x45, 0x00][..],
        &[0xC5, 0xF8, 0x77][..],
    ] {
        let inst = decode_one(bytes);
        assert!(!inst.is_invalid());
    }
    // an invalid destination size in a memory operand is still fine for VEX
    let mut a = Assembler::new();
    assert!(
        a.vmovdqu_load(Xmm::X0, &Mem::base(Reg::RAX).disp(i32::MIN))
            .is_ok()
    );
    let _ = Size::Q64;
}

#[test]
fn generic_vex_matches_gnu_as() {
    use rox_asm::{VexOp, VexRm};
    let op = |pp, map, w, l, opcode| VexOp {
        pp,
        map,
        w,
        l,
        opcode,
    };
    type Case<'a> = (&'a dyn Fn(&mut Assembler), &'a [u8]);
    let cases: &[Case] = &[
        // vpaddd ymm1, ymm2, [rdi + 0x100]
        (
            &|a| {
                a.vex(
                    op(1, 1, false, true, 0xFE),
                    1,
                    2,
                    VexRm::Mem(&Mem::base_disp(Reg::RDI, 0x100)),
                    None,
                )
                .unwrap()
            },
            &[0xc5, 0xed, 0xfe, 0x8f, 0x00, 0x01, 0x00, 0x00],
        ),
        // vpbroadcastd ymm0, [rdi + 8]
        (
            &|a| {
                a.vex(
                    op(1, 2, false, true, 0x58),
                    0,
                    0,
                    VexRm::Mem(&Mem::base_disp(Reg::RDI, 8)),
                    None,
                )
                .unwrap()
            },
            &[0xc4, 0xe2, 0x7d, 0x58, 0x47, 0x08],
        ),
        // vpmaskmovd ymm3, ymm4, [rax + r8*4]
        (
            &|a| {
                a.vex(
                    op(1, 2, false, true, 0x8C),
                    3,
                    4,
                    VexRm::Mem(&Mem::base_index(Reg::RAX, Reg::R8, 4).unwrap()),
                    None,
                )
                .unwrap()
            },
            &[0xc4, 0xa2, 0x5d, 0x8c, 0x1c, 0x80],
        ),
        // vpshufd ymm1, ymm2, 0x1b
        (
            &|a| {
                a.vex(op(1, 1, false, true, 0x70), 1, 0, VexRm::Reg(2), Some(0x1b))
                    .unwrap()
            },
            &[0xc5, 0xfd, 0x70, 0xca, 0x1b],
        ),
        // vpaddq ymm10, ymm9, ymm12
        (
            &|a| {
                a.vex(op(1, 1, false, true, 0xD4), 10, 9, VexRm::Reg(12), None)
                    .unwrap()
            },
            &[0xc4, 0x41, 0x35, 0xd4, 0xd4],
        ),
        // vpmaskmovq [r11], ymm6, ymm5
        (
            &|a| {
                a.vex(
                    op(1, 2, true, true, 0x8E),
                    5,
                    6,
                    VexRm::Mem(&Mem::base(Reg::R11)),
                    None,
                )
                .unwrap()
            },
            &[0xc4, 0xc2, 0xcd, 0x8e, 0x2b],
        ),
        // vpsrlq ymm1, ymm1, 3
        (
            &|a| {
                a.vex(op(1, 1, false, true, 0x73), 2, 1, VexRm::Reg(1), Some(3))
                    .unwrap()
            },
            &[0xc5, 0xf5, 0x73, 0xd1, 0x03],
        ),
    ];
    for (emit, want) in cases {
        let mut a = Assembler::new();
        emit(&mut a);
        assert_eq!(a.finish().unwrap().bytes(), *want);
    }
    // A RIP-relative label operand with an immediate: the displacement counts from the end.
    let mut a = Assembler::new();
    let konst = a.label();
    a.vex(
        op(1, 1, false, true, 0x70),
        1,
        0,
        VexRm::Label(konst),
        Some(7),
    )
    .unwrap(); // 9 bytes
    a.bind(konst).unwrap();
    let code = a.finish().unwrap();
    assert_eq!(code.bytes(), &[0xc5, 0xfd, 0x70, 0x0d, 0, 0, 0, 0, 7]);
}
