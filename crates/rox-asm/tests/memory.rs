//! Memory-operand forms: ModRM/SIB selection, disp8 vs disp32, rbp/r13 and rsp/r12 special
//! cases, RIP-relative and absolute addressing.

mod common;

use common::{assert_bytes, bytes, decode_one, disasm};
use rox_asm::{Assembler, Error, Mem, Reg, Size};

fn load(operand: &Mem) -> Vec<u8> {
    let mut a = Assembler::new();
    a.mov_rm(Reg::RAX, operand).unwrap();
    bytes(a)
}

#[test]
fn simple_base() {
    assert_bytes(&load(&Mem::base(Reg::RAX)), &[0x48, 0x8B, 0x00]);
    assert_eq!(disasm(&load(&Mem::base(Reg::RAX))), "movrax,[rax]");
}

#[test]
fn disp8_and_disp32() {
    // disp8 when it fits
    assert_bytes(
        &load(&Mem::base(Reg::RAX).disp(8)),
        &[0x48, 0x8B, 0x40, 0x08],
    );
    assert_bytes(
        &load(&Mem::base(Reg::RAX).disp(-8)),
        &[0x48, 0x8B, 0x40, 0xF8],
    );
    assert_bytes(
        &load(&Mem::base(Reg::RAX).disp(127)),
        &[0x48, 0x8B, 0x40, 0x7F],
    );
    // disp32 when it does not
    assert_bytes(
        &load(&Mem::base(Reg::RAX).disp(0x1000)),
        &[0x48, 0x8B, 0x80, 0x00, 0x10, 0x00, 0x00],
    );
    assert_bytes(
        &load(&Mem::base(Reg::RAX).disp(128)),
        &[0x48, 0x8B, 0x80, 0x80, 0x00, 0x00, 0x00],
    );
    assert_bytes(
        &load(&Mem::base(Reg::RAX).disp(-129)),
        &[0x48, 0x8B, 0x80, 0x7F, 0xFF, 0xFF, 0xFF],
    );
    assert_bytes(
        &load(&Mem::base(Reg::RAX).disp(i32::MIN)),
        &[0x48, 0x8B, 0x80, 0x00, 0x00, 0x00, 0x80],
    );
}

#[test]
fn rbp_and_r13_need_a_displacement() {
    // mod=00 rm=101 means RIP-relative, so rbp/r13 must use mod=01 disp8=0.
    assert_bytes(&load(&Mem::base(Reg::RBP)), &[0x48, 0x8B, 0x45, 0x00]);
    assert_bytes(&load(&Mem::base(Reg::R13)), &[0x49, 0x8B, 0x45, 0x00]);
    assert_bytes(
        &load(&Mem::base(Reg::RBP).disp(0x1000)),
        &[0x48, 0x8B, 0x85, 0x00, 0x10, 0x00, 0x00],
    );
    assert_bytes(
        &load(&Mem::base(Reg::R13).disp(0x1000)),
        &[0x49, 0x8B, 0x85, 0x00, 0x10, 0x00, 0x00],
    );
}

#[test]
fn rsp_and_r12_need_a_sib() {
    assert_bytes(&load(&Mem::base(Reg::RSP)), &[0x48, 0x8B, 0x04, 0x24]);
    assert_bytes(&load(&Mem::base(Reg::R12)), &[0x49, 0x8B, 0x04, 0x24]);
    assert_bytes(
        &load(&Mem::base(Reg::RSP).disp(8)),
        &[0x48, 0x8B, 0x44, 0x24, 0x08],
    );
    assert_bytes(
        &load(&Mem::base(Reg::R12).disp(8)),
        &[0x49, 0x8B, 0x44, 0x24, 0x08],
    );
    assert_bytes(
        &load(&Mem::base(Reg::RSP).disp(0x1000)),
        &[0x48, 0x8B, 0x84, 0x24, 0x00, 0x10, 0x00, 0x00],
    );
}

#[test]
fn base_index_scale() {
    let m = Mem::base_index(Reg::RAX, Reg::RCX, 4).unwrap().disp(16);
    assert_bytes(&load(&m), &[0x48, 0x8B, 0x44, 0x88, 0x10]);
    assert_eq!(disasm(&load(&m)), "movrax,[rax+rcx*4+10h]");
    let m = Mem::base_index(Reg::RAX, Reg::RCX, 1).unwrap();
    assert_bytes(&load(&m), &[0x48, 0x8B, 0x04, 0x08]);
    let m = Mem::base_index(Reg::RAX, Reg::RDX, 8).unwrap().disp(-1);
    assert_bytes(&load(&m), &[0x48, 0x8B, 0x44, 0xD0, 0xFF]);
    // r12 as base, r9 as index, disp32
    let m = Mem::base_index(Reg::R12, Reg::R9, 8).unwrap().disp(0x100);
    assert_bytes(&load(&m), &[0x4B, 0x8B, 0x84, 0xCC, 0x00, 0x01, 0x00, 0x00]);
    // r12 as index is legal (REX.X), rsp is not
    let m = Mem::base(Reg::RAX).index(Reg::R12, 2).unwrap();
    assert_bytes(&load(&m), &[0x4A, 0x8B, 0x04, 0x60]);
    assert_eq!(
        Mem::base(Reg::RAX).index(Reg::RSP, 1).unwrap_err(),
        Error::RspAsIndex
    );
}

#[test]
fn rip_relative_and_absolute() {
    assert_bytes(
        &load(&Mem::rip()),
        &[0x48, 0x8B, 0x05, 0x00, 0x00, 0x00, 0x00],
    );
    assert_bytes(
        &load(&Mem::rip_disp(0x1000)),
        &[0x48, 0x8B, 0x05, 0x00, 0x10, 0x00, 0x00],
    );
    assert_bytes(
        &load(&Mem::abs(0x1000)),
        &[0x48, 0x8B, 0x04, 0x25, 0x00, 0x10, 0x00, 0x00],
    );
    // [index*scale + disp32] has no base
    let m = Mem::abs(0x20).index(Reg::RDX, 4).unwrap();
    assert_bytes(&load(&m), &[0x48, 0x8B, 0x04, 0x95, 0x20, 0x00, 0x00, 0x00]);
    let mut a = Assembler::new();
    assert_eq!(
        a.mov_rm(Reg::RAX, &Mem::rip().index(Reg::RAX, 1).unwrap())
            .unwrap_err(),
        Error::Unsupported("RIP-relative operand with a base or index register")
    );
}

#[test]
fn width_and_rex_combinations() {
    // 8-bit and 16-bit loads
    let mut a = Assembler::new();
    a.mov_rm(Reg::AL, &Mem::base(Reg::RBX)).unwrap();
    assert_bytes(&bytes(a), &[0x8A, 0x03]);
    let mut a = Assembler::new();
    a.mov_rm(Reg::AX, &Mem::base(Reg::RBX)).unwrap();
    assert_bytes(&bytes(a), &[0x66, 0x8B, 0x03]);
    // store with a high register: REX.R + REX.B
    let mut a = Assembler::new();
    a.mov_mr(&Mem::base(Reg::R8).disp(4), Reg::R15).unwrap();
    assert_bytes(&bytes(a), &[0x4D, 0x89, 0x78, 0x04]);
    // dec byte [rax] is FE /1: no REX
    let mut a = Assembler::new();
    a.dec_m(&Mem::base(Reg::RAX), Size::B8).unwrap();
    assert_bytes(&bytes(a), &[0xFE, 0x08]);
    // 32-bit addressing must zero-extend: mov eax, [rax] is 8B 00
    let mut a = Assembler::new();
    a.mov_rm(Reg::EAX, &Mem::base(Reg::RAX)).unwrap();
    assert_bytes(&bytes(a), &[0x8B, 0x00]);
    decode_one(&load(&Mem::base(Reg::R13)));
}

#[test]
fn bad_scales_are_errors() {
    let mut m = Mem::base(Reg::RAX);
    m.scale = 3;
    m.index = Some(Reg::RCX);
    let mut a = Assembler::new();
    assert_eq!(a.mov_rm(Reg::RAX, &m).unwrap_err(), Error::BadScale(3));
}

#[test]
fn locked_read_modify_writes() {
    let mut a = Assembler::new();
    a.lock().unwrap();
    a.cmpxchg_mr(&Mem::base(Reg::RDX), Reg::RCX).unwrap();
    assert_eq!(disasm(&bytes(a)), "lockcmpxchg[rdx],rcx");

    let mut a = Assembler::new();
    a.lock().unwrap();
    a.cmpxchg_mr(&Mem::base(Reg::R11), Reg::CX).unwrap();
    assert_eq!(disasm(&bytes(a)), "lockcmpxchg[r11],cx");

    let mut a = Assembler::new();
    a.lock().unwrap();
    a.cmpxchg_mr(&Mem::base(Reg::RDX), Reg::SIL).unwrap();
    assert_eq!(disasm(&bytes(a)), "lockcmpxchg[rdx],sil");

    let mut a = Assembler::new();
    a.lock().unwrap();
    a.xadd_mr(&Mem::base(Reg::RDX), Reg::ECX).unwrap();
    assert_eq!(disasm(&bytes(a)), "lockxadd[rdx],ecx");

    let mut a = Assembler::new();
    a.xchg_mr(&Mem::base(Reg::RDX), Reg::CL).unwrap();
    assert_eq!(disasm(&bytes(a)), "xchg[rdx],cl");

    let mut a = Assembler::new();
    a.lock().unwrap();
    a.cmpxchg16b_m(&Mem::base(Reg::R11)).unwrap();
    assert_eq!(disasm(&bytes(a)), "lockcmpxchg16b[r11]");
}
