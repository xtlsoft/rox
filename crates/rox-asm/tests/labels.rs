//! Labels, self-relative fixups and absolute relocations.

mod common;

use common::{assert_bytes, bytes};
use rox_asm::{Assembler, Cond, Error, Label, Mem, Reg, RelocKind};

#[test]
fn backward_jump() {
    let mut a = Assembler::new();
    let top = a.label();
    assert_eq!(a.label_offset(top), None);
    a.bind(top).unwrap();
    a.nop().unwrap();
    a.nop().unwrap();
    a.jmp(top).unwrap();
    let code = a.finish().unwrap();
    // jmp is at offset 2, its rel32 field at 3: 0 - (3 + 4) = -7.
    assert_bytes(code.bytes(), &[0x90, 0x90, 0xE9, 0xF9, 0xFF, 0xFF, 0xFF]);
    assert_eq!(code.label_offset(top), Some(0));
}

#[test]
fn forward_jump() {
    let mut a = Assembler::new();
    let target = a.label();
    a.jmp(target).unwrap();
    a.nop().unwrap();
    a.bind(target).unwrap();
    let code = a.finish().unwrap();
    // rel32 field at 1, target 6: 6 - (1 + 4) = 1.
    assert_bytes(code.bytes(), &[0xE9, 0x01, 0x00, 0x00, 0x00, 0x90]);
    assert_eq!(code.label_offset(target), Some(6));
}

#[test]
fn conditional_branches_in_both_directions() {
    let mut a = Assembler::new();
    let top = a.label();
    let done = a.label();
    a.bind(top).unwrap();
    a.dec_r(Reg::RCX).unwrap();
    a.jcc(Cond::Ne, top).unwrap();
    a.jmp(done).unwrap();
    a.bind(done).unwrap();
    a.ret().unwrap();
    let code = a.finish().unwrap();
    assert_bytes(
        code.bytes(),
        &[
            0x48, 0xFF, 0xC9, // dec rcx
            0x0F, 0x85, 0xF7, 0xFF, 0xFF, 0xFF, // jne top
            0xE9, 0x00, 0x00, 0x00, 0x00, // jmp done
            0xC3, // ret
        ],
    );
}

#[test]
fn call_to_a_label() {
    let mut a = Assembler::new();
    a.call(Label::from_id(0)).unwrap_err();
    let target = a.label();
    a.call(target).unwrap();
    a.nop().unwrap();
    a.bind(target).unwrap();
    a.ret().unwrap();
    let code = a.finish().unwrap();
    assert_bytes(code.bytes(), &[0xE8, 0x01, 0x00, 0x00, 0x00, 0x90, 0xC3]);
}

#[test]
fn rip_relative_lea_to_a_label() {
    let mut a = Assembler::new();
    let data = a.label();
    a.lea_label(Reg::RAX, data).unwrap();
    a.nop().unwrap();
    a.bind(data).unwrap();
    a.raw(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
    let code = a.finish().unwrap();
    // lea is 7 bytes (disp32 at 3), nop at 7, data at 8: 8 - (3 + 4) = 1.
    assert_bytes(
        code.bytes(),
        &[
            0x48, 0x8D, 0x05, 0x01, 0x00, 0x00, 0x00, 0x90, 0xDE, 0xAD, 0xBE, 0xEF,
        ],
    );
    assert_eq!(code.label_offset(data), Some(8));
}

#[test]
fn absolute_relocation_is_reported_and_can_be_resolved() {
    let mut a = Assembler::new();
    let target = a.label();
    a.mov_label_abs(Reg::RAX, target).unwrap();
    a.bind(target).unwrap();
    a.ret().unwrap();
    let mut code = a.finish().unwrap();
    assert_eq!(code.relocations().len(), 1);
    let reloc = code.relocations()[0];
    assert_eq!(reloc.site, 2);
    assert_eq!(reloc.kind, RelocKind::Abs64);
    assert_eq!(reloc.label, target);
    assert_eq!(code.label_offset(target), Some(10));
    // Before resolution the immediate is zero.
    assert_bytes(&code.bytes()[..10], &[0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0]);
    code.resolve_absolute(0x1000).unwrap();
    assert_bytes(
        &code.bytes()[..10],
        &[0x48, 0xB8, 0x0A, 0x10, 0, 0, 0, 0, 0, 0],
    );
    assert_eq!(code.label_address(target, 0x1000), Some(0x100A));
    assert_eq!(code.len(), 11);
}

#[test]
fn absolute_relocation_32_bit() {
    let mut a = Assembler::new();
    let target = a.label();
    a.mov_label_abs32(Reg::EAX, target).unwrap();
    a.bind(target).unwrap();
    let mut code = a.finish().unwrap();
    assert_eq!(code.relocations().len(), 1);
    assert_eq!(code.relocations()[0].kind, RelocKind::Abs32);
    assert_bytes(code.bytes(), &[0xB8, 0x00, 0x00, 0x00, 0x00]);
    code.resolve_absolute(0x10_0000).unwrap();
    assert_bytes(code.bytes(), &[0xB8, 0x05, 0x00, 0x10, 0x00]);
    // A base that does not fit in 32 bits is reported, not silently truncated.
    let mut a = Assembler::new();
    let target = a.label();
    a.mov_label_abs32(Reg::R8D, target).unwrap();
    a.bind(target).unwrap();
    let mut code = a.finish().unwrap();
    assert_eq!(
        code.resolve_absolute(0x1_0000_0000).unwrap_err(),
        Error::DisplacementOutOfRange
    );
    // Only 32-bit destinations have this form.
    let mut a = Assembler::new();
    let target = a.label();
    assert!(a.mov_label_abs32(Reg::RAX, target).is_err());
}

#[test]
fn unbound_labels_are_errors() {
    let mut a = Assembler::new();
    let target = a.label();
    a.jmp(target).unwrap();
    assert_eq!(a.finish().unwrap_err(), Error::UnboundLabel(target.id()));

    // A relocation to an unbound label is an error too: finish consumes the assembler, so the
    // label could never be bound afterwards.
    let mut a = Assembler::new();
    let target = a.label();
    a.mov_label_abs(Reg::RAX, target).unwrap();
    assert_eq!(a.finish().unwrap_err(), Error::UnboundLabel(target.id()));

    // A label that is allocated but never used is fine.
    let mut a = Assembler::new();
    let _unused = a.label();
    a.nop().unwrap();
    assert!(a.finish().is_ok());
}

#[test]
fn label_errors() {
    let mut a = Assembler::new();
    let l = a.label();
    a.bind(l).unwrap();
    assert_eq!(a.bind(l).unwrap_err(), Error::LabelAlreadyBound(l.id()));

    let mut b = Assembler::new();
    let foreign = b.label();
    let mut a = Assembler::new();
    assert_eq!(
        a.jmp(foreign).unwrap_err(),
        Error::UnknownLabel(foreign.id())
    );
    assert_eq!(
        a.bind(foreign).unwrap_err(),
        Error::UnknownLabel(foreign.id())
    );
    assert_eq!(
        a.jcc(Cond::E, foreign).unwrap_err(),
        Error::UnknownLabel(foreign.id())
    );
    assert_eq!(
        a.call(foreign).unwrap_err(),
        Error::UnknownLabel(foreign.id())
    );
    assert_eq!(
        a.lea_label(Reg::RAX, foreign).unwrap_err(),
        Error::UnknownLabel(foreign.id())
    );
    assert_eq!(
        a.mov_label_abs(Reg::RAX, foreign).unwrap_err(),
        Error::UnknownLabel(foreign.id())
    );
    assert_eq!(a.label_offset(foreign), None);
}

#[test]
fn many_labels_resolve() {
    let mut a = Assembler::new();
    let mut labels = Vec::new();
    for i in 0..64 {
        let l = a.label();
        if i % 2 == 0 {
            a.jmp(l).unwrap();
        }
        labels.push(l);
    }
    for l in &labels {
        a.bind(*l).unwrap();
    }
    for (i, l) in labels.iter().enumerate() {
        if i % 2 == 0 {
            a.jmp(*l).unwrap();
        }
    }
    let code = a.finish().unwrap();
    assert_eq!(code.bytes().len(), 64 * 5);
    for l in &labels {
        assert!(code.label_offset(*l).is_some());
    }
}

#[test]
fn raw_data_and_lengths() {
    let mut a = Assembler::new();
    assert!(a.is_empty());
    a.raw(&[1, 2, 3]).unwrap();
    assert_eq!(a.len(), 3);
    assert!(!a.is_empty());
    a.nop().unwrap();
    assert_bytes(a.bytes(), &[1, 2, 3, 0x90]);
    let code = a.finish().unwrap();
    assert_eq!(code.len(), 4);
    assert_eq!(code.into_bytes(), vec![1, 2, 3, 0x90]);
}

#[test]
fn rip_relative_label_loads_are_patched() {
    // Two RIP-relative references to the same forward label, the second to a backward one.
    let mut a = Assembler::new();
    let fwd = a.label();
    let start = a.label();
    a.bind(start).unwrap();
    a.lea_label(Reg::RAX, fwd).unwrap();
    a.lea_label(Reg::RCX, start).unwrap();
    a.bind(fwd).unwrap();
    a.ret().unwrap();
    let code = a.finish().unwrap();
    // First lea at 0, disp32 at 3, target 14: 14 - 7 = 7.
    // Second lea at 7, disp32 at 10, target 0: 0 - 14 = -14.
    assert_bytes(
        code.bytes(),
        &[
            0x48, 0x8D, 0x05, 0x07, 0x00, 0x00, 0x00, 0x48, 0x8D, 0x0D, 0xF2, 0xFF, 0xFF, 0xFF,
            0xC3,
        ],
    );
    assert_eq!(bytes(Assembler::new()).len(), 0);
}

#[test]
fn lea_label_requires_a_64_or_32_bit_destination() {
    let mut a = Assembler::new();
    let l = a.label();
    assert!(a.lea_label(Reg::AL, l).is_err());
    assert!(a.mov_label_abs(Reg::EAX, l).is_err());
    let _ = Mem::rip();
}

#[test]
fn cut_and_paste_moves_code_with_its_labels_and_fixups() {
    let mut a = Assembler::new();
    let cold = a.label();
    let done = a.label();
    // Hot path: a branch into the cold code, then the join.
    a.jcc(Cond::Ne, cold).unwrap(); // 0..6
    let from = a.len();
    a.bind(cold).unwrap();
    a.nop().unwrap();
    a.jmp(done).unwrap(); // cold: nop; jmp done
    let chunk = a.cut(from).unwrap();
    assert_eq!(chunk.len(), 6);
    a.bind(done).unwrap(); // the join now follows the hot path directly
    a.int3().unwrap();
    assert_eq!(a.paste(chunk).unwrap(), 7);
    let code = a.finish().unwrap();
    assert_eq!(code.label_offset(cold), Some(7));
    assert_eq!(code.label_offset(done), Some(6));
    // jne cold: 7 - 6 = +1; jmp done at 8 with its field at 9: 6 - 13 = -7.
    assert_bytes(
        code.bytes(),
        &[
            0x0F, 0x85, 0x01, 0x00, 0x00, 0x00, 0xCC, 0x90, 0xE9, 0xF9, 0xFF, 0xFF, 0xFF,
        ],
    );
}
