mod common;

use common::*;
use rox_a64::{Op, Persona, decode};
use rox_ir::{BinOp, InstKind, StateKey, StateLocation, Terminator, Type, UnaryOp};
use rox_t2::lifter::{ExitKind, LiftError, MAX_BLOCK_INSNS, RegionConfig, lift_block, lift_region};

fn text(words: &[u32]) -> String {
    lift_words(words).function.to_text()
}

#[test]
fn encoder_sanity() {
    fn op(word: u32) -> Op {
        decode(word, CODE, &Persona::BASELINE).op
    }
    assert!(matches!(
        op(movz(0, 0x1234, 16, true)),
        Op::MoveWide {
            rd: 0,
            imm16: 0x1234,
            shift: 16,
            op: rox_a64::MoveWideOp::MovZ,
            is_64: true
        }
    ));
    assert!(matches!(
        op(movn(0, 0, 0, false)),
        Op::MoveWide {
            op: rox_a64::MoveWideOp::MovN,
            ..
        }
    ));
    assert!(matches!(
        op(movk(1, 2, 32, true)),
        Op::MoveWide {
            op: rox_a64::MoveWideOp::MovK,
            shift: 32,
            ..
        }
    ));
    assert!(matches!(
        op(addsub_imm(0, 1, 5, false, false, false, true)),
        Op::AddSubImm {
            rd: 0,
            rn: 1,
            imm: 5,
            is_64: true,
            ..
        }
    ));
    assert!(matches!(
        op(addsub_reg(0, 1, 2, 0, 3, false, false, true)),
        Op::AddSubReg {
            rd: 0,
            rn: 1,
            rm: 2,
            shift: rox_a64::Shift {
                kind: rox_a64::ShiftType::Lsl,
                amount: 3
            },
            ..
        }
    ));
    assert!(matches!(
        op(logical_imm(0, 1, 0xff, 0, true)),
        Op::LogicalImm {
            rd: 0,
            rn: 1,
            imm: 0xff,
            op: rox_a64::LogicalOp::And,
            is_64: true
        }
    ));
    assert!(matches!(
        op(logical_reg(0, 1, 2, 1, 4, 0b100, true)),
        Op::LogicalReg {
            op: rox_a64::LogicalOp::Bic,
            ..
        }
    ));
    assert!(matches!(
        op(cond_select(0, 1, 2, 0, 0, true)),
        Op::CondSelect {
            op: rox_a64::CondSelectOp::Csel,
            ..
        }
    ));
    assert!(matches!(
        op(cond_select(0, 1, 2, 1, 1, true)),
        Op::CondSelect {
            op: rox_a64::CondSelectOp::Csinc,
            ..
        }
    ));
    assert!(matches!(
        op(cond_select(0, 1, 2, 2, 2, true)),
        Op::CondSelect {
            op: rox_a64::CondSelectOp::Csinv,
            ..
        }
    ));
    assert!(matches!(
        op(cond_select(0, 1, 2, 3, 3, true)),
        Op::CondSelect {
            op: rox_a64::CondSelectOp::Csneg,
            ..
        }
    ));
    assert!(matches!(
        op(ldst_unsigned(0, 1, 8, 16, true, false, true)),
        Op::LoadStore {
            size: 8,
            load: true,
            addr: rox_a64::MemAddr::Offset { rn: 1, imm: 16 },
            ..
        }
    ));
    assert!(matches!(
        op(ldst_unsigned(0, 1, 4, 8, true, true, false)),
        Op::LoadStore {
            size: 4,
            signed: true,
            load: true,
            reg64: false,
            ..
        }
    ));
    assert!(matches!(
        op(ldst_indexed(0, 1, 8, -8, false, false, true, true)),
        Op::LoadStore {
            load: false,
            addr: rox_a64::MemAddr::PreIndex { rn: 1, imm: -8 },
            ..
        }
    ));
    assert!(matches!(
        op(ldst_indexed(0, 1, 1, 3, true, false, false, false)),
        Op::LoadStore {
            size: 1,
            addr: rox_a64::MemAddr::PostIndex { rn: 1, imm: 3 },
            ..
        }
    ));
    assert!(matches!(op(b(-4)), Op::Branch { .. }));
    assert!(matches!(op(bl(8)), Op::BranchLink { target } if target == CODE + 8));
    assert!(matches!(
        op(b_cond(0, 8)),
        Op::CondBranch {
            cond: rox_a64::Cond::Eq,
            ..
        }
    ));
    assert!(matches!(
        op(cbz(1, 8, false, true)),
        Op::CompareBranch {
            rt: 1,
            nonzero: false,
            is_64: true,
            ..
        }
    ));
    assert!(matches!(
        op(divide(0, 1, 2, true, true)),
        Op::Div {
            rd: 0,
            rn: 1,
            rm: 2,
            signed: true,
            is_64: true
        }
    ));
    assert!(matches!(
        op(divide(0, 1, 2, false, false)),
        Op::Div {
            signed: false,
            is_64: false,
            ..
        }
    ));
    assert!(matches!(
        op(tbz(1, 40, 8, true)),
        Op::TestBranch {
            rt: 1,
            bit: 40,
            nonzero: true,
            ..
        }
    ));
    assert!(matches!(op(br(3)), Op::BranchReg { rn: 3 }));
    assert!(matches!(op(blr(4)), Op::BranchLinkReg { rn: 4 }));
    assert!(matches!(op(ret(30)), Op::Ret { rn: 30 }));
    assert!(matches!(op(NOP), Op::System { .. }));
    assert!(matches!(
        op(svc(0)),
        Op::System {
            op: rox_a64::SysOp::Svc(0)
        }
    ));
    assert!(matches!(
        op(hlt(0)),
        Op::System {
            op: rox_a64::SysOp::Hlt(0)
        }
    ));
}

#[test]
fn lift_move_wide_families() {
    let movz = text(&[movz(0, 0x1234, 16, true), exit_branch()]);
    assert!(movz.contains("const 0x12340000 : i64"), "{movz}");
    assert!(writes_key(&movz, "x0"), "{movz}");

    let movn = text(&[movn(0, 0, 0, false), exit_branch()]);
    assert!(movn.contains("not"), "{movn}");
    assert!(movn.contains("zext"), "{movn}");
    assert!(writes_key(&movn, "x0"), "{movn}");

    let movk = text(&[movk(0, 1, 32, true), exit_branch()]);
    assert!(movk.contains("get-state x0"), "{movk}");
    assert!(movk.contains("and"), "{movk}");
    assert!(movk.contains("or"), "{movk}");
    assert!(writes_key(&movk, "x0"), "{movk}");
}

#[test]
fn lift_add_sub_immediate_flags_and_sp() {
    let adds = text(&[addsub_imm(0, 1, 1, false, false, true, true), exit_branch()]);
    assert!(adds.contains("nzcv-from-adds"), "{adds}");
    assert!(adds.contains("set-state nzcv"), "{adds}");
    assert!(writes_key(&adds, "x0"), "{adds}");

    let subs = text(&[addsub_imm(2, 3, 4, false, true, true, false), exit_branch()]);
    assert!(subs.contains("nzcv-from-subs"), "{subs}");
    assert!(subs.contains("carry"), "{subs}");
    assert!(subs.contains("zext"), "{subs}");

    let cmp = text(&[addsub_imm(31, 1, 1, false, true, true, true), exit_branch()]);
    assert!(cmp.contains("nzcv-from-subs"), "{cmp}");
    assert!(!cmp.contains("set-state x31"), "{cmp}");

    let sp = text(&[
        addsub_imm(31, 31, 16, false, false, false, true),
        exit_branch(),
    ]);
    assert!(sp.contains("get-state sp"), "{sp}");
    assert!(writes_key(&sp, "sp"), "{sp}");

    // A64 quirk: ADD (immediate) with Rd=31 writes SP, not XZR.
    let add_zr = text(&[
        addsub_imm(31, 1, 1, false, false, false, true),
        exit_branch(),
    ]);
    assert!(writes_key(&add_zr, "sp"), "{add_zr}");
}

#[test]
fn lift_add_sub_shifted_register() {
    for (shift, mnemonic) in [(0u32, "shl"), (1, "lshr"), (2, "ashr")] {
        let body = text(&[
            addsub_reg(0, 1, 2, shift, 3, false, false, true),
            exit_branch(),
        ]);
        assert!(body.contains(mnemonic), "{mnemonic}: {body}");
    }
    let subs = text(&[addsub_reg(0, 1, 2, 1, 3, true, true, true), exit_branch()]);
    assert!(subs.contains("nzcv-from-subs"), "{subs}");
    assert!(subs.contains("carry"), "{subs}");
}

#[test]
fn lift_logical_immediate_and_tst() {
    let and = text(&[logical_imm(0, 1, 0xff, 0, true), exit_branch()]);
    assert!(and.contains("and"), "{and}");
    assert!(and.contains("const 0xff"), "{and}");
    assert!(writes_key(&and, "x0"), "{and}");

    let orr = text(&[logical_imm(0, 1, 0xff, 1, true), exit_branch()]);
    assert!(orr.contains("or"), "{orr}");
    let eor = text(&[logical_imm(0, 1, 0xff, 2, true), exit_branch()]);
    assert!(eor.contains("xor"), "{eor}");

    let tst = text(&[logical_imm(31, 1, 0xff, 3, true), exit_branch()]);
    assert!(tst.contains("nzcv-from-logic"), "{tst}");
    assert!(!tst.contains("set-state x31"), "{tst}");
}

#[test]
fn lift_logical_register_inversions() {
    for opc in [4u32, 5, 6, 7] {
        let body = text(&[logical_reg(0, 1, 2, 0, 0, opc, true), exit_branch()]);
        assert!(body.contains("not"), "opc {opc}: {body}");
    }
    let tst = text(&[logical_reg(31, 1, 2, 0, 0, 7, true), exit_branch()]);
    assert!(tst.contains("nzcv-from-logic"), "{tst}");
    let shifted = text(&[logical_reg(0, 1, 2, 3, 4, 1, true), exit_branch()]);
    assert!(shifted.contains("rotr"), "{shifted}");
}

#[test]
fn lift_conditional_select_families() {
    let text_all = text(&[
        cond_select(0, 1, 2, 0, 0, true),
        cond_select(3, 1, 2, 1, 1, true),
        cond_select(4, 1, 2, 2, 2, true),
        cond_select(5, 1, 2, 3, 3, true),
        exit_branch(),
    ]);
    assert!(text_all.contains("cond eq"), "{text_all}");
    assert!(text_all.contains("select"), "{text_all}");
    assert!(text_all.contains("const 0x1"), "{text_all}");
    assert!(text_all.contains("not"), "{text_all}");
    assert!(text_all.contains("neg"), "{text_all}");
    assert!(text_all.contains("get-state nzcv"), "{text_all}");
}

#[test]
fn lift_direct_and_conditional_branches() {
    let direct = lift_words(&[b(8)]);
    assert_eq!(direct.function.block_count(), 3);
    assert_eq!(direct.blocks.len(), 1);
    assert_eq!(direct.header, rox_ir::BlockId::from_raw(1));
    assert_eq!(direct.entry_pc, CODE);
    assert_eq!(direct.exits.len(), 1);
    assert_eq!(direct.exits[0].pc, Some(CODE + 8));
    assert_eq!(direct.exits[0].kind, ExitKind::Branch);
    assert!(direct.exits[0].block.is_some());
    assert!(
        direct.function.to_text().contains("br bb"),
        "{}",
        direct.function.to_text()
    );

    let conditional = lift_words(&[b_cond(0, 8)]);
    assert_eq!(conditional.function.block_count(), 4);
    assert_eq!(conditional.exits.len(), 2);
    assert_eq!(conditional.exits[0].pc, Some(CODE + 8));
    assert_eq!(conditional.exits[0].kind, ExitKind::Branch);
    assert_eq!(conditional.exits[1].pc, Some(CODE + 4));
    assert_eq!(conditional.exits[1].kind, ExitKind::Fallthrough);
    assert!(conditional.function.to_text().contains("cond-br"));

    for word in [
        cbz(1, 8, false, true),
        cbz(1, 8, true, false),
        tbz(1, 2, 8, false),
        tbz(1, 40, 8, true),
    ] {
        let block = lift_words(&[word]);
        block.function.verify().unwrap();
        assert_eq!(block.exits.len(), 2);
        assert_eq!(block.function.block_count(), 4);
        check_state_maps(&block);
    }

    let cbz_text = text(&[cbz(1, 8, false, true)]);
    assert!(cbz_text.contains("icmp.eq"), "{cbz_text}");
    let cbnz_text = text(&[cbz(1, 8, true, true)]);
    assert!(cbnz_text.contains("icmp.ne"), "{cbnz_text}");
    let tbz_text = text(&[tbz(1, 40, 8, true)]);
    assert!(tbz_text.contains("and"), "{tbz_text}");
    assert!(tbz_text.contains("const 0x10000000000"), "{tbz_text}");
}

#[test]
fn lift_calls_are_dispatch_exits() {
    // A BL is a dispatch exit to the callee with the link register already written; the IR has
    // no call terminator and the region never contains the callee body.
    let call = lift_words(&[bl(8)]);
    let call_text = call.function.to_text();
    assert!(!call_text.contains("call "), "{call_text}");
    assert!(writes_key(&call_text, "x30"), "{call_text}");
    assert!(call_text.contains("const 0x1004"), "{call_text}");
    assert_eq!(call.function.block_count(), 3);
    assert_eq!(call.exits.len(), 1);
    assert_eq!(call.exits[0].pc, Some(CODE + 8));
    assert_eq!(call.exits[0].kind, ExitKind::Call);
    let pad = call.exits[0].block.expect("a call exit has an exit pad");
    assert!(matches!(
        call.function.terminator(pad),
        Some(Terminator::Unreachable { .. })
    ));
    // The link register is committed to CpuState by the SetState before the exit, so the pad's
    // exit map names it at its home and the callee sees the continuation without an exit store.
    let state = call.function.terminator(pad).unwrap().state_map();
    let map = call.function.state_map(state).unwrap();
    assert_eq!(
        map.get(rox_ir::StateKey::Reg(30))
            .map(|entry| entry.location),
        Some(StateLocation::Home),
        "{call_text}"
    );
    check_state_maps(&call);

    // A BLR cannot name its callee: it writes the link register and stops the region, and the
    // dispatcher finishes the single BLR under T0.
    let indirect = lift_words(&[blr(3)]);
    let indirect_text = indirect.function.to_text();
    assert!(!indirect_text.contains("call "), "{indirect_text}");
    assert!(writes_key(&indirect_text, "x30"), "{indirect_text}");
    assert_eq!(indirect.exits.len(), 1);
    assert_eq!(indirect.exits[0].pc, None);
    assert_eq!(indirect.exits[0].kind, ExitKind::Indirect);
    assert!(indirect.exits[0].block.is_none());

    for (word, kind) in [
        (br(3), ExitKind::Indirect),
        (ret(30), ExitKind::Return),
        (hlt(0), ExitKind::Halt),
    ] {
        let block = lift_words(&[word]);
        block.function.verify().unwrap();
        assert_eq!(block.exits.len(), 1);
        assert_eq!(block.exits[0].pc, None);
        assert_eq!(block.exits[0].kind, kind);
        assert!(matches!(
            block.function.terminator(block.header),
            Some(Terminator::Unreachable { .. })
        ));
        check_state_maps(&block);
    }

    let svc = lift_words(&[svc(0)]);
    svc.function.verify().unwrap();
    assert_eq!(svc.exits.len(), 1);
    assert_eq!(svc.exits[0].pc, Some(CODE + 4));
    assert_eq!(svc.exits[0].kind, ExitKind::Syscall);
    assert!(matches!(
        svc.function.terminator(svc.header),
        Some(Terminator::Unreachable { .. })
    ));
    check_state_maps(&svc);
}

#[test]
fn lift_pc_relative_addresses() {
    for (word, expected) in [
        (adr(0, 0x10), CODE + 0x10),
        (adr(3, -4), CODE - 4),
        (adrp(1, 0x2000), (CODE & !0xfff) + 0x2000),
        (adrp(30, -0x1000), (CODE & !0xfff) - 0x1000),
    ] {
        let region = lift_words(&[word, exit_branch()]);
        region.function.verify().unwrap();
        let body = region.function.to_text();
        assert!(
            body.contains(&format!("const {expected:#x} : i64")),
            "{word:#010x}: {body}"
        );
        // ADR/ADRP write the full 64-bit constant and set no flags.
        assert!(writes_key(&body, "x"), "{body}");
        assert!(!body.contains("nzcv-from"), "{body}");
        check_state_maps(&region);
    }

    // The destination is XZR: the constant is still materialised but nothing is written.
    let xzr = lift_words(&[adr(31, 0x10), exit_branch()]);
    assert!(!xzr.function.to_text().contains("set-state x31"));
}

#[test]
fn lift_bitfield_and_extract_shapes() {
    for &is64 in &[false, true] {
        let limit = if is64 { 64 } else { 32 };
        for &opc in &[0u32, 1, 2] {
            for immr in [0u32, 1, 4, 7, limit - 1] {
                for imms in [0u32, 1, 7, 15, (limit / 2) - 1, limit - 1] {
                    let region = lift_words(&[
                        movz(4, 0xaaaa, 0, is64),
                        bitfield(1, 2, immr, imms, opc, is64),
                        exit_branch(),
                    ]);
                    region.function.verify().unwrap();
                    check_state_maps(&region);
                }
            }
        }
    }

    // The three architectural moves the compiler emits for sign extension and insertion.
    for (word, mnemonic) in [
        (bitfield(0, 1, 0, 7, 0, true), "sxtb"),
        (bitfield(0, 1, 0, 15, 0, true), "sxth"),
        (bitfield(0, 1, 0, 31, 0, true), "sxtw"),
        (bitfield(0, 1, 0, 7, 2, true), "uxtb"),
    ] {
        let region = lift_words(&[word, exit_branch()]);
        region.function.verify().unwrap();
        let body = region.function.to_text();
        // Every shape is a shift/mask/or sequence at the instruction width.
        assert!(
            body.contains("shl")
                || body.contains("lshr")
                || body.contains("ashr")
                || body.contains("and"),
            "{mnemonic}: {body}"
        );
    }

    for &is64 in &[false, true] {
        let limit = if is64 { 64 } else { 32 };
        for lsb in [0u32, 1, 5, limit - 1] {
            let region = lift_words(&[extract(0, 1, 2, lsb, is64), exit_branch()]);
            region.function.verify().unwrap();
            check_state_maps(&region);
        }
    }
}

#[test]
fn lift_conditional_compare_shapes() {
    for &is64 in &[false, true] {
        for &is_imm in &[false, true] {
            for &add in &[false, true] {
                // 0b0101 (N and Z) has no producer witness, so it stays in T0.
                for cond in [0u32, 1, 2, 10, 13, 14, 15] {
                    let region = lift_words(&[
                        cond_compare(1, 2, 3, cond, 0b0110, is_imm, is64, add),
                        exit_branch(),
                    ]);
                    region.function.verify().unwrap();
                    let body = region.function.to_text();
                    assert!(body.contains("select"), "{body}");
                    assert!(body.contains("get-state nzcv"), "{body}");
                    assert!(body.contains("set-state nzcv"), "{body}");
                    check_state_maps(&region);
                }
            }
        }
    }

    // The unconditional form (cond = AL) is still a select, not a plain compare.
    let always = lift_words(&[
        cond_compare(1, 2, 0, 14, 0, false, true, false),
        exit_branch(),
    ]);
    assert!(always.function.to_text().contains("select"));

    // An image no producer can reproduce is refused instead of approximated.
    for (word, detail) in [
        (
            cond_compare(1, 2, 0, 14, 0b0101, false, true, false),
            "flag image",
        ),
        (
            cond_compare(1, 2, 0, 14, 0b1100, false, true, false),
            "flag image",
        ),
        (
            cond_compare(1, 2, 0, 14, 0b1110, true, true, true),
            "flag image",
        ),
    ] {
        let mem = code_memory(&[word]);
        match lift_block(&mem, CODE, Persona::BASELINE) {
            Err(LiftError::Unsupported { detail: got, .. }) => {
                assert!(got.contains(detail), "{got}");
            }
            other => panic!("{word:#010x} should be unsupported, got {other:?}"),
        }
    }
}

#[test]
fn lift_register_offset_and_literal_load_store_shapes() {
    for &size in &[1u8, 2, 4, 8] {
        for &(load, signed, reg64) in &[
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            if size == 8 && signed {
                continue;
            }
            for &(option, s) in &[
                (0b011u32, false),
                (0b011, true),
                (0b010, true),
                (0b110, true),
                (0b111, false),
            ] {
                let word = ldst_reg(0, 20, 2, size, load, signed, reg64, option, s);
                let region = lift_words(&[word, exit_branch()]);
                region.function.verify().unwrap();
                let body = region.function.to_text();
                let verb = if load { "load" } else { "store" };
                assert!(body.contains(verb), "{word:#010x}: {body}");
                assert!(body.contains("get-state x20"), "{word:#010x}: {body}");
                assert!(body.contains("get-state x2"), "{word:#010x}: {body}");
                check_recovery_maps(&region, &[CODE]);
            }
        }
    }

    // A literal load has a constant address, so it needs no base register at all.
    for form in 0..3u32 {
        let region = lift_words(&[ldr_literal(0, 0x40, form), exit_branch()]);
        region.function.verify().unwrap();
        let body = region.function.to_text();
        assert!(body.contains("load"), "form {form}: {body}");
        assert!(
            body.contains(&format!("const {:#x}", CODE + 0x40)),
            "{body}"
        );
    }
}

#[test]
fn lift_load_store_unsigned_offset() {
    let cases: &[(u32, &str, &str)] = &[
        (
            ldst_unsigned(0, 1, 8, 0, false, false, true),
            "store",
            "size=8 unsigned relaxed",
        ),
        (
            ldst_unsigned(0, 1, 8, 0, true, false, true),
            "load",
            "size=8 unsigned relaxed",
        ),
        (
            ldst_unsigned(0, 1, 4, 0, false, false, false),
            "store",
            "size=4 unsigned relaxed",
        ),
        (
            ldst_unsigned(0, 1, 1, 0, true, false, false),
            "load",
            "size=1 unsigned relaxed",
        ),
        (
            ldst_unsigned(0, 1, 1, 0, true, true, true),
            "load",
            "size=1 signed relaxed",
        ),
        (
            ldst_unsigned(0, 1, 2, 0, true, true, false),
            "load",
            "size=2 signed relaxed",
        ),
        (
            ldst_unsigned(0, 1, 4, 0, true, true, true),
            "load",
            "size=4 signed relaxed",
        ),
    ];
    for (word, verb, attrs) in cases {
        let block = lift_words(&[*word, exit_branch()]);
        block.function.verify().unwrap();
        let body = block.function.to_text();
        assert!(body.contains(verb), "{word:#010x}: {body}");
        assert!(body.contains(attrs), "{word:#010x}: {body}");
        assert!(body.contains("recovery r0: pc=0x1000"), "{body}");
        assert!(body.contains("get-state x1"), "{body}");
        check_recovery_maps(&block, &[CODE]);
    }
}

#[test]
fn lift_load_store_pre_post_index() {
    // Post-index store: the store uses the old base, then the base is written back.
    let post = lift_words(&[
        ldst_indexed(0, 1, 8, 8, false, false, true, false),
        exit_branch(),
    ]);
    let body = post.function.to_text();
    // Register writes are committed lazily: the writeback is the exit map's x1 value.
    assert!(body.contains("store"), "{body}");
    assert!(writes_key(&body, "x1"), "base writeback: {body}");
    assert!(body.contains("recovery r0: pc=0x1000"), "{body}");

    // Pre-index load: address is base + imm, result commits before the writeback.
    let pre = lift_words(&[
        ldst_indexed(0, 1, 8, -8, true, false, true, true),
        exit_branch(),
    ]);
    let body = pre.function.to_text();
    assert!(body.contains("load"), "{body}");
    assert!(writes_key(&body, "x0"), "load result: {body}");
    assert!(writes_key(&body, "x1"), "base writeback: {body}");

    // Same register as base and destination: the loaded value is overwritten by the writeback.
    let same = lift_words(&[
        ldst_indexed(1, 1, 8, 8, true, false, true, false),
        exit_branch(),
    ]);
    let body = same.function.to_text();
    assert!(writes_key(&body, "x1"), "{body}");

    check_state_maps(&post);
    check_state_maps(&pre);
}

#[test]
fn recovery_maps_cover_every_live_gpr() {
    let words = [
        movz(0, 0x1234, 0, true),
        ldst_unsigned(0, 20, 8, 8, false, false, true),
        ldst_unsigned(1, 20, 8, 8, true, false, true),
        ldst_indexed(2, 21, 4, -4, false, false, false, true),
        ldst_indexed(3, 21, 4, 4, true, false, false, false),
        exit_branch(),
    ];
    let block = lift_words(&words);
    block.function.verify().unwrap();
    assert_eq!(block.function.recovery_map_count(), 4);
    check_recovery_maps(&block, &[CODE + 4, CODE + 8, CODE + 12, CODE + 16]);
}

#[test]
fn state_maps_cover_live_out() {
    let cases = [
        vec![exit_branch()],
        vec![b_cond(0, 8)],
        vec![cbz(1, 8, false, true)],
        vec![tbz(1, 3, 8, true)],
        vec![bl(8)],
        vec![blr(3)],
        vec![br(3)],
        vec![ret(30)],
        vec![svc(0)],
        vec![hlt(0)],
        vec![NOP; MAX_BLOCK_INSNS + 4],
    ];
    for words in cases {
        let block = lift_words(&words);
        block.function.verify().unwrap();
        check_state_maps(&block);
    }
}

#[test]
fn verify_every_supported_opcode() {
    let words = [
        movz(0, 1, 0, true),
        movn(0, 1, 16, false),
        movk(0, 1, 32, true),
        addsub_imm(0, 1, 1, false, false, false, true),
        addsub_imm(0, 1, 1, true, true, true, false),
        addsub_reg(0, 1, 2, 0, 3, false, false, true),
        addsub_reg(0, 1, 2, 1, 3, true, true, false),
        logical_imm(0, 1, 0xff, 0, true),
        logical_imm(0, 1, 0xff, 1, false),
        logical_imm(0, 1, 0xff, 2, true),
        logical_imm(0, 1, 0xff, 3, false),
        logical_reg(0, 1, 2, 0, 0, 0, true),
        logical_reg(0, 1, 2, 0, 0, 1, true),
        logical_reg(0, 1, 2, 0, 0, 2, true),
        logical_reg(0, 1, 2, 3, 2, 7, true),
        cond_select(0, 1, 2, 0, 0, true),
        cond_select(0, 1, 2, 1, 1, false),
        cond_select(0, 1, 2, 2, 2, true),
        cond_select(0, 1, 2, 3, 3, false),
        ldst_unsigned(0, 1, 8, 0, false, false, true),
        ldst_unsigned(0, 1, 8, 0, true, false, true),
        ldst_unsigned(0, 1, 4, 0, false, false, false),
        ldst_unsigned(0, 1, 1, 0, true, true, true),
        ldst_unsigned(0, 1, 1, 0, true, true, false),
        ldst_unsigned(0, 1, 2, 0, true, false, false),
        ldst_unsigned(0, 1, 4, 0, true, true, true),
        ldst_indexed(0, 1, 8, 8, false, false, true, true),
        ldst_indexed(0, 1, 8, 8, true, false, true, false),
        ldst_indexed(0, 1, 4, -4, true, true, false, true),
        ldst_indexed(0, 1, 2, 2, false, false, false, false),
        exit_branch(),
        bl(0),
        b_cond(0, 0),
        b_cond(14, 0),
        cbz(0, 0, false, true),
        cbz(31, 0, true, false),
        tbz(0, 0, 0, false),
        tbz(0, 63, 0, true),
        br(0),
        blr(0),
        ret(30),
        madd(0, 1, 2, 3, false, true),
        madd(0, 1, 2, 3, true, false),
        varshift(0, 1, 2, 0, true),
        varshift(0, 1, 2, 3, false),
        divide(0, 1, 2, false, false),
        divide(0, 1, 2, false, true),
        divide(0, 1, 2, true, false),
        divide(0, 1, 2, true, true),
        mul_high(0, 1, 2, false, true),
        mul_high(0, 1, 2, true, true),
        clz(0, 1, false),
        clz(0, 1, true),
        rbit(0, 1, false),
        rbit(0, 1, true),
        rev16(0, 1, false),
        rev16(0, 1, true),
        rev32(0, 1, false),
        rev32(0, 1, true),
        rev64(0, 1),
        mrs_tpidr_el0(0),
        NOP,
        svc(0),
        hlt(0),
    ];
    for word in words {
        let block = lift_words(&[word, exit_branch()]);
        block.function.verify().unwrap();
        check_state_maps(&block);
    }
}

#[test]
fn unsupported_instructions_return_unsupported() {
    // Scalar floating point is lifted (see tests/fp.rs); this list is the neighbouring families
    // that stay in T0.
    let unsupported = [
        (0xD53B_4200u32, "mrs"),
        (0xBA02_0020, "add/sub with carry"),
        // CLS has no IR operation and is not used by the libc/TLS subset.
        (cls(0, 1, true), "count leading sign bits"),
        (0x1AC2_4020, "crc32"),
        // Only TPIDR_EL0 is modelled; every other MRS/MSR stays in T0.
        (mrs(0, rox_a64::SysReg::CNTVCT_EL0), "mrs"),
        (mrs(0, rox_a64::SysReg::TPIDRRO_EL0), "mrs"),
        (0xD51B_4200, "msr"),
    ];
    for (word, detail) in unsupported {
        let mem = code_memory(&[word]);
        match lift_block(&mem, CODE, Persona::BASELINE) {
            Err(LiftError::Unsupported {
                pc,
                word: got,
                detail: got_detail,
            }) => {
                assert_eq!(pc, CODE);
                assert_eq!(got, word);
                assert_eq!(got_detail, detail);
            }
            other => panic!("{word:#010x} should be unsupported, got {other:?}"),
        }
    }
}

#[test]
fn atomics_exclusives_and_msr_tpidr_are_lifted() {
    // One region covering every newly lifted family: MSR TPIDR_EL0, LDXR/STXR, an LSE
    // read-modify-write, SWP and CAS at several widths.
    let words = [
        msr_tpidr_el0(0),
        ldxr(2, 20, 4, false),
        stxr(3, 2, 20, 4, false),
        lse(LSE_ADD, 0, 1, 20, 4, false, false),
        lse(LSE_SWP, 0, 1, 20, 8, true, false),
        cas(0, 1, 20, 1, false, true),
        exit_branch(),
    ];
    let region = lift_words(&words);
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(lifted, words.len(), "{}", region.function.to_text());
    region.function.verify().unwrap();
    check_state_maps(&region);
}

#[test]
fn decode_and_fetch_errors() {
    let mem = code_memory(&[0]);
    assert!(matches!(
        lift_block(&mem, CODE, Persona::BASELINE),
        Err(LiftError::Decode { pc: CODE, word: 0 })
    ));

    let empty = rox_mem::FlatMemory::new(16);
    assert!(matches!(
        lift_block(&empty, CODE, Persona::BASELINE),
        Err(LiftError::Fetch { pc: CODE, .. })
    ));
}

#[test]
fn cap_stops_after_max_instructions() {
    let words = [NOP; MAX_BLOCK_INSNS];
    let block = lift_words(&words);
    assert_eq!(block.guest_bytes, MAX_BLOCK_INSNS as u64 * 4);
    assert_eq!(block.function.block_count(), 3);
    assert_eq!(block.exits.len(), 1);
    assert_eq!(block.exits[0].pc, Some(CODE + MAX_BLOCK_INSNS as u64 * 4));
    assert_eq!(block.exits[0].kind, ExitKind::Fallthrough);
    assert!(block.function.insts(block.header).unwrap().is_empty());
    check_state_maps(&block);
}

#[test]
fn zero_register_and_stack_pointer_contexts() {
    // MOVK XZR reads zero and discards the result.
    let movk = text(&[movk(31, 1, 0, true), exit_branch()]);
    assert!(!movk.contains("set-state x31"), "{movk}");
    assert!(movk.contains("const 0x0"), "{movk}");

    // ADDS XZR discards the destination but still writes flags.
    let adds = text(&[
        addsub_imm(31, 1, 1, false, false, true, true),
        exit_branch(),
    ]);
    assert!(!adds.contains("set-state x31"), "{adds}");
    assert!(adds.contains("nzcv-from-adds"), "{adds}");

    // LDR XZR still performs (and can fault on) the load.
    let ldr = text(&[ldst_unsigned(31, 1, 8, 0, true, false, true), exit_branch()]);
    assert!(ldr.contains("load"), "{ldr}");
    assert!(!ldr.contains("set-state x31"), "{ldr}");
    assert!(ldr.contains("recovery"), "{ldr}");
}

#[test]
fn w_writes_zero_extend() {
    let body = text(&[
        addsub_reg(0, 1, 2, 0, 0, false, false, false),
        exit_branch(),
    ]);
    assert!(body.contains("trunc"), "{body}");
    assert!(body.contains("add"), "{body}");
    assert!(body.contains("zext"), "{body}");
    assert!(writes_key(&body, "x0"), "{body}");

    let block = lift_words(&[
        addsub_reg(0, 1, 2, 0, 0, false, false, false),
        exit_branch(),
    ]);
    let entry = block.header;
    let mut saw_set = false;
    for inst_id in block.function.insts(entry).unwrap() {
        let inst = block.function.inst(*inst_id).unwrap();
        if let InstKind::SetState { key, value } = inst.kind()
            && key == rox_ir::StateKey::Reg(0)
        {
            assert_eq!(block.function.value_type(value), Some(rox_ir::Type::I64));
            saw_set = true;
        }
    }
    assert!(saw_set);
}

#[test]
fn lift_load_store_pairs() {
    // Two accesses at the pair address and the pair address plus the element size, sharing
    // one recovery map (the state before the instruction: a fault on the second access must
    // restart the whole instruction, and the first load may already have replaced the base),
    // and a single base writeback.
    for &size in &[4u8, 8] {
        for &load in &[false, true] {
            for &mode in &[0u32, 1, 2] {
                let word = ldst_pair(0, 1, 20, size, 16, load, mode);
                let region = lift_words(&[word, exit_branch()]);
                region.function.verify().unwrap();
                let body = region.function.to_text();
                let verb = if load { "load" } else { "store" };
                assert_eq!(body.matches(verb).count(), 2, "{word:#010x}: {body}");
                assert_eq!(
                    body.matches("pc=0x1000").count(),
                    1,
                    "one recovery map shared by both accesses: {body}"
                );
                assert!(body.contains(&format!("size={size} unsigned")), "{body}");
                check_recovery_maps(&region, &[CODE]);
                check_state_maps(&region);
                if mode != 0 {
                    assert!(writes_key(&body, "x20"), "writeback: {body}");
                }
            }
        }
    }

    // An LDP with the base register as one destination: the writeback wins.
    let aliased = lift_words(&[ldst_pair(20, 1, 20, 8, 8, true, 1), exit_branch()]);
    let body = aliased.function.to_text();
    assert!(writes_key(&body, "x20"), "writeback: {body}");

    // XZR destinations still perform the access but write nothing.
    let xzr = lift_words(&[ldst_pair(31, 31, 20, 8, 0, true, 0), exit_branch()]);
    let body = xzr.function.to_text();
    assert!(!body.contains("set-state x31"), "{body}");
    assert_eq!(body.matches("load").count(), 2, "{body}");
}

#[test]
fn pair_differential_matches_interp() {
    for &size in &[4u8, 8] {
        for &load in &[false, true] {
            for &mode in &[0u32, 1, 2] {
                let words = [
                    ldst_pair(0, 1, 20, size, 8, load, mode),
                    ldst_pair(2, 3, 21, size, -16, load, mode),
                    exit_branch(),
                ];
                for seed in 1..6 {
                    differential(&words, seed, 3).unwrap();
                }
            }
        }
    }

    // The compiler's own prologue/epilogue pair on SP, plus base-aliasing writebacks.
    let cases: &[&[u32]] = &[
        &[
            ldst_pair(29, 30, 31, 8, -16, false, 2),
            ldst_pair(29, 30, 31, 8, 16, true, 1),
            exit_branch(),
        ],
        &[
            ldst_pair(20, 1, 20, 8, 8, true, 1),
            ldst_pair(20, 1, 20, 8, -8, false, 2),
            exit_branch(),
        ],
        &[
            // A load into the base register ends that base's usefulness; the store half of the
            // pair is covered by a fresh base.
            ldst_pair(20, 21, 20, 4, 4, true, 0),
            exit_branch(),
        ],
        &[
            ldst_pair(31, 21, 20, 4, 4, false, 0),
            ldst_pair(0, 1, 20, 4, 4, true, 0),
            exit_branch(),
        ],
    ];
    for words in cases {
        for seed in 1..6 {
            differential(words, seed, words.len()).unwrap();
        }
    }
}

#[test]
fn bitfield_differential_matches_interp() {
    for &is64 in &[false, true] {
        let limit = if is64 { 64 } else { 32 };
        for &opc in &[0u32, 1, 2] {
            for immr in [0u32, 1, 3, 7, 16, limit - 1] {
                for imms in [0u32, 1, 7, 15, 30, limit - 1] {
                    if imms >= limit || immr >= limit {
                        continue;
                    }
                    // The destination is preloaded so BFM/BFXIL has something to merge, and
                    // one shape uses rd == rn to cover the read-before-write order.
                    let words = [
                        movz(4, 0xaaaa, 0, is64),
                        bitfield(4, 1, immr, imms, opc, is64),
                        bitfield(1, 1, immr, imms, opc, is64),
                        exit_branch(),
                    ];
                    for seed in 1..4 {
                        differential(&words, seed, words.len()).unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn extract_differential_matches_interp() {
    for &is64 in &[false, true] {
        let limit = if is64 { 64 } else { 32 };
        for lsb in [0u32, 1, 5, limit / 2, limit - 1] {
            let words = [
                extract(0, 1, 2, lsb, is64),
                extract(1, 1, 1, lsb, is64),
                extract(2, 2, 1, lsb, is64),
                exit_branch(),
            ];
            for seed in 1..4 {
                differential(&words, seed, words.len()).unwrap();
            }
        }
    }
}

#[test]
fn conditional_compare_differential_matches_interp() {
    for &is64 in &[false, true] {
        for &is_imm in &[false, true] {
            for &add in &[false, true] {
                for cond in [0u32, 1, 2, 10, 13, 14] {
                    for nzcv_imm in [0u32, 0b0010, 0b0100, 0b0110, 0b1000, 0b1010, 0b0111, 0b0011] {
                        let words = [
                            movz(0, 5, 0, is64),
                            movz(1, 9, 0, is64),
                            addsub_reg(31, 0, 1, 0, 0, true, true, is64),
                            cond_compare(0, 1, 3, cond, nzcv_imm, is_imm, is64, add),
                            exit_branch(),
                        ];
                        for seed in 1..4 {
                            differential(&words, seed, words.len()).unwrap();
                        }
                    }
                }
            }
        }
    }

    // Rn = XZR compares against zero; and the flags before the CCMP come from a logical op.
    let words = [
        movz(0, 0x40, 0, true),
        logical_imm(31, 0, 0x40, 3, true),
        cond_compare(31, 0, 7, 0, 0b0100, false, true, false),
        exit_branch(),
    ];
    for seed in 1..4 {
        differential(&words, seed, words.len()).unwrap();
    }
}

#[test]
fn register_offset_and_literal_differential_matches_interp() {
    for &size in &[1u8, 2, 4, 8] {
        for &(load, signed, reg64) in &[
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            if size == 8 && signed {
                continue;
            }
            for &(option, s) in &[
                (0b011u32, false),
                (0b011, true),
                (0b010, true),
                (0b110, true),
                (0b111, false),
            ] {
                let words = [
                    movz(2, 0x18, 0, true),
                    ldst_reg(0, 20, 2, size, load, signed, reg64, option, s),
                    movz(2, 0x8, 0, true),
                    ldst_reg(1, 21, 2, size, load, signed, reg64, option, s),
                    exit_branch(),
                ];
                for seed in 1..4 {
                    differential(&words, seed, words.len()).unwrap();
                }
                // Only a signed extend keeps a negative index small; the unsigned forms would
                // produce an offset near 2^32 and fault, which T0 does too.
                if option == 0b110 || option == 0b111 {
                    let words = [
                        movn(2, 0, 0, true),
                        ldst_reg(0, 20, 2, size, load, signed, reg64, option, s),
                        exit_branch(),
                    ];
                    for seed in 1..4 {
                        differential(&words, seed, words.len()).unwrap();
                    }
                }
            }
        }
    }

    // Literal loads: the address is a constant, so nothing else may move them.
    for form in 0..3u32 {
        let words = [ldr_literal(0, 0x40, form), exit_branch()];
        for seed in 1..4 {
            differential(&words, seed, 2).unwrap();
        }
    }
}

#[test]
fn multiply_and_variable_shift_differential_matches_interp() {
    for &is64 in &[false, true] {
        let words = [
            madd(0, 1, 2, 3, false, is64),
            madd(4, 1, 2, 3, true, is64),
            madd(0, 31, 2, 3, false, is64),
            madd(5, 1, 2, 31, false, is64),
            madd(31, 1, 2, 3, false, is64),
            exit_branch(),
        ];
        for seed in 1..5 {
            differential(&words, seed, words.len()).unwrap();
        }
        for kind in 0..4u32 {
            // x2 holds a random 64-bit count, so the architectural count masking is covered.
            let words = [varshift(0, 1, 2, kind, is64), exit_branch()];
            for seed in 1..5 {
                differential(&words, seed, 2).unwrap();
            }
            let words = [
                movz(2, 0, 0, true),
                varshift(3, 1, 2, kind, is64),
                movz(2, 63, 0, true),
                varshift(4, 1, 2, kind, is64),
                exit_branch(),
            ];
            for seed in 1..5 {
                differential(&words, seed, words.len()).unwrap();
            }
        }
    }
    // High multiply is exact at both widths now that the IR carries SMULH/UMULH.
    for signed in [false, true] {
        for is_64 in [true] {
            let words = [
                mul_high(0, 1, 2, signed, is_64),
                mul_high(3, 1, 2, signed, is_64),
                exit_branch(),
            ];
            for seed in 1..5 {
                differential(&words, seed, 3).unwrap();
            }
        }
    }
}

#[test]
fn lift_divide_shapes() {
    for (signed, mnemonic) in [(false, "udiv"), (true, "sdiv")] {
        let expected_op = if signed { BinOp::SDiv } else { BinOp::UDiv };
        for is64 in [false, true] {
            // The encoded word selects SDIV/UDIV and the W or X destination form.
            let words = [divide(0, 1, 2, signed, is64), exit_branch()];
            let block = lift_words(&words);
            block.function.verify().unwrap();
            let body = block.function.to_text();
            assert!(body.contains(mnemonic), "{mnemonic} missing: {body}");
            assert!(writes_key(&body, "x0"), "{body}");
            // A W-form source is truncated and the destination is zero-extended; the X form is
            // one I64 operation end to end.
            assert_eq!(body.contains("trunc"), !is64, "{body}");
            assert_eq!(body.contains("zext"), !is64, "{body}");

            let want_ty = if is64 { Type::I64 } else { Type::I32 };
            let mut found = false;
            for inst_id in block.function.insts(block.header).unwrap() {
                let inst = block.function.inst(*inst_id).unwrap();
                if let InstKind::Binary { op, .. } = inst.kind() {
                    assert_eq!(op, expected_op, "{body}");
                    let result = inst.result().unwrap();
                    assert_eq!(block.function.value_type(result), Some(want_ty), "{body}");
                    found = true;
                }
            }
            assert!(found, "no divide binary in {body}");
        }
    }

    // XZR as the destination keeps the operation and discards the result.
    let block = lift_words(&[divide(31, 1, 2, true, true), exit_branch()]);
    let body = block.function.to_text();
    assert!(body.contains("sdiv"), "{body}");
    assert!(!body.contains("set-state x31"), "{body}");

    // Architectural edge operands lift without a guard: the IR operation is total, so the
    // lifter must not grow a zero-divisor or overflow branch. The differential tests prove the
    // resulting values; here the shape must stay one divide plus the writes.
    let edge_cases = [
        // Zero divisor, X and W forms.
        vec![
            movz(1, 5, 0, true),
            movz(2, 0, 0, true),
            divide(0, 1, 2, true, true),
            divide(3, 1, 2, false, false),
            exit_branch(),
        ],
        // INT64_MIN / -1 and INT32_MIN / -1.
        vec![
            movz(1, 0x8000, 48, true),
            movn(2, 0, 0, true),
            divide(0, 1, 2, true, true),
            movz(4, 0, 0, false),
            movk(4, 0x8000, 16, false),
            movn(5, 0, 0, false),
            divide(3, 4, 5, true, false),
            exit_branch(),
        ],
        // Negative operands on both sides, X and W forms.
        vec![
            movn(1, 5, 0, true),
            movz(2, 3, 0, true),
            divide(0, 1, 2, true, true),
            movn(4, 5, 0, false),
            movz(5, 3, 0, false),
            divide(3, 4, 5, true, false),
            exit_branch(),
        ],
        // Unsigned operands with the high bit set.
        vec![
            movn(1, 0, 0, true),
            movz(2, 7, 0, true),
            divide(0, 1, 2, false, true),
            movn(4, 0, 0, false),
            movz(5, 7, 0, false),
            divide(3, 4, 5, false, false),
            exit_branch(),
        ],
    ];
    for words in edge_cases {
        let block = lift_words(&words);
        block.function.verify().unwrap();
        check_state_maps(&block);
        let divides = block
            .function
            .blocks()
            .iter()
            .flat_map(|block| block.insts())
            .filter(|inst| {
                matches!(
                    block.function.inst(**inst).map(|inst| inst.kind()),
                    Some(InstKind::Binary {
                        op: BinOp::SDiv | BinOp::UDiv,
                        ..
                    })
                )
            })
            .count();
        assert_eq!(divides, 2, "expected one divide per form");
    }
}

#[test]
fn lift_count_and_reverse_shapes() {
    let cases = [
        (clz(0, 1, false), "clz", Type::I32),
        (clz(0, 1, true), "clz", Type::I64),
        (rbit(0, 1, false), "rbit", Type::I32),
        (rbit(0, 1, true), "rbit", Type::I64),
        (rev16(0, 1, false), "rev-bytes", Type::I32),
        (rev16(0, 1, true), "rev-bytes", Type::I64),
        (rev32(0, 1, false), "rev-bytes", Type::I32),
        (rev32(0, 1, true), "rev-bytes", Type::I64),
        (rev64(0, 1), "rev-bytes", Type::I64),
    ];
    for (word, mnemonic, ty) in cases {
        let block = lift_words(&[word, exit_branch()]);
        block.function.verify().unwrap();
        let body = block.function.to_text();
        assert!(body.contains(mnemonic), "{mnemonic} missing: {body}");
        assert!(writes_key(&body, "x0"), "{body}");
        let mut found = false;
        for inst_id in block.function.insts(block.header).unwrap() {
            let inst = block.function.inst(*inst_id).unwrap();
            let Some(result) = inst.result() else {
                continue;
            };
            match inst.kind() {
                InstKind::Unary {
                    op: UnaryOp::Clz | UnaryOp::Rbit,
                    ..
                } => {
                    assert_eq!(block.function.value_type(result), Some(ty), "{body}");
                    found = true;
                }
                InstKind::ReverseBytes { group, .. } => {
                    assert_eq!(block.function.value_type(result), Some(ty), "{body}");
                    let expected = match word & 0x1c00 {
                        0x0400 => 2,
                        0x0800 => 4,
                        _ => 8,
                    };
                    assert_eq!(group, expected, "{body}");
                    found = true;
                }
                _ => {}
            }
        }
        assert!(found, "no count/reverse operation in {body}");
        // The W form truncates the source and zero-extends the destination; the X form is one
        // I64 operation end to end.
        assert_eq!(body.contains("trunc"), ty == Type::I32, "{body}");
        assert_eq!(body.contains("zext"), ty == Type::I32, "{body}");
    }

    // XZR as the destination keeps the operation and discards the result.
    let block = lift_words(&[clz(31, 1, true), rbit(31, 1, false), exit_branch()]);
    let body = block.function.to_text();
    assert!(body.contains("clz"), "{body}");
    assert!(body.contains("rbit"), "{body}");
    assert!(!body.contains("set-state x31"), "{body}");
}

#[test]
fn lift_high_multiply_shapes() {
    for signed in [false, true] {
        let (expected_op, mnemonic) = if signed {
            (BinOp::SMulHigh, "smulh")
        } else {
            (BinOp::UMulHigh, "umulh")
        };
        // SMULH/UMULH exist only in the 64-bit form; the 0x1B00_7C00 encodings that look like
        // a W high multiply are the SMADDL/SMSUBL long-multiply aliases and decode as MADD.
        let block = lift_words(&[mul_high(0, 1, 2, signed, true), exit_branch()]);
        block.function.verify().unwrap();
        let body = block.function.to_text();
        assert!(body.contains(mnemonic), "{mnemonic} missing: {body}");
        let mut found = false;
        for inst_id in block.function.insts(block.header).unwrap() {
            let inst = block.function.inst(*inst_id).unwrap();
            if let InstKind::Binary { op, .. } = inst.kind() {
                assert_eq!(op, expected_op, "{body}");
                let result = inst.result().unwrap();
                assert_eq!(block.function.value_type(result), Some(Type::I64), "{body}");
                found = true;
            }
        }
        assert!(found, "no high multiply in {body}");
    }

    // XZR discards the high word but the operation still happens.
    let block = lift_words(&[mul_high(31, 1, 2, true, true), exit_branch()]);
    let body = block.function.to_text();
    assert!(body.contains("smulh"), "{body}");
    assert!(!body.contains("set-state x31"), "{body}");
}

#[test]
fn lift_mrs_tpidr_el0_shape() {
    let block = lift_words(&[mrs_tpidr_el0(3), exit_branch()]);
    block.function.verify().unwrap();
    let body = block.function.to_text();
    assert!(body.contains("get-state tpidr_el0"), "{body}");
    assert!(writes_key(&body, "x3"), "{body}");
    let reads = block
        .function
        .blocks()
        .iter()
        .flat_map(|block| block.insts())
        .filter(|inst| {
            matches!(
                block.function.inst(**inst).map(|inst| inst.kind()),
                Some(InstKind::GetState {
                    key: StateKey::TpidrEl0
                })
            )
        })
        .count();
    assert_eq!(reads, 1, "{body}");
    for inst_id in block.function.insts(block.header).unwrap() {
        let inst = block.function.inst(*inst_id).unwrap();
        if let InstKind::GetState { key } = inst.kind() {
            assert_eq!(key, StateKey::TpidrEl0);
            assert_eq!(
                block.function.value_type(inst.result().unwrap()),
                Some(Type::I64),
                "{body}"
            );
        }
    }

    // MRS XZR, TPIDR_EL0 discards the value without writing x31.
    let block = lift_words(&[mrs_tpidr_el0(31), exit_branch()]);
    let body = block.function.to_text();
    assert!(!body.contains("set-state x31"), "{body}");
}

/// A TLS-style region that reads TPIDR_EL0 and loads through it on generated code.
#[test]
fn lifted_tls_mrs_runs_on_the_backend() {
    use rox_t2::backend::{BackendConfig, CompiledRunner, compile_function};

    let words = vec![
        mrs_tpidr_el0(0),
        addsub_imm(0, 0, 8, false, false, false, true),
        ldst_unsigned(1, 0, 8, 0, true, false, true),
        addsub_reg(2, 1, 0, 0, 0, false, false, true),
        exit_branch(),
    ];
    let source = code_memory(&words);
    let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default()).unwrap();
    let config = BackendConfig::from_lifted_region(&region);
    let compiled = compile_function(&region.function, &config).unwrap();
    let runner = CompiledRunner::new(&compiled).unwrap();

    for seed in 1..=4 {
        let mut expected_mem = source.clone();
        let mut expected_state = initial_state(seed);
        expected_state.tpidr_el0 = DATA;
        let expected_pc = run_ir(&region, &mut expected_state, &mut expected_mem).unwrap();

        let mut actual_mem = source.clone();
        let mut actual_state = initial_state(seed);
        actual_state.tpidr_el0 = DATA;
        let exit = runner.run(&mut actual_state, &mut actual_mem.bytes);

        let context = format!("seed {seed} exit {exit:?}");
        assert_same_state(
            &expected_state,
            &actual_state,
            expected_pc,
            actual_state.pc,
            &context,
        );
        assert_same_memory(&expected_mem, &actual_mem, &context);
        assert_eq!(actual_state.tpidr_el0, DATA, "{context}");
    }
}

/// The generated stack-slot code for a lifted divide agrees with the IR evaluator, which the
/// differential suite already cross-checks against rox-interp. This keeps lifter-to-backend
/// divide regressions inside cargo test rather than only in the e2e sweep.
#[test]
fn lifted_divide_runs_on_the_backend() {
    use rox_t2::backend::{BackendConfig, CompiledRunner, compile_function};

    let cases = [
        // SDIV X: -6 / 3.
        vec![
            movn(1, 5, 0, true),
            movz(2, 3, 0, true),
            divide(0, 1, 2, true, true),
            exit_branch(),
        ],
        // SDIVW: INT32_MIN / -1 -> INT32_MIN, zero-extended into x0 by the W-form write.
        vec![
            movz(4, 0, 0, false),
            movk(4, 0x8000, 16, false),
            movn(5, 0, 0, false),
            divide(0, 4, 5, true, false),
            exit_branch(),
        ],
        // UDIV X by zero -> 0 with no trap.
        vec![
            movn(1, 0, 0, true),
            movz(2, 0, 0, true),
            divide(0, 1, 2, false, true),
            exit_branch(),
        ],
        // UDIVW with all-ones / 7.
        vec![
            movn(1, 0, 0, false),
            movz(2, 7, 0, false),
            divide(0, 1, 2, false, false),
            exit_branch(),
        ],
    ];

    for words in cases {
        let source = code_memory(&words);
        let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
            .unwrap_or_else(|error| {
                panic!(
                    "lift failed: {error}
words {words:08x?}"
                )
            });
        let config = BackendConfig::from_lifted_region(&region);
        let compiled = compile_function(&region.function, &config).unwrap_or_else(|error| {
            panic!(
                "compile failed: {error}
{}",
                region.function.to_text()
            )
        });
        let runner = CompiledRunner::new(&compiled).unwrap();

        for seed in 1..=4 {
            let mut expected_mem = source.clone();
            let mut expected_state = initial_state(seed);
            let expected_pc = run_ir(&region, &mut expected_state, &mut expected_mem).unwrap();

            let mut actual_mem = source.clone();
            let mut actual_state = initial_state(seed);
            let exit = runner.run(&mut actual_state, &mut actual_mem.bytes);

            let context = format!("seed {seed} words {words:08x?} exit {exit:?}");
            assert_same_state(
                &expected_state,
                &actual_state,
                expected_pc,
                actual_state.pc,
                &context,
            );
            assert_same_memory(&expected_mem, &actual_mem, &context);
        }
    }
}

#[test]
fn call_then_return_dispatch_matches_interp() {
    // 0x1000: bl 0x1008
    // 0x1004: b 0x2000        (the continuation after the callee returns; 0x2000 is unallocated)
    // 0x1008: add x0, x0, #1
    // 0x100c: ret
    let mut words = vec![NOP; 4];
    words[0] = bl(0x8);
    words[1] = b(0x2000 - (CODE + 4) as i64);
    words[2] = addsub_imm(0, 0, 1, false, false, false, true);
    words[3] = ret(30);
    for seed in 1..8 {
        differential_dispatch(&words, seed, 0x2000, 16).unwrap();
    }
}

#[test]
fn nested_call_dispatch_matches_interp() {
    // 0x1000: bl 0x1018
    // 0x1004: add x0, x0, #1
    // 0x1008: add x1, x1, #2
    // 0x100c: b 0x2000        (observed exit)
    // 0x1010: nop
    // 0x1014: nop
    // 0x1018: mov x9, x30
    // 0x101c: bl 0x1034
    // 0x1020: mov x30, x9
    // 0x1024: add x3, x3, #4
    // 0x1028: ret
    // 0x102c: nop
    // 0x1030: nop
    // 0x1034: add x4, x4, #5
    // 0x1038: ret
    let mut words = vec![NOP; 16];
    words[0] = bl(0x18);
    words[1] = addsub_imm(0, 0, 1, false, false, false, true);
    words[2] = addsub_imm(1, 1, 2, false, false, false, true);
    words[3] = b(0x2000 - (CODE + 0x0c) as i64);
    words[6] = logical_reg(9, 31, 30, 0, 0, 1, true);
    words[7] = bl(0x18);
    words[8] = logical_reg(30, 31, 9, 0, 0, 1, true);
    words[9] = addsub_imm(3, 3, 4, false, false, false, true);
    words[10] = ret(30);
    words[13] = addsub_imm(4, 4, 5, false, false, false, true);
    words[14] = ret(30);
    for seed in 1..8 {
        differential_dispatch(&words, seed, 0x2000, 24).unwrap();
    }
}

#[test]
fn indirect_call_dispatch_matches_interp() {
    // 0x1000: adr x9, 0x1010
    // 0x1004: blr x9
    // 0x1008: b 0x2000
    // 0x1010: add x0, x0, #7
    // 0x1014: ret
    let mut words = vec![NOP; 6];
    words[0] = adr(9, 0x10);
    words[1] = blr(9);
    words[2] = b(0x2000 - (CODE + 8) as i64);
    words[4] = addsub_imm(0, 0, 7, false, false, false, true);
    words[5] = ret(30);
    for seed in 1..8 {
        differential_dispatch(&words, seed, 0x2000, 16).unwrap();
    }
}

#[test]
fn state_map_values_track_writes() {
    // A general-register write is committed with SetState, so the exit map names the whole live
    // set at its architectural home and the write itself is the SSA value feeding the SetState.
    // (Only V registers inside loops are committed lazily.)
    let block = lift_words(&[movz(0, 7, 0, true), exit_branch()]);
    let term = block.function.terminator(block.header).unwrap();
    let map = block.function.state_map(term.state_map()).unwrap();
    assert_eq!(map.entries().len(), block.function.live_out().len());
    let x0 = map.get(rox_ir::StateKey::Reg(0)).expect("x0 entry");
    assert_eq!(x0.location, StateLocation::Home, "x0 should read CpuState");
    let mut committed = None;
    for inst_id in block.function.insts(block.header).unwrap() {
        let inst = block.function.inst(*inst_id).unwrap();
        if let InstKind::SetState {
            key: rox_ir::StateKey::Reg(0),
            value,
        } = inst.kind()
        {
            committed = Some(value);
        }
    }
    let committed = committed.expect("x0 write");
    assert_eq!(
        block.function.value_type(committed),
        Some(rox_ir::Type::I64)
    );
    assert!(
        block.function.constant_value(committed).is_some(),
        "x0 should be the MOVZ constant"
    );

    // A recovery map still names live values as SSA values, including one written earlier in the
    // block, so a fault can describe the state before the access.
    let block = lift_words(&[
        movz(0, 7, 0, true),
        ldst_unsigned(1, 20, 8, 0, true, false, true),
        exit_branch(),
    ]);
    let mut found = false;
    for inst_id in block.function.insts(block.header).unwrap() {
        let inst = block.function.inst(*inst_id).unwrap();
        if let Some(attrs) = inst.kind().memory_attrs() {
            let map = block.function.recovery_map(attrs.recovery).unwrap();
            let entry = map
                .entries()
                .iter()
                .find(|entry| entry.key == rox_ir::StateKey::Reg(0))
                .expect("x0 recovery entry");
            let StateLocation::Value(value) = entry.location else {
                panic!("the committed x0 should be an SSA value in the recovery map: {map:?}");
            };
            assert_eq!(block.function.value_type(value), Some(rox_ir::Type::I64));
            found = true;
        }
    }
    assert!(found, "no memory operation in {}", block.function.to_text());
}

// ---------------------------------------------------------------------------
// System registers and cache maintenance
// ---------------------------------------------------------------------------

/// The instruction kinds of one lifted block, in program order.
fn block_insts(block: &rox_t2::lifter::LiftedRegion) -> Vec<InstKind> {
    block
        .function
        .insts(block.header)
        .expect("header has instructions")
        .iter()
        .map(|id| block.function.inst(*id).expect("instruction").kind())
        .collect()
}

/// The defining kind of one value in a lifted block.
fn kind_of(block: &rox_t2::lifter::LiftedRegion, value: rox_ir::ValueId) -> InstKind {
    let inst = block
        .function
        .def_inst(value)
        .expect("value has a defining instruction");
    block.function.inst(inst).expect("instruction").kind()
}

#[test]
fn identification_registers_lift_to_ir_constants() {
    // The encoder in common/mod.rs must agree with the encoding each register has in real code:
    // the words below are what aarch64-linux-gnu-gcc emits (MRS Xt, DCZID_EL0 is 0xd53b00e0,
    // MRS Xt, ID_AA64ISAR0_EL1 is 0xd5380600, and so on).
    for (reg, word, value) in identification_constants() {
        assert_eq!(mrs(0, reg), word, "encoder disagrees for {reg:?}");
        let block = lift_words(&[word, exit_branch()]);
        block.function.verify().unwrap();
        check_state_maps(&block);
        check_pruned_params(&block);
        let insts = block_insts(&block);
        let InstKind::Constant(constant) = insts[0] else {
            panic!("{reg:?} should lower to a constant, got {:?}", insts[0]);
        };
        assert_eq!(
            constant,
            rox_ir::Constant::Int(u128::from(value)),
            "{reg:?} at {word:#010x}"
        );
        let text = block.function.to_text();
        let expected = format!("const 0x{value:x}");
        assert!(
            text.contains(&expected),
            "{reg:?} should lift to {expected}: {text}"
        );
        // The value is committed to the architectural home like any other GPR write, and the
        // region reads no memory and no other guest state.
        assert!(writes_key(&text, "x0"), "{text}");
        assert!(!text.contains("store"), "{text}");
        assert!(!text.contains("load"), "{text}");
        assert!(!text.contains("get-state"), "{text}");
    }
}

#[test]
fn an_identification_read_to_xzr_writes_nothing() {
    let text = text(&[mrs(31, rox_a64::SysReg::MIDR_EL1), exit_branch()]);
    assert!(text.contains("const 0x410fd0c0"), "{text}");
    assert!(!text.contains("set-state x31"), "{text}");
}

#[test]
fn mrs_loads_and_stores_share_one_region() {
    // MRS x0, CTR_EL0; STR x0, [x20]; LDR x1, [x20]; MRS x2, DCZID_EL0; STR x2, [x20, #8]
    let words = [
        mrs(0, rox_a64::SysReg::CTR_EL0),
        ldst_unsigned(0, 20, 8, 0, false, false, true),
        ldst_unsigned(1, 20, 8, 0, true, false, true),
        mrs(2, rox_a64::SysReg::DCZID_EL0),
        ldst_unsigned(2, 20, 8, 8, false, false, true),
        exit_branch(),
    ];
    let block = lift_words(&words);
    block.function.verify().unwrap();
    check_state_maps(&block);
    let insts = block_insts(&block);
    assert!(
        matches!(
            insts[0],
            InstKind::Constant(rox_ir::Constant::Int(0x8444_c004))
        ),
        "{}",
        block.function.to_text()
    );
    assert!(
        insts
            .iter()
            .any(|kind| matches!(kind, InstKind::Constant(rox_ir::Constant::Int(0x4)))),
        "{}",
        block.function.to_text()
    );
    let stores = insts
        .iter()
        .filter(|kind| matches!(kind, InstKind::Store { .. }))
        .count();
    let loads = insts
        .iter()
        .filter(|kind| matches!(kind, InstKind::Load { .. }))
        .count();
    assert_eq!((loads, stores), (1, 2), "{}", block.function.to_text());
    // Every memory operation still carries its own recovery map at its own instruction address.
    let mut guest_pcs = Vec::new();
    for kind in &insts {
        if let Some(attrs) = kind.memory_attrs() {
            let map = block
                .function
                .recovery_map(attrs.recovery)
                .expect("recovery map");
            guest_pcs.push(map.guest_pc);
        }
    }
    assert_eq!(
        guest_pcs,
        vec![CODE + 4, CODE + 8, CODE + 16],
        "recovery maps should name each access's own instruction"
    );
}

#[test]
fn only_representable_system_registers_are_lifted() {
    // Mutable EL1 control registers, FP state, the typed flag registers, a thread pointer with a
    // different architectural definition and the non-constant counters all stay in T0.
    let refused = [
        rox_a64::SysReg::SCTLR_EL1,
        rox_a64::SysReg::TTBR0_EL1,
        rox_a64::SysReg::TCR_EL1,
        rox_a64::SysReg::FPCR,
        rox_a64::SysReg::FPSR,
        rox_a64::SysReg::NZCV,
        rox_a64::SysReg::DAIF,
        rox_a64::SysReg::TPIDRRO_EL0,
        rox_a64::SysReg::CNTVCT_EL0,
        rox_a64::SysReg::CNTPCT_EL0,
        rox_a64::SysReg::MPIDR_EL1,
        rox_a64::SysReg::CURRENT_EL,
        rox_a64::SysReg::SPSEL,
    ];
    for reg in refused {
        let word = mrs(0, reg);
        let mem = code_memory(&[word]);
        match lift_block(&mem, CODE, Persona::BASELINE) {
            Err(LiftError::Unsupported { detail, .. }) => assert_eq!(detail, "mrs", "{reg:?}"),
            other => panic!("{reg:?} ({word:#010x}) should stay unsupported, got {other:?}"),
        }
    }
    // The table in the lifter is the single source of truth for what is lifted.
    for (reg, _, value) in identification_constants() {
        assert_eq!(
            rox_t2::lifter::system_register_constant(reg),
            Some(value),
            "{reg:?}"
        );
    }
    assert_eq!(
        rox_t2::lifter::system_register_constant(rox_a64::SysReg::SCTLR_EL1),
        None
    );
    assert_eq!(
        rox_t2::lifter::system_register_constant(rox_a64::SysReg::TPIDR_EL0),
        None
    );
}

#[test]
fn dc_zva_lowers_to_four_16_byte_zero_stores() {
    let block = lift_words(&[movz(2, 0x8000, 0, true), dc_zva(2), exit_branch()]);
    block.function.verify().unwrap();
    check_state_maps(&block);
    let insts = block_insts(&block);
    let mut stores = Vec::new();
    for kind in &insts {
        if let InstKind::Store { addr, value, mem } = kind {
            stores.push((*addr, *value, *mem));
        }
    }
    assert_eq!(stores.len(), 4, "{}", block.function.to_text());
    let base = stores[0].0;
    // The first store address is X[Rt] aligned down to the 64-byte block.
    let InstKind::Binary { op, lhs, rhs } = kind_of(&block, base) else {
        panic!("the block base should be an and");
    };
    assert_eq!(op, BinOp::And);
    assert_eq!(
        block.function.constant_value(lhs),
        Some(rox_ir::Constant::Int(0x8000)),
        "the block base masks X[Rt] itself"
    );
    assert_eq!(
        block.function.constant_value(rhs),
        Some(rox_ir::Constant::Int(u128::from(!63u64)))
    );
    let mut recoveries = Vec::new();
    for (index, (addr, value, mem)) in stores.iter().enumerate() {
        assert_eq!(mem.size, 16, "each chunk is 16 bytes");
        assert_eq!(mem.alias, rox_ir::AliasClass::GuestMemory);
        assert_eq!(mem.order, rox_ir::MemoryOrder::Relaxed);
        assert_eq!(block.function.value_type(*value), Some(Type::I128));
        assert_eq!(
            block.function.constant_value(*value),
            Some(rox_ir::Constant::Int(0))
        );
        let map = block
            .function
            .recovery_map(mem.recovery)
            .expect("recovery map");
        assert_eq!(map.guest_pc, CODE + 4, "the DC ZVA's own address");
        assert!(!recoveries.contains(&mem.recovery), "one map per store");
        recoveries.push(mem.recovery);
        if index > 0 {
            // Addresses are X[Rt] + 16 * index, computed without re-reading the register.
            let kind = kind_of(&block, *addr);
            let InstKind::Binary { op, lhs, rhs } = kind else {
                panic!("store {index} address should be an add, got {kind:?}");
            };
            assert_eq!(op, BinOp::Add);
            assert_eq!(lhs, base);
            assert_eq!(
                block.function.constant_value(rhs),
                Some(rox_ir::Constant::Int(u128::from(16 * index as u64)))
            );
        }
    }
}

#[test]
fn dc_zva_of_xzr_uses_address_zero() {
    let block = lift_words(&[dc_zva(31), exit_branch()]);
    block.function.verify().unwrap();
    check_state_maps(&block);
    let insts = block_insts(&block);
    let mut addresses = Vec::new();
    for kind in &insts {
        if let InstKind::Store { addr, .. } = kind {
            addresses.push(*addr);
        }
    }
    assert_eq!(addresses.len(), 4);
    let InstKind::Binary { op, lhs, .. } = kind_of(&block, addresses[0]) else {
        panic!("the block base should be an and");
    };
    assert_eq!(op, BinOp::And);
    assert_eq!(
        block.function.constant_value(lhs),
        Some(rox_ir::Constant::Int(0)),
        "XZR reads as zero"
    );
    assert!(
        !block.function.to_text().contains("get-state"),
        "{}",
        block.function.to_text()
    );
}

#[test]
fn cache_maintenance_noops_retire_without_memory_traffic() {
    let block = lift_words(&[movz(2, 0x8000, 0, true), ic_ivau(2), exit_branch()]);
    block.function.verify().unwrap();
    check_state_maps(&block);
    let text = block.function.to_text();
    assert!(!text.contains("store"), "{text}");
    assert!(!text.contains("load"), "{text}");
    assert!(!text.contains("get-state"), "{text}");
    // A no-op still retires, so the region ends at the out-of-region branch after it.
    assert_eq!(block.exits.len(), 1);
    // exit_branch() is a B at 0x1008, so its target is 0x1408.
    assert_eq!(block.exits[0].pc, Some(CODE + 0x408));
    assert_eq!(block.exits[0].kind, ExitKind::Branch);
}

/// Whether the lifted text writes guest key `key` (a prefix such as `x` matches any register):
/// a SetState, or a lazily committed value in an exit state map.
fn writes_key(text: &str, key: &str) -> bool {
    text.contains(&format!("set-state {key}"))
        || text.match_indices(&format!(" {key}")).any(|(at, matched)| {
            let rest = &text[at + matched.len()..];
            let rest = rest.trim_start_matches(|c: char| c.is_ascii_digit());
            rest.starts_with("=%v")
        })
}
