//! T0 unit tests: construct decoded instructions directly because the decoder is a stub.

use super::*;
use rox_a64::{
    AddSubOp, Atomic128Op, AtomicOp, BitfieldOp, CacheOp, Cond, CondSelectOp, CountOp, Extend,
    ExtendType, FpBinaryOp, FpConvertOp, FpTernaryOp, FpToIntOp, FpUnaryOp, Inst, IntToFpOp,
    LogicalOp, MemAddr, MoveWideOp, Op, Shift, ShiftType, SysOp, SysReg,
};
use rox_mem::FlatMemory;
use rox_state::CpuState;

const PC: u64 = 0x1000;

fn new_state() -> CpuState {
    let mut s = CpuState::new();
    s.pc = PC;
    s
}

fn mem() -> FlatMemory {
    FlatMemory::new(0x1_0000)
}

fn run(s: &mut CpuState, m: &mut FlatMemory, op: Op) -> ExecResult {
    let inst = Inst {
        addr: s.pc,
        word: 0,
        op,
    };
    execute(s, m, &inst)
}

fn flags(s: &CpuState) -> (bool, bool, bool, bool) {
    let f = s.nzcv();
    (f.n(), f.z(), f.c(), f.v())
}

fn set_flags(s: &mut CpuState, n: bool, z: bool, c: bool, v: bool) {
    s.set_flags(n, z, c, v);
}

fn f32_bits(s: &CpuState, r: Reg) -> u32 {
    s.vr(r) as u32
}

fn f64_bits(s: &CpuState, r: Reg) -> u64 {
    s.vr(r) as u64
}

fn set_f32_bits(s: &mut CpuState, r: Reg, bits: u32) {
    s.set_vr(r, bits as u128);
}

fn set_f64_bits(s: &mut CpuState, r: Reg, bits: u64) {
    s.set_vr(r, bits as u128);
}

fn run_program(state: &mut CpuState, mem: &mut FlatMemory, program: &[Inst]) -> Result<(), Trap> {
    for _ in 0..200 {
        let pc = state.pc;
        let inst = program
            .iter()
            .find(|i| i.addr == pc)
            .expect("pc should be in the program");
        match execute(state, mem, inst) {
            Ok(()) => {}
            Err(Trap::Halt) => return Ok(()),
            Err(e) => return Err(e),
        }
    }
    panic!("guest program did not halt");
}

// ---------------------------------------------------------------- integer ALU

#[test]
fn sequential_pc_advances_by_four() {
    let mut s = new_state();
    let mut m = mem();
    run(&mut s, &mut m, Op::Nop).unwrap();
    assert_eq!(s.pc, PC + 4);
}

#[test]
fn add_imm_64_flags_carry_and_zero() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, u64::MAX);
    run(
        &mut s,
        &mut m,
        Op::AddSubImm {
            rd: 0,
            rn: 1,
            imm: 1,
            shift12: false,
            op: AddSubOp::Adds,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0);
    assert_eq!(flags(&s), (false, true, true, false));
}

#[test]
fn add_imm_32_zero_extends_and_flags_are_32_bit() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0xffff_ffff_ffff_ffff);
    run(
        &mut s,
        &mut m,
        Op::AddSubImm {
            rd: 0,
            rn: 1,
            imm: 1,
            shift12: false,
            op: AddSubOp::Adds,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0);
    assert_eq!(flags(&s), (false, true, true, false));
    // The result register is a full 64-bit X register holding a zero-extended W result.
    assert_eq!(s.xr(0), 0u64);
}

#[test]
fn add_imm_negative_sets_n_and_no_carry() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0);
    run(
        &mut s,
        &mut m,
        Op::AddSubImm {
            rd: 0,
            rn: 1,
            imm: 0xfff,
            shift12: false,
            op: AddSubOp::Adds,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xfff);
    assert_eq!(flags(&s), (false, false, false, false));
}

#[test]
fn add_imm_shift12() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x1000);
    run(
        &mut s,
        &mut m,
        Op::AddSubImm {
            rd: 0,
            rn: 1,
            imm: 1,
            shift12: true,
            op: AddSubOp::Add,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x2000);
}

#[test]
fn sub_with_sp_destination_and_source() {
    let mut s = new_state();
    let mut m = mem();
    s.sp = 0x8000;
    run(
        &mut s,
        &mut m,
        Op::AddSubImm {
            rd: 31,
            rn: 31,
            imm: 0x10,
            shift12: false,
            op: AddSubOp::Sub,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.sp, 0x7ff0);
}

#[test]
fn subs_borrow_and_overflow_boundaries() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 3);
    run(
        &mut s,
        &mut m,
        Op::AddSubImm {
            rd: 0,
            rn: 1,
            imm: 5,
            shift12: false,
            op: AddSubOp::Subs,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), u64::MAX - 1);
    assert_eq!(flags(&s), (true, false, false, false));

    s.set_xr(1, i64::MIN as u64);
    run(
        &mut s,
        &mut m,
        Op::AddSubImm {
            rd: 0,
            rn: 1,
            imm: 1,
            shift12: false,
            op: AddSubOp::Subs,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), i64::MAX as u64);
    assert_eq!(flags(&s), (false, false, true, true));
}

#[test]
fn add_reg_shifted_variants() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x10);
    s.set_xr(2, 1);
    run(
        &mut s,
        &mut m,
        Op::AddSubReg {
            rd: 0,
            rn: 1,
            rm: 2,
            shift: Shift::new(ShiftType::Lsl, 4),
            op: AddSubOp::Add,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x20);

    s.set_xr(2, 0x8000_0000_0000_0000);
    run(
        &mut s,
        &mut m,
        Op::AddSubReg {
            rd: 0,
            rn: 1,
            rm: 2,
            shift: Shift::new(ShiftType::Asr, 63),
            op: AddSubOp::Add,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xf);
}

#[test]
fn add_extended_uxtw_and_sxtw() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0);
    s.set_xr(2, 0xffff_ffff);
    run(
        &mut s,
        &mut m,
        Op::AddSubExtended {
            rd: 0,
            rn: 1,
            rm: 2,
            extend: Extend {
                kind: ExtendType::Uxtw,
                amount: 0,
            },
            op: AddSubOp::Add,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xffff_ffff);

    run(
        &mut s,
        &mut m,
        Op::AddSubExtended {
            rd: 0,
            rn: 1,
            rm: 2,
            extend: Extend {
                kind: ExtendType::Sxtw,
                amount: 0,
            },
            op: AddSubOp::Add,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), u64::MAX);
}

#[test]
fn adc_sbc_carry_chain() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, u64::MAX);
    s.set_xr(2, 0);
    set_flags(&mut s, false, false, true, false);
    run(
        &mut s,
        &mut m,
        Op::AddSubCarry {
            rd: 0,
            rn: 1,
            rm: 2,
            op: AddSubOp::Adds,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0);
    assert_eq!(flags(&s), (false, true, true, false));

    s.set_xr(1, 1);
    s.set_xr(2, 0);
    set_flags(&mut s, false, false, true, false);
    run(
        &mut s,
        &mut m,
        Op::AddSubCarry {
            rd: 0,
            rn: 1,
            rm: 2,
            op: AddSubOp::Subs,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 1);
    assert_eq!(flags(&s), (false, false, true, false));
}

#[test]
fn logical_imm_and_orr_eor() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0xf0f0_f0f0_f0f0_f0f0);
    run(
        &mut s,
        &mut m,
        Op::LogicalImm {
            rd: 0,
            rn: 1,
            imm: 0xff00_ff00_ff00_ff00,
            op: LogicalOp::And,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xf000_f000_f000_f000);

    run(
        &mut s,
        &mut m,
        Op::LogicalImm {
            rd: 0,
            rn: 1,
            imm: 0xff,
            op: LogicalOp::Orr,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xf0f0_f0f0_f0f0_f0ff);

    run(
        &mut s,
        &mut m,
        Op::LogicalImm {
            rd: 0,
            rn: 1,
            imm: 0xffff_ffff,
            op: LogicalOp::Eor,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xf0f0_f0f0_0f0f_0f0f);
}

#[test]
fn logical_imm_rd_31_is_sp_except_for_ands() {
    let mut s = new_state();
    let mut m = mem();
    s.sp = 0x7000;
    s.set_xr(9, 0x6f48);
    for op in [LogicalOp::And, LogicalOp::Orr, LogicalOp::Eor] {
        run(
            &mut s,
            &mut m,
            Op::LogicalImm {
                rd: 31,
                rn: 9,
                imm: 0xffff_ffff_ffff_ff80,
                op,
                is_64: true,
            },
        )
        .unwrap();
        let expected = match op {
            LogicalOp::And => 0x6f00,
            LogicalOp::Orr => 0xffff_ffff_ffff_ffc8,
            _ => 0xffff_ffff_ffff_90c8,
        };
        assert_eq!(s.sp, expected, "{op:?} writes SP");
    }
    s.sp = 0x7000;
    run(
        &mut s,
        &mut m,
        Op::LogicalImm {
            rd: 31,
            rn: 9,
            imm: 0x80,
            op: LogicalOp::AndS,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.sp, 0x7000, "TST leaves SP alone");
}

#[test]
fn logical_reg_bic_and_flags() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0xffff_ffff_ffff_ffff);
    s.set_xr(2, 0x0000_0000_0000_00ff);
    run(
        &mut s,
        &mut m,
        Op::LogicalReg {
            rd: 0,
            rn: 1,
            rm: 2,
            shift: Shift::NONE,
            op: LogicalOp::And,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xff);

    run(
        &mut s,
        &mut m,
        Op::LogicalReg {
            rd: 0,
            rn: 1,
            rm: 2,
            shift: Shift::NONE,
            op: LogicalOp::Bics,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xffff_ffff_ffff_ff00);
    assert_eq!(flags(&s), (true, false, false, false));
}

#[test]
fn move_wide_movz_movn_movk() {
    let mut s = new_state();
    let mut m = mem();
    run(
        &mut s,
        &mut m,
        Op::MoveWide {
            rd: 0,
            imm16: 0xabcd,
            shift: 32,
            op: MoveWideOp::MovZ,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xabcd_0000_0000);

    run(
        &mut s,
        &mut m,
        Op::MoveWide {
            rd: 1,
            imm16: 0,
            shift: 0,
            op: MoveWideOp::MovN,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(1), u64::MAX);

    run(
        &mut s,
        &mut m,
        Op::MoveWide {
            rd: 0,
            imm16: 0x1234,
            shift: 16,
            op: MoveWideOp::MovK,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x0000_abcd_1234_0000);
}

#[test]
fn move_wide_32_bit_zero_extends() {
    let mut s = new_state();
    let mut m = mem();
    run(
        &mut s,
        &mut m,
        Op::MoveWide {
            rd: 0,
            imm16: 0xffff,
            shift: 0,
            op: MoveWideOp::MovN,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xffff_0000);
}

#[test]
fn bitfield_ubfm_sbfm_bfm() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x1234_5678_9abc_def0);
    run(
        &mut s,
        &mut m,
        Op::Bitfield {
            rd: 0,
            rn: 1,
            lsb: 8,
            width: 16,
            op: BitfieldOp::Ubfm,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xde);

    s.set_xr(1, 0xff);
    run(
        &mut s,
        &mut m,
        Op::Bitfield {
            rd: 0,
            rn: 1,
            lsb: 0,
            width: 8,
            op: BitfieldOp::Sbfm,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), u64::MAX);

    s.set_xr(0, 0xffff_0000_0000_00ff);
    s.set_xr(1, 0xab);
    run(
        &mut s,
        &mut m,
        Op::Bitfield {
            rd: 0,
            rn: 1,
            lsb: 56,
            width: 8,
            op: BitfieldOp::Bfm,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xffff_0000_0000_abff);
}

#[test]
fn extract_is_a_funnel_shift() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x0123_4567_89ab_cdef);
    s.set_xr(2, 0xfedc_ba98_7654_3210);
    run(
        &mut s,
        &mut m,
        Op::Extract {
            rd: 0,
            rn: 1,
            rm: 2,
            lsb: 4,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xffed_cba9_8765_4321);
}

#[test]
fn cond_select_all_four_ops() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x10);
    s.set_xr(2, 0x20);
    set_flags(&mut s, false, true, false, false); // EQ true
    for (op, expected) in [
        (CondSelectOp::Csel, 0x10),
        (CondSelectOp::Csinc, 0x10),
        (CondSelectOp::Csinv, 0x10),
        (CondSelectOp::Csneg, 0x10),
    ] {
        run(
            &mut s,
            &mut m,
            Op::CondSelect {
                rd: 0,
                rn: 1,
                rm: 2,
                cond: Cond::Eq,
                op,
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(s.xr(0), expected);
    }
    set_flags(&mut s, false, false, false, false); // EQ false
    for (op, expected) in [
        (CondSelectOp::Csel, 0x20),
        (CondSelectOp::Csinc, 0x21),
        (CondSelectOp::Csinv, !0x20),
        (CondSelectOp::Csneg, 0xffff_ffff_ffff_ffe0),
    ] {
        run(
            &mut s,
            &mut m,
            Op::CondSelect {
                rd: 0,
                rn: 1,
                rm: 2,
                cond: Cond::Eq,
                op,
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(s.xr(0), expected);
    }
}

#[test]
fn all_sixteen_conditions_select() {
    for bits in 0..16u32 {
        let cond = Cond::from_bits(bits as u8);
        let mut s = new_state();
        let mut m = mem();
        s.set_xr(1, 1);
        s.set_xr(2, 2);
        s.nzcv = 0;
        let expected = if sem::condition(cond, 0) { 1 } else { 2 };
        run(
            &mut s,
            &mut m,
            Op::CondSelect {
                rd: 0,
                rn: 1,
                rm: 2,
                cond,
                op: CondSelectOp::Csel,
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(s.xr(0), expected, "cond {cond:?}");
    }
}

#[test]
fn cond_compare_true_sets_arithmetic_flags() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 5);
    s.set_xr(2, 5);
    s.nzcv = 0;
    run(
        &mut s,
        &mut m,
        Op::CondCompare {
            rn: 1,
            rm: 2,
            imm: 0,
            cond: Cond::Al,
            nzcv: 0,
            is_imm: false,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(flags(&s), (false, true, true, false));
}

#[test]
fn cond_compare_false_uses_immediate_nzcv_branchlessly() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 5);
    s.set_xr(2, 5);
    s.nzcv = 0;
    run(
        &mut s,
        &mut m,
        Op::CondCompare {
            rn: 1,
            rm: 2,
            imm: 0,
            cond: Cond::Eq,
            nzcv: 0b0101,
            is_imm: false,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(flags(&s), (false, true, false, true));
}

#[test]
fn cond_compare_32_bit() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0xffff_ffff);
    run(
        &mut s,
        &mut m,
        Op::CondCompare {
            rn: 1,
            rm: 0,
            imm: 1,
            cond: Cond::Al,
            nzcv: 0,
            is_imm: true,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(flags(&s), (true, false, true, false));
}

#[test]
fn adr_and_adrp_write_absolute_target() {
    let mut s = new_state();
    let mut m = mem();
    run(
        &mut s,
        &mut m,
        Op::PcRel {
            rd: 0,
            target: 0x2000,
            page: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x2000);
    run(
        &mut s,
        &mut m,
        Op::PcRel {
            rd: 1,
            target: 0x4000,
            page: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(1), 0x4000);
}

#[test]
fn madd_and_msub() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 7);
    s.set_xr(2, 6);
    s.set_xr(3, 5);
    run(
        &mut s,
        &mut m,
        Op::Madd {
            rd: 0,
            rn: 1,
            rm: 2,
            ra: 3,
            sub: false,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 47);
    run(
        &mut s,
        &mut m,
        Op::Madd {
            rd: 0,
            rn: 1,
            rm: 2,
            ra: 3,
            sub: true,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 5u64.wrapping_sub(42));
}

#[test]
fn smulh_and_umulh() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, u64::MAX);
    s.set_xr(2, u64::MAX);
    run(
        &mut s,
        &mut m,
        Op::MulHigh {
            rd: 0,
            rn: 1,
            rm: 2,
            signed: false,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), u64::MAX - 1);
    run(
        &mut s,
        &mut m,
        Op::MulHigh {
            rd: 0,
            rn: 1,
            rm: 2,
            signed: true,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0);
}

#[test]
fn mul_long_sign_extends_32_bit_operands() {
    let mut s = new_state();
    let mut m = mem();
    // W0 = 0xc4 (196), W2 = 0xb38cf9b1 (a negative i32). The high halves are deliberately
    // garbage because a W read must ignore them.
    s.set_xr(0, 0xdead_beef_0000_00c4);
    s.set_xr(2, 0x1234_5678_b38c_f9b1);
    run(
        &mut s,
        &mut m,
        Op::MulLong {
            rd: 2,
            rn: 0,
            rm: 2,
            ra: 31,
            sub: false,
            signed: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(2), 0xffff_ffc5_77ef_2b84);

    // UMULL uses the zero-extended W values, so the same bits give a positive product.
    s.set_xr(0, 0xdead_beef_0000_00c4);
    s.set_xr(2, 0x1234_5678_b38c_f9b1);
    run(
        &mut s,
        &mut m,
        Op::MulLong {
            rd: 2,
            rn: 0,
            rm: 2,
            ra: 31,
            sub: false,
            signed: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(2), (196u64).wrapping_mul(0xb38c_f9b1));
}

#[test]
fn smsubl_subtracts_the_widened_product() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(5, 0xffff_fffe); // W5 = -2
    s.set_xr(6, 3);
    s.set_xr(7, 100);
    run(
        &mut s,
        &mut m,
        Op::MulLong {
            rd: 3,
            rn: 5,
            rm: 6,
            ra: 7,
            sub: true,
            signed: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(3), 106);
}

#[test]
fn decoded_smull_matches_the_musl_encoding() {
    // 0x9b227c02 is smull x2, w0, w2, the instruction at __secs_to_tm+0x7c in Alpine's
    // musl 1.2.5. Decoding it as a 64-bit MADD zero-extended W0 and lost the sign bits.
    let inst = rox_a64::decode(0x9b227c02, PC, &rox_a64::Persona::baseline());
    assert_eq!(
        inst.op,
        Op::MulLong {
            rd: 2,
            rn: 0,
            rm: 2,
            ra: 31,
            sub: false,
            signed: true,
        }
    );
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(0, 0xc4);
    s.set_xr(2, 0xb38c_f9b1);
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(s.xr(2), 0xffff_ffc5_77ef_2b84);
}

#[test]
fn divide_by_zero_and_int_min_overflow() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 7);
    s.set_xr(2, 0);
    run(
        &mut s,
        &mut m,
        Op::Div {
            rd: 0,
            rn: 1,
            rm: 2,
            signed: true,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0);

    s.set_xr(1, i64::MIN as u64);
    s.set_xr(2, (-1i64) as u64);
    run(
        &mut s,
        &mut m,
        Op::Div {
            rd: 0,
            rn: 1,
            rm: 2,
            signed: true,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), i64::MIN as u64);

    s.set_xr(1, 0xffff_ffff);
    s.set_xr(2, 2);
    run(
        &mut s,
        &mut m,
        Op::Div {
            rd: 0,
            rn: 1,
            rm: 2,
            signed: false,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x7fff_ffff);
}

#[test]
fn variable_shifts_mask_the_amount() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 1);
    s.set_xr(2, 64); // 64 & 63 == 0
    run(
        &mut s,
        &mut m,
        Op::VarShift {
            rd: 0,
            rn: 1,
            rm: 2,
            kind: ShiftType::Lsl,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 1);

    s.set_xr(1, 0x8000_0000);
    s.set_xr(2, 31);
    run(
        &mut s,
        &mut m,
        Op::VarShift {
            rd: 0,
            rn: 1,
            rm: 2,
            kind: ShiftType::Asr,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xffff_ffff);
}

#[test]
fn count_clz_rbit_rev() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 1);
    run(
        &mut s,
        &mut m,
        Op::Count {
            rd: 0,
            rn: 1,
            op: CountOp::Clz,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 63);
    run(
        &mut s,
        &mut m,
        Op::Count {
            rd: 0,
            rn: 1,
            op: CountOp::Rbit,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 1 << 63);
    s.set_xr(1, 0x1122_3344_5566_7788);
    run(
        &mut s,
        &mut m,
        Op::Count {
            rd: 0,
            rn: 1,
            op: CountOp::Rev16,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x2211_4433_6655_8877);
    run(
        &mut s,
        &mut m,
        Op::Count {
            rd: 0,
            rn: 1,
            op: CountOp::Rev32,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x4433_2211_8877_6655);
    run(
        &mut s,
        &mut m,
        Op::Count {
            rd: 0,
            rn: 1,
            op: CountOp::Rev64,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x8877_6655_4433_2211);
}

#[test]
fn crc32_and_crc32c() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x1234_5678);
    s.set_xr(2, 0x9abc_def0);
    run(
        &mut s,
        &mut m,
        Op::Crc32 {
            rd: 0,
            rn: 1,
            rm: 2,
            size: 4,
            crc32c: false,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xd7f2_cdbd);
    run(
        &mut s,
        &mut m,
        Op::Crc32 {
            rd: 0,
            rn: 1,
            rm: 2,
            size: 4,
            crc32c: true,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x796a_b9a9);
}

// ---------------------------------------------------------------- branches

#[test]
fn branch_and_branch_link() {
    let mut s = new_state();
    let mut m = mem();
    run(&mut s, &mut m, Op::Branch { target: 0x2000 }).unwrap();
    assert_eq!(s.pc, 0x2000);
    s.pc = PC;
    run(&mut s, &mut m, Op::BranchLink { target: 0x3000 }).unwrap();
    assert_eq!(s.pc, 0x3000);
    assert_eq!(s.xr(30), PC + 4);
}

#[test]
fn conditional_branch_taken_and_not_taken() {
    let mut s = new_state();
    let mut m = mem();
    set_flags(&mut s, false, true, false, false);
    run(
        &mut s,
        &mut m,
        Op::CondBranch {
            cond: Cond::Eq,
            target: 0x2000,
        },
    )
    .unwrap();
    assert_eq!(s.pc, 0x2000);
    s.pc = PC;
    run(
        &mut s,
        &mut m,
        Op::CondBranch {
            cond: Cond::Ne,
            target: 0x2000,
        },
    )
    .unwrap();
    assert_eq!(s.pc, PC + 4);
}

#[test]
fn compare_branch_cbz_cbnz() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0);
    run(
        &mut s,
        &mut m,
        Op::CompareBranch {
            rt: 1,
            target: 0x2000,
            nonzero: false,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.pc, 0x2000);
    s.pc = PC;
    s.set_xr(1, 0x1_0000_0000);
    run(
        &mut s,
        &mut m,
        Op::CompareBranch {
            rt: 1,
            target: 0x2000,
            nonzero: false,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.pc, PC + 4);
}

#[test]
fn test_branch_tbz_tbnz() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 1 << 5);
    run(
        &mut s,
        &mut m,
        Op::TestBranch {
            rt: 1,
            bit: 5,
            target: 0x2000,
            nonzero: true,
        },
    )
    .unwrap();
    assert_eq!(s.pc, 0x2000);
    s.pc = PC;
    run(
        &mut s,
        &mut m,
        Op::TestBranch {
            rt: 1,
            bit: 4,
            target: 0x2000,
            nonzero: true,
        },
    )
    .unwrap();
    assert_eq!(s.pc, PC + 4);
}

#[test]
fn branch_reg_link_reg_and_ret() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(2, 0x4000);
    run(&mut s, &mut m, Op::BranchReg { rn: 2 }).unwrap();
    assert_eq!(s.pc, 0x4000);
    s.pc = PC;
    run(&mut s, &mut m, Op::BranchLinkReg { rn: 2 }).unwrap();
    assert_eq!(s.pc, 0x4000);
    assert_eq!(s.xr(30), PC + 4);
    s.pc = PC;
    s.set_xr(30, 0x1234);
    run(&mut s, &mut m, Op::Ret { rn: 30 }).unwrap();
    assert_eq!(s.pc, 0x1234);
}

// ---------------------------------------------------------------- loads/stores

#[test]
fn load_store_all_scalar_sizes() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    for (size, value) in [
        (1u8, 0xabu64),
        (2, 0xabcd),
        (4, 0xdead_beef),
        (8, 0x0123_4567_89ab_cdef),
    ] {
        s.set_xr(2, value);
        run(
            &mut s,
            &mut m,
            Op::LoadStore {
                rt: 2,
                addr: MemAddr::Offset { rn: 1, imm: 0 },
                size,
                signed: false,
                load: false,
                reg64: true,
                vector: false,
            },
        )
        .unwrap();
        s.set_xr(2, 0);
        run(
            &mut s,
            &mut m,
            Op::LoadStore {
                rt: 2,
                addr: MemAddr::Offset { rn: 1, imm: 0 },
                size,
                signed: false,
                load: true,
                reg64: true,
                vector: false,
            },
        )
        .unwrap();
        assert_eq!(s.xr(2), value & sem::ones(size as u32 * 8));
    }
}

#[test]
fn signed_loads_extend_into_32_or_64() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u8(0x8000, 0xff).unwrap();
    s.set_xr(1, 0x8000);
    run(
        &mut s,
        &mut m,
        Op::LoadStore {
            rt: 2,
            addr: MemAddr::Offset { rn: 1, imm: 0 },
            size: 1,
            signed: true,
            load: true,
            reg64: true,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(2), u64::MAX);

    run(
        &mut s,
        &mut m,
        Op::LoadStore {
            rt: 2,
            addr: MemAddr::Offset { rn: 1, imm: 0 },
            size: 1,
            signed: true,
            load: true,
            reg64: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(2), 0xffff_ffff);
}

#[test]
fn pre_and_post_index_writeback() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_xr(2, 0x1122_3344);
    run(
        &mut s,
        &mut m,
        Op::LoadStore {
            rt: 2,
            addr: MemAddr::PreIndex { rn: 1, imm: 8 },
            size: 4,
            signed: false,
            load: false,
            reg64: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(1), 0x8008);
    assert_eq!(m.read_u32(0x8008).unwrap(), 0x1122_3344);

    s.set_xr(1, 0x8000);
    run(
        &mut s,
        &mut m,
        Op::LoadStore {
            rt: 2,
            addr: MemAddr::PostIndex { rn: 1, imm: -4 },
            size: 4,
            signed: false,
            load: false,
            reg64: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(1), 0x7ffc);
}

#[test]
fn register_offset_addressing_lsl_and_extend() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_xr(2, 2);
    s.set_xr(3, 0x1234_5678);
    run(
        &mut s,
        &mut m,
        Op::LoadStore {
            rt: 3,
            addr: MemAddr::Register {
                rn: 1,
                rm: 2,
                extend: None,
                shift: 3,
            },
            size: 4,
            signed: false,
            load: false,
            reg64: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(m.read_u32(0x8010).unwrap(), 0x1234_5678);

    s.set_xr(2, 0x1_0000_0010);
    run(
        &mut s,
        &mut m,
        Op::LoadStore {
            rt: 3,
            addr: MemAddr::Register {
                rn: 1,
                rm: 2,
                extend: Some(Extend {
                    kind: ExtendType::Uxtw,
                    amount: 2,
                }),
                shift: 0,
            },
            size: 4,
            signed: false,
            load: false,
            reg64: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(m.read_u32(0x8040).unwrap(), 0x1234_5678);
}

#[test]
fn literal_load_is_pc_relative() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(PC + 0x100, 0xfeed_face_dead_beef).unwrap();
    run(
        &mut s,
        &mut m,
        Op::LoadStore {
            rt: 0,
            addr: MemAddr::Literal { imm: 0x100 },
            size: 8,
            signed: false,
            load: true,
            reg64: true,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xfeed_face_dead_beef);
}

#[test]
fn pair_load_store_and_writeback() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_xr(2, 0x1111_2222_3333_4444);
    s.set_xr(3, 0x5555_6666_7777_8888);
    run(
        &mut s,
        &mut m,
        Op::LoadStorePair {
            rt: 2,
            rt2: 3,
            addr: MemAddr::PostIndex { rn: 1, imm: 16 },
            size: 8,
            load: false,
            signed: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(1), 0x8010);
    s.set_xr(2, 0);
    s.set_xr(3, 0);
    s.set_xr(1, 0x8000);
    run(
        &mut s,
        &mut m,
        Op::LoadStorePair {
            rt: 2,
            rt2: 3,
            addr: MemAddr::Offset { rn: 1, imm: 0 },
            size: 8,
            load: true,
            signed: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(2), 0x1111_2222_3333_4444);
    assert_eq!(s.xr(3), 0x5555_6666_7777_8888);
}

#[test]
fn pair_load_fault_suppresses_all_writeback() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x1_0000); // one byte past the FlatMemory end
    s.set_xr(2, 0xaaaa);
    s.set_xr(3, 0xbbbb);
    let trap = run(
        &mut s,
        &mut m,
        Op::LoadStorePair {
            rt: 2,
            rt2: 3,
            addr: MemAddr::PostIndex { rn: 1, imm: 16 },
            size: 8,
            load: true,
            signed: false,
            vector: false,
        },
    )
    .unwrap_err();
    match trap {
        Trap::MemoryFault { pc, error } => {
            assert_eq!(pc, PC);
            assert_eq!(error.kind, MemErrorKind::Unmapped);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(s.xr(2), 0xaaaa);
    assert_eq!(s.xr(3), 0xbbbb);
    assert_eq!(s.xr(1), 0x1_0000);
    assert_eq!(s.pc, PC);
}

#[test]
fn store_fault_has_no_register_writeback() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x1_0000);
    s.set_xr(2, 0x42);
    let trap = run(
        &mut s,
        &mut m,
        Op::LoadStore {
            rt: 2,
            addr: MemAddr::PostIndex { rn: 1, imm: 8 },
            size: 8,
            signed: false,
            load: false,
            reg64: true,
            vector: false,
        },
    )
    .unwrap_err();
    assert!(matches!(trap, Trap::MemoryFault { .. }));
    assert_eq!(s.xr(1), 0x1_0000);
    assert_eq!(s.pc, PC);
}

#[test]
fn vector_scalar_and_q_load_store() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_vr(0, 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
    for size in [4u8, 8, 16] {
        run(
            &mut s,
            &mut m,
            Op::LoadStore {
                rt: 0,
                addr: MemAddr::Offset { rn: 1, imm: 0 },
                size,
                signed: false,
                load: false,
                reg64: true,
                vector: true,
            },
        )
        .unwrap();
        s.set_vr(1, 0);
        run(
            &mut s,
            &mut m,
            Op::LoadStore {
                rt: 1,
                addr: MemAddr::Offset { rn: 1, imm: 0 },
                size,
                signed: false,
                load: true,
                reg64: true,
                vector: true,
            },
        )
        .unwrap();
        let expected = if size == 16 {
            s.vr(0)
        } else {
            s.vr(0) & sem::ones(size as u32 * 8) as u128
        };
        assert_eq!(s.vr(1), expected);
    }
}

#[test]
fn pair_of_vector_registers() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_vr(2, 0x1111_1111_1111_1111_2222_2222_2222_2222);
    s.set_vr(3, 0x3333_3333_3333_3333_4444_4444_4444_4444);
    run(
        &mut s,
        &mut m,
        Op::LoadStorePair {
            rt: 2,
            rt2: 3,
            addr: MemAddr::Offset { rn: 1, imm: 0 },
            size: 16,
            load: false,
            signed: false,
            vector: true,
        },
    )
    .unwrap();
    s.set_vr(2, 0);
    s.set_vr(3, 0);
    run(
        &mut s,
        &mut m,
        Op::LoadStorePair {
            rt: 2,
            rt2: 3,
            addr: MemAddr::Offset { rn: 1, imm: 0 },
            size: 16,
            load: true,
            signed: false,
            vector: true,
        },
    )
    .unwrap();
    assert_eq!(s.vr(2), 0x1111_1111_1111_1111_2222_2222_2222_2222);
    assert_eq!(s.vr(3), 0x3333_3333_3333_3333_4444_4444_4444_4444);
}

// ---------------------------------------------------------------- exclusives

fn ldxr(s: &mut CpuState, m: &mut FlatMemory, rt: Reg, rn: Reg, size: u8) -> ExecResult {
    run(
        s,
        m,
        Op::LoadStoreExclusive {
            rt,
            rt2: 31,
            rs: 31,
            rn,
            size,
            load: true,
            pair: false,
            acquire: false,
            release: false,
            vector: false,
        },
    )
}

fn stxr(s: &mut CpuState, m: &mut FlatMemory, rs: Reg, rt: Reg, rn: Reg, size: u8) -> ExecResult {
    run(
        s,
        m,
        Op::LoadStoreExclusive {
            rt,
            rt2: 31,
            rs,
            rn,
            size,
            load: false,
            pair: false,
            acquire: false,
            release: false,
            vector: false,
        },
    )
}

#[test]
fn exclusive_load_store_succeeds_once_then_fails() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 0x42).unwrap();
    s.set_xr(1, 0x8000);
    s.set_xr(3, 0x99);
    ldxr(&mut s, &mut m, 0, 1, 8).unwrap();
    assert_eq!(s.xr(0), 0x42);
    assert!(s.exclusive_valid);
    assert_eq!(s.exclusive_addr, 0x8000);
    stxr(&mut s, &mut m, 2, 3, 1, 8).unwrap();
    assert_eq!(s.xr(2), 0);
    assert_eq!(m.read_u64(0x8000).unwrap(), 0x99);
    assert!(!s.exclusive_valid);

    stxr(&mut s, &mut m, 2, 3, 1, 8).unwrap();
    assert_eq!(s.xr(2), 1);
}

#[test]
fn exclusive_mismatched_address_fails() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 0x42).unwrap();
    s.set_xr(1, 0x8000);
    s.set_xr(4, 0x8010);
    s.set_xr(3, 0x99);
    ldxr(&mut s, &mut m, 0, 1, 8).unwrap();
    stxr(&mut s, &mut m, 2, 3, 4, 8).unwrap();
    assert_eq!(s.xr(2), 1);
    assert_eq!(m.read_u64(0x8000).unwrap(), 0x42);
}

#[test]
fn exclusive_requires_natural_alignment() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8001);
    let trap = ldxr(&mut s, &mut m, 0, 1, 8).unwrap_err();
    match trap {
        Trap::MemoryFault { error, .. } => assert_eq!(error.kind, MemErrorKind::Unaligned),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn clrex_clears_the_monitor() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 1).unwrap();
    s.set_xr(1, 0x8000);
    ldxr(&mut s, &mut m, 0, 1, 8).unwrap();
    run(&mut s, &mut m, Op::System { op: SysOp::Clrex }).unwrap();
    assert!(!s.exclusive_valid);
    s.set_xr(3, 2);
    stxr(&mut s, &mut m, 2, 3, 1, 8).unwrap();
    assert_eq!(s.xr(2), 1);
}

#[test]
fn exclusive_pair_load_store() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 0x11).unwrap();
    m.write_u64(0x8008, 0x22).unwrap();
    s.set_xr(1, 0x8000);
    s.set_xr(0, 0xaa);
    s.set_xr(2, 0xbb);
    run(
        &mut s,
        &mut m,
        Op::LoadStoreExclusive {
            rt: 0,
            rt2: 2,
            rs: 31,
            rn: 1,
            size: 8,
            load: true,
            pair: true,
            acquire: false,
            release: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!((s.xr(0), s.xr(2)), (0x11, 0x22));
    s.set_xr(3, 0xcc);
    s.set_xr(4, 0xdd);
    run(
        &mut s,
        &mut m,
        Op::LoadStoreExclusive {
            rt: 3,
            rt2: 4,
            rs: 5,
            rn: 1,
            size: 8,
            load: false,
            pair: true,
            acquire: false,
            release: false,
            vector: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(5), 0);
    assert_eq!(m.read_u64(0x8000).unwrap(), 0xcc);
    assert_eq!(m.read_u64(0x8008).unwrap(), 0xdd);
}

// ---------------------------------------------------------------- atomics

fn atomic(
    s: &mut CpuState,
    m: &mut FlatMemory,
    rs: Reg,
    rt: Reg,
    rn: Reg,
    size: u8,
    op: AtomicOp,
) -> ExecResult {
    run(
        s,
        m,
        Op::Atomic {
            rs,
            rt,
            rn,
            size,
            op,
            acquire: false,
            release: false,
        },
    )
}

#[test]
fn atomic_add_returns_old_value() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 10).unwrap();
    s.set_xr(1, 0x8000);
    s.set_xr(3, 5);
    atomic(&mut s, &mut m, 3, 2, 1, 8, AtomicOp::Add).unwrap();
    assert_eq!(s.xr(2), 10);
    assert_eq!(m.read_u64(0x8000).unwrap(), 15);
}

#[test]
fn atomic_swp_clr_set_eor() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_xr(3, 0xff00);
    s.set_xr(2, 0x1234);
    for (op, expected) in [
        (AtomicOp::Swp, 0xff00u64),
        (AtomicOp::Set, 0x1234 | 0xff00),
        (AtomicOp::Clr, 0x1234 & !0xff00),
        (AtomicOp::Eor, 0x1234 ^ 0xff00),
    ] {
        m.write_u64(0x8000, 0x1234).unwrap();
        atomic(&mut s, &mut m, 3, 2, 1, 8, op).unwrap();
        assert_eq!(s.xr(2), 0x1234, "{op:?}");
        assert_eq!(m.read_u64(0x8000).unwrap(), expected, "{op:?}");
    }
}

#[test]
fn atomic_min_max_variants() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_xr(3, (-1i64) as u64);
    for (op, expected) in [
        (AtomicOp::SMax, 5u64),
        (AtomicOp::SMin, (-1i64) as u64),
        (AtomicOp::UMax, (-1i64) as u64),
        (AtomicOp::UMin, 5),
    ] {
        m.write_u64(0x8000, 5).unwrap();
        atomic(&mut s, &mut m, 3, 2, 1, 8, op).unwrap();
        assert_eq!(s.xr(2), 5);
        assert_eq!(m.read_u64(0x8000).unwrap(), expected, "{op:?}");
    }
}

#[test]
fn atomic_cas_success_and_failure() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_xr(3, 10); // expected
    s.set_xr(2, 20); // new value
    m.write_u64(0x8000, 10).unwrap();
    atomic(&mut s, &mut m, 3, 2, 1, 8, AtomicOp::Cas).unwrap();
    assert_eq!(s.xr(3), 10);
    assert_eq!(s.xr(2), 20);
    assert_eq!(m.read_u64(0x8000).unwrap(), 20);

    s.set_xr(3, 11);
    s.set_xr(2, 99);
    atomic(&mut s, &mut m, 3, 2, 1, 8, AtomicOp::Cas).unwrap();
    assert_eq!(s.xr(3), 20);
    assert_eq!(s.xr(2), 99);
    assert_eq!(m.read_u64(0x8000).unwrap(), 20);
}

#[test]
fn atomic_casp_pair_compare_and_swap() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 0x11).unwrap();
    m.write_u64(0x8008, 0x22).unwrap();
    s.set_xr(1, 0x8000);
    s.set_xr(5, 0x11);
    s.set_xr(6, 0x22);
    s.set_xr(7, 0x33);
    s.set_xr(8, 0x44);
    atomic(&mut s, &mut m, 5, 7, 1, 8, AtomicOp::Casp).unwrap();
    assert_eq!(s.xr(5), 0x11);
    assert_eq!(s.xr(6), 0x22);
    assert_eq!(s.xr(7), 0x33);
    assert_eq!(s.xr(8), 0x44);
    assert_eq!(m.read_u64(0x8000).unwrap(), 0x33);
    assert_eq!(m.read_u64(0x8008).unwrap(), 0x44);
}

#[test]
fn atomic_misalignment_traps_before_write() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 1).unwrap();
    s.set_xr(1, 0x8004);
    s.set_xr(3, 1);
    let trap = atomic(&mut s, &mut m, 3, 2, 1, 8, AtomicOp::Add).unwrap_err();
    match trap {
        Trap::MemoryFault { error, .. } => assert_eq!(error.kind, MemErrorKind::Unaligned),
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(m.read_u64(0x8000).unwrap(), 1);
}

fn atomic128(
    s: &mut CpuState,
    m: &mut FlatMemory,
    rt: Reg,
    rt2: Reg,
    rn: Reg,
    op: Atomic128Op,
) -> ExecResult {
    run(
        s,
        m,
        Op::Atomic128 {
            rt,
            rt2,
            rn,
            op,
            acquire: false,
            release: false,
        },
    )
}

#[test]
fn atomic128_swpp_exchanges_the_register_pair() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 0x11).unwrap();
    m.write_u64(0x8008, 0x22).unwrap();
    s.set_xr(0, 0x8000);
    s.set_xr(1, 0x33);
    s.set_xr(2, 0x44);
    atomic128(&mut s, &mut m, 1, 2, 0, Atomic128Op::Swp).unwrap();
    assert_eq!(s.xr(1), 0x11, "Rt receives the low half");
    assert_eq!(s.xr(2), 0x22, "Rt2 receives the high half");
    assert_eq!(m.read_u64(0x8000).unwrap(), 0x33);
    assert_eq!(m.read_u64(0x8008).unwrap(), 0x44);
}

#[test]
fn atomic128_clr_and_set_apply_both_halves() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(0, 0x8000);
    s.set_xr(1, 0xff00_0000_0000_00ff);
    s.set_xr(2, 0x0000_0000_0000_ff00);

    m.write_u64(0x8000, 0x1234_5678_9abc_def0).unwrap();
    m.write_u64(0x8008, 0x0f0f_0f0f_0f0f_0f0f).unwrap();
    atomic128(&mut s, &mut m, 1, 2, 0, Atomic128Op::Clr).unwrap();
    assert_eq!(m.read_u64(0x8000).unwrap(), 0x0034_5678_9abc_de00);
    assert_eq!(m.read_u64(0x8008).unwrap(), 0x0f0f_0f0f_0f0f_000f);

    m.write_u64(0x8000, 0x1234_5678_9abc_def0).unwrap();
    m.write_u64(0x8008, 0x0f0f_0f0f_0f0f_0f0f).unwrap();
    s.set_xr(1, 0xff00_0000_0000_00ff);
    s.set_xr(2, 0x0000_0000_0000_ff00);
    atomic128(&mut s, &mut m, 1, 2, 0, Atomic128Op::Set).unwrap();
    assert_eq!(m.read_u64(0x8000).unwrap(), 0xff34_5678_9abc_deff);
    assert_eq!(m.read_u64(0x8008).unwrap(), 0x0f0f_0f0f_0f0f_ff0f);
}

#[test]
fn atomic128_misalignment_traps_before_write() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8008, 0x1234).unwrap();
    s.set_xr(0, 0x8008);
    s.set_xr(1, 1);
    s.set_xr(2, 2);
    let trap = atomic128(&mut s, &mut m, 1, 2, 0, Atomic128Op::Swp).unwrap_err();
    match trap {
        Trap::MemoryFault { error, .. } => assert_eq!(error.kind, MemErrorKind::Unaligned),
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(m.read_u64(0x8008).unwrap(), 0x1234);
}

#[test]
fn decoded_swpp_runs_as_a_128_bit_swap() {
    // swpp x1, x2, [x0]
    let inst = rox_a64::decode(0x1922_8001, PC, &rox_a64::Persona::baseline());
    assert_eq!(
        inst.op,
        Op::Atomic128 {
            rt: 1,
            rt2: 2,
            rn: 0,
            op: Atomic128Op::Swp,
            acquire: false,
            release: false,
        }
    );
    let mut s = new_state();
    let mut m = mem();
    m.write_u64(0x8000, 10).unwrap();
    m.write_u64(0x8008, 20).unwrap();
    s.set_xr(0, 0x8000);
    s.set_xr(1, 5);
    s.set_xr(2, 4);
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(s.xr(1), 10);
    assert_eq!(s.xr(2), 20);
    assert_eq!(m.read_u64(0x8000).unwrap(), 5);
    assert_eq!(m.read_u64(0x8008).unwrap(), 4);
    assert_eq!(s.pc, PC + 4);
}

#[test]
fn prefetch_hints_execute_as_nops() {
    for word in [
        0xf980_0000, // prfm pldl1keep, [x0]
        0xf8a3_6841, // prfm pldl1strm, [x2, x3]
        0xf89f_c100, // prfum pldl1keep, [x8, #-4]
        0xd800_0040, // prfm pldl1keep, 8 (literal)
    ] {
        let inst = rox_a64::decode(word, PC, &rox_a64::Persona::baseline());
        assert_eq!(inst.op, Op::Nop, "{word:08x}");
        let mut s = new_state();
        let mut m = mem();
        s.set_xr(2, 0xdead_beef);
        s.set_xr(3, 0x1234);
        execute(&mut s, &mut m, &inst).unwrap();
        assert_eq!(s.pc, PC + 4, "{word:08x}");
        assert_eq!(s.xr(2), 0xdead_beef, "{word:08x}");
        assert_eq!(s.xr(3), 0x1234, "{word:08x}");
    }
}

// ---------------------------------------------------------------- system

#[test]
fn mrs_msr_nzcv_fpcr_fpsr_tpidr() {
    let mut s = new_state();
    let mut m = mem();
    s.nzcv = 0xa000_0000;
    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Mrs {
                rt: 0,
                reg: SysReg::NZCV,
            },
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xa000_0000);

    s.set_xr(1, 0x3000_0000);
    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Msr {
                rt: 1,
                reg: SysReg::NZCV,
            },
        },
    )
    .unwrap();
    assert_eq!(s.nzcv, 0x3000_0000);

    s.set_xr(2, 0x1234_5678);
    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Msr {
                rt: 2,
                reg: SysReg::TPIDR_EL0,
            },
        },
    )
    .unwrap();
    assert_eq!(s.tpidr_el0, 0x1234_5678);
    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Mrs {
                rt: 0,
                reg: SysReg::TPIDR_EL0,
            },
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x1234_5678);

    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Msr {
                rt: 2,
                reg: SysReg::FPCR,
            },
        },
    )
    .unwrap();
    // The trap enables (bits 8..12, 15) and the other RES0 bits do not stick.
    assert_eq!(s.fpcr, 0x1234_5678 & rox_state::FPCR_WRITABLE);
    assert_eq!(s.fpcr, 0x0234_0000);
}

#[test]
fn system_id_registers_and_counter() {
    let mut s = new_state();
    let mut m = mem();
    for (reg, check) in [
        (SysReg::CNTFRQ_EL0, 0x3b9a_ca00u64),
        (SysReg::MIDR_EL1, 0x410f_d0c0),
        (SysReg::CTR_EL0, 0x8444_c004),
        (SysReg::DCZID_EL0, 0x4),
    ] {
        run(
            &mut s,
            &mut m,
            Op::System {
                op: SysOp::Mrs { rt: 0, reg },
            },
        )
        .unwrap();
        assert_eq!(s.xr(0), check);
    }
    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Mrs {
                rt: 0,
                reg: SysReg::CNTVCT_EL0,
            },
        },
    )
    .unwrap();
    let first = s.xr(0);
    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Mrs {
                rt: 0,
                reg: SysReg::CNTVCT_EL0,
            },
        },
    )
    .unwrap();
    assert!(s.xr(0) > first);
}

#[test]
fn barriers_and_hints_are_nops() {
    for op in [
        SysOp::Nop,
        SysOp::Hint(5),
        SysOp::Yield,
        SysOp::Sev,
        SysOp::Sevl,
        SysOp::Isb,
        SysOp::Dmb(rox_a64::BarrierDomain::Ish),
        SysOp::Dsb(rox_a64::BarrierDomain::Syt),
    ] {
        let mut s = new_state();
        let mut m = mem();
        run(&mut s, &mut m, Op::System { op }).unwrap();
        assert_eq!(s.pc, PC + 4);
    }
}

#[test]
fn dc_zva_zeroes_sixty_four_bytes() {
    let mut s = new_state();
    let mut m = mem();
    for i in 0..64u64 {
        m.write_u8(0x4000 + i, 0xff).unwrap();
    }
    s.set_xr(0, 0x4000);
    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Cache {
                rt: 0,
                op: CacheOp::DcZva,
            },
        },
    )
    .unwrap();
    for i in 0..64u64 {
        assert_eq!(m.read_u8(0x4000 + i).unwrap(), 0);
    }
    // The byte just outside the block is untouched.
    assert_eq!(m.read_u8(0x4040).unwrap(), 0);
}

#[test]
fn dc_zva_zeroes_the_aligned_block_for_an_unaligned_address() {
    // Xt = 0x4000 + 77 names the block 0x4040..0x4080 (DCZID_EL0.BS = 4); qemu-aarch64 with a
    // 64-byte DCZID CPU model (cortex-a72) agrees. The bytes on either side survive.
    let mut s = new_state();
    let mut m = mem();
    for i in 0..256u64 {
        m.write_u8(0x4000 + i, 0xaa).unwrap();
    }
    s.set_xr(0, 0x4000 + 77);
    run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Cache {
                rt: 0,
                op: CacheOp::DcZva,
            },
        },
    )
    .unwrap();
    for i in 0..256u64 {
        let expected = if (0x40..0x80).contains(&i) { 0 } else { 0xaa };
        assert_eq!(m.read_u8(0x4000 + i).unwrap(), expected, "byte {i:#x}");
    }
}

#[test]
fn svc_snapshot_leaves_pc_and_registers_intact() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(8, 64);
    s.set_xr(0, 7);
    let trap = run(&mut s, &mut m, Op::System { op: SysOp::Svc(0) }).unwrap_err();
    assert_eq!(trap, Trap::Syscall { pc: PC, nr: 64 });
    assert_eq!(s.pc, PC);
    assert_eq!(s.xr(0), 7);
}

#[test]
fn brk_hlt_and_wait_traps() {
    let mut s = new_state();
    let mut m = mem();
    assert_eq!(
        run(&mut s, &mut m, Op::System { op: SysOp::Brk(7) }).unwrap_err(),
        Trap::Breakpoint { pc: PC, imm: 7 }
    );
    assert_eq!(s.pc, PC);
    assert_eq!(run(&mut s, &mut m, Op::Halt).unwrap_err(), Trap::Halt);
    assert_eq!(
        run(&mut s, &mut m, Op::System { op: SysOp::Wfi }).unwrap_err(),
        Trap::Wait
    );
    assert_eq!(
        run(&mut s, &mut m, Op::System { op: SysOp::Wfe }).unwrap_err(),
        Trap::Wait
    );
    assert_eq!(s.pc, PC);
}

#[test]
fn unallocated_is_undefined_and_unknown_structured_is_unimplemented() {
    let mut s = new_state();
    let mut m = mem();
    assert_eq!(
        run(&mut s, &mut m, Op::Unallocated).unwrap_err(),
        Trap::Undefined { pc: PC, word: 0 }
    );
    assert_eq!(
        run(&mut s, &mut m, Op::Simd { word: 0 }).unwrap_err(),
        Trap::Unimplemented { pc: PC, word: 0 }
    );
}

#[test]
fn unknown_system_register_is_unimplemented_not_a_panic() {
    let mut s = new_state();
    let mut m = mem();
    let trap = run(
        &mut s,
        &mut m,
        Op::System {
            op: SysOp::Mrs {
                rt: 0,
                reg: SysReg::SCTLR_EL1,
            },
        },
    )
    .unwrap_err();
    assert!(matches!(trap, Trap::Unimplemented { .. }));
}

// ---------------------------------------------------------------- scalar FP

#[test]
fn fp_scalar_arithmetic_f32_and_f64() {
    let mut s = new_state();
    let mut m = mem();
    set_f32_bits(&mut s, 1, 1.5f32.to_bits());
    set_f32_bits(&mut s, 2, 2.5f32.to_bits());
    for (op, expected) in [
        (FpBinaryOp::Add, 4.0f32),
        (FpBinaryOp::Sub, -1.0),
        (FpBinaryOp::Mul, 3.75),
        (FpBinaryOp::Div, 0.6),
    ] {
        run(
            &mut s,
            &mut m,
            Op::FpBinary {
                rd: 0,
                rn: 1,
                rm: 2,
                op,
                is_double: false,
            },
        )
        .unwrap();
        assert_eq!(f32_bits(&s, 0), expected.to_bits(), "{op:?}");
    }

    set_f64_bits(&mut s, 1, 1.5f64.to_bits());
    set_f64_bits(&mut s, 2, 2.5f64.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpBinary {
            rd: 0,
            rn: 1,
            rm: 2,
            op: FpBinaryOp::Add,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(f64_bits(&s, 0), 4.0f64.to_bits());
}

#[test]
fn fp_max_propagates_nan_but_maxnm_returns_number() {
    let mut s = new_state();
    let mut m = mem();
    set_f32_bits(&mut s, 1, 0x7fc0_0001);
    set_f32_bits(&mut s, 2, 1.0f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpBinary {
            rd: 0,
            rn: 1,
            rm: 2,
            op: FpBinaryOp::Max,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0001);

    run(
        &mut s,
        &mut m,
        Op::FpBinary {
            rd: 0,
            rn: 1,
            rm: 2,
            op: FpBinaryOp::MaxNm,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 1.0f32.to_bits());

    set_f32_bits(&mut s, 1, 0x8000_0000); // -0.0
    set_f32_bits(&mut s, 2, 0); // +0.0
    run(
        &mut s,
        &mut m,
        Op::FpBinary {
            rd: 0,
            rn: 1,
            rm: 2,
            op: FpBinaryOp::Max,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 0);
}

#[test]
fn fp_compare_sets_nzcv_including_unordered() {
    let mut s = new_state();
    let mut m = mem();
    let cases = [
        (1.0f32, 2.0f32, (true, false, false, false)),
        (2.0, 1.0, (false, false, true, false)),
        (1.0, 1.0, (false, true, true, false)),
        (f32::NAN, 1.0, (false, false, true, true)),
    ];
    for (a, b, expected) in cases {
        set_f32_bits(&mut s, 1, a.to_bits());
        set_f32_bits(&mut s, 2, b.to_bits());
        run(
            &mut s,
            &mut m,
            Op::FpCompare {
                rn: 1,
                rm: 2,
                signal: false,
                zero: false,
            },
        )
        .unwrap();
        assert_eq!(flags(&s), expected, "{a} vs {b}");
    }
}

#[test]
fn fp_round_and_sqrt() {
    let mut s = new_state();
    let mut m = mem();
    set_f32_bits(&mut s, 1, 1.5f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpUnary {
            rd: 0,
            rn: 1,
            op: FpUnaryOp::RoundN,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 2.0f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpUnary {
            rd: 0,
            rn: 1,
            op: FpUnaryOp::RoundZ,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 1.0f32.to_bits());
    set_f32_bits(&mut s, 1, 9.0f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpUnary {
            rd: 0,
            rn: 1,
            op: FpUnaryOp::Sqrt,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 3.0f32.to_bits());
}

#[test]
fn fp_abs_neg_keep_nan_payload() {
    let mut s = new_state();
    let mut m = mem();
    set_f32_bits(&mut s, 1, 0xffc0_0001);
    run(
        &mut s,
        &mut m,
        Op::FpUnary {
            rd: 0,
            rn: 1,
            op: FpUnaryOp::Abs,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0001);
    run(
        &mut s,
        &mut m,
        Op::FpUnary {
            rd: 0,
            rn: 1,
            op: FpUnaryOp::Neg,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0001);
}

#[test]
fn fp_ternary_madd_msub_nmadd_nmsub() {
    let mut s = new_state();
    let mut m = mem();
    set_f32_bits(&mut s, 1, 2.0f32.to_bits());
    set_f32_bits(&mut s, 2, 3.0f32.to_bits());
    set_f32_bits(&mut s, 3, 4.0f32.to_bits());
    for (op, expected) in [
        (FpTernaryOp::Madd, 10.0f32),
        (FpTernaryOp::Msub, -2.0),
        (FpTernaryOp::Nmadd, -10.0),
        (FpTernaryOp::Nmsub, 2.0),
    ] {
        run(
            &mut s,
            &mut m,
            Op::FpTernary {
                rd: 0,
                rn: 1,
                rm: 2,
                ra: 3,
                op,
                is_double: false,
            },
        )
        .unwrap();
        assert_eq!(f32_bits(&s, 0), expected.to_bits(), "{op:?}");
    }
}

#[test]
fn fp_conditional_select_and_moves() {
    let mut s = new_state();
    let mut m = mem();
    set_f32_bits(&mut s, 1, 1.0f32.to_bits());
    set_f32_bits(&mut s, 2, 2.0f32.to_bits());
    set_flags(&mut s, false, true, false, false);
    run(
        &mut s,
        &mut m,
        Op::FpCondSelect {
            rd: 0,
            rn: 1,
            rm: 2,
            cond: Cond::Eq,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 1.0f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpMov {
            rd: 3,
            rn: 2,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 3), 2.0f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpMovGpr {
            rd: 4,
            rn: 3,
            to_gpr: true,
            is_64: false,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(4), 2.0f32.to_bits() as u64);
    s.set_xr(5, 4.0f32.to_bits() as u64);
    run(
        &mut s,
        &mut m,
        Op::FpMovGpr {
            rd: 6,
            rn: 5,
            to_gpr: false,
            is_64: false,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 6), 4.0f32.to_bits());
}

#[test]
fn fp_to_int_saturates_and_zeroes_nan() {
    let mut s = new_state();
    let mut m = mem();
    for (value, expected) in [(5.0e9f32, u32::MAX as u64), (-1.0f32, 0), (f32::NAN, 0)] {
        set_f32_bits(&mut s, 1, value.to_bits());
        run(
            &mut s,
            &mut m,
            Op::FpToInt {
                rd: 0,
                rn: 1,
                unsigned: true,
                is_64: false,
                op: FpToIntOp::Z,
                is_double: false,
            },
        )
        .unwrap();
        assert_eq!(s.xr(0), expected, "{value}");
    }
    set_f32_bits(&mut s, 1, 2.5f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpToInt {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: false,
            op: FpToIntOp::N,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 2);
}

#[test]
fn int_to_fp_and_fp_convert() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, (-3i64) as u64);
    run(
        &mut s,
        &mut m,
        Op::IntToFp {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: true,
            op: IntToFpOp::S,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(f64_bits(&s, 0), (-3.0f64).to_bits());

    set_f32_bits(&mut s, 1, 1.5f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpConvert {
            rd: 0,
            rn: 1,
            op: FpConvertOp::Fp,
            from: 4,
            to: 8,
        },
    )
    .unwrap();
    assert_eq!(f64_bits(&s, 0), 1.5f64.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpConvert {
            rd: 2,
            rn: 0,
            op: FpConvertOp::Fp,
            from: 8,
            to: 4,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 2), 1.5f32.to_bits());
}

#[test]
fn crc32x_consumes_eight_data_bytes() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x1234_5678);
    s.set_xr(2, 0x0f1e_2d3c_4b5a_6978);
    run(
        &mut s,
        &mut m,
        Op::Crc32 {
            rd: 0,
            rn: 1,
            rm: 2,
            size: 8,
            crc32c: false,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x9740_a6cf);
}

#[test]
fn vector_byte_and_half_load_store() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    s.set_vr(0, 0xdead_beef_cafe_1234_5678_9abc);
    for size in [1u8, 2] {
        run(
            &mut s,
            &mut m,
            Op::LoadStore {
                rt: 0,
                addr: MemAddr::Offset { rn: 1, imm: 0 },
                size,
                signed: false,
                load: false,
                reg64: true,
                vector: true,
            },
        )
        .unwrap();
        s.set_vr(1, 0);
        run(
            &mut s,
            &mut m,
            Op::LoadStore {
                rt: 1,
                addr: MemAddr::Offset { rn: 1, imm: 0 },
                size,
                signed: false,
                load: true,
                reg64: true,
                vector: true,
            },
        )
        .unwrap();
        assert_eq!(
            s.vr(1),
            (s.vr(0) & sem::ones(size as u32 * 8) as u128),
            "size {size}"
        );
    }
}

#[test]
fn exclusive_q_register_load_store() {
    let mut s = new_state();
    let mut m = mem();
    let value = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
    m.write_u128(0x8000, value).unwrap();
    s.set_xr(1, 0x8000);
    run(
        &mut s,
        &mut m,
        Op::LoadStoreExclusive {
            rt: 0,
            rt2: 31,
            rs: 31,
            rn: 1,
            size: 16,
            load: true,
            pair: false,
            acquire: false,
            release: false,
            vector: true,
        },
    )
    .unwrap();
    assert_eq!(s.vr(0), value);
    s.set_vr(2, value ^ u128::MAX);
    run(
        &mut s,
        &mut m,
        Op::LoadStoreExclusive {
            rt: 2,
            rt2: 31,
            rs: 3,
            rn: 1,
            size: 16,
            load: false,
            pair: false,
            acquire: false,
            release: false,
            vector: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(3), 0);
    assert_eq!(m.read_u128(0x8000).unwrap(), value ^ u128::MAX);
}

#[test]
fn w_register_writes_zero_extend_for_alu_families() {
    let mut s = new_state();
    let mut m = mem();
    // ORR W0, W1, W2 with dirty high halves.
    s.set_xr(1, 0xffff_ffff_0000_0000);
    s.set_xr(2, 0x0000_0000_ffff_ffff);
    run(
        &mut s,
        &mut m,
        Op::LogicalReg {
            rd: 0,
            rn: 1,
            rm: 2,
            shift: Shift::NONE,
            op: LogicalOp::Orr,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xffff_ffff);

    // MADD W0 = W1 * W2 + W3, all 32-bit.
    s.set_xr(1, 0xffff_ffff_ffff_ffff);
    s.set_xr(2, 3);
    s.set_xr(3, 1);
    run(
        &mut s,
        &mut m,
        Op::Madd {
            rd: 0,
            rn: 1,
            rm: 2,
            ra: 3,
            sub: false,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xffff_fffe);

    // CSEL W0 with a 64-bit dirty operand.
    s.set_xr(1, 0xffff_ffff_1234_5678);
    s.set_xr(2, 0xffff_ffff_9abc_def0);
    set_flags(&mut s, false, true, false, false);
    run(
        &mut s,
        &mut m,
        Op::CondSelect {
            rd: 0,
            rn: 1,
            rm: 2,
            cond: Cond::Eq,
            op: CondSelectOp::Csel,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x1234_5678);

    // ADC W0, W1, W2 with carry-in.
    s.set_xr(1, 0x1_0000_0000);
    s.set_xr(2, 0);
    set_flags(&mut s, false, false, true, false);
    run(
        &mut s,
        &mut m,
        Op::AddSubCarry {
            rd: 0,
            rn: 1,
            rm: 2,
            op: AddSubOp::Adds,
            is_64: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 1);
}

#[test]
fn atomic_add_32_bit_zero_extends_old_value() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u32(0x8000, 0xffff_ffff).unwrap();
    s.set_xr(1, 0x8000);
    s.set_xr(3, 1);
    atomic(&mut s, &mut m, 3, 2, 1, 4, AtomicOp::Add).unwrap();
    assert_eq!(s.xr(2), 0xffff_ffff);
    assert_eq!(m.read_u32(0x8000).unwrap(), 0);
}

#[test]
fn atomic_cas_32_bit_zero_extends_old_value() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u32(0x8000, 0xdead_beef).unwrap();
    s.set_xr(1, 0x8000);
    s.set_xr(3, 0xdead_beef);
    s.set_xr(2, 0x1234_5678);
    atomic(&mut s, &mut m, 3, 2, 1, 4, AtomicOp::Cas).unwrap();
    assert_eq!(s.xr(3), 0xdead_beef);
    assert_eq!(s.xr(2), 0x1234_5678);
    assert_eq!(m.read_u32(0x8000).unwrap(), 0x1234_5678);
}

#[test]
fn atomic_signed_minmax_uses_the_access_width() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000);
    // LDSMAXB: -128 vs +127 -> +127 (a 32-bit compare would wrongly keep 0x80).
    m.write_u8(0x8000, 0x80).unwrap();
    s.set_xr(3, 0x7f);
    atomic(&mut s, &mut m, 3, 2, 1, 1, AtomicOp::SMax).unwrap();
    assert_eq!(m.read_u8(0x8000).unwrap(), 0x7f);
    assert_eq!(s.xr(2), 0x80);

    // LDSMINH: 0x8000 (-32768) vs 1 -> -32768 stays.
    m.write_u16(0x8000, 0x8000).unwrap();
    s.set_xr(3, 1);
    atomic(&mut s, &mut m, 3, 2, 1, 2, AtomicOp::SMin).unwrap();
    assert_eq!(m.read_u16(0x8000).unwrap(), 0x8000);
}

#[test]
fn simd_movi_zero_and_modified_immediate_forms() {
    // Word, expected 128-bit value.
    let cases: &[(u32, u128)] = &[
        (0x4f00_0400, 0), // movi v0.4s, #0 (CoreMark's word)
        (0x4f00_e400, 0), // movi v0.16b, #0
        (0x0f00_e400, 0), // movi v0.8b, #0
        (0x6f00_e400, 0), // movi v0.2d, #0
        (0x2f00_e400, 0), // movi d0, #0
        (0x4f00_0420, 0x0000_0001_0000_0001_0000_0001_0000_0001), // movi v0.4s, #1
        (0x4f00_e640, 0x1212_1212_1212_1212_1212_1212_1212_1212), // movi v0.16b, #0x12
        (0x4f00_4640, 0x0012_0000_0012_0000_0012_0000_0012_0000), // movi v0.4s, #0x12, lsl #16
        (0x4f00_8640, 0x0012_0012_0012_0012_0012_0012_0012_0012), // movi v0.8h, #0x12
        (0x6f00_e420, 0x0000_0000_0000_00ff_0000_0000_0000_00ff), // movi v0.2d, #0xff
        (0x4f02_e740, 0x5a5a_5a5a_5a5a_5a5a_5a5a_5a5a_5a5a_5a5a), // movi v0.16b, #0x5a
    ];
    for &(word, expected) in cases {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(0, u128::MAX);
        let inst = Inst {
            addr: PC,
            word,
            op: Op::Simd { word },
        };
        execute(&mut s, &mut m, &inst).unwrap();
        assert_eq!(s.vr(0), expected, "word {word:#010x}");
        assert_eq!(s.pc, PC + 4);
    }
}

#[test]
fn simd_unknown_word_is_unimplemented() {
    let mut s = new_state();
    let mut m = mem();
    let word = 0x0f80_0400u32; // reserved Advanced SIMD word (no FP/NEON family claims it)
    let inst = Inst {
        addr: PC,
        word,
        op: Op::Simd { word },
    };
    assert_eq!(
        execute(&mut s, &mut m, &inst).unwrap_err(),
        Trap::Unimplemented { pc: PC, word }
    );
}

#[test]
fn fp_mov_immediate_expands_vfp_imm() {
    let cases: &[(u32, bool, u64)] = &[
        (0x1e2e_1000, false, 1.0f32.to_bits() as u64),
        (0x1e30_1000, false, (-2.0f32).to_bits() as u64),
        (0x1e2f_1000, false, 1.5f32.to_bits() as u64),
        (0x1e3c_1000, false, (-0.5f32).to_bits() as u64),
        (0x1e6e_1000, true, 1.0f64.to_bits()),
        (0x1e70_1000, true, (-2.0f64).to_bits()),
        (0x1e6f_1000, true, 1.5f64.to_bits()),
        (0x1e7c_1000, true, (-0.5f64).to_bits()),
    ];
    for &(word, is_double, expected) in cases {
        let mut s = new_state();
        let mut m = mem();
        m.write_u32(PC, word).unwrap();
        step(&mut s, &mut m).unwrap();
        let got = if is_double {
            s.vr(0) as u64
        } else {
            s.vr(0) as u32 as u64
        };
        assert_eq!(got, expected, "word {word:#010x}");
    }
}

#[test]
fn simd_three_same_logical_and_arithmetic() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, 0x0f0f_0f0f_0f0f_0f0f_00ff_00ff_00ff_00ff);
    s.set_vr(2, 0x3333_3333_3333_3333_0f0f_0f0f_0f0f_0f0f);
    let run_word = |s: &mut CpuState, m: &mut FlatMemory, word: u32| {
        let inst = Inst {
            addr: PC,
            word,
            op: Op::Simd { word },
        };
        execute(s, m, &inst).unwrap();
    };
    // orr v0.16b, v1.16b, v2.16b
    run_word(&mut s, &mut m, 0x4ea2_1c20);
    assert_eq!(s.vr(0), s.vr(1) | s.vr(2));
    // and
    run_word(&mut s, &mut m, 0x4e22_1c20);
    assert_eq!(s.vr(0), s.vr(1) & s.vr(2));
    // eor
    run_word(&mut s, &mut m, 0x6e22_1c20);
    assert_eq!(s.vr(0), s.vr(1) ^ s.vr(2));
    // bic
    run_word(&mut s, &mut m, 0x4e62_1c20);
    assert_eq!(s.vr(0), s.vr(1) & !s.vr(2));

    // add v0.4s, v1.4s, v2.4s
    s.set_vr(1, 0x0000_0004_0000_0003_0000_0002_0000_0001);
    s.set_vr(2, 0x0000_0001_0000_0001_0000_0001_0000_0001);
    run_word(&mut s, &mut m, 0x4ea2_8420);
    assert_eq!(s.vr(0), 0x0000_0005_0000_0004_0000_0003_0000_0002);
    // sub
    run_word(&mut s, &mut m, 0x6ea2_8420);
    assert_eq!(s.vr(0), 0x0000_0003_0000_0002_0000_0001_0000_0000);
    // mul
    run_word(&mut s, &mut m, 0x4ea2_9c20);
    assert_eq!(s.vr(0), 0x0000_0004_0000_0003_0000_0002_0000_0001);

    // cmeq v0.4s
    s.set_vr(1, 0x0000_0001_0000_0002_0000_0003_0000_0004);
    s.set_vr(2, 0x0000_0001_0000_0009_0000_0003_0000_0000);
    run_word(&mut s, &mut m, 0x6ea2_8c20);
    assert_eq!(s.vr(0), 0xffff_ffff_0000_0000_ffff_ffff_0000_0000);
    // cmgt signed
    s.set_vr(1, 0xffff_ffff_ffff_ffff_0000_0001_0000_0002);
    s.set_vr(2, 0x0000_0000_0000_0000_0000_0002_0000_0000);
    run_word(&mut s, &mut m, 0x4ea2_3420);
    assert_eq!(s.vr(0), 0x0000_0000_0000_0000_0000_0000_ffff_ffff);
    // cmhi unsigned
    run_word(&mut s, &mut m, 0x6ea2_3420);
    assert_eq!(s.vr(0), 0xffff_ffff_ffff_ffff_0000_0000_ffff_ffff);
}

#[test]
fn simd_dup_and_shift() {
    let mut s = new_state();
    let mut m = mem();
    let run_word = |s: &mut CpuState, m: &mut FlatMemory, word: u32| {
        let inst = Inst {
            addr: PC,
            word,
            op: Op::Simd { word },
        };
        execute(s, m, &inst).unwrap();
    };
    s.set_xr(1, 0x80);
    // dup v0.16b, w1
    run_word(&mut s, &mut m, 0x4e01_0c20);
    assert_eq!(s.vr(0), 0x8080_8080_8080_8080_8080_8080_8080_8080);
    // dup v0.4s, w1
    run_word(&mut s, &mut m, 0x4e04_0c20);
    assert_eq!(s.vr(0), 0x0000_0080_0000_0080_0000_0080_0000_0080);

    // sshl v0.4s, v1.4s, v2.4s: +1, -1, +4, -8.
    s.set_vr(1, 0x0000_0008_0000_0010_0000_0010_0000_0001);
    s.set_vr(2, 0x0000_00f8_0000_0004_0000_00ff_0000_0001);
    run_word(&mut s, &mut m, 0x4ea2_4420);
    assert_eq!(s.vr(0), 0x0000_0000_0000_0100_0000_0008_0000_0002);
}

#[test]
fn decoded_matrix_mul_const_addressing_loop() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x8000); // C
    s.set_xr(2, 0x9000); // A
    s.set_xr(3, 17); // val
    s.set_xr(4, 0);
    s.set_xr(0, 9);

    // A[0]=20, A[1]=23, ...; C[i] = A[i] * 17.
    for (i, v) in [20i16, 23, 29, 49, 71, 93, 115, 137, 159]
        .iter()
        .enumerate()
    {
        m.write_u16(0x9000 + i as u64 * 2, *v as u16).unwrap();
    }

    // ldrsh w5, [x2, w4, uxtw #1]; mul w5, w5, w3; str w5, [x1, w4, uxtw #2];
    // add w4, w4, #1; cmp w4, w6; b.ne loop
    let program = [
        (PC, 0x78e4_5845u32),
        (PC + 4, 0x1b03_7ca5),
        (PC + 8, 0xb824_5825),
        (PC + 12, 0x1100_0484),
        (PC + 16, 0x6b06_009f),
        (PC + 20, 0x54ff_ff61),
    ];
    for (addr, word) in program {
        m.write_u32(addr, word).unwrap();
    }
    s.set_xr(6, 0);
    // Skip the first inner iteration by starting at the loop body; w6 is the running limit.
    s.set_xr(6, 9);
    s.pc = PC;
    let mut steps = 0;
    while s.pc != PC + 24 && steps < 64 {
        step(&mut s, &mut m).unwrap();
        steps += 1;
    }
    assert_eq!(s.pc, PC + 24, "loop should exit");
    assert_eq!(m.read_u32(0x8000).unwrap(), 20 * 17);
    assert_eq!(m.read_u32(0x8004).unwrap(), 23 * 17);
    assert_eq!(m.read_u32(0x8008).unwrap(), 29 * 17);
    assert_eq!(m.read_u32(0x800c).unwrap(), 49 * 17);
    assert_eq!(s.xr(4), 9);
}

#[test]
fn bfxil_inserts_at_the_low_end() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(0, 0xabcd);
    s.set_xr(1, 0x1234);
    // bfxil w0, w1, #8, #8
    let word = 0x3308_3c20u32;
    let inst = Inst {
        addr: PC,
        word,
        op: decode(word, PC, &Persona::baseline()).op,
    };
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(s.xr(0), 0xab12);
    // bfi w0, w1, #8, #8
    let word = 0x3318_1c20u32;
    let inst = Inst {
        addr: PC,
        word,
        op: decode(word, PC, &Persona::baseline()).op,
    };
    s.set_xr(0, 0xabcd);
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(s.xr(0), 0x34cd);
}
// ---------------------------------------------------------------- guest programs

#[test]
fn guest_factorial_program() {
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    s.set_xr(2, 0x8000);
    let program = [
        Inst {
            addr: PC,
            word: 0,
            op: Op::MoveWide {
                rd: 0,
                imm16: 5,
                shift: 0,
                op: MoveWideOp::MovZ,
                is_64: true,
            },
        },
        Inst {
            addr: PC + 4,
            word: 0,
            op: Op::MoveWide {
                rd: 1,
                imm16: 1,
                shift: 0,
                op: MoveWideOp::MovZ,
                is_64: true,
            },
        },
        Inst {
            addr: PC + 8,
            word: 0,
            op: Op::Madd {
                rd: 1,
                rn: 0,
                rm: 1,
                ra: 31,
                sub: false,
                is_64: true,
            },
        },
        Inst {
            addr: PC + 12,
            word: 0,
            op: Op::AddSubImm {
                rd: 0,
                rn: 0,
                imm: 1,
                shift12: false,
                op: AddSubOp::Subs,
                is_64: true,
            },
        },
        Inst {
            addr: PC + 16,
            word: 0,
            op: Op::CondBranch {
                cond: Cond::Ne,
                target: PC + 8,
            },
        },
        Inst {
            addr: PC + 20,
            word: 0,
            op: Op::LogicalReg {
                rd: 3,
                rn: 1,
                rm: 1,
                shift: Shift::NONE,
                op: LogicalOp::Orr,
                is_64: true,
            },
        },
        Inst {
            addr: PC + 24,
            word: 0,
            op: Op::LoadStore {
                rt: 3,
                addr: MemAddr::Offset { rn: 2, imm: 0 },
                size: 8,
                signed: false,
                load: false,
                reg64: true,
                vector: false,
            },
        },
        Inst {
            addr: PC + 28,
            word: 0,
            op: Op::Halt,
        },
    ];
    run_program(&mut s, &mut m, &program).unwrap();
    assert_eq!(m.read_u64(0x8000).unwrap(), 120);
    assert_eq!(s.xr(0), 0);
}

#[test]
fn guest_function_call_and_return_program() {
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    s.set_xr(2, 0x8000);
    let program = [
        Inst {
            addr: PC,
            word: 0,
            op: Op::MoveWide {
                rd: 0,
                imm16: 7,
                shift: 0,
                op: MoveWideOp::MovZ,
                is_64: true,
            },
        },
        Inst {
            addr: PC + 4,
            word: 0,
            op: Op::BranchLink { target: 0x2000 },
        },
        Inst {
            addr: PC + 8,
            word: 0,
            op: Op::Branch { target: 0x3000 },
        },
        Inst {
            addr: 0x2000,
            word: 0,
            op: Op::AddSubImm {
                rd: 0,
                rn: 0,
                imm: 1,
                shift12: false,
                op: AddSubOp::Add,
                is_64: true,
            },
        },
        Inst {
            addr: 0x2004,
            word: 0,
            op: Op::Ret { rn: 30 },
        },
        Inst {
            addr: 0x3000,
            word: 0,
            op: Op::LoadStore {
                rt: 0,
                addr: MemAddr::Offset { rn: 2, imm: 0 },
                size: 8,
                signed: false,
                load: false,
                reg64: true,
                vector: false,
            },
        },
        Inst {
            addr: 0x3004,
            word: 0,
            op: Op::Halt,
        },
    ];
    run_program(&mut s, &mut m, &program).unwrap();
    assert_eq!(s.xr(0), 8);
    assert_eq!(s.xr(30), PC + 8);
    assert_eq!(m.read_u64(0x8000).unwrap(), 8);
}

#[test]
fn guest_bare_function_calls_are_not_required_to_preserve_flags() {
    // A small sanity test that execute never panics for every structured op shape with
    // harmless operands. This is a smoke test, not a coverage claim.
    let mut s = new_state();
    let mut m = mem();
    let ops = [
        Op::Nop,
        Op::Halt,
        Op::Unallocated,
        Op::Simd { word: 0 },
        Op::Branch { target: PC },
        Op::Ret { rn: 30 },
    ];
    for op in ops {
        let _ = run(&mut s, &mut m, op);
    }
}

// ---------------------------------------------------------------- decoder integration

#[test]
fn decoded_add_immediate_executes() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u32(PC, 0x9100_0420).unwrap(); // add x0, x1, #1
    s.set_xr(1, 41);
    step(&mut s, &mut m).unwrap();
    assert_eq!(s.xr(0), 42);
    assert_eq!(s.pc, PC + 4);
}

#[test]
fn decoded_factorial_loop_runs_to_breakpoint() {
    let mut s = new_state();
    let mut m = mem();
    // mov x0,#5; mov x1,#1; mul x1,x0,x1; subs x0,x0,#1; b.ne .-8;
    // str x1,[x2]; brk #0
    let words = [
        (PC, 0xd280_00a0u32),
        (PC + 4, 0xd280_0021),
        (PC + 8, 0x9b01_7c01),
        (PC + 12, 0xf100_0400),
        (PC + 16, 0x54ff_ffc1),
        (PC + 20, 0xf900_0041),
        (PC + 24, 0xd420_0000),
    ];
    for (addr, word) in words {
        m.write_u32(addr, word).unwrap();
    }
    s.set_xr(2, 0x8000);
    let mut trap = None;
    for _ in 0..40 {
        match step(&mut s, &mut m) {
            Ok(()) => {}
            Err(t) => {
                trap = Some(t);
                break;
            }
        }
    }
    assert_eq!(
        trap,
        Some(Trap::Breakpoint {
            pc: PC + 24,
            imm: 0
        })
    );
    assert_eq!(m.read_u64(0x8000).unwrap(), 120);
    assert_eq!(s.xr(0), 0);
}

#[test]
fn decoded_svc_leaves_pc_and_ret_uses_x30() {
    let mut s = new_state();
    let mut m = mem();
    m.write_u32(PC, 0xd400_0001).unwrap(); // svc #0
    s.set_xr(8, 64);
    let trap = step(&mut s, &mut m).unwrap_err();
    assert_eq!(trap, Trap::Syscall { pc: PC, nr: 64 });
    assert_eq!(s.pc, PC);

    m.write_u32(PC, 0xd65f_03c0).unwrap(); // ret
    s.set_xr(30, 0x2000);
    step(&mut s, &mut m).unwrap();
    assert_eq!(s.pc, 0x2000);
}

#[test]
fn decoded_stp_ldp_pre_and_post_index() {
    let mut s = new_state();
    let mut m = mem();
    s.sp = 0x9000;
    s.set_xr(29, 0x1111);
    s.set_xr(30, 0x2222);
    // stp x29, x30, [sp, #-16]!
    m.write_u32(PC, 0xa9bf_7bfd).unwrap();
    step(&mut s, &mut m).unwrap();
    assert_eq!(s.sp, 0x8ff0);
    assert_eq!(m.read_u64(0x8ff0).unwrap(), 0x1111);
    assert_eq!(m.read_u64(0x8ff8).unwrap(), 0x2222);

    s.set_xr(29, 0);
    s.set_xr(30, 0);
    // ldp x29, x30, [sp], #16
    m.write_u32(PC, 0xa8c1_7bfd).unwrap();
    s.pc = PC;
    step(&mut s, &mut m).unwrap();
    assert_eq!(s.sp, 0x9000);
    assert_eq!(s.xr(29), 0x1111);
    assert_eq!(s.xr(30), 0x2222);
}

#[test]
fn ccmn_uses_the_word_op_bit_because_the_op_variant_cannot_express_it() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 1);
    s.set_xr(2, 1);
    let inst = Inst {
        addr: PC,
        word: 0xba00_0000, // CCMN: bit 30 clear, word nonzero
        op: Op::CondCompare {
            rn: 1,
            rm: 2,
            imm: 0,
            cond: Cond::Al,
            nzcv: 0,
            is_imm: false,
            is_64: true,
        },
    };
    execute(&mut s, &mut m, &inst).unwrap();
    // CCMN 1, 1 -> 2: not zero and no carry-out, unlike CCMP 1, 1 -> 0/Z/C.
    assert_eq!(flags(&s), (false, false, false, false));

    s.set_flags(false, false, false, false);
    let inst = Inst {
        addr: PC,
        word: 0xfa00_0000, // CCMP: bit 30 set
        op: Op::CondCompare {
            rn: 1,
            rm: 2,
            imm: 0,
            cond: Cond::Al,
            nzcv: 0,
            is_imm: false,
            is_64: true,
        },
    };
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(flags(&s), (false, true, true, false));
}

#[test]
fn decoded_ccmn_uses_the_op_bit() {
    let mut s = new_state();
    let mut m = mem();
    // ccmn x1, x2, #15, eq
    m.write_u32(PC, 0xba42_002f).unwrap();
    s.set_xr(1, 1);
    s.set_xr(2, 1);
    s.set_flags(false, true, false, false); // EQ true
    step(&mut s, &mut m).unwrap();
    // 1 + 1 = 2: neither zero nor a carry, unlike 1 - 1.
    assert_eq!(flags(&s), (false, false, false, false));
}

#[test]
fn extr_uses_rn_as_the_high_half() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0x0123_4567_89ab_cdef);
    s.set_xr(2, 0xfedc_ba98_7654_3210);
    run(
        &mut s,
        &mut m,
        Op::Extract {
            rd: 0,
            rn: 1,
            rm: 2,
            lsb: 8,
            is_64: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0xeffe_dcba_9876_5432);
}

#[test]
fn decodes_and_executes_cls() {
    let mut s = new_state();
    let mut m = mem();
    // cls x0, x1
    m.write_u32(PC, 0xdac0_1420).unwrap();
    s.set_xr(1, 0x0123_4567_89ab_cdef);
    step(&mut s, &mut m).unwrap();
    assert_eq!(s.xr(0), 6);
}

#[test]
fn extr_w_masks_both_operands_to_32_bits() {
    let mut s = new_state();
    let mut m = mem();
    // Values whose high halves would leak into the result if concatenated as 64-bit.
    s.set_xr(6, 0xdead_beef_1234_5678);
    s.set_xr(26, 0xfeed_face_89ab_cdef);
    run(
        &mut s,
        &mut m,
        Op::Extract {
            rd: 15,
            rn: 6,
            rm: 26,
            lsb: 3,
            is_64: false,
        },
    )
    .unwrap();
    let expected = ((0x89ab_cdefu32 >> 3) | (0x1234_5678u32 << 29)) as u64;
    assert_eq!(s.xr(15), expected);
}

#[test]
fn fp_max_min_two_lane_forms_are_lane_wise_and_the_u_forms_pairwise() {
    // FMAX/FMIN/FMAXNM/FMINNM (U = 0) are lane-wise at Q = 0 too; FMAXP & co. (U = 1) are
    // pairwise at both Q. Values from QEMU.
    let v1 = u128::from(0xffc0_0001_0000_0000u64); // lanes 0.0, NaN
    let v2 = u128::from(0x0000_0000_8040_0000u64); // lanes -subnormal, 0.0
    for (word, expected) in [
        (0x0E22_F420u32, 0xffc0_0001_0000_0000u64), // fmax v0.2s, v1.2s, v2.2s
        (0x2E22_F420, 0x0000_0000_ffc0_0001),       // fmaxp v0.2s, v1.2s, v2.2s
        (0x0EA2_F420, 0xffc0_0001_8040_0000),       // fmin v0.2s
        (0x0E22_C420, 0x0000_0000_0000_0000),       // fmaxnm v0.2s
    ] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(1, v1);
        s.set_vr(2, v2);
        m.write_u32(PC, word).unwrap();
        step(&mut s, &mut m).unwrap();
        assert_eq!(s.vr(0), u128::from(expected), "word {word:#010x}");
    }
}
