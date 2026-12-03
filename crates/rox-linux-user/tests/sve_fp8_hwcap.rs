//! Execution audit for the newly advertised FEAT_FP8/FPMR HWCAP2 bits.
//!
//! `fp8_bits_are_advertised_only_for_sve2_personas` in `loader.rs` and
//! `crates/rox-cli/tests/sve2p2_fp8.rs` pin the auxv/procfs projection.  This test backs
//! each advertised bit with a real decoder+interpreter run: F8CVT (F1CVT), F8FMA (FMLALB),
//! F8DP4 (4-way FDOT) and F8DP2 (2-way FDOT), with both E5M2 and E4M3 selected through the
//! writable FPMR.  It also executes representative forms of the two 2023-DPISA groups that
//! HWCAP_SVE2P2 and HWCAP2_SVE_B16B16 promise: the remaining SVE2.2 /Z class and the
//! non-widening BFloat16 arithmetic (docs/SVE.md section 6).

use rox_a64::{Op, Persona, SveFp8UpKind, SveSize, decode};
use rox_interp::execute;
use rox_mem::FlatMemory;
use rox_state::CpuState;

const PC: u64 = 0x1000;

fn new_state() -> CpuState {
    let mut state = CpuState::new();
    state.pc = PC;
    state
}

fn mem() -> FlatMemory {
    FlatMemory::new(0x1_0000)
}

fn step(state: &mut CpuState, memory: &mut FlatMemory, word: u32) {
    let inst = decode(word, PC, &Persona::MAX);
    assert!(
        !matches!(inst.op, Op::Unallocated),
        "advertised instruction {word:#010x} must decode"
    );
    execute(state, memory, &inst).unwrap();
}

/// Write FPMR through the real MSR encoding.
fn set_fpmr(state: &mut CpuState, memory: &mut FlatMemory, value: u64) {
    state.x[0] = value;
    step(state, memory, 0xd51b_4440);
}

fn byte(state: &mut CpuState, reg: u8, lane: u32, value: u8) {
    state.set_z_lane(reg, SveSize::B, lane, u64::from(value));
}

#[test]
fn fp8_conversions_select_e5m2_and_e4m3_through_fpmr() {
    let mut state = new_state();
    let mut memory = mem();
    // The same byte 0x3c is 1.0 in E5M2 and 1.5 in E4M3.
    byte(&mut state, 1, 0, 0x3c);

    set_fpmr(&mut state, &mut memory, 0); // F8S1 = E5M2
    step(&mut state, &mut memory, 0x6508_3020); // f1cvt z0.h, p0/m, z1.b
    assert_eq!(state.z_lane(0, SveSize::H, 0), 0x3c00, "E5M2 0x3c is 1.0");

    byte(&mut state, 1, 0, 0x3c);
    set_fpmr(&mut state, &mut memory, 1); // F8S1 = E4M3
    step(&mut state, &mut memory, 0x6508_3020);
    assert_eq!(state.z_lane(0, SveSize::H, 0), 0x3e00, "E4M3 0x3c is 1.5");

    // HWCAP2_FPMR promises the register itself, not just its effect: MRS X1, FPMR
    // reads back the written value.
    step(&mut state, &mut memory, 0xd53b_4441);
    assert_eq!(state.x[1], 1, "FPMR is readable through MRS");

    // The word must be the FEAT_FP8 conversion, not an alias.
    assert!(matches!(
        decode(0x6508_3020, PC, &Persona::MAX).op,
        Op::SveFp8Up {
            kind: SveFp8UpKind::F1,
            ..
        }
    ));
}

#[test]
fn fp8_dot2_dot4_and_fma_execute_with_both_formats() {
    // F8DP2: fdot z0.h, z1.b, z2.b.  Every byte is 1.0, so the two products sum to 2.0.
    let mut state = new_state();
    let mut memory = mem();
    for lane in 0..16 {
        byte(&mut state, 1, lane, 0x3c);
        byte(&mut state, 2, lane, 0x3c);
    }
    set_fpmr(&mut state, &mut memory, 0); // E5M2
    step(&mut state, &mut memory, 0x6422_8420);
    assert_eq!(state.z_lane(0, SveSize::H, 0), 0x4000, "E5M2 fdot2");

    // F8DP4: fdot z0.s, z1.b, z2.b.  Four 1.0 products per .S lane.
    let mut state = new_state();
    let mut memory = mem();
    for lane in 0..32 {
        byte(&mut state, 1, lane, 0x38);
        byte(&mut state, 2, lane, 0x38);
    }
    set_fpmr(&mut state, &mut memory, 0x9); // F8S1/F8S2 = E4M3
    step(&mut state, &mut memory, 0x6462_8420);
    assert_eq!(state.z_lane(0, SveSize::S, 0), 0x4080_0000, "E4M3 fdot4");

    // F8FMA: fmlalb z0.h, z1.b, z2.b; addend 1.0 plus the E5M2 product 1.0 * 1.0.
    let mut state = new_state();
    let mut memory = mem();
    state.set_z_lane(0, SveSize::H, 0, 0x3c00);
    for lane in 0..16 {
        byte(&mut state, 1, lane, 0x3c);
        byte(&mut state, 2, lane, 0x3c);
    }
    set_fpmr(&mut state, &mut memory, 0); // E5M2
    step(&mut state, &mut memory, 0x64a2_8820);
    assert_eq!(state.z_lane(0, SveSize::H, 0), 0x4000, "E5M2 fmlalb");
}

/// The SVE2.2 /Z forms and FEAT_SVE_B16B16 arithmetic are now covered by HWCAP_SVE2P2
/// (AT_HWCAP 41) and HWCAP2_SVE_B16B16 (45).  This audit decodes one representative of every
/// group and executes enough of them to prove the bits are truthful; the encodings are the
/// Arm ARM 2025-12 diagrams (binutils 2.42 and LLVM 18/19 reject every /Z form).
#[test]
fn sve2p2_and_b16b16_advertised_forms_decode_and_execute() {
    let mut state = new_state();
    let mut memory = mem();
    // The six /Z extends, FSQRT, BFCVT, FCVTZS/FCVTZU and the top conversions all decode.
    for (word, what) in [
        (0x0440_a8c5, "SXTB /Z"),
        (0x0441_a8c5, "UXTB /Z"),
        (0x0482_a8c5, "SXTH /Z"),
        (0x0483_a8c5, "UXTH /Z"),
        (0x04c4_a8c5, "SXTW /Z"),
        (0x04c5_a8c5, "UXTW /Z"),
        (0x645b_a020, "FSQRT /Z"),
        (0x649a_c020, "BFCVT /Z"),
        (0x645e_c020, "FCVTZS /Z"),
        (0x645e_e020, "FCVTZU /Z"),
        (0x64de_8020, "FCVTZS D->S /Z"),
        (0x64df_8020, "FCVTZS S->D /Z"),
        (0x6480_a020, "FCVTNT /Z"),
        (0x6481_a020, "FCVTLT /Z"),
        (0x6482_a020, "BFCVTNT /Z"),
        (0x64c2_a020, "FCVTNT D->S /Z"),
        (0x64c3_a020, "FCVTLT S->D /Z"),
        (0x6500_8020, "BFADD"),
        (0x6501_8020, "BFSUB"),
        (0x6502_8020, "BFMUL"),
        (0x6506_8020, "BFMAX"),
        (0x6507_8020, "BFMIN"),
        (0x6522_0020, "BFMLA"),
        (0x6522_2020, "BFMLS"),
    ] {
        assert!(
            !matches!(decode(word, PC, &Persona::MAX).op, Op::Unallocated),
            "{what} ({word:#010x}) must decode now that the bit is advertised"
        );
    }

    // FSQRT /Z: 4.0 -> 2.0 and the inactive lane is zeroed.
    state.set_z_lane(1, SveSize::H, 0, 0x4400);
    state.set_z_lane(0, SveSize::H, 0, 0x1234);
    state.set_z_lane(0, SveSize::H, 1, 0x1234);
    state.set_pr(0, 1);
    step(&mut state, &mut memory, 0x645b_a020);
    assert_eq!(state.z_lane(0, SveSize::H, 0), 0x4000);
    assert_eq!(state.z_lane(0, SveSize::H, 1), 0, "the /Z class zeroes");

    // BFMLA /M: 1.0 + 2.0 * 3.0 = 7.0 in the active lane.
    let mut state = new_state();
    let mut memory = mem();
    state.set_z_lane(0, SveSize::H, 0, 0x3f80);
    state.set_z_lane(1, SveSize::H, 0, 0x4000);
    state.set_z_lane(2, SveSize::H, 0, 0x4040);
    state.set_pr(0, 1);
    step(&mut state, &mut memory, 0x6522_0020);
    assert_eq!(state.z_lane(0, SveSize::H, 0), 0x40e0);
}
