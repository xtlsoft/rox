//! Conditional exits that decide their condition straight from the stored NZCV tuple.
//!
//! The T1 block ABI keeps the architectural flags in `CpuState::nzcv` at every block boundary.
//! A block that only needs them to decide its terminating `B.cond` therefore does not have to
//! unpack them into EFLAGS: [`T1Config::direct_conditions`] makes it read N, Z, C and V out of
//! the tuple with one or two bit tests, leave the tuple untouched at both exits, and skip both
//! the entry restore and the exit pack. These tests pin that path against T0 for all sixteen
//! NZCV tuples, every condition, both branch widths, and the chained, paired and indirect ways
//! of entering such a block, with the kill switch on and off.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{T1, T1Config, T1Stats};

/// The default configuration with one block per basic block: these tests pin the
/// per-block flag, exit and stub shapes that superblocks would merge away.
fn basic_blocks() -> T1Config {
    T1Config {
        superblocks: false,
        ..T1Config::default()
    }
}

/// `cmp x1, x2` (a flag producer).
const CMP: u32 = 0xeb02_003f;
/// `movz x3, #0xa` (the not-taken marker).
const MOVZ_A: u32 = 0xd280_0143;
/// `movz x3, #0xb` (the taken marker).
const MOVZ_B: u32 = 0xd280_0163;
/// `b +8` (over the taken arm).
const B_END: u32 = 0x1400_0002;
/// `nop`.
const NOP: u32 = 0xd503_201f;
/// `ret`.
const RET: u32 = 0xd65f_03c0;
/// `hlt #0`.
const HLT: u32 = 0xd440_0000;

/// All sixteen NZCV tuples, in architectural bit positions.
const TUPLES: [u32; 16] = [
    0x0000_0000,
    0x1000_0000,
    0x2000_0000,
    0x3000_0000,
    0x4000_0000,
    0x5000_0000,
    0x6000_0000,
    0x7000_0000,
    0x8000_0000,
    0x9000_0000,
    0xa000_0000,
    0xb000_0000,
    0xc000_0000,
    0xd000_0000,
    0xe000_0000,
    0xf000_0000,
];

/// `b.cond` with a forward displacement of `imm19` instructions.
fn b_cond(cond: u32, imm19: u32) -> u32 {
    0x5400_0000 | (imm19 << 5) | cond
}

/// `cbz`/`cbnz`, 32- or 64-bit, with a forward displacement of `imm19` instructions.
fn cbz(rt: u32, imm19: u32, is_64: bool, nonzero: bool) -> u32 {
    let base = match (is_64, nonzero) {
        (true, false) => 0xb400_0000,
        (true, true) => 0xb500_0000,
        (false, false) => 0x3400_0000,
        (false, true) => 0x3500_0000,
    };
    base | (imm19 << 5) | rt
}

/// `tbz`/`tbnz` of bit `bit` with a forward displacement of `imm14` instructions.
fn tbz(rt: u32, bit: u32, imm14: u32, nonzero: bool) -> u32 {
    let opcode = if nonzero { 0x3700_0000 } else { 0x3600_0000 };
    opcode | (((bit >> 5) & 1) << 31) | ((bit & 0x1f) << 19) | (imm14 << 5) | rt
}

/// `br xN`.
fn br(rn: u32) -> u32 {
    0xd61f_0000 | (rn << 5)
}

/// Evaluate an Arm condition against an NZCV word, independently of rox-state and rox-t1.
fn arm_condition(cond: u32, nzcv: u32) -> bool {
    let n = nzcv & (1 << 31) != 0;
    let z = nzcv & (1 << 30) != 0;
    let c = nzcv & (1 << 29) != 0;
    let v = nzcv & (1 << 28) != 0;
    match cond {
        0 => z,
        1 => !z,
        2 => c,
        3 => !c,
        4 => n,
        5 => !n,
        6 => v,
        7 => !v,
        8 => c && !z,
        9 => !c || z,
        10 => n == v,
        11 => n != v,
        12 => !z && n == v,
        13 => z || n != v,
        // AL and NV are both "always" on A64.
        _ => true,
    }
}

fn state_for(base: u64, nzcv: u32) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state.nzcv = nzcv;
    state
}

/// The configuration under test: the direct path on or off, everything else identical.
fn config(direct: bool) -> T1Config {
    T1Config {
        direct_conditions: direct,
        ..basic_blocks()
    }
}

/// Translate one block and report the flag-work counters it emitted.
fn compile_stats(words: &[u32], nzcv: u32, config: T1Config) -> T1Stats {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state_for(mem.base(), nzcv);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the test block compiles");
    jit.stats()
}

#[test]
fn every_condition_from_every_tuple_at_block_entry() {
    // `b.cond` is the block's first instruction, so `CpuState::nzcv` is the only flag source:
    // this is exactly the direct-condition entry. The branch's taken arm writes x3 = 0xb, the
    // not-taken arm leaves x3 = 0, and the independent evaluator says which one T0 must pick.
    for &nzcv in &TUPLES {
        for cond in 0..14u32 {
            let words = [b_cond(cond, 3), MOVZ_A, B_END, MOVZ_B, HLT];
            for direct in [true, false] {
                let label = format!("cond {cond} tuple {nzcv:#x} direct {direct}");
                let outcome = check_with_config(
                    &label,
                    &words,
                    &[],
                    &|base| state_for(base, nzcv),
                    config(direct),
                );
                assert_eq!(
                    outcome.t1.x[3],
                    if arm_condition(cond, nzcv) { 0xb } else { 0xa },
                    "{label}: wrong path"
                );
            }
        }
    }
}

#[test]
fn the_direct_path_replaces_the_entry_restore() {
    // One `b.cond` block: with the switch on it is entered parked and decides from the tuple,
    // so it neither restores NZCV nor packs it again. With the switch off it restores at entry
    // and packs at both arms, which is the pre-change code.
    let words = [b_cond(8, 3), MOVZ_A, B_END, MOVZ_B, HLT];
    let direct = compile_stats(&words, 0x9000_0000, config(true));
    assert_eq!(
        direct.direct_entries, 1,
        "the branch block is entered parked"
    );
    assert_eq!(direct.direct_conditions, 1, "the condition reads the tuple");
    assert_eq!(direct.restores, 0, "no EFLAGS unpack");
    assert_eq!(direct.materialisations, 0, "no NZCV pack at either arm");
    let indirect = compile_stats(&words, 0x9000_0000, config(false));
    assert_eq!(indirect.direct_entries, 0);
    assert_eq!(indirect.direct_conditions, 0);
    assert_eq!(indirect.restores, 1, "the kill switch restores at entry");
    assert_eq!(
        indirect.materialisations, 2,
        "the kill switch packs NZCV at both arms"
    );
}

#[test]
fn a_chain_of_conditional_branches_pays_for_flags_once() {
    // cmp x1,x2 ; b L ; L: b.eq T ; b E ; T: movz x3,#0xb ; E: hlt
    // The compare's block packs the tuple once; the branch block that follows reads it from
    // CpuState, decides its condition with bit tests and leaves the tuple alone, so the two
    // blocks together cost one pack and no restore. The kill switch restores the tuple into
    // EFLAGS at the branch block and packs it again on both of its arms.
    let words = [CMP, 0x1400_0002, MOVZ_A, b_cond(0, 2), B_END, MOVZ_B, HLT];
    for &nzcv in &[0x6000_0000u32, 0x9000_0000] {
        for direct in [true, false] {
            let label = format!("chain tuple {nzcv:#x} direct {direct}");
            let outcome = check_with_config(
                &label,
                &words,
                &[],
                &|base| {
                    let mut state = state_for(base, nzcv);
                    state.x[1] = 5;
                    state.x[2] = 5;
                    state
                },
                config(direct),
            );
            assert_eq!(outcome.t1.x[3], 0xb, "{label}: eq must be taken");
        }
    }
    // Only the first block is compiled here (the rest need the guest to run), so the counters
    // are checked on the two blocks the chain starts with, compiled in run order.
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state_for(mem.base(), 0x6000_0000);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config(true));
    let first = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the compare block compiles");
    assert_eq!(jit.stats().materialisations, 1, "the compare packs once");
    let branch = jit
        .compile(
            &mut cache,
            &state,
            &mem,
            first.guest_pc + 12,
            Persona::baseline(),
        )
        .expect("the branch block compiles");
    assert_eq!(branch.guest_pc, first.guest_pc + 12);
    let stats = jit.stats();
    assert_eq!(
        stats.direct_entries, 1,
        "the branch block is entered parked"
    );
    assert_eq!(stats.direct_conditions, 1);
    assert_eq!(stats.restores, 0, "nothing unpacks the tuple");
    assert_eq!(
        stats.materialisations, 1,
        "the branch block adds no pack of its own"
    );
}

#[test]
fn a_local_producer_still_decides_from_eflags() {
    // cmp x1,x2 ; b.cond taken ; ...  The producer is in the same block, so the condition comes
    // from EFLAGS and the direct path does not fire; both switch settings must agree with T0.
    let pairs: [(u64, u64); 7] = [
        (0, 0),
        (1, 2),
        (u64::MAX, 1),
        (0, 1),
        (0x8000_0000_0000_0000, 1),
        (0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
        (5, 5),
    ];
    for &(a, b) in &pairs {
        for cond in 0..14u32 {
            let words = [CMP, b_cond(cond, 3), MOVZ_A, B_END, MOVZ_B, HLT];
            for direct in [true, false] {
                let label = format!("producer cond {cond} ({a:#x},{b:#x}) direct {direct}");
                let outcome = check_with_config(
                    &label,
                    &words,
                    &[],
                    &|base| {
                        let mut state = state_for(base, 0);
                        state.x[1] = a;
                        state.x[2] = b;
                        state
                    },
                    config(direct),
                );
                let expected = arm_condition(cond, outcome.t0.nzcv);
                assert_eq!(
                    outcome.t1.x[3],
                    if expected { 0xb } else { 0xa },
                    "{label}: T0 nzcv {:#x}",
                    outcome.t0.nzcv
                );
            }
        }
    }
    let stats = compile_stats(
        &[CMP, b_cond(0, 3), MOVZ_A, B_END, MOVZ_B, HLT],
        0,
        config(true),
    );
    assert_eq!(stats.direct_entries, 0, "the block starts with a producer");
    assert_eq!(stats.direct_conditions, 0);
    assert_eq!(
        stats.restores, 0,
        "a producer does not need an entry restore"
    );
}

#[test]
fn always_encodings_become_unconditional_exits() {
    // `b.al` and `b.nv` are the two always encodings: no tuple bit decides them, so the direct
    // form is a plain exit in both cases.
    for cond in [14u32, 15] {
        let words = [b_cond(cond, 3), MOVZ_A, B_END, MOVZ_B, HLT];
        for direct in [true, false] {
            let label = format!("always {cond} direct {direct}");
            let outcome = check_with_config(
                &label,
                &words,
                &[],
                &|base| state_for(base, 0x4000_0000),
                config(direct),
            );
            assert_eq!(outcome.t1.x[3], 0xb, "{label}: must be taken");
        }
        let stats = compile_stats(&words, 0x4000_0000, config(true));
        assert_eq!(
            stats.direct_entries, 1,
            "cond {cond} is still a parked entry"
        );
        assert_eq!(stats.materialisations, 0);
    }
}

#[test]
fn cbz_and_cbnz_compare_the_guest_value_directly() {
    // cbz/cbnz of x9 or w9, taken arm writes x3 = 0xb. The W form only sees the low word, so a
    // value of 0x1_0000_0000 is zero for W and non-zero for X: that is what makes the width
    // test worthwhile. rt = 0 exercises the home-register form, rt = 9 the CpuState form and
    // rt = 31 the architectural zero.
    let values: [u64; 6] = [
        0,
        1,
        0x1_0000_0000,
        0xffff_ffff,
        0xffff_ffff_0000_0000,
        0x8000_0000_0000_0000,
    ];
    for &value in &values {
        for &rt in &[0u32, 9, 31] {
            for is_64 in [true, false] {
                for nonzero in [false, true] {
                    let words = [cbz(rt, 3, is_64, nonzero), MOVZ_A, B_END, MOVZ_B, HLT];
                    // XZR is zero whatever the value column says, and the W form never sees
                    // the upper half.
                    let seen = if rt == 31 {
                        0
                    } else if is_64 {
                        value
                    } else {
                        value & 0xffff_ffff
                    };
                    let taken = (seen == 0) != nonzero;
                    for direct in [true, false] {
                        let label = format!(
                            "cbz rt {rt} value {value:#x} 64 {is_64} nonzero {nonzero} direct {direct}"
                        );
                        let outcome = check_with_config(
                            &label,
                            &words,
                            &[],
                            &|base| {
                                let mut state = state_for(base, 0);
                                if rt != 31 {
                                    state.x[rt as usize] = value;
                                }
                                state
                            },
                            config(direct),
                        );
                        assert_eq!(
                            outcome.t1.x[3],
                            if taken { 0xb } else { 0xa },
                            "{label}: wrong path"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn tbz_and_tbnz_test_every_bit() {
    // Every bit 0..63 of a home register (x0 = rbx), a second home that needs a REX.B prefix
    // (x1 = r12) and a CpuState register (x9), against a value with only that bit set and one
    // with only that bit clear: together they expose a wrong bit index, a wrong mask, a lost
    // prefix or a shift that reached the wrong half.
    for bit in 0..64u32 {
        let values: [u64; 2] = [1u64 << bit, !(1u64 << bit)];
        for &value in &values {
            for &rt in &[0u32, 1, 9] {
                for nonzero in [false, true] {
                    let seen = if rt == 31 { 0 } else { value };
                    let taken = ((seen >> bit) & 1 != 0) == nonzero;
                    let words = [tbz(rt, bit, 3, nonzero), MOVZ_A, B_END, MOVZ_B, HLT];
                    for direct in [true, false] {
                        let label = format!(
                            "tbz bit {bit} rt {rt} value {value:#x} nonzero {nonzero} direct {direct}"
                        );
                        let outcome = check_with_config(
                            &label,
                            &words,
                            &[],
                            &|base| {
                                let mut state = state_for(base, 0);
                                if rt != 31 {
                                    state.x[rt as usize] = value;
                                }
                                state
                            },
                            config(direct),
                        );
                        assert_eq!(
                            outcome.t1.x[3],
                            if taken { 0xb } else { 0xa },
                            "{label}: wrong path"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_chained_branch_block_reads_the_tuple_it_was_handed() {
    // cmp x1,x2 ; b L ; L: b.eq T ; b E ; T: movz x3,#0xb ; E: hlt
    // The chained edge into L carries the tuple, and L's two chained exits hand on the same one.
    for &nzcv in &TUPLES {
        for &eq in &[true, false] {
            let words = [CMP, 0x1400_0002, MOVZ_A, b_cond(0, 2), B_END, MOVZ_B, HLT];
            let (a, b) = if eq { (3u64, 3u64) } else { (3, 4) };
            // The taken arm is the only one that writes x3 here, so "not taken" leaves it zero.
            let expected = if eq { 0xb } else { 0 };
            for direct in [true, false] {
                let label = format!("chained tuple {nzcv:#x} eq {eq} direct {direct}");
                let outcome = check_with_config(
                    &label,
                    &words,
                    &[],
                    &|base| {
                        let mut state = state_for(base, nzcv);
                        state.x[1] = a;
                        state.x[2] = b;
                        state
                    },
                    config(direct),
                );
                assert_eq!(outcome.t1.x[3], expected, "{label}");
            }
        }
    }
}

#[test]
fn a_paired_callee_reads_the_tuple_at_its_entry() {
    // cmp x1,x2 ; bl func ; movz x3,#1 ; hlt ; func: b.ne T ; ret ; T: ret
    // The call is paired through the host stack, so the callee's first instruction is the
    // conditional branch of a block that starts parked; both of its arms return to the landing
    // pad. The caller packs the tuple once for the callee, and the callee must not have to.
    const BL_FUNC: u32 = 0x9400_0004; // bl +16 from pc 4
    let words = [
        CMP,
        BL_FUNC,      // 0x04: bl func (0x14)
        HLT,          // 0x08: the landing pad continues here
        NOP,          // 0x0c
        NOP,          // 0x10
        b_cond(1, 3), // 0x14: func: b.ne T (0x20)
        0xd280_0143,  // 0x18: movz x3, #0xa
        RET,          // 0x1c
        0xd280_0163,  // 0x20: T: movz x3, #0xb
        RET,          // 0x24
    ];
    for &(a, b) in &[(4u64, 4u64), (4, 5)] {
        for direct in [true, false] {
            let label = format!("paired ({a},{b}) direct {direct}");
            let outcome = check_with_config(
                &label,
                &words,
                &[],
                &|base| {
                    let mut state = state_for(base, 0x3000_0000);
                    state.x[1] = a;
                    state.x[2] = b;
                    state
                },
                config(direct),
            );
            assert_eq!(
                outcome.t1.x[3],
                if a == b { 0xa } else { 0xb },
                "{label}: the branch inside the callee picked the wrong arm"
            );
        }
    }
}

#[test]
fn an_indirectly_dispatched_branch_block_reads_the_tuple() {
    // cmp x1,x2 ; br x9 ; L: b.ls T ; movz x3,#0xa ; b E ; T: movz x3,#0xb ; E: hlt
    // The shadow-map probe jumps straight into L's body, which starts parked, so the tuple the
    // compare packed is what decides b.ls.
    let words = [CMP, br(9), b_cond(9, 3), MOVZ_A, B_END, MOVZ_B, HLT];
    for &(a, b) in &[(0u64, 1u64), (1, 2), (7, 7)] {
        let expected = if a <= b { 0xb } else { 0xa };
        for direct in [true, false] {
            for dispatch in [true, false] {
                let label = format!("indirect ({a},{b}) direct {direct} probe {dispatch}");
                let outcome = check_with_config(
                    &label,
                    &words,
                    &[],
                    &|base| {
                        let mut state = state_for(base, 0x2000_0000);
                        state.x[1] = a;
                        state.x[2] = b;
                        state.x[9] = base + CODE_OFF as u64 + 8;
                        state
                    },
                    T1Config {
                        direct_conditions: direct,
                        indirect_dispatch: dispatch,
                        ..basic_blocks()
                    },
                );
                assert_eq!(outcome.t1.x[3], expected, "{label}");
            }
        }
    }
}

#[test]
fn a_second_predecessor_still_finds_a_correct_tuple() {
    // Two paths reach the same branch block: one through a chained edge from the compare, one
    // from an unrelated block that leaves the flags dead. Both must agree with T0.
    //   cmp x1,x2 ; b.eq L2 ; b L1 ; L1: movz x9,#1 ; b L2 ; L2: b.ls T ; ...
    let words = [
        CMP,          // 0x00
        b_cond(0, 4), // 0x04: b.eq L2 (0x14)
        0x1400_0001,  // 0x08: b L1 (0x0c)
        0xd280_0029,  // 0x0c: L1: movz x9, #1
        0x1400_0001,  // 0x10: b L2 (0x14)
        b_cond(9, 3), // 0x14: L2: b.ls T (0x20)
        MOVZ_A,       // 0x18
        B_END,        // 0x1c: b E (0x24)
        MOVZ_B,       // 0x20: T
        HLT,          // 0x24: E
    ];
    for &(a, b) in &[(2u64, 1u64), (1, 2), (9, 9), (0, 0)] {
        for direct in [true, false] {
            let label = format!("two predecessors ({a},{b}) direct {direct}");
            let outcome = check_with_config(
                &label,
                &words,
                &[],
                &|base| {
                    let mut state = state_for(base, 0x5000_0000);
                    state.x[1] = a;
                    state.x[2] = b;
                    state
                },
                config(direct),
            );
            // LS holds exactly when a <= b, whichever of the two paths reached the branch.
            if a <= b {
                assert_eq!(outcome.t1.x[3], 0xb, "{label}: ls must be taken");
            } else {
                assert_eq!(outcome.t1.x[3], 0xa, "{label}: the compare's flags win");
            }
        }
    }
}

#[test]
fn the_direct_form_survives_every_exit_configuration() {
    // A parked block leaves CpuState::nzcv untouched, so the exit convention it relies on is
    // only the tuple's: no chaining (one block per run_block), no call pairing, no shadow
    // dispatch and no flag liveness must all still agree with T0.
    // cmp x1,x2 ; b.eq L1 ; b E ; L1: b.ls T ; b E ; T: movz x3,#0xb ; E: hlt
    let words = [
        CMP,          // 0x00
        b_cond(0, 2), // 0x04: b.eq L1 (0x0c)
        0x1400_0001,  // 0x08: b L1 (0x0c)
        b_cond(9, 2), // 0x0c: L1: b.ls T (0x14)
        0x1400_0002,  // 0x10: b E (0x18)
        MOVZ_B,       // 0x14: T
        HLT,          // 0x18: E
    ];
    for &(a, b) in &[(2u64, 1u64), (1, 2), (9, 9)] {
        for chain in [true, false] {
            for liveness in [true, false] {
                for direct in [true, false] {
                    let label = format!(
                        "exits ({a},{b}) chain {chain} liveness {liveness} direct {direct}"
                    );
                    let outcome = check_with_config(
                        &label,
                        &words,
                        &[],
                        &|base| {
                            let mut state = state_for(base, 0x7000_0000);
                            state.x[1] = a;
                            state.x[2] = b;
                            state
                        },
                        T1Config {
                            chain,
                            call_pairing: chain,
                            indirect_dispatch: chain,
                            flag_liveness: liveness,
                            direct_conditions: direct,
                            ..basic_blocks()
                        },
                    );
                    // a <= b takes b.ls, which writes the 0xb marker; otherwise x3 stays zero.
                    assert_eq!(outcome.t1.x[3], if a <= b { 0xb } else { 0 }, "{label}");
                }
            }
        }
    }
}

#[test]
fn the_kill_switch_generates_the_pre_change_code() {
    // The two configurations must differ in exactly the flag work: same guest results, different
    // counters, and the switch must be inert under the AbiFlags policy (where the tuple is dead
    // at boundaries and the direct form must never be used).
    let words = [b_cond(6, 3), MOVZ_A, B_END, MOVZ_B, HLT];
    let direct = compile_stats(&words, 0x1000_0000, config(true));
    let off = compile_stats(&words, 0x1000_0000, config(false));
    assert!(
        direct.code_bytes < off.code_bytes,
        "the direct form is smaller"
    );
    assert_eq!(direct.restores, 0);
    assert_eq!(off.restores, 1);
    let abi = compile_stats(
        &words,
        0x1000_0000,
        T1Config {
            direct_conditions: true,
            flags_policy: rox_t1::FlagsPolicy::AbiFlags,
            ..basic_blocks()
        },
    );
    assert_eq!(abi.direct_entries, 0, "AbiFlags has no authoritative tuple");
    assert_eq!(abi.direct_conditions, 0);
}
