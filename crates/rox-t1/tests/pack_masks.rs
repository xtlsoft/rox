//! Per-bit live-mask NZCV packs: which bits each condition actually reads across a boundary.
//!
//! Every test here is differential (T0 is the oracle) *and* asserts the pack-mask histogram
//! [rox_t1::T1Stats::pack_masks], so a wrong bit position or an over-wide pack is caught even
//! when the branch outcome happens to agree. The shapes are written so that the only flag
//! reader reachable from a producer is a `B.cond` that starts its own block: that is the case
//! the partial pack exists for, and the case where a mistake would silently pack Z into the C
//! bit.

mod common;

use common::{DATA_OFF, check_with_config, run_with_config};
use rox_state::CpuState;
use rox_t1::{T1Config, T1Stats};

/// The default configuration with one block per basic block: these tests pin the
/// per-block flag, exit and stub shapes that superblocks would merge away.
fn basic_blocks() -> T1Config {
    T1Config {
        superblocks: false,
        ..T1Config::default()
    }
}

/// The Arm condition numbers in encoding order, with the tuple bits each one reads.
///
/// N is bit 3, Z bit 2, C bit 1 and V bit 0 of the mask, which is the architectural nibble
/// order (N at bit 31 of `CpuState::nzcv`). This table is written out independently of the
/// compiler's own so a wrong mapping cannot agree with itself.
const MATRIX: [(u32, u8); 14] = [
    (0, 0b0100),  // EQ  reads Z
    (1, 0b0100),  // NE  reads Z
    (2, 0b0010),  // CS  reads C
    (3, 0b0010),  // CC  reads C
    (4, 0b1000),  // MI  reads N
    (5, 0b1000),  // PL  reads N
    (6, 0b0001),  // VS  reads V
    (7, 0b0001),  // VC  reads V
    (8, 0b0110),  // HI  reads C and Z
    (9, 0b0110),  // LS  reads C and Z
    (10, 0b1001), // GE  reads N and V
    (11, 0b1001), // LT  reads N and V
    (12, 0b1101), // GT  reads Z, N and V
    (13, 0b1101), // LE  reads Z, N and V
];

/// Whether a PC-relative displacement fits the branch immediate fields used here.
fn displacement_ok(displacement: i32) -> bool {
    (-(1 << 18)..(1 << 18)).contains(&displacement)
}

/// `b.cond` by word displacement from the branch's own instruction.
fn b_cond(cond: u32, displacement: i32) -> u32 {
    assert!(displacement_ok(displacement));
    0x5400_0000 | (((displacement as u32) & 0x7ffff) << 5) | cond
}

/// `b` by word displacement from its own instruction.
fn b(displacement: i32) -> u32 {
    assert!(displacement_ok(displacement));
    0x1400_0000 | ((displacement as u32) & 0x03ff_ffff)
}

/// `cmp w0, w1`: the producer, writing all four flags.
const CMP_W0_W1: u32 = 0x6b01_001f;
/// `adds w5, w5, #1`: a writer, so its own entry needs no flags.
const ADDS_W5: u32 = 0x3100_04a5;
/// `adds w6, w6, #1`.
const ADDS_W6: u32 = 0x3100_04c6;
/// `hlt #0`: a boundary that observes the whole tuple.
const HLT: u32 = 0xd440_0000;

/// Register values whose `cmp w0, w1` produces every flag combination at least once, so both
/// arms of every condition are exercised.
const PAIRS: [(u64, u64); 8] = [
    (0, 0),
    (1, 2),
    (2, 1),
    (0x8000_0000, 1),
    (1, 0x8000_0000),
    (0x7fff_ffff, 0xffff_ffff),
    (5, 5),
    (0xffff_ffff, 0x8000_0000),
];

fn setup(base: u64, a: u64, b: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state.x[0] = a;
    state.x[1] = b;
    state
}

/// A producer whose taken arm is decided by a one-instruction `B.cond` block.
///
/// `text
/// 0:  cmp w0, w1
/// 1:  b.cond 8        ; the consumer block, which only knows the bits it tests
/// 2:  b 15            ; the other arm, a pass-through to the halt (needs all four bits)
/// 3..7: hlt           ; unreachable fillers
/// 8:  b.cond 12       ; one instruction, entered with the tuple
/// 9:  adds w5, w5, #1 ; consumer fallthrough: a writer, so it needs nothing at entry
/// 10: b 15
/// 11: hlt
/// 12: adds w6, w6, #1
/// 13: b 15
/// 14: hlt
/// 15: hlt
/// `
fn matrix_words(cond: u32, consumer_cond: u32) -> Vec<u32> {
    let mut words = vec![CMP_W0_W1, b_cond(cond, 7), b(13)];
    words.resize(8, HLT);
    words.push(b_cond(consumer_cond, 4)); // 8
    words.push(ADDS_W5); // 9: the consumer's fallthrough
    words.push(b(5)); // 10 -> 15
    words.push(HLT); // 11
    words.push(ADDS_W6); // 12: the consumer's taken arm
    words.push(b(2)); // 13 -> 15
    words.push(HLT); // 14
    words.push(HLT); // 15
    words
}

/// The partial entries of the pack-mask histogram, for a compact assertion message.
fn partial_masks(stats: &T1Stats) -> Vec<(u8, u64)> {
    (0..16u8)
        .filter(|&mask| mask != 0b1111 && stats.pack_masks[usize::from(mask)] != 0)
        .map(|mask| (mask, stats.pack_masks[usize::from(mask)]))
        .collect()
}

/// Every condition crossing a boundary reads exactly its own bits, and the branch it decides is
/// still the one T0 takes.
#[test]
fn every_condition_packs_only_the_bits_it_reads() {
    for (cond, mask) in MATRIX {
        // The consumer tests the same bit mask as the producer's condition, once in each
        // polarity, so both of its arms are exercised while the pack mask stays the same.
        let mut taken = 0;
        let mut not_taken = 0;
        for consumer_cond in [cond, cond ^ 1] {
            let words = matrix_words(cond, consumer_cond);
            for &(a, b) in &PAIRS {
                let label = format!("cond {cond} a={a:#x} b={b:#x}");
                let outcome = check_with_config(
                    &label,
                    &words,
                    &[],
                    &|base| setup(base, a, b),
                    basic_blocks(),
                );
                let stats = outcome.stats;
                assert_eq!(
                    partial_masks(&stats),
                    vec![(mask, 1)],
                    "{label}: expected one partial pack of {mask:#06b}, got {:?} (all {:?})",
                    partial_masks(&stats),
                    stats.pack_masks
                );
                assert_eq!(stats.partial_packs, 1, "{label}");
                assert!(
                    stats.pack_masks[0b1111] >= 1,
                    "{label}: the boundary arm must still pack all four bits ({:?})",
                    stats.pack_masks
                );
                if outcome.t1.x[5] != 0 {
                    taken += 1;
                }
                if outcome.t1.x[6] != 0 {
                    not_taken += 1;
                }
                // When the consumer ran, it was entered with the tuple rather than with a popfq
                // restore: that is what makes the partial pack sufficient.
                if outcome.t1.x[5] != 0 || outcome.t1.x[6] != 0 {
                    assert!(stats.direct_entries >= 1, "{label}: no parked entry");
                    assert_eq!(stats.restores, 0, "{label}: the tuple should be enough");
                }
            }
        }
        assert!(taken > 0, "cond {cond} never took the consumer's branch");
        assert!(not_taken > 0, "cond {cond} never fell through the consumer");
    }
}

/// Two different partial needs from the same producer block, one per exit arm.
///
/// `text
/// 0:  cmp w0, w1
/// 1:  b.eq 6       ; arm 1 packs Z only
/// 2:  b.hi 11      ; arm 2 packs C and Z only
/// 3:  adds w8, w8, #1   ; block 2's fallthrough: a writer, so it needs nothing at entry
/// 4:  b 16
/// 5:  hlt
/// 6:  b.eq 14      ; Z consumer (both its successors are writers)
/// 7:  adds w5, w5, #1
/// 8:  b 16
/// 9..10: hlt
/// 11: b.hi 14      ; C+Z consumer
/// 12: adds w6, w6, #1
/// 13: b 16
/// 14: adds w7, w7, #1
/// 15: b 16
/// 16: hlt
/// `
#[test]
fn two_partial_needs_from_one_producer() {
    let mut words = vec![HLT; 17];
    words[0] = CMP_W0_W1;
    words[1] = b_cond(0, 5); // 1 -> 6
    words[2] = b_cond(8, 9); // 2 -> 11
    words[3] = 0x3100_0508; // adds w8, w8, #1
    words[4] = b(12); // 4 -> 16
    words[6] = b_cond(0, 8); // 6 -> 14
    words[7] = ADDS_W5;
    words[8] = b(8); // 8 -> 16
    words[11] = b_cond(8, 3); // 11 -> 14
    words[12] = ADDS_W6;
    words[13] = b(3); // 13 -> 16
    words[14] = 0x3100_04e7; // adds w7, w7, #1
    words[15] = b(1); // 15 -> 16
    words[16] = HLT;
    for &(a, b) in &PAIRS {
        let label = format!("diamond a={a:#x} b={b:#x}");
        let outcome = check_with_config(
            &label,
            &words,
            &[],
            &|base| setup(base, a, b),
            basic_blocks(),
        );
        let stats = outcome.stats;
        assert_eq!(
            partial_masks(&stats),
            vec![(0b0100, 1), (0b0110, 1)],
            "{label}: expected Z and C+Z partial packs, got {:?}",
            stats.pack_masks
        );
        assert_eq!(stats.partial_packs, 2, "{label}");
        // The producer itself never packs all four: both of its arms are partial. Only the
        // executed writer block packs full, at its own exit into the halt.
        assert!(
            stats.pack_masks[0b1111] <= 1,
            "{label}: the producer's arms must not pack all four bits ({:?})",
            stats.pack_masks
        );
    }
}

/// The kill switch restores the boolean analysis and the ten-instruction full pack.
#[test]
fn the_pack_mask_kill_switch_packs_all_four_bits() {
    for (cond, _mask) in MATRIX {
        let words = matrix_words(cond, cond);
        for &(a, b) in &PAIRS {
            let outcome = check_with_config(
                &format!("kill cond {cond} a={a:#x}"),
                &words,
                &[],
                &|base| setup(base, a, b),
                T1Config {
                    pack_masks: false,
                    ..basic_blocks()
                },
            );
            assert_eq!(outcome.stats.partial_packs, 0);
            assert!(
                outcome.stats.pack_masks[0b1111] >= 1,
                "cond {cond}: the kill switch must keep the full pack"
            );
            assert!(
                outcome.stats.pack_masks[..0b1111]
                    .iter()
                    .all(|&count| count == 0),
                "cond {cond}: the kill switch must not emit a narrow pack ({:?})",
                outcome.stats.pack_masks
            );
        }
    }
}

/// Without the direct-condition lowering no block is entered with the tuple, so no pack may be
/// partial either.
#[test]
fn the_direct_condition_kill_switch_also_disables_partial_packs() {
    let words = matrix_words(0, 1);
    let outcome = check_with_config(
        "no direct conditions",
        &words,
        &[],
        &|base| setup(base, 3, 4),
        T1Config {
            direct_conditions: false,
            ..basic_blocks()
        },
    );
    assert_eq!(outcome.stats.partial_packs, 0);
    assert!(outcome.stats.pack_masks[0b1111] >= 1);
    assert!(
        outcome.stats.pack_masks[..0b1111]
            .iter()
            .all(|&count| count == 0),
        "{:?}",
        outcome.stats.pack_masks
    );
}

/// A partial tuple must never be the only thing a boundary sees: as soon as a full observation
/// (a halt, a syscall, an untrusted return) is reachable without an intervening flag write, the
/// analysis has to ask for all four bits again.
#[test]
fn a_partial_pack_never_reaches_a_boundary() {
    // 0 cmp w0, w1
    // 1 b.eq 4       ; the consumer's successors are both halts, so it needs all four bits
    // 2 hlt
    // 3 hlt
    // 4 b.eq 6
    // 5 hlt
    // 6 hlt
    let words = vec![CMP_W0_W1, b_cond(0, 3), HLT, HLT, b_cond(0, 2), HLT, HLT];
    let outcome = check_with_config(
        "partial into a boundary",
        &words,
        &[],
        &|base| setup(base, 3, 4),
        basic_blocks(),
    );
    assert_eq!(
        outcome.stats.partial_packs, 0,
        "{:?}",
        outcome.stats.pack_masks
    );
    assert!(outcome.stats.pack_masks[0b1111] >= 1);
}

/// A consumer that unpacks the tuple into EFLAGS needs every bit: CSEL and CCMP read the flags
/// before writing them, so a partial pack would install garbage in the host flags.
#[test]
fn a_select_and_a_conditional_compare_need_the_whole_tuple() {
    // cmp w0, w1 ; b.eq 6 ; b 8 ; hlt ; hlt ; hlt ; csel w3, w4, w5, eq ; b 8 ; hlt
    let csel_words = vec![
        CMP_W0_W1,
        b_cond(0, 4),
        b(6),
        HLT,
        HLT,
        HLT,
        0x1a85_0083, // csel w3, w4, w5, eq
        b(1),
        HLT,
    ];
    // cmp w0, w1 ; b.eq 5 ; b 7 ; hlt ; hlt ; ccmp w0, w1, #0, eq ; b 7 ; hlt
    let ccmp_words = vec![
        CMP_W0_W1,
        b_cond(0, 3),
        b(4),
        HLT,
        HLT,
        0x3a41_0000, // ccmp w0, w1, #0, eq
        b(1),
        HLT,
    ];
    for (label, words) in [("csel", csel_words), ("ccmp", ccmp_words)] {
        for &(a, b) in &PAIRS {
            let outcome = check_with_config(
                &format!("{label} a={a:#x}"),
                &words,
                &[],
                &|base| setup(base, a, b),
                basic_blocks(),
            );
            assert_eq!(
                outcome.stats.partial_packs, 0,
                "{label}: {:?}",
                outcome.stats.pack_masks
            );
        }
    }
}

/// The mask does not depend on chaining: an unchained run still serves the parked entry from
/// the tuple, and the partial pack is the same.
#[test]
fn partial_packs_work_unchained() {
    let words = matrix_words(0, 1);
    let outcome = check_with_config(
        "unchained",
        &words,
        &[],
        &|base| setup(base, 3, 4),
        T1Config {
            chain: false,
            ..basic_blocks()
        },
    );
    assert_eq!(outcome.stats.partial_packs, 1);
    assert_eq!(partial_masks(&outcome.stats), vec![(0b0100, 1)]);
}

/// The value cache borrows r8..r10, which the pack never touches; both features together must
/// still be exact.
#[test]
fn partial_packs_agree_with_the_value_cache() {
    let words = matrix_words(9, 8);
    for &(a, b) in &PAIRS {
        let outcome = run_with_config(
            &words,
            &[],
            &|base| setup(base, a, b),
            T1Config {
                value_cache: true,
                ..basic_blocks()
            },
        );
        common::assert_same("value cache", &outcome);
        assert_eq!(outcome.stats.partial_packs, 1);
    }
}
