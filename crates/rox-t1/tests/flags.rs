//! Condition-flag tests: polarity for every Arm condition after an add, a sub and a logic
//! producer, compared against T0 and checked against an independent condition evaluator.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check, check_with_config, new_cache};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{T1 as TemplateJit, T1Config};

/// The default configuration with one block per basic block: these tests pin the
/// per-block flag, exit and stub shapes that superblocks would merge away.
fn basic_blocks() -> T1Config {
    T1Config {
        superblocks: false,
        ..T1Config::default()
    }
}

/// Prologues that produce flags: adds x0,x1,x2, subs x0,x1,x2, ands x0,x1,x2.
const ADDS: u32 = 0xab02_0020;
const SUBS: u32 = 0xeb02_0020;
const ANDS: u32 = 0xea02_0020;

/// b.cond with a 12-byte forward displacement (to the movz x3,#0xb below).
const B_COND: u32 = 0x5400_0060;
/// b with an 8-byte forward displacement (over the taken arm).
const B_END: u32 = 0x1400_0002;
/// movz x3,#0xa
const MOVZ_A: u32 = 0xd280_0143;
/// movz x3,#0xb
const MOVZ_B: u32 = 0xd280_0163;
/// hlt #0
const HLT: u32 = 0xd440_0000;

/// The Arm condition numbers in encoding order.
const CONDITIONS: [u32; 14] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];

/// Evaluate an Arm condition against an NZCV word, independently of rox-state.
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
        _ => true,
    }
}

fn state_for(base: u64, a: u64, b: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + common::DATA_OFF as u64 + 0x400;
    state.x[1] = a;
    state.x[2] = b;
    state
}

#[test]
fn polarity_after_add_sub_and_logical() {
    let pairs: [(u64, u64); 6] = [
        (0, 0),
        (1, 2),
        (u64::MAX, 1),
        (0, 1),
        (0x8000_0000_0000_0000, 1),
        (0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
    ];
    for (name, producer) in [("adds", ADDS), ("subs", SUBS), ("ands", ANDS)] {
        let mut taken = 0;
        let mut not_taken = 0;
        for &(a, b) in &pairs {
            for cond in CONDITIONS {
                let words = [producer, B_COND | cond, MOVZ_A, B_END, MOVZ_B, HLT];
                let label = format!("{name} cond {cond}");
                let outcome = check(&label, &words, &[], &|base| state_for(base, a, b));
                let expected = arm_condition(cond, outcome.t0.nzcv);
                let landed = outcome.t1.x[3] == 0xb;
                assert_eq!(
                    landed, expected,
                    "{label}: wrong path (nzcv {:#x}, x3 {:#x})",
                    outcome.t0.nzcv, outcome.t1.x[3]
                );
                if landed {
                    taken += 1;
                } else {
                    not_taken += 1;
                }
            }
        }
        assert!(taken > 0, "{name} never took the branch");
        assert!(not_taken > 0, "{name} always took the branch");
    }
}

#[test]
fn every_condition_at_block_entry() {
    // b.cond is the first instruction of the block, so the flags must be restored from
    // CpuState::nzcv: this is the block-boundary convention under test.
    const SEEDS: [u32; 4] = [0x0000_0000, 0xf000_0000, 0x6000_0000, 0x9000_0000];
    for seed in SEEDS {
        for cond in CONDITIONS {
            let words = [B_COND | cond, MOVZ_A, B_END, MOVZ_B, HLT];
            let outcome = check(
                &format!("entry cond {cond} seed {seed:#x}"),
                &words,
                &[],
                &|base| {
                    let mut state = state_for(base, 0, 0);
                    state.nzcv = seed;
                    state
                },
            );
            assert_eq!(
                outcome.t1.x[3] == 0xb,
                arm_condition(cond, seed),
                "entry cond {cond} with nzcv {seed:#x}"
            );
        }
    }
}

#[test]
fn flags_cross_a_block_boundary() {
    // cmp x1,x2 ; b.ne taken ; cset x0,eq ; b end ; taken: cset x3,ne ; end: hlt
    const WORDS: &[u32] = &[
        0xeb02003f, 0x54000061, 0x9a9f17e0, 0x14000002, 0x9a9f07e3, 0xd4400000,
    ];
    for &(a, b) in &[(5u64, 5u64), (5, 6)] {
        let outcome = check("cross_block", WORDS, &[], &|base| state_for(base, a, b));
        assert!(outcome.blocks >= 2, "expected at least two blocks");
        if a == b {
            assert_eq!(outcome.t1.x[0], 1);
            assert_eq!(outcome.t1.x[3], 0);
        } else {
            assert_eq!(outcome.t1.x[0], 0);
            assert_eq!(outcome.t1.x[3], 1);
        }
    }
}

#[test]
fn logic_producer_clears_carry() {
    // ands x0,x1,x2 ; b.hs taken ; movz x3,#0xa ; b end ; taken: movz x3,#0xb ; end: hlt
    // A logic producer sets C = 0, so HS must not be taken; x86's CF is also 0, which is the
    // opposite polarity, so this needs the stc normalisation.
    const B_HS: u32 = 0x5400_0062;
    let words = [ANDS, B_HS, MOVZ_A, B_END, MOVZ_B, HLT];
    let outcome = check("logic_carry", &words, &[], &|base| {
        state_for(base, 0xf0f0_f0f0_f0f0_f0f0, 0x0f0f_0f0f_0f0f_0f0f)
    });
    assert_eq!(outcome.t0.nzcv & (1 << 29), 0, "logic must clear C");
    assert_eq!(outcome.t1.x[3], 0xa, "HS must not be taken");
}

#[test]
fn add_producer_sets_carry() {
    // adds x0,x1,x2 ; b.cs taken ; movz x3,#0xa ; b end ; taken: movz x3,#0xb ; end: hlt
    const B_CS: u32 = 0x5400_0062;
    let words = [ADDS, B_CS, MOVZ_A, B_END, MOVZ_B, HLT];
    let outcome = check("add_carry", &words, &[], &|base| {
        state_for(base, u64::MAX, 1)
    });
    assert_eq!(outcome.t0.nzcv & (1 << 29), 1 << 29, "add must set C");
    assert_eq!(outcome.t1.x[3], 0xb);
}

#[test]
fn sub_producer_sets_carry_when_no_borrow() {
    // subs x0,x1,x2 ; b.cs taken ; ...  -- C = 1 when a >= b (no borrow), C = 0 on borrow.
    const B_CS: u32 = 0x5400_0062;
    let words = [SUBS, B_CS, MOVZ_A, B_END, MOVZ_B, HLT];
    let outcome = check("sub_carry", &words, &[], &|base| state_for(base, 5, 3));
    assert_eq!(outcome.t1.x[3], 0xb, "5 - 3 must not borrow");
    let outcome = check("sub_borrow", &words, &[], &|base| state_for(base, 3, 5));
    assert_eq!(outcome.t1.x[3], 0xa, "3 - 5 must borrow");
}

#[test]
fn flags_survive_a_compare_and_branch() {
    // cmp x1,x2 ; cbz x3,L ; cset x0,eq ; b E ; L: cset x4,eq ; E: hlt
    // CBZ clobbers EFLAGS but both successors read the flags the compare produced, so the block
    // has to park them in CpuState::nzcv and restore them in the successor blocks.
    const WORDS: &[u32] = &[
        0xeb02003f, 0xb4000063, 0x9a9f17e0, 0x14000002, 0x9a9f17e4, 0xd4400000,
    ];
    for &(a, b) in &[(4u64, 4u64), (4, 5)] {
        for &third in &[0u64, 9] {
            let outcome = check("park", WORDS, &[], &|base| {
                let mut state = state_for(base, a, b);
                state.x[3] = third;
                state
            });
            let eq = a == b;
            if third == 0 {
                assert_eq!(outcome.t1.x[0], 0);
                assert_eq!(outcome.t1.x[4], u64::from(eq));
            } else {
                assert_eq!(outcome.t1.x[0], u64::from(eq));
                assert_eq!(outcome.t1.x[4], 0);
            }
            assert_eq!(outcome.t1.x[5], 0);
        }
    }
}

#[test]
fn flags_survive_a_flag_clobbering_consumer() {
    // cmp x1,x2 ; csneg x0,x3,x4,ne ; cset x5,eq ; hlt
    // CSNEG lowers through setcc/test, which clobbers EFLAGS, so the block saves and restores
    // them around the template.
    const WORDS: &[u32] = &[0xeb02003f, 0xda841460, 0x9a9f17e5, 0xd4400000];
    for &(a, b) in &[(4u64, 4u64), (4, 5)] {
        let outcome = check("csneg_live", WORDS, &[], &|base| {
            let mut state = state_for(base, a, b);
            state.x[3] = 7;
            state.x[4] = 9;
            state
        });
        let eq = a == b;
        assert_eq!(outcome.t1.x[5], u64::from(eq), "flags must survive CSNEG");
        if eq {
            assert_eq!(outcome.t1.x[0], 0xffff_ffff_ffff_fff7, "CSNEG of 9");
        } else {
            assert_eq!(outcome.t1.x[0], 7);
        }
    }
}

#[test]
fn csneg_with_a_home_destination_reads_the_captured_condition() {
    // Regression guest: `cmp x1,x2 ; csneg x0,x3,x4,<cond> ; hlt`.
    //
    // CSNEG has to capture the guest condition before its own negation clobbers EFLAGS. The
    // home-destination form used to select the negated operand with a guest condition evaluated
    // after that capture's `test`, so every condition that is not decided by ZF (MI/PL/CS/CC/
    // VS/VC/LT/GE/GT/LE, and both arms of EQ/NE) picked the wrong operand. The OpenSSL 3.5.9
    // `ERR_new` index computation is this exact shape (`negs` / `and` / `csneg ... mi`), and the
    // bad index then made `CRYPTO_free` free a 0xffffffff00000000 pointer.
    let csneg_ne = 0xda84_1460u32; // csneg x0,x3,x4,ne
    for cond in 0..14u32 {
        let csneg = (csneg_ne & !0xf000) | (cond << 12);
        for &(a, b) in &[
            (1u64, 2u64),               // N=1, Z=0, C=0, V=0
            (2, 1),                     // N=0, Z=0, C=1, V=0
            (4, 4),                     // N=0, Z=1, C=1, V=0
            (0x8000_0000_0000_0000, 1), // signed overflow: N=0, Z=0, C=0, V=1
            (1, 0x8000_0000_0000_0000), // signed overflow: N=1, Z=0, C=1, V=1
        ] {
            check("csneg_home", &[0xeb02_003f, csneg, HLT], &[], &|base| {
                let mut state = state_for(base, a, b);
                state.x[3] = 7;
                state.x[4] = 9;
                state
            });
        }
    }
}

#[test]
fn flag_liveness_skips_the_boundary_round_trip() {
    // ldr x1,[x0] ; add x0,x0,#8 ; cmp x1,#0 ; b.ne loop ; hlt
    // The loop head starts with a flag setter, so the back edge needs no NZCV round trip; the
    // fallthrough to the HLT block does, because the halt's successor is unknown.
    const WORDS: &[u32] = &[0xf9400001, 0x91002000, 0xf100001f, 0x54ffffa1, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, WORDS);
    let mut state = CpuState::new();
    state.sp = mem.base() + DATA_OFF as u64 + 0x400;
    state.pc = mem.addr(CODE_OFF);

    let compile = |liveness: bool| {
        let mut cache = new_cache();
        let mut jit = TemplateJit::new(T1Config {
            flag_liveness: liveness,
            ..basic_blocks()
        });
        jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("loop head compiles");
        jit.stats()
    };
    let lazy = compile(true);
    let conservative = compile(false);
    assert_eq!(
        lazy.materialisations, 1,
        "only the path to the unknown HLT successor materialises"
    );
    assert_eq!(
        conservative.materialisations, 2,
        "the kill switch materialises on both edges"
    );
    assert_eq!(lazy.restores, 0, "the loop head does not read flags");
}

#[test]
fn flag_liveness_is_transitive_through_a_neutral_block() {
    // cmp x1,x2 ; b.eq L ; movz x9,#1 ; L: cset x0,eq ; hlt
    // The middle block is flag-neutral and falls through to the flags reader, so the flags have
    // to be materialised at both of its edges even though it never touches them.
    const WORDS: &[u32] = &[0xeb02003f, 0x54000040, 0xd2800029, 0x9a9f17e0, 0xd4400000];
    for &(a, b) in &[(3u64, 3u64), (3, 4), (0, 0)] {
        for liveness in [true, false] {
            let outcome = check_with_config(
                "transitive",
                WORDS,
                &[],
                &|base| state_for(base, a, b),
                T1Config {
                    flag_liveness: liveness,
                    ..basic_blocks()
                },
            );
            assert_eq!(outcome.t1.x[0], u64::from(a == b), "liveness {liveness}");
            assert_eq!(outcome.t1.x[9], u64::from(a != b), "liveness {liveness}");
        }
    }
}

#[test]
fn liveness_off_is_a_conservative_kill_switch() {
    // The block-boundary flag program from flags_cross_a_block_boundary, run with liveness on
    // and off; both must match T0 exactly.
    const WORDS: &[u32] = &[
        0xeb02003f, 0x54000061, 0x9a9f17e0, 0x14000002, 0x9a9f07e3, 0xd4400000,
    ];
    for &(a, b) in &[(5u64, 5u64), (5, 6)] {
        for liveness in [true, false] {
            let outcome = check_with_config(
                "kill_switch",
                WORDS,
                &[],
                &|base| state_for(base, a, b),
                T1Config {
                    flag_liveness: liveness,
                    ..basic_blocks()
                },
            );
            assert_eq!(outcome.t1.x[0], u64::from(a == b));
            assert_eq!(outcome.t1.x[3], u64::from(a != b));
        }
    }
}

#[test]
fn tbz_tbnz_carry_all_flags_when_flags_are_live() {
    // cmp x5,x6 ; tbz x7,#2,L ; b E ; L: nop ; E: cset x0,cs ; cset x1,eq ; cset x2,mi
    // cset x3,vs ; cset x4,hi ; hlt
    // The TBZ runs while the compare's flags are live, so it must not disturb any of NZCV.
    const TBZ: &[u32] = &[
        0xeb0600bf, 0x36100047, 0x14000002, 0xd503201f, 0x9a9f37e0, 0x9a9f17e1, 0x9a9f57e2,
        0x9a9f77e3, 0x9a9f97e4, 0xd4400000,
    ];
    // The TBNZ variant also records which path ran in x8.
    const TBNZ: &[u32] = &[
        0xeb0600bf, 0x37100047, 0x14000002, 0xd2800028, 0x9a9f37e0, 0x9a9f17e1, 0x9a9f57e2,
        0x9a9f77e3, 0x9a9f97e4, 0xd4400000,
    ];
    const PAIRS: [(u64, u64); 7] = [
        (0, 0),
        (1, 2),
        (u64::MAX, 1),
        (0, 1),
        (0x8000_0000_0000_0000, 1),
        (0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
        (5, 5),
    ];
    for &(a, b) in &PAIRS {
        for &test_value in &[0u64, 4] {
            for liveness in [true, false] {
                let config = T1Config {
                    flag_liveness: liveness,
                    ..basic_blocks()
                };
                check_with_config(
                    "tbz_flags",
                    TBZ,
                    &[],
                    &|base| {
                        let mut state = state_for(base, a, b);
                        state.x[5] = a;
                        state.x[6] = b;
                        state.x[7] = test_value;
                        state
                    },
                    config,
                );
                let outcome = check_with_config(
                    "tbnz_flags",
                    TBNZ,
                    &[],
                    &|base| {
                        let mut state = state_for(base, a, b);
                        state.x[5] = a;
                        state.x[6] = b;
                        state.x[7] = test_value;
                        state
                    },
                    config,
                );
                let taken = test_value & 4 != 0;
                assert_eq!(
                    outcome.t1.x[8],
                    u64::from(taken),
                    "TBNZ left x8 showing the path it took"
                );
            }
        }
    }
}

#[test]
fn cbz_and_cbnz_carry_all_flags_when_flags_are_live() {
    // cmp x5,x6 ; cbz x7,L ; b E ; L: nop ; E: cset x0,cs ; cset x1,eq ; cset x2,mi
    // cset x3,vs ; cset x4,hi ; hlt
    const CBZ: &[u32] = &[
        0xeb0600bf, 0xb4000067, 0x14000002, 0xd503201f, 0x9a9f37e0, 0x9a9f17e1, 0x9a9f57e2,
        0x9a9f77e3, 0x9a9f97e4, 0xd4400000,
    ];
    const CBNZ: &[u32] = &[
        0xeb0600bf, 0xb5000067, 0x14000002, 0xd503201f, 0x9a9f37e0, 0x9a9f17e1, 0x9a9f57e2,
        0x9a9f77e3, 0x9a9f97e4, 0xd4400000,
    ];
    for &(a, b) in &[(0u64, 0u64), (u64::MAX, 1), (0, 1), (7, 7)] {
        for &value in &[0u64, 9] {
            for words in [CBZ, CBNZ] {
                for liveness in [true, false] {
                    check_with_config(
                        "cbz_flags",
                        words,
                        &[],
                        &|base| {
                            let mut state = state_for(base, a, b);
                            state.x[5] = a;
                            state.x[6] = b;
                            state.x[7] = value;
                            state
                        },
                        T1Config {
                            flag_liveness: liveness,
                            ..basic_blocks()
                        },
                    );
                }
            }
        }
    }
}

#[test]
fn neutral_self_loop_carries_flags_to_a_later_reader() {
    // cmp x1,x2 ; b loop ; loop: ldr x9,[x10] ; sub x9,x9,#1 ; str x9,[x10] ; cbnz x9,loop
    // csel x0,x3,x4,eq ; hlt
    //
    // The loop block neither reads nor writes the flags, and it is its own successor, so the
    // liveness query meets a cycle before it reaches the \`csel\` that does read them. The flags
    // of the compare must still be correct at the \`csel\`, which is only true if the cycle does
    // not make the analysis give up (it answers "not live" on the cycle and keeps exploring)
    // and if the neutral block really carries CpuState::nzcv through untouched.
    const WORDS: &[u32] = &[
        0xeb02003f, // cmp x1, x2
        0x14000001, // b loop
        0xf9400149, // loop: ldr x9, [x10]
        0xd1000529, //       sub x9, x9, #1   (flag-free)
        0xf9000149, //       str x9, [x10]
        0xb5ffffa9, //       cbnz x9, loop
        0x9a840060, // csel x0, x3, x4, eq
        0xd4400000, // hlt
    ];
    let data = [3u8, 0, 0, 0, 0, 0, 0, 0];
    for &(a, b) in &[(7u64, 7u64), (7, 8), (0, 0)] {
        for liveness in [true, false] {
            let outcome = check_with_config(
                "neutral_self_loop",
                WORDS,
                &data,
                &|base| {
                    let mut state = state_for(base, a, b);
                    state.x[3] = 0x33;
                    state.x[4] = 0x44;
                    state.x[10] = base + common::DATA_OFF as u64;
                    state
                },
                T1Config {
                    flag_liveness: liveness,
                    ..basic_blocks()
                },
            );
            let expected = if a == b { 0x33 } else { 0x44 };
            assert_eq!(
                outcome.t1.x[0], expected,
                "the neutral loop must carry the compare's flags (liveness {liveness})"
            );
            assert_eq!(
                outcome.t1.nzcv, outcome.t0.nzcv,
                "NZCV after the neutral loop (liveness {liveness})"
            );
        }
    }
}

#[test]
fn flag_neutral_block_emits_no_flag_round_trip() {
    // A block that never reads or writes the flags must not restore them at entry nor
    // materialise them at exit: CpuState::nzcv is already correct and stays untouched. The
    // kill switch (flag_liveness off) keeps that elision, because it is a property of the block
    // itself, but restores the conservative exit materialisation everywhere else.
    const NEUTRAL: &[u32] = &[
        0xf9400149, // ldr x9, [x10]
        0xb5000069, // cbnz x9, +12
        0xd4400000, // hlt
    ];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, NEUTRAL);
    let mut state = CpuState::new();
    state.sp = mem.base() + DATA_OFF as u64 + 0x400;
    state.pc = mem.addr(CODE_OFF);
    let stats = |liveness: bool| {
        let mut cache = new_cache();
        let mut jit = TemplateJit::new(T1Config {
            flag_liveness: liveness,
            ..basic_blocks()
        });
        jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("a neutral block compiles");
        jit.stats()
    };
    let lazy = stats(true);
    assert_eq!(lazy.restores, 0, "a neutral block has nothing to restore");
    assert_eq!(
        lazy.materialisations, 0,
        "a neutral block has nothing to materialise"
    );
    // The elision is a property of the block, not of the liveness policy: a block that never
    // loaded the flags cannot materialise them, because EFLAGS at its exit are whatever its own
    // templates left there. Passing CpuState::nzcv through untouched is the only correct
    // behaviour, so the kill switch does not change it.
    let conservative = stats(false);
    assert_eq!(
        conservative.materialisations, 0,
        "a neutral block cannot materialise flags it never loaded"
    );
    assert_eq!(
        conservative.restores, 0,
        "a neutral block cannot restore flags it never reads"
    );
    // The strict convention still has to hold for a neutral block: T0's NZCV survives it.
    const PROGRAM: &[u32] = &[
        0xeb02003f, // cmp x1, x2
        0x14000002, // b neutral
        0xd2800029, // movz x9, #1  (jumped over)
        0xd503201f, // neutral: nop
        0x9a840060, // csel x0, x3, x4, eq
        0xd4400000, // hlt
    ];
    for &(a, b) in &[(5u64, 5u64), (5, 6)] {
        let outcome = check("neutral_carry", PROGRAM, &[], &|base| {
            let mut state = state_for(base, a, b);
            state.x[3] = 0x33;
            state.x[4] = 0x44;
            state
        });
        assert_eq!(outcome.t1.x[0], if a == b { 0x33 } else { 0x44 });
    }
}

// ------------------------------------------------- flag-save coalescing and lahf

/// cmp w1,#0 ; add w2,w2,#1 ; eor w3,w3,w2 ; and w3,w3,#0xff ; b.<cond> +12.
/// The two successors write flags (cmp) before their hlt, so no exit needs a pack. EQ reads
/// only Z, while GE reads V and must keep the exact pushfq/popfq save.
fn flag_save_program(cond: u32) -> [u32; 9] {
    [
        0x7100_003f,        // cmp w1,#0
        0x1100_0442,        // add w2,w2,#1
        0x4a02_0063,        // eor w3,w3,w2
        0x1200_1c63,        // and w3,w3,#0xff
        0x5400_0060 | cond, // b.<cond> +12
        0x7100_009f,        // cmp w4,#0
        0xd440_0000,        // hlt
        0x7100_00bf,        // cmp w5,#0
        0xd440_0000,        // hlt
    ]
}

fn flag_save_stats(cond: u32, config: T1Config) -> rox_t1::T1Stats {
    let words = flag_save_program(cond);
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state_for(mem.base(), 0, 0);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = TemplateJit::new(config);
    jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the block compiles");
    jit.stats()
}

#[test]
fn flag_saves_coalesce_and_use_lahf_when_v_is_unobserved() {
    let words = flag_save_program(0);
    for &x1 in &[0u64, 1] {
        let setup = |base| {
            let mut state = state_for(base, 0, 0);
            state.x[1] = x1;
            state
        };
        check_with_config("flag_save_default", &words, &[], &setup, basic_blocks());
        check_with_config(
            "flag_save_no_coalesce",
            &words,
            &[],
            &setup,
            T1Config {
                coalesce_flag_saves: false,
                ..basic_blocks()
            },
        );
        check_with_config(
            "flag_save_no_lahf",
            &words,
            &[],
            &setup,
            T1Config {
                lahf_flag_saves: false,
                ..basic_blocks()
            },
        );
        check_with_config(
            "flag_save_value_cache",
            &words,
            &[],
            &setup,
            T1Config {
                value_cache: true,
                ..basic_blocks()
            },
        );
    }
    let default = flag_save_stats(0, no_remat());
    assert_eq!(default.flag_saves_lahf, 1, "the run uses one lahf save");
    assert_eq!(default.flag_saves_stack, 0);
    let no_lahf = flag_save_stats(
        0,
        T1Config {
            lahf_flag_saves: false,
            ..no_remat()
        },
    );
    assert_eq!(no_lahf.flag_saves_lahf, 0);
    assert_eq!(no_lahf.flag_saves_stack, 1, "the kill switch keeps pushfq");
    let no_coalesce = flag_save_stats(
        0,
        T1Config {
            coalesce_flag_saves: false,
            ..no_remat()
        },
    );
    assert_eq!(no_coalesce.flag_saves_lahf, 0);
    assert_eq!(no_coalesce.flag_saves_stack, 0);
    // The value cache hands r10 to the flag save, so the lahf form fires with or without it.
    for value_cache in [true, false] {
        let stats = flag_save_stats(
            0,
            T1Config {
                value_cache,
                ..no_remat()
            },
        );
        assert_eq!(stats.flag_saves_lahf, 1, "value_cache={value_cache}");
        assert_eq!(stats.flag_saves_stack, 0, "value_cache={value_cache}");
    }
}

#[test]
fn cached_flag_liveness_matches_the_per_query_analysis() {
    // A diamond whose join reads the flags, so both predecessors' exits need a pack and the
    // analysis has a real answer to memoise:
    //
    //   movz x0,#1 ; cmp x0,#1 ; b.eq T
    //   movz x3,#2              (flag-neutral, not executed)
    // T: b.hi U                  (reads C/Z; cmp 1,#1 clears HI)
    //   movz x4,#4 ; b END
    // U: movz x5,#5
    // END: hlt
    const WORDS: &[u32] = &[
        0xd280_0020, // movz x0,#1
        0xf100_041f, // cmp x0,#1
        0x5400_0040, // b.eq T (0x10)
        0xd280_0043, // movz x3,#2
        0x5400_0068, // T: b.hi U (0x1c)
        0xd280_0084, // movz x4,#4
        0x1400_0002, // b END (0x20)
        0xd280_00a5, // U: movz x5,#5
        0xd440_0000, // END: hlt
    ];
    let setup = |base| state_for(base, 0, 0);
    let on = check_with_config("liveness memo on", WORDS, &[], &setup, basic_blocks());
    let off = check_with_config(
        "liveness memo off",
        WORDS,
        &[],
        &setup,
        T1Config {
            cache_flag_liveness: false,
            ..basic_blocks()
        },
    );
    assert_eq!(on.blocks, off.blocks);
    // The memo is observable: the same successor is queried from both paths, and the cached
    // answer needs no second walk.
    assert!(
        on.stats.flag_query_nodes <= off.stats.flag_query_nodes,
        "memo on visited {} summaries, off visited {}",
        on.stats.flag_query_nodes,
        off.stats.flag_query_nodes
    );
    assert_eq!(on.stats.flag_queries, off.stats.flag_queries);
}

#[test]
fn flag_saves_use_the_stack_form_when_the_condition_reads_v() {
    // GE (condition 10) reads V; sahf cannot restore OF, so the exact stack pair is required.
    let words = flag_save_program(10);
    for &x1 in &[0u64, 1] {
        let setup = |base| {
            let mut state = state_for(base, 0, 0);
            state.x[1] = x1;
            state
        };
        check_with_config("flag_save_ge", &words, &[], &setup, basic_blocks());
    }
    let stats = flag_save_stats(10, no_remat());
    assert_eq!(stats.flag_saves_lahf, 0, "GE needs OF");
    assert_eq!(stats.flag_saves_stack, 1);
}

/// The save forms above, with the re-execution of the producer turned off.
fn no_remat() -> T1Config {
    T1Config {
        remat_flag_saves: false,
        ..basic_blocks()
    }
}

#[test]
fn flag_saves_rematerialise_an_unchanged_compare_or_ands() {
    // The flag_save_program run with `cmp w1,#0` as its producer: the run writes w2/w3 only,
    // so the reader gets the flags back from a second `cmp` instead of a save. EQ and GE
    // (which reads V) alike.
    for cond in [0u32, 10, 11, 12, 13] {
        let words = flag_save_program(cond);
        for &x1 in &[0u64, 1, 0x8000_0000, 0xffff_ffff] {
            let setup = |base| {
                let mut state = state_for(base, 0, 0);
                state.x[1] = x1;
                state.x[2] = 0x7fff_ffff;
                state
            };
            check_with_config("flag_remat", &words, &[], &setup, basic_blocks());
        }
        let stats = flag_save_stats(cond, basic_blocks());
        assert_eq!(stats.flag_saves_remat, 1, "cond={cond}");
        assert_eq!(
            stats.flag_saves_lahf + stats.flag_saves_stack,
            0,
            "cond={cond}"
        );
    }
    // `cmp x1, x2` (register form) and `ands x6, x1, x2` producers, each followed by a
    // clobbering run that writes other registers and then by a flag reader; and a run that
    // overwrites a compare source, which has to fall back to a real save.
    const PROGRAMS: &[(&str, &[u32])] = &[
        (
            "cmp_reg",
            &[
                0xeb02003f, // cmp x1, x2
                0x91000463, // add x3, x3, #1
                0xca030084, // eor x4, x4, x3
                0x9a841060, // csel x0, x3, x4, ne
                0x9a84b0a5, // csel x5, x5, x4, lt
                0xd4400000, // hlt
            ],
        ),
        (
            "ands",
            &[
                0xea020026, // ands x6, x1, x2
                0x91000463, // add x3, x3, #1
                0xca030084, // eor x4, x4, x3
                0x9a841060, // csel x0, x3, x4, ne
                0x9a84b0a5, // csel x5, x5, x4, lt
                0xd4400000, // hlt
            ],
        ),
        (
            "tst_imm",
            &[
                0xf27f003f, // tst x1, #0x2
                0x8b410800, // add x0, x0, x1, lsr #2
                0xca030084, // eor x4, x4, x3
                0x9a841060, // csel x0, x3, x4, ne
                0x9a84b0a5, // csel x5, x5, x4, lt
                0xd4400000, // hlt
            ],
        ),
        (
            "tst_reg",
            &[
                0x6a02003f, // tst w1, w2
                0x8b410800, // add x0, x0, x1, lsr #2
                0xca030084, // eor x4, x4, x3
                0x9a841060, // csel x0, x3, x4, ne
                0x9a84b0a5, // csel x5, x5, x4, lt
                0xd4400000, // hlt
            ],
        ),
        (
            "source_overwritten",
            &[
                0xeb02003f, // cmp x1, x2
                0x91000463, // add x3, x3, #1
                0x91000421, // add x1, x1, #1
                0xca030084, // eor x4, x4, x3
                0x9a841060, // csel x0, x3, x4, ne
                0x9a8130a5, // csel x5, x5, x1, cc
                0xd4400000, // hlt
            ],
        ),
    ];
    for &(name, words) in PROGRAMS {
        for &(a, b) in &[
            (5u64, 5u64),
            (5, 6),
            (6, 5),
            (u64::MAX, 1),
            (1 << 63, 1),
            (0xf0, 0x0f),
        ] {
            let setup = |base| {
                let mut state = state_for(base, a, b);
                state.x[3] = 0x1234;
                state.x[4] = 0x5678;
                state.x[5] = 0x9abc;
                state
            };
            check_with_config(name, words, &[], &setup, basic_blocks());
            check_with_config(name, words, &[], &setup, no_remat());
        }
    }
}
