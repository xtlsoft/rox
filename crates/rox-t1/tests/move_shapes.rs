//! Differential tests for the move selector and the in-place ALU shape.
//!
//! A64 has no separate move: the assembler writes `mov Rd, Rm` as `ORR Rd, XZR, Rm`,
//! `neg Rd, Rm` as `SUB Rd, XZR, Rm` and `mov Rd, SP` as `ADD Rd, SP, #0`, and the logical
//! families collapse when one operand is `XZR`. T1 recognizes those aliases and emits the copy
//! instead of the generic zero/or/store template ([crate::rox_t1]'s move selector).
//!
//! These tests pin every shape against T0: X and W forms (a W write must clear the upper half),
//! the `AND`/`BIC` zero results, the `ORN`/`EON` complements, SP operands, flags live across a
//! move, the in-place 32-bit path, and the chained, paired, unchained and memory-only-map
//! configurations. There is no separate kill switch: the selector only changes how a register
//! copy is spelled, and `RegisterMap::memory_only` removes the homes it uses.

mod common;

use common::{check, check_unchained, check_with_config};
use rox_state::CpuState;
use rox_t1::{RegisterMap, T1Config};

/// `hlt`, which ends every test program.
const HLT: u32 = 0xd440_0000;

/// A state with a valid guest stack just above the data area.
fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + common::DATA_OFF as u64 + 0x400;
    state
}

/// A state with the given GPRs set.
fn with(base: u64, regs: &[(usize, u64)]) -> CpuState {
    let mut state = state(base);
    for &(reg, value) in regs {
        state.x[reg] = value;
    }
    state
}

/// Interesting 64-bit inputs: zero, one, all ones, sign bit, mixed, 32-bit-only.
const VALUES: [u64; 6] = [
    0,
    1,
    0xffff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0x1234_5678_9abc_def0,
    0x0000_0000_f0f0_f0f0,
];

#[test]
fn register_move_aliases_match_t0() {
    // mov x9,x10 ; mov w9,w10 ; mov x0,x10 ; mov x1,x10 ; mov x2,x10 ; mov w1,w10
    // mov w2,w10 ; mov w3,w4 ; mov x3,x4 ; mov x9,x4 ; mov w9,w4 ; mov x0,x4 ; mov w0,w4
    // mov x0,x0 ; mov w0,w0 ; mov x9,x9 ; mov w9,w9 ; mov x30,x10 ; mov w30,w10
    // add x9,xzr,x10 ; add w9,wzr,w10 ; sub x9,xzr,x10 ; sub w9,wzr,w10 ; sub x0,xzr,x10
    // sub x9,xzr,x4 ; add x9,x10,xzr ; sub x9,x10,xzr ; hlt
    const WORDS: &[u32] = &[
        0xaa0a03e9, 0x2a0a03e9, 0xaa0a03e0, 0xaa0a03e1, 0xaa0a03e2, 0x2a0a03e1, 0x2a0a03e2,
        0x2a0403e3, 0xaa0403e3, 0xaa0403e9, 0x2a0403e9, 0xaa0403e0, 0x2a0403e0, 0xaa0003e0,
        0x2a0003e0, 0xaa0903e9, 0x2a0903e9, 0xaa0a03fe, 0x2a0a03fe, 0x8b0a03e9, 0x0b0a03e9,
        0xcb0a03e9, 0x4b0a03e9, 0xcb0a03e0, 0xcb0403e9, 0x8b1f0149, 0xcb1f0149, HLT,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            for &c in &VALUES {
                check("register_move_aliases", WORDS, &[], &|base| {
                    with(
                        base,
                        &[(0, c), (1, b), (2, c), (3, b), (4, a), (9, b), (10, c)],
                    )
                });
            }
        }
    }
}

#[test]
fn logical_move_and_constant_aliases_match_t0() {
    // and x9,xzr,x10 ; and x9,x10,xzr ; eor x9,xzr,x10 ; eor x9,x10,xzr
    // bic x9,xzr,x10 ; bic x9,x10,xzr ; mvn x9,x10 ; orn x9,x10,xzr
    // eon x9,xzr,x10 ; eon x9,x10,xzr ; orr x9,xzr,x10,lsl#4 ; orr x9,xzr,x10,lsr#4
    // orr x9,xzr,x10,asr#4 ; orr x9,xzr,x10,ror#4 ; orr w9,wzr,w10,lsl#4
    // add x9,xzr,x10,lsl#3 ; neg x9,x10,lsl#3 ; mov x9,xzr ; mvn x9,xzr ; eon x9,xzr,xzr
    // add x9,xzr,xzr ; neg x9,xzr ; hlt
    const WORDS: &[u32] = &[
        0x8a0a03e9, 0x8a1f0149, 0xca0a03e9, 0xca1f0149, 0x8a2a03e9, 0x8a3f0149, 0xaa2a03e9,
        0xaa3f0149, 0xca2a03e9, 0xca3f0149, 0xaa0a13e9, 0xaa4a13e9, 0xaa8a13e9, 0xaaca13e9,
        0x2a0a13e9, 0x8b0a0fe9, 0xcb0a0fe9, 0xaa1f03e9, 0xaa3f03e9, 0xca3f03e9, 0x8b1f03e9,
        0xcb1f03e9, HLT,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            check("logical_move_aliases", WORDS, &[], &|base| {
                with(base, &[(4, a), (9, b), (10, a ^ b)])
            });
        }
    }
}

#[test]
fn sp_move_aliases_match_t0() {
    // mov x9,sp ; add x9,sp,#16 ; add x0,sp,#16 ; sub x0,sp,#16 ; mov x0,sp
    // sub x9,sp,#16 ; mov sp,x9 ; mov sp,sp ; sub sp,sp,#0 ; hlt
    const WORDS: &[u32] = &[
        0x910003e9, 0x910043e9, 0x910043e0, 0xd10043e0, 0x910003e0, 0xd10043e9, 0x9100013f,
        0x910003ff, 0xd10003ff, HLT,
    ];
    // `mov sp, x9` sets SP to the value the three movs above computed, which is still a valid
    // stack address (the initial SP minus 16).
    check("sp_move_aliases", WORDS, &[], &|base| state(base));
    for &a in &VALUES {
        check("sp_move_aliases_regs", WORDS, &[], &|base| {
            with(base, &[(0, a), (9, a)])
        });
    }
}

#[test]
fn a_move_preserves_live_flags() {
    // cmp x1,x2 ; mov x9,x10 ; b.eq +12 ; movz x0,#1 ; b +8 ; movz x0,#2 ; hlt
    const NEUTRAL: &[u32] = &[
        0xeb02003f, 0xaa0a03e9, 0x54000060, 0xd2800020, 0x14000002, 0xd2800040, HLT,
    ];
    // The shifted and negated forms clobber EFLAGS, so the template has to save them.
    // cmp x1,x2 ; orr x9,xzr,x10,lsl#3 ; b.eq +12 ; movz x0,#1 ; b +8 ; movz x0,#2 ; hlt
    const SHIFTED: &[u32] = &[
        0xeb02003f, 0xaa0a13e9, 0x54000060, 0xd2800020, 0x14000002, 0xd2800040, HLT,
    ];
    // cmp x1,x2 ; sub x9,xzr,x10 ; b.eq +12 ; ...
    const NEGATED: &[u32] = &[
        0xeb02003f, 0xcb0a03e9, 0x54000060, 0xd2800020, 0x14000002, 0xd2800040, HLT,
    ];
    // cmp x1,x2 ; and x9,xzr,x10 (a zero result) ; b.hi +12 ; ... -- checks carry polarity.
    const ZERO: &[u32] = &[
        0xeb02003f, 0x8a0a03e9, 0x54000068, 0xd2800020, 0x14000002, 0xd2800040, HLT,
    ];
    for &(label, words) in &[
        ("move_flags_neutral", NEUTRAL),
        ("move_flags_shifted", SHIFTED),
        ("move_flags_negated", NEGATED),
        ("move_flags_zero", ZERO),
    ] {
        for &a in &VALUES {
            for &b in &VALUES {
                let outcome = check(label, words, &[], &|base| {
                    with(base, &[(1, a), (2, b), (9, b), (10, a)])
                });
                let eq = a == b;
                let hi = a > b;
                let expected = match label {
                    "move_flags_zero" => {
                        if hi {
                            2
                        } else {
                            1
                        }
                    }
                    _ => {
                        if eq {
                            2
                        } else {
                            1
                        }
                    }
                };
                assert_eq!(
                    outcome.t1.x[0], expected,
                    "{label}: the move changed the condition (a={a:#x}, b={b:#x})"
                );
            }
        }
    }
}

#[test]
fn a_w_move_clears_the_upper_half() {
    // Each shape writes w9 (or w0); the initial x9/x10 have garbage in the upper halves.
    const SHAPES: &[(&str, u32)] = &[
        ("mov", 0x2a0a03e9),
        ("mov_home", 0x2a0a03e0),
        ("add_xzr", 0x0b0a03e9),
        ("sub_xzr", 0x4b0a03e9),
        ("neg", 0x4b0a03e9),
        ("eor_xzr", 0x4a0a03e9),
        ("orr_shift", 0x2a0a13e9),
        ("bic_xzr_rhs", 0x0a3f0149),
        ("mov_self", 0x2a0903e9),
        ("add_imm0", 0x11000149),
        ("sub_imm0", 0x51000149),
        ("and_xzr", 0x0a0a03e9),
        ("orr_lsr", 0x2a4a0949),
        ("neg_shift", 0x4b8a0be9),
        ("add_home_imm0", 0x11000140),
        ("sub_home_imm0", 0x51000140),
        ("mov_home_from_mem", 0x2a0903e0),
        ("and_home", 0x0a0a03e0),
        ("neg_home", 0x4b0a03e0),
    ];
    for &(label, word) in SHAPES {
        let words = [word, HLT];
        for &init in &[
            0xdead_beef_0000_0000u64,
            0xdead_beef_ffff_ffff,
            0x8000_0000_0000_0000,
        ] {
            let outcome = check(label, &words, &[], &|base| {
                with(base, &[(0, init), (9, init), (10, 0x1234_5678_9abc_def0)])
            });
            // The destination is the instruction's Rd field: every shape here writes x0 or x9.
            let reg = (word & 31) as usize;
            assert_eq!(
                outcome.t1.x[reg] >> 32,
                0,
                "{label}: a 32-bit write left the upper half set"
            );
            assert_eq!(
                outcome.t1.x[reg], outcome.t0.x[reg],
                "{label}: the 32-bit result differs from T0"
            );
        }
    }
}

#[test]
fn in_place_alu_aliases_match_t0() {
    // add w9,w9,w10 ; sub w9,w9,w10 ; and w9,w9,w10 ; orr w9,w9,w10 ; eor w9,w9,w10
    // bic w9,w9,w10 ; orn w9,w9,w10 ; eon w9,w9,w10 ; add x9,x9,#13 ; sub w9,w9,#7
    // add x0,x0,x4 ; add x9,x9,x4 ; hlt
    const WORDS: &[u32] = &[
        0x0b0a0129, 0x4b0a0129, 0x0a0a0129, 0x2a0a0129, 0x4a0a0129, 0x0a2a0129, 0x2a2a0129,
        0x4a2a0129, 0x91003529, 0x51001d29, 0x8b040000, 0x8b040129, HLT,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            for &c in &VALUES {
                check("in_place_alu", WORDS, &[], &|base| {
                    with(base, &[(0, a), (4, c), (9, b), (10, a)])
                });
            }
        }
    }
}

#[test]
fn flag_setting_xzr_forms_still_match_t0() {
    // adds x9,x10,xzr ; subs w9,w10,wzr ; ands x9,x10,xzr ; tst x10,xzr ; hlt
    //
    // These write the flags and are deliberately *not* move-selected: the generic template has
    // to produce the same NZCV as T0 (including the zero result of ANDS with XZR).
    const WORDS: &[u32] = &[0xab1f0149, 0x6b1f0149, 0xea1f0149, 0xea1f015f, HLT];
    for &a in &VALUES {
        for &b in &VALUES {
            check("flag_setting_xzr", WORDS, &[], &|base| {
                with(base, &[(9, a), (10, b)])
            });
        }
    }
}

#[test]
fn move_aliases_in_a_paired_callee() {
    // movz x0,#1 ; bl +20 ; hlt ; nop ; nop ; mov x9,x10 ; orr x9,xzr,x10,lsl#4
    // sub x9,xzr,x4 ; add w9,w9,w10 ; ret
    const WORDS: &[u32] = &[
        0xd2800020, 0x94000004, HLT, 0xd503201f, 0xd503201f, 0xaa0a03e9, 0xaa0a13e9, 0xcb0403e9,
        0x0b0a0129, 0xd65f03c0,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            check("paired_move_callee", WORDS, &[], &|base| {
                with(base, &[(4, a), (9, b), (10, a ^ b)])
            });
            // The same program without host call/return pairing: the callee is entered through
            // the dispatcher, which is the other entry contract the selector has to honour.
            check_with_config(
                "unpaired_move_callee",
                WORDS,
                &[],
                &|base| with(base, &[(4, a), (9, b), (10, a ^ b)]),
                T1Config {
                    call_pairing: false,
                    ..T1Config::default()
                },
            );
        }
    }
}

#[test]
fn move_aliases_are_correct_unchained() {
    // The same shapes with chaining off: each block is its own invocation, so this is also the
    // path where the per-block home masks decide which homes to save.
    const WORDS: &[u32] = &[
        0xaa0a03e9, 0x2a0a03e9, 0xaa0a03e0, 0x2a0403e9, 0xcb0a03e9, 0xcb0403e9, 0x8a0a03e9,
        0xca0a13e9, 0xaa3f0149, 0x8b0a0fe9, 0x91003529, 0x0b0a0129, HLT,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            check_unchained("unchained_move_aliases", WORDS, &[], &|base| {
                with(base, &[(0, b), (4, a), (9, b), (10, a)])
            });
        }
    }
}

#[test]
fn move_aliases_work_without_static_homes() {
    // The memory-only map is the kill switch for the static homes and the fallback shape of
    // every template: the selector must produce the same values through CpuState operands.
    const WORDS: &[u32] = &[
        0xaa0a03e9, 0x2a0a03e9, 0xaa0a03e0, 0x2a0403e9, 0xcb0a03e9, 0xcb0403e9, 0x8a0a03e9,
        0xca0a13e9, 0xaa3f0149, 0x8b0a0fe9, 0x91003529, 0x0b0a0129, 0x910003e9, HLT,
    ];
    let config = T1Config {
        register_map: RegisterMap::memory_only(),
        ..T1Config::default()
    };
    for &a in &VALUES {
        for &b in &VALUES {
            check_with_config(
                "memory_only_move_aliases",
                WORDS,
                &[],
                &|base| with(base, &[(0, b), (4, a), (9, b), (10, a)]),
                config,
            );
        }
    }
}

#[test]
fn the_template_shape_kill_switch_matches_t0() {
    // The same shapes with the template-shape switch off: the generic zero/or/store template is
    // emitted again, so this is the differential check for the fallback path.
    const WORDS: &[u32] = &[
        0xaa0a03e9, 0x2a0a03e9, 0xaa0a03e0, 0x2a0403e9, 0xcb0a03e9, 0xcb0403e9, 0x8a0a03e9,
        0xca0a13e9, 0xaa3f0149, 0x8b0a0fe9, 0x0b0a0129, 0x51001d29, 0x910003e9, HLT,
    ];
    let config = T1Config {
        template_shapes: false,
        ..T1Config::default()
    };
    for &a in &VALUES {
        for &b in &VALUES {
            check_with_config(
                "template_shape_kill_switch",
                WORDS,
                &[],
                &|base| with(base, &[(0, b), (4, a), (9, b), (10, a)]),
                config,
            );
        }
    }
    // And with the switch off *and* chaining off, where the home masks are disabled too.
    let config = T1Config {
        template_shapes: false,
        chain: false,
        ..T1Config::default()
    };
    for &a in &VALUES {
        check_with_config(
            "template_shape_kill_switch_unchained",
            WORDS,
            &[],
            &|base| with(base, &[(0, a), (4, a), (9, a), (10, a)]),
            config,
        );
    }
}

#[test]
fn move_aliases_with_the_value_cache() {
    // A load/use/store chain: x19 is used as a store source twice (so the block-local value
    // cache may promote it), then copied, then 32-bit self-copied and stored again. Every
    // accessor the cache routes through the move selector is exercised, and both settings of the
    // switch must match T0.
    // ldr x19,[x0] ; str x19,[x0,#8] ; mov x20,x19 ; str x20,[x0,#16]
    // mov w19,w19 ; str w19,[x0,#24] ; mov x21,xzr ; hlt
    const WORDS: &[u32] = &[
        0xf9400013, 0xf9000413, 0xaa1303f4, 0xf9000814, 0x2a1303f3, 0xb9001813, 0xaa1f03f5, HLT,
    ];
    let data = [
        0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01, 0x11, 0x22, 0x33, 0x44,
    ];
    for (label, config) in [
        ("move_value_cache_off", T1Config::default()),
        (
            "move_value_cache_on",
            T1Config {
                value_cache: true,
                ..T1Config::default()
            },
        ),
    ] {
        for &a in &VALUES {
            let outcome = check_with_config(
                label,
                WORDS,
                &data,
                &|base| with(base, &[(0, base + common::DATA_OFF as u64), (9, a)]),
                config,
            );
            // x19 was loaded from the data area and then truncated by `mov w19,w19`.
            assert_eq!(outcome.t1.x[19], 0x0123_4567_89ab_cdef & 0xffff_ffff);
            assert_eq!(outcome.t1.x[20], 0x0123_4567_89ab_cdef);
        }
    }
}
