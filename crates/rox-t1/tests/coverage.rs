//! Coverage templates added for the hot integer families: bitfield moves (including the
//! shift and extend aliases), MADD/MSUB, ADD/SUB extended register and ADR/ADRP.
//!
//! Every program runs on T0 and T1 from identical state and compares the whole register file,
//! SP, PC, NZCV and the memory image. The input vectors include values that make every sign
//! bit, carry and 32-bit boundary do something.

mod common;

use common::{DATA_OFF, check};
use rox_state::CpuState;

fn state_with(base: u64, regs: &[(usize, u64)]) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    for &(reg, value) in regs {
        state.x[reg] = value;
    }
    state
}

/// Inputs chosen so that sign bits, carries, zeros and 32-bit boundaries all occur.
const SEEDS: [u64; 7] = [
    0,
    1,
    0xffff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0x1234_5678_9abc_def0,
    0x0000_0000_ffff_ffff,
    0x00ff_00ff_00ff_00ff,
];

#[test]
fn bitfield_moves_match_t0() {
    // ubfx/sbfx/sxtb/sxth/sxtw/uxtb/uxth, lsl/lsr/asr immediate, ubfiz/sbfiz, bfi/bfxil,
    // the W-register forms, the full-width ubfx and the 63-bit shifts.
    const WORDS: &[u32] = &[
        0xd3442c20, 0x93442c22, 0x93401c23, 0x93403c24, 0x93407c25, 0x53001c26, 0x53003c27,
        0xd379e048, 0xd347fc49, 0x9347fc4a, 0xd37b244b, 0x937b244c, 0xb37b242d, 0xb345382e,
        0x531d704f, 0x53037c50, 0x13037c51, 0x53031c52, 0x13031c53, 0x331d1034, 0x33031c35,
        0x13001c56, 0x13003c57, 0xd340fc38, 0x937ffc39, 0xd37ffc3a, 0x53007c5b, 0xd4400000,
    ];
    for seed in SEEDS {
        check("bitfield", WORDS, &[], &|base| {
            state_with(base, &[(1, seed), (2, !seed), (13, seed.rotate_left(17))])
        });
    }
}

#[test]
fn multiply_add_match_t0() {
    // mul, madd, msub, mneg at 64 bits, then the same four at 32 bits.
    const WORDS: &[u32] = &[
        0x9b027c20, 0x9b021023, 0x9b029025, 0x9b02fc26, 0x1b027c27, 0x1b020c28, 0x1b028c29,
        0x1b02fc2a, 0xd4400000,
    ];
    for seed in SEEDS {
        check("madd", WORDS, &[], &|base| {
            state_with(
                base,
                &[
                    (1, seed),
                    (2, seed.rotate_left(29)),
                    (3, !seed),
                    (4, seed >> 3),
                ],
            )
        });
    }
}

#[test]
fn add_sub_extended_match_t0() {
    // All eight extends, both directions, flag-setting and non-flag forms, 64- and 32-bit
    // destinations, an SP writeback and a CMP extended.
    const WORDS: &[u32] = &[
        0x8b220020, 0x8b222023, 0x8b224024, 0x8b226025, 0x8b228026, 0x8b22a027, 0x8b22c028,
        0x8b22e029, 0xcb22002a, 0xcb22882b, 0xab22002c, 0xeb22802d, 0x0b22002e, 0x4b22802f,
        0x2b220030, 0x6b228031, 0x8b2273ff, 0xcb236fff, 0xeb22003f, 0x9a9f17f2, 0xd4400000,
    ];
    for seed in SEEDS {
        check("addsub_ext", WORDS, &[], &|base| {
            state_with(
                base,
                &[
                    (1, seed),
                    (2, seed.rotate_right(11)),
                    (3, !seed),
                    (4, seed.wrapping_add(0x9e37_79b9)),
                ],
            )
        });
    }
}

#[test]
fn pc_relative_addresses_match_t0() {
    // adr x0,. ; adrp x1,. ; adr x2,far ; adrp x3,far ; adr xzr,. ; adrp x4,far ; nop ; hlt
    // The decoded target is absolute, so T1 and T0 must agree wherever the block is placed.
    const WORDS: &[u32] = &[
        0x10000000, 0x90000001, 0x10000082, 0x90000003, 0x1000001f, 0x90000004, 0xd503201f,
        0xd4400000,
    ];
    let outcome = check("pcrel", WORDS, &[], &|base| state_with(base, &[]));
    // ADR of itself is the block's own address; ADRP of itself is the containing page.
    let base = outcome.t0.x[0];
    assert_eq!(outcome.t0.x[1], base & !0xfff);
    // "far" is the seventh word, 0x18 bytes after the block's ADR.
    assert_eq!(outcome.t0.x[2], base + 0x18);
    assert_eq!(outcome.t0.x[3], (base + 0x18) & !0xfff);
    assert_eq!(outcome.t0.x[4], (base + 0x18) & !0xfff);
    assert_eq!(outcome.t1.x[0], base, "ADR must not depend on the tier");
}

#[test]
fn adds_extended_flags_are_readable() {
    // adds x0, x1, w2, uxtb ; cset x1, cs ; subs x2, x1, w2, sxtb ; cset x3, cs
    // cset x4, mi ; cset x5, vs ; hlt
    const WORDS: &[u32] = &[
        0xab220020, 0x9a9f37e1, 0xeb228022, 0x9a9f37e3, 0x9a9f57e4, 0x9a9f77e5, 0xd4400000,
    ];
    for a in SEEDS {
        for b in SEEDS {
            check("adds_ext_flags", WORDS, &[], &|base| {
                state_with(base, &[(1, a), (2, b)])
            });
        }
    }
}

#[test]
fn register_offset_addressing_matches_t0() {
    // ldr w0,[x2,w3,uxtw #2] ; ldr x1,[x2,x3,lsl #3] ; ldrsh w4,[x2,w3,sxtw #1]
    // ldrb w5,[x2,x3] ; str w6,[x2,w3,uxtw #2] ; ldr x7,[x2,x3,sxtx]
    // ldr w8,[sp,w3,uxtw #2] ; str x1,[x2,w3,uxtw #3] ; hlt
    const WORDS: &[u32] = &[
        0xb8635840, 0xf8637841, 0x78e3d844, 0x38636845, 0xb8235846, 0xf863e847, 0xb8635be8,
        0xf8235841, 0xd4400000,
    ];
    let mut data = vec![0u8; 0x300];
    for (index, byte) in data.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(7).wrapping_add(3);
    }
    for index in [2u64, 0, 7] {
        check("reg_offset", WORDS, &data, &|base| {
            let mut state = CpuState::new();
            state.x[2] = base + (DATA_OFF + 0x100) as u64;
            state.x[3] = index;
            state.x[6] = 0xfeed_face_dead_beef;
            state.sp = base + (DATA_OFF + 0x200) as u64;
            state
        });
    }
}

#[test]
fn literal_loads_match_t0() {
    // ldr x0,lit ; ldr w1,lit ; hlt ; .quad 0x1122334455667788 ; .word 0xdeadbeef ...
    const WORDS: &[u32] = &[
        0x58000060, 0x18000041, 0xd4400000, 0x55667788, 0x11223344, 0xdeadbeef, 0x12345678,
    ];
    let outcome = check("literal", WORDS, &[], &|base| state_with(base, &[]));
    // Both LDRs name the same label, so the word load reads the low half of the quad.
    assert_eq!(outcome.t1.x[0], 0x1122_3344_5566_7788);
    assert_eq!(outcome.t1.x[1], 0x5566_7788);
}

#[test]
fn conditional_compare_matches_t0() {
    // cmp x1,x2 ; ccmp x3,x4,#4,eq ; then readers ; cmp ; ccmp x3,#7,#0xa,ne ; readers
    // cmp ; ccmn x3,x4,#2,gt ; readers ; cmp ; ccmp x3,x4,#0xf,ls ; readers ; hlt
    const WORDS: &[u32] = &[
        0xeb02003f, 0xfa440064, 0x9a9f37e5, 0x9a9f17e6, 0x9a9f57e7, 0x9a9f77e8, 0xeb02003f,
        0xfa47186a, 0x9a9f37e9, 0x9a9f17ea, 0xeb02003f, 0xba44c062, 0x9a9f37eb, 0x9a9f97ec,
        0xeb02003f, 0xfa44906f, 0x9a9fc7ed, 0x9a9fb7ee, 0xd4400000,
    ];
    let values: [u64; 5] = [0, 1, 9, u64::MAX, 0x8000_0000_0000_0000];
    for a in values {
        for b in values {
            for c in [0u64, 3, u64::MAX] {
                for d in [0u64, 5] {
                    check("ccmp", WORDS, &[], &|base| {
                        state_with(base, &[(1, a), (2, b), (3, c), (4, d)])
                    });
                }
            }
        }
    }
}

#[test]
fn conditional_compare_every_condition_including_nv() {
    // cmp x1,x2 ; ccmp x3,x4,#4,<cond> ; cset x5,cs ; cset x6,eq ; cset x7,mi
    // cset x8,vs ; hlt
    // The condition field is patched in for all sixteen values; AL and NV both behave as
    // "always take the comparison" (NV is not "never" on AArch64).
    for cond in 0u32..16 {
        let word = (0xfa44_0064 & !0xf000) | (cond << 12);
        let words = [
            0xeb02_003f,
            word,
            0x9a9f_37e5,
            0x9a9f_17e6,
            0x9a9f_57e7,
            0x9a9f_77e8,
            0xd440_0000,
        ];
        for (a, b) in [(0u64, 0u64), (5, 5), (5, 6), (u64::MAX, 1)] {
            for (c, d) in [(0u64, 0u64), (u64::MAX, 1), (7, 3), (3, 7)] {
                check(&format!("ccmp_cond_{cond}"), &words, &[], &|base| {
                    state_with(base, &[(1, a), (2, b), (3, c), (4, d)])
                });
            }
        }
    }
}

#[test]
fn bitfield_matrix_matches_t0() {
    // Every SBFM/UBFM/BFM field shape (immr/imms) for both operand widths, encoded as one long
    // program with rotating destination/source registers so one pass covers hundreds of shapes.
    // This is the template with the most corner cases (both Imm>=Immr cases, the masks, the
    // sign extension and the 32-bit zero-extension), so it gets a matrix rather than a handful
    // of hand-picked aliases.
    let mut words = Vec::new();
    let mut shape = 0usize;
    for sf in [0u32, 1] {
        let bits = if sf == 1 { 64u32 } else { 32 };
        for opc in [0u32, 1, 2] {
            for immr in (0..bits).step_by(9) {
                for imms in (0..bits).step_by(7) {
                    let rd = (shape % 30) as u32;
                    let rn = ((shape * 7 + 3) % 30) as u32;
                    words.push(
                        (sf << 31)
                            | (opc << 29)
                            | (0b100110 << 23)
                            | (sf << 22)
                            | (immr << 16)
                            | (imms << 10)
                            | (rn << 5)
                            | rd,
                    );
                    shape += 1;
                }
            }
        }
    }
    words.push(0xd440_0000);
    for seed in SEEDS {
        check("bitfield_matrix", &words, &[], &|base| {
            let mut state = CpuState::new();
            state.sp = base + DATA_OFF as u64 + 0x400;
            for reg in 0..30usize {
                state.x[reg] =
                    seed ^ (reg as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (seed << (reg % 17));
            }
            state
        });
    }
}

#[test]
fn negative_register_offset_matches_t0() {
    // ldr w0,[x2,w3,sxtw #2] ; str w1,[x2,w3,sxtw] ; ldr x4,[x2,x3,sxtx] ; hlt
    // A negative signed index has to reach memory before the base.
    const WORDS: &[u32] = &[0xb863d840, 0xb823c841, 0xf863e844, 0xd4400000];
    let data = vec![0x5au8; 0x200];
    check("negative_index", WORDS, &data, &|base| {
        let mut state = CpuState::new();
        state.x[2] = base + (DATA_OFF + 0x100) as u64;
        // w3 = -2: sxtw #2 gives -8, sxtw gives -2, sxtx (full 64-bit) gives -2.
        state.x[3] = 0xffff_ffff_ffff_fffe;
        state.x[1] = 0x1122_3344;
        state
    });
}
