//! Differential tests: the same guest words on T0 and T1, full state compared.
//!
//! Every case runs a short program on both tiers from identical state and compares x0..x30, SP,
//! PC, NZCV and the whole guest memory image. Encodings were produced with
//! \`aarch64-linux-gnu-as\` and are annotated with the instruction they encode.

mod common;

use common::{DATA_OFF, check};
use rox_state::CpuState;

/// Base state: a valid guest stack just above the data area, everything else zero.
fn base_state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

/// Base state with the given GPRs set.
fn with(base: u64, regs: &[(usize, u64)]) -> CpuState {
    let mut state = base_state(base);
    for &(reg, value) in regs {
        state.x[reg] = value;
    }
    state
}

/// Interesting 64-bit inputs: zero, all ones, a carry-inducing pair, a sign-inducing pair.
const VALUES: [u64; 6] = [
    0,
    1,
    0xffff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0x1234_5678_9abc_def0,
    0x0000_0000_ffff_ffff,
];

#[test]
fn move_wide() {
    // movz x1, #0x1234 ; movk x1, #0xabcd, lsl #16 ; movk x1, #0x5678, lsl #48
    // movz w2, #0xffff ; movn x3, #0 ; movn w4, #0xffff ; hlt
    const WORDS: &[u32] = &[
        0xd2824681, 0xf2b579a1, 0xf2eacf01, 0x529fffe2, 0x92800003, 0x129fffe4, 0xd4400000,
    ];
    check("move_wide", WORDS, &[], &|base| base_state(base));
}

#[test]
fn move_wide_keeps_the_other_bits() {
    // movk x1, #0xbeef, lsl #32 ; movk w5, #0x1234, lsl #16 ; hlt
    const WORDS: &[u32] = &[0xf2d7dde1, 0x72a24685, 0xd4400000];
    for &value in &VALUES {
        check("move_wide_keeps", WORDS, &[], &|base| {
            with(base, &[(1, value), (5, value)])
        });
    }
}

#[test]
fn add_sub_immediate() {
    // add x0,x1,#0x123 ; add x2,x1,#0x123,lsl#12 ; sub x3,x1,#7 ; adds x4,x1,#1
    // subs x5,x1,#8 ; add sp,sp,#16 ; sub sp,sp,#32 ; add w6,w1,#3 ; subs w7,w1,#1 ; hlt
    const WORDS: &[u32] = &[
        0x91048c20, 0x91448c22, 0xd1001c23, 0xb1000424, 0xf1002025, 0x910043ff, 0xd10083ff,
        0x11000c26, 0x71000427, 0xd4400000,
    ];
    for &value in &VALUES {
        check("add_sub_imm", WORDS, &[], &|base| with(base, &[(1, value)]));
    }
    // The largest immediate: add x0, x1, #0xfff, lsl #12.
    check("add_imm_big", &[0x917ffc20, 0xd4400000], &[], &|base| {
        with(base, &[(1, 0xffff_ffff_ffff_fff0)])
    });
}

#[test]
fn add_sub_shifted_register() {
    // add x0,x1,x2 ; add x3,x1,x2,lsl#4 ; add x4,x1,x2,lsr#8 ; add x5,x1,x2,asr#2
    // add x6,x1,x2,asr#8 ; sub x7,x1,x2 ; sub x8,x1,x2,lsl#3 ; adds x9,x1,x2
    // subs x10,x1,x2 ; add w11,w1,w2 ; cmp x1,x2 ; cmn x3,x4 ; hlt
    const WORDS: &[u32] = &[
        0x8b020020, 0x8b021023, 0x8b422024, 0x8b820825, 0x8b822026, 0xcb020027, 0xcb020c28,
        0xab020029, 0xeb02002a, 0x0b02002b, 0xeb02003f, 0xab04007f, 0xd4400000,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            check("add_sub_reg", WORDS, &[], &|base| {
                with(base, &[(1, a), (2, b), (3, a), (4, b)])
            });
        }
    }
}

#[test]
fn logical_immediate() {
    // and x0,x1,#0xff ; and x2,x1,#0xffffffff00000000 ; orr x3,x1,#0x0f0f..
    // eor x4,x1,#0x5555.. ; ands x5,x1,#0x3 ; tst x1,#0x1 ; and w6,w1,#0xff
    // orr w7,w1,#0xf0f0f0f0 ; hlt
    const WORDS: &[u32] = &[
        0x92401c20, 0x92607c22, 0xb200cc23, 0xd200f024, 0xf2400425, 0xf240003f, 0x12001c26,
        0x3204cc27, 0xd4400000,
    ];
    for &value in &VALUES {
        check("logical_imm", WORDS, &[], &|base| with(base, &[(1, value)]));
    }
}

#[test]
fn logical_immediate_writes_sp() {
    // AND/ORR/EOR (immediate) with Rd = 31 write SP (HotSpot and rustc align frames with
    // `and sp, x9, #~0x7f`); ANDS/TST with Rd = 31 discards the result.
    // and sp,x1,#~0x7f ; orr sp,x2,#0x40 ; eor sp,x2,#0xff0 ; mov x3,sp
    // and wsp,w1,#0xfffffff0 ; mov x4,sp ; tst x1,#0x80 ; and sp,x1,#~0x7f ; hlt
    const WORDS: &[u32] = &[
        0x9279e03f, 0xb27a005f, 0xd27c1c5f, 0x910003e3, 0x121c6c3f, 0x910003e4, 0xf279003f,
        0x9279e03f, 0xd4400000,
    ];
    for &value in &VALUES {
        let outcome = check("logical_imm_sp", WORDS, &[], &|base| {
            with(base, &[(1, value), (2, 0x1234_5000)])
        });
        assert_eq!(outcome.t1.x[3], 0x1234_5000 ^ 0xff0, "eor sp result");
        assert_eq!(outcome.t1.x[4], value & 0xffff_fff0, "and wsp result");
        assert_eq!(outcome.t1.sp, value & !0x7f, "and sp result");
    }
}

#[test]
fn logical_shifted_register() {
    // and x0,x1,x2 ; and x3,x1,x2,lsl#8 ; orr x4,x1,x2,lsr#4 ; eor x5,x1,x2,ror#3
    // bic x6,x1,x2 ; orn x7,x1,x2 ; ands x8,x1,x2 ; and w9,w1,w2 ; hlt
    const WORDS: &[u32] = &[
        0x8a020020, 0x8a022023, 0xaa421024, 0xcac20c25, 0x8a220026, 0xaa220027, 0xea020028,
        0x0a020029, 0xd4400000,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            check("logical_reg", WORDS, &[], &|base| {
                with(base, &[(1, a), (2, b)])
            });
        }
    }
}

#[test]
fn conditional_select() {
    // cmp x10,x11 ; csel x0,x1,x2,eq ; csel x3,x1,x2,hi ; csinc x4,x1,x2,ne
    // cset x5,eq ; cset w6,lt ; csinv x7,x1,x2,mi ; csneg x8,x1,x2,vs
    // csel w9,w1,w2,ls ; hlt
    const WORDS: &[u32] = &[
        0xeb0b015f, 0x9a820020, 0x9a828023, 0x9a821424, 0x9a9f17e5, 0x1a9fa7e6, 0xda824027,
        0xda826428, 0x1a829029, 0xd4400000,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            check("cond_select", WORDS, &[], &|base| {
                with(base, &[(1, a), (2, b), (10, a), (11, b)])
            });
        }
    }
    // csetm x7, ne (CSINV of XZR/XZR), and CSEL with XZR as the true operand.
    for &a in &VALUES {
        for &b in &VALUES {
            check(
                "cond_select_forms",
                &[0xeb0b015f, 0xda9f03e7, 0x9a8203e0, 0xd4400000],
                &[],
                &|base| with(base, &[(1, a), (2, b), (10, a), (11, b)]),
            );
        }
    }
}

#[test]
fn compare_flag_forms() {
    // cmp x1,x2 ; cset x0,eq ; cmn x1,#5 ; cset x3,cs ; tst x1,x2 ; cset x4,eq
    // cmp w1,w2 ; cset x5,hi ; hlt
    const WORDS: &[u32] = &[
        0xeb02003f, 0x9a9f17e0, 0xb100143f, 0x9a9f37e3, 0xea02003f, 0x9a9f17e4, 0x6b02003f,
        0x9a9f97e5, 0xd4400000,
    ];
    for &a in &VALUES {
        for &b in &VALUES {
            check("compare_forms", WORDS, &[], &|base| {
                with(base, &[(1, a), (2, b)])
            });
        }
    }
}

#[test]
fn unconditional_branch() {
    // b +8 ; movz x0,#1 ; movz x0,#2 ; hlt
    const WORDS: &[u32] = &[0x14000002, 0xd2800020, 0xd2800040, 0xd4400000];
    let outcome = check("branch", WORDS, &[], &|base| base_state(base));
    assert_eq!(outcome.t0.x[0], 2);
}

#[test]
fn conditional_branch() {
    // cmp x1,x2 ; b.eq +12 ; movz x0,#1 ; b +8 ; movz x0,#2 ; hlt
    const WORDS: &[u32] = &[
        0xeb02003f, 0x54000060, 0xd2800020, 0x14000002, 0xd2800040, 0xd4400000,
    ];
    for &(a, b) in &[(7u64, 7u64), (7, 8), (0, 0), (0xffff_ffff_ffff_ffff, 1)] {
        let outcome = check("cond_branch", WORDS, &[], &|base| {
            with(base, &[(1, a), (2, b)])
        });
        let expected = if a == b { 2 } else { 1 };
        assert_eq!(outcome.t1.x[0], expected, "branch took the wrong path");
    }
}

#[test]
fn compare_and_branch() {
    // cbz x1,+12 ; movz x0,#1 ; b +8 ; movz x0,#2 ; hlt
    const CBZ: &[u32] = &[0xb4000061, 0xd2800020, 0x14000002, 0xd2800040, 0xd4400000];
    // cbnz x1,+12 ; ...
    const CBNZ: &[u32] = &[0xb5000061, 0xd2800020, 0x14000002, 0xd2800040, 0xd4400000];
    // cbz w1,+12 ; ... (only the low 32 bits matter)
    const CBZ_W: &[u32] = &[0x34000061, 0xd2800020, 0x14000002, 0xd2800040, 0xd4400000];
    for &value in &[0u64, 1, 0xffff_ffff_0000_0000, 0x1_0000_0000] {
        let outcome = check("cbz", CBZ, &[], &|base| with(base, &[(1, value)]));
        assert_eq!(outcome.t1.x[0], if value == 0 { 2 } else { 1 });
        let outcome = check("cbnz", CBNZ, &[], &|base| with(base, &[(1, value)]));
        assert_eq!(outcome.t1.x[0], if value != 0 { 2 } else { 1 });
        let outcome = check("cbz_w", CBZ_W, &[], &|base| with(base, &[(1, value)]));
        assert_eq!(outcome.t1.x[0], if value as u32 == 0 { 2 } else { 1 });
    }
}

#[test]
fn test_and_branch() {
    // tbz w1,#5,+12 ; movz x0,#1 ; b +8 ; movz x0,#2 ; hlt
    const TBZ: &[u32] = &[0x36280061, 0xd2800020, 0x14000002, 0xd2800040, 0xd4400000];
    // tbnz x1,#40,+12 ; ...
    const TBNZ: &[u32] = &[0xb7400061, 0xd2800020, 0x14000002, 0xd2800040, 0xd4400000];
    for &value in &[0u64, 1 << 5, 1 << 40, u64::MAX] {
        let outcome = check("tbz", TBZ, &[], &|base| with(base, &[(1, value)]));
        assert_eq!(outcome.t1.x[0], if value & (1 << 5) == 0 { 2 } else { 1 });
        let outcome = check("tbnz", TBNZ, &[], &|base| with(base, &[(1, value)]));
        assert_eq!(outcome.t1.x[0], if value & (1 << 40) != 0 { 2 } else { 1 });
    }
}
