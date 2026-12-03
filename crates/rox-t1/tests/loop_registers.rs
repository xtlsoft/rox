//! Block-local homes, flag-free templates and the flag save/restore forms that avoid `popfq`.
//!
//! Every program runs against T0 field for field (NZCV included) and byte for byte, with the
//! feature under test on and, where it has a switch, off. Programs are hand-assembled
//! (aarch64-linux-gnu-as, then the words below).
//!
//! | test | shape |
//! |------|-------|
//! | a self-loop | unmapped accumulators kept in loop homes across the back-edge |
//! | a straight-line block | heavy unmapped use ending in a paired call and a return |
//! | add between cmp and cset | non-flag-setting ADD/SUB immediates become `lea` |
//! | CCMP/CCMN | every NZCV immediate and both condition outcomes, no `popfq` |
//! | a flag save | all four bits observed across shifts that clobber EFLAGS |
//! | an entry restore | a block that reads all four bits at its entry |
//! | AAPCS64 returns | `abi_return_flags` keeps every register exact |
//! | superblock side exits | flags read by a side target, live across CBZ/TBNZ side exits, a parked entry read first by a side exit, GT/LE sides |
//! | a side exit before a write | unchained per-block home masks load every home the block may store |
//! | a two-block loop | merged into one self-loop with a side exit, then given loop homes |
//! | backward side exits and one-instruction skips | the `mainGtU` shape stays one self-loop |
//! | an if/else loop body | both arms end in `b loop`; one block with a multi-instruction hop |
//! | CCMP + B.cond | fused decision, the taken arm rebuilds NZCV for a flag reader; hop with a side exit inside |
//! | ADD/SUB extended between cmp and a reader | the `lea` forms keep the flags in EFLAGS |

mod common;

use rox_state::CpuState;
use rox_t1::{FlagsPolicy, T1Config};

fn data_pointer(base: u64) -> u64 {
    base + common::DATA_OFF as u64
}

fn image(size: usize) -> Vec<u8> {
    (0..size)
        .map(|i| (i as u8).wrapping_mul(37) ^ 0x5a)
        .collect()
}

fn with_loops(on: bool) -> T1Config {
    T1Config {
        loop_registers: on,
        ..T1Config::default()
    }
}

/// mov x8, #0 ; mov x6, #0 ; mov x7, #3
/// 1: ldrsh w5, [x0, x8, lsl #1] ; add w8, w8, #1 ; mul w5, w5, w7 ; ubfx x9, x5, #2, #4
///    madd w6, w9, w5, w6 ; add x7, x7, #1 ; cmp w8, #40 ; b.ne 1b
/// hlt
const LOOP: &[u32] = &[
    0xd2800008, 0xd2800006, 0xd2800067, 0x78e87805, 0x11000508, 0x1b077ca5, 0xd34214a9, 0x1b051926,
    0x910004e7, 0x7100a11f, 0x54ffff21, 0xd4400000,
];

/// mov x8, #0 ; mov x6, #0 ; mov x9, #1
/// 1: ldrsh w5, [x0, x8, lsl #1] ; add w8, w8, #1 ; add w6, w6, w5 ; cmp w8, #40
///    lsl w9, w9, #1 ; eor w10, w9, w6 ; b.ne 1b
/// hlt
///
/// The shifts between the compare and the branch need a flag save while `r10` is a loop home.
const LOOP_SAVE: &[u32] = &[
    0xd2800008, 0xd2800006, 0xd2800029, 0x78e87805, 0x11000508, 0x0b0500c6, 0x7100a11f, 0x531f7929,
    0x4a06012a, 0x54ffff41, 0xd4400000,
];

/// mov x9, x0 ; ldr x10, [x9, #8] ; add x10, x10, x9 ; eor x11, x10, x9 ; str x11, [x9, #16]
/// add x12, x11, x10 ; str x12, [x9, #24] ; bl f ; add x10, x10, #1 ; hlt
/// f: add x11, x11, x12 ; add x13, x11, #5 ; eor x13, x13, x11 ; ret
const STRAIGHT: &[u32] = &[
    0xaa0003e9, 0xf940052a, 0x8b09014a, 0xca09014b, 0xf900092b, 0x8b0a016c, 0xf9000d2c, 0x94000003,
    0x9100054a, 0xd4400000, 0x8b0c016b, 0x9100156d, 0xca0b01ad, 0xd65f03c0,
];

/// mov w1, #5 ; mov w2, #7 ; mov w9, #0 ; cmp w1, w2 ; add w9, w9, #1 ; add x10, x9, #0x123
/// sub w11, w9, #2 ; cset w4, lt ; hlt
const LEA: &[u32] = &[
    0x528000a1, 0x528000e2, 0x52800009, 0x6b02003f, 0x11000529, 0x91048d2a, 0x5100092b, 0x1a9fa7e4,
    0xd4400000,
];

/// cmp w1, w2 ; lsl w9, w3, #3 ; eor w10, w9, w3 ; cset w11, vs ; cset w12, lo ; cset w13, mi
/// cset w14, eq ; b.ge 1f ; add w15, w15, #1 ; 1: hlt
const SAVE: &[u32] = &[
    0x6b02003f, 0x531d7069, 0x4a03012a, 0x1a9f77eb, 0x1a9f27ec, 0x1a9f57ed, 0x1a9f17ee, 0x5400004a,
    0x110005ef, 0xd4400000,
];

/// cmp w1, w2 ; b 1f ; 1: cset w11, vs ; cset w12, hs ; cset w13, mi ; cset w14, eq
/// csel w15, w1, w2, gt ; hlt
const RESTORE: &[u32] = &[
    0x6b02003f, 0x14000001, 0x1a9f77eb, 0x1a9f37ec, 0x1a9f57ed, 0x1a9f17ee, 0x1a82c02f, 0xd4400000,
];

/// Operand pairs that reach every N/Z/C/V combination a 32-bit compare can produce.
const PAIRS: &[(u64, u64)] = &[
    (5, 7),
    (7, 5),
    (9, 9),
    (0x7fff_ffff, 0xffff_ffff),
    (0x8000_0000, 1),
    (0, 0x8000_0000),
    (0xffff_ffff, 0),
];

#[test]
fn a_self_loop_keeps_unmapped_registers_in_loop_homes() {
    let data = image(0x200);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state.x[19] = 0x1919;
        state.x[20] = 0x2020;
        state
    };
    let on = common::check_with_config("loop (on)", LOOP, &data, &setup, with_loops(true));
    assert!(on.stats.loop_blocks >= 1, "the loop body takes loop homes");
    assert!(on.stats.loop_regs >= 3, "x5, x6, x7 and x9 are candidates");
    let saved = common::check_with_config("loop save", LOOP_SAVE, &data, &setup, with_loops(true));
    assert!(saved.stats.loop_blocks >= 1);
    common::check_with_config(
        "loop save (off)",
        LOOP_SAVE,
        &data,
        &setup,
        with_loops(false),
    );
    let off = common::check_with_config("loop (off)", LOOP, &data, &setup, with_loops(false));
    assert_eq!(off.stats.loop_blocks, 0);
    // Unchained, a block is only ever entered at its root and there is no loop to keep.
    common::check_unchained("loop (unchained)", LOOP, &data, &setup);
}

#[test]
fn a_straight_line_block_hands_its_homes_back_at_every_exit() {
    let data = image(0x100);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state.x[1] = 0x1111;
        state.x[19] = 0x1919;
        state.x[20] = 0x2020;
        state
    };
    let on = common::check_with_config("straight (on)", STRAIGHT, &data, &setup, with_loops(true));
    assert!(on.stats.loop_blocks >= 1, "x10/x11 are used often enough");
    common::check_with_config("straight (off)", STRAIGHT, &data, &setup, with_loops(false));
}

#[test]
fn add_and_sub_between_a_compare_and_its_reader_keep_the_flags() {
    common::check("lea", LEA, &[], &|_| CpuState::new());
}

#[test]
fn ccmp_and_ccmn_select_every_flag_image() {
    // ccmp/ccmn w3, w4, #nzcv, cond (register form) and the #imm5 form, after cmp w1, w2.
    for (index, &(a, b)) in PAIRS.iter().enumerate() {
        for cond in [0u32, 1, 2, 3, 10, 11, 12, 13] {
            for nzcv in 0..16u32 {
                for word in [
                    0x7a40_0000 | (4 << 16) | (cond << 12) | (3 << 5) | nzcv,
                    0x3a40_0000 | (4 << 16) | (cond << 12) | (3 << 5) | nzcv,
                    0x7a40_0800 | (17 << 16) | (cond << 12) | (3 << 5) | nzcv,
                ] {
                    let program = [0x6b02003f, word, 0xd4400000];
                    let setup = |_| {
                        let mut state = CpuState::new();
                        state.x[1] = a;
                        state.x[2] = b;
                        let (c, d) = PAIRS[(index + 3) % PAIRS.len()];
                        state.x[3] = c;
                        state.x[4] = d;
                        state
                    };
                    common::check(
                        &format!("ccmp {word:#010x} after cmp {a:#x}, {b:#x}"),
                        &program,
                        &[],
                        &setup,
                    );
                }
            }
        }
    }
}

#[test]
fn a_flag_save_and_an_entry_restore_keep_all_four_bits() {
    for &(a, b) in PAIRS {
        let setup = |_| {
            let mut state = CpuState::new();
            state.x[1] = a;
            state.x[2] = b;
            state.x[3] = 0x1234_5678;
            state
        };
        common::check(&format!("save {a:#x}, {b:#x}"), SAVE, &[], &setup);
        common::check(&format!("restore {a:#x}, {b:#x}"), RESTORE, &[], &setup);
        common::check_unchained(
            &format!("restore unchained {a:#x}, {b:#x}"),
            RESTORE,
            &[],
            &setup,
        );
    }
}

#[test]
fn aapcs64_return_flags_keep_every_register_exact() {
    let data = image(0x100);
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = data_pointer(base);
        state
    };
    let config = T1Config {
        abi_return_flags: true,
        flags_policy: FlagsPolicy::Strict,
        ..T1Config::default()
    };
    let outcome = common::run_with_config(STRAIGHT, &data, &setup, config);
    for reg in 0..31 {
        assert_eq!(outcome.t0.x[reg], outcome.t1.x[reg], "x{reg}");
    }
    assert_eq!(outcome.mem0, outcome.mem1);
}

// ------------------------------------------------------------------ superblocks

/// cmp w1, w2 ; b.eq 1f ; cset w3, lt ; cmp w3, #0 ; b.ne 2f ; add w4, w4, #1 ; hlt
/// 1: cset w5, hs ; cset w6, vs ; hlt ; 2: cset w7, mi ; hlt
const SIDE_FLAGS: &[u32] = &[
    0x6b02003f, 0x540000c0, 0x1a9fa7e3, 0x7100007f, 0x540000c1, 0x11000484, 0xd4400000, 0x1a9f37e5,
    0x1a9f77e6, 0xd4400000, 0x1a9f57e7, 0xd4400000,
];

/// cmp w1, w2 ; cbz w9, 1f ; tbnz w10, #3, 2f ; cset w3, gt ; hlt
/// 1: cset w4, le ; cset w11, vs ; hlt ; 2: cset w5, cc ; hlt
///
/// The flags stay live across both side exits, so CBZ and TBNZ take the flag-free forms.
const SIDE_LIVE: &[u32] = &[
    0x6b02003f, 0x34000089, 0x371800ca, 0x1a9fd7e3, 0xd4400000, 0x1a9fc7e4, 0x1a9f77eb, 0xd4400000,
    0x1a9f27e5, 0xd4400000,
];

/// cmp w1, w2 ; b next ; next: cbnz w9, 1f ; b.gt 2f ; b.le 3f ; hlt
/// 1: cset w4, eq ; hlt ; 2: mov w5, #2 ; hlt ; 3: mov w6, #3 ; hlt
///
/// The second block is entered with the flags parked and reads them first in a side exit.
const SIDE_PARKED: &[u32] = &[
    0x6b02003f, 0x14000001, 0x35000089, 0x540000ac, 0x540000cd, 0xd4400000, 0x1a9f17e4, 0xd4400000,
    0x52800045, 0xd4400000, 0x52800066, 0xd4400000,
];

/// mov x8, #0 ; 1: ldr x3, [x0, x8, lsl #3] ; cbz x3, 2f ; add x8, x8, #1
/// ldrsh w6, [x0, x8, lsl #1] ; cmp w6, w5 ; b.ne 1b ; 2: mov x9, x8 ; hlt
///
/// Two basic blocks per iteration; as a superblock the body is a self-loop with a side exit.
const SIDE_LOOP: &[u32] = &[
    0xd2800008, 0xf8687803, 0xb40000a3, 0x91000508, 0x78e87806, 0x6b0500df, 0x54ffff61, 0xaa0803e9,
    0xd4400000,
];

fn superblocks(on: bool) -> T1Config {
    T1Config {
        superblocks: on,
        ..T1Config::default()
    }
}

#[test]
fn superblock_side_exits_match_t0_with_flags_in_every_state() {
    for &(a, b) in PAIRS {
        for (w9, w10) in [(0u64, 0u64), (1, 0), (0, 8), (5, 8)] {
            let setup = |_| {
                let mut state = CpuState::new();
                state.x[1] = a;
                state.x[2] = b;
                state.x[9] = w9;
                state.x[10] = w10;
                state
            };
            for (name, words) in [
                ("side flags", SIDE_FLAGS),
                ("side live", SIDE_LIVE),
                ("side parked", SIDE_PARKED),
            ] {
                let on = common::check_with_config(
                    &format!("{name} {a:#x},{b:#x} w9={w9} w10={w10}"),
                    words,
                    &[],
                    &setup,
                    superblocks(true),
                );
                assert!(on.stats.side_exits >= 1, "{name} has a side exit");
                common::check_with_config(name, words, &[], &setup, superblocks(false));
                common::check_unchained(name, words, &[], &setup);
            }
        }
    }
}

#[test]
fn a_two_block_loop_becomes_a_self_loop() {
    let mut data = image(0x200);
    // A zero pointer at slot 12 ends the walk if no halfword matches first.
    data[12 * 8..13 * 8].copy_from_slice(&0u64.to_le_bytes());
    for w5 in [0x1234u64, 0xffff_ffff, 0] {
        let setup = |base: u64| {
            let mut state = CpuState::new();
            state.x[0] = data_pointer(base);
            state.x[5] = w5;
            state
        };
        let on =
            common::check_with_config("side loop", SIDE_LOOP, &data, &setup, superblocks(true));
        assert!(on.stats.side_exits >= 1);
        assert!(on.stats.loop_blocks >= 1, "the merged body is a self-loop");
        common::check_with_config(
            "side loop (off)",
            SIDE_LOOP,
            &data,
            &setup,
            superblocks(false),
        );
    }
}

/// b 2f ; 1: cset w0, hi ; hlt
/// 2: add w8, w0, #1 ; add w7, w1, #1 ; ldrb w10, [x2, x8] ; ldrb w9, [x2, x7] ; cmp w10, w9
///    b.ne 1b ; ldrh w8, [x3, x8, lsl #1] ; ldrh w7, [x3, x7, lsl #1] ; cmp w8, w7 ; b.ne 1b
///    add w0, w0, #2 ; add w1, w1, #2 ; cmp w4, w0 ; b.hi 3f ; sub w0, w0, w4
/// 3: cmp w4, w1 ; b.hi 4f ; sub w1, w1, w4
/// 4: subs w6, w6, #1 ; b.pl 2b ; mov w0, #0 ; hlt
///
/// bzip2's `mainGtU` loop shape: backward side exits to a flag reader before the block, and
/// two `if`s that each skip one instruction. As a superblock the whole body is one self-loop
/// with the skips inside it, so it gets loop homes for x7..x10.
const GTU_LOOP: &[u32] = &[
    0x14000003, 0x1a9f97e0, 0xd4400000, 0x11000408, 0x11000427, 0x3868684a, 0x38676849, 0x6b09015f,
    0x54ffff21, 0x78687868, 0x78677867, 0x6b07011f, 0x54fffea1, 0x11000800, 0x11000821, 0x6b00009f,
    0x54000048, 0x4b040000, 0x6b01009f, 0x54000048, 0x4b040021, 0x710004c6, 0x54fffda5, 0x52800000,
    0xd4400000,
];

#[test]
fn a_loop_with_backward_side_exits_and_skips_is_one_self_loop() {
    // Bytes repeat every 16 and halfwords every 16, so i1 and i2 sixteen apart always match;
    // a planted difference ends the walk early through a backward side exit.
    let mut data = vec![0u8; 0x200];
    for (k, byte) in data[..0x80].iter_mut().enumerate() {
        *byte = (k % 16) as u8 * 7;
    }
    for k in 0..0x80 {
        let value = ((k % 16) as u16).wrapping_mul(0x0101);
        data[0x100 + 2 * k..0x100 + 2 * k + 2].copy_from_slice(&value.to_le_bytes());
    }
    let mut planted = data.clone();
    planted[37] ^= 0x40;
    let mut planted_half = data.clone();
    planted_half[0x100 + 2 * 21] ^= 0x01;
    for (name, image) in [
        ("equal", &data),
        ("byte", &planted),
        ("half", &planted_half),
    ] {
        for (x0, x1, x4, x6) in [
            (0u64, 16u64, 64u64, 40u64),
            (3, 19, 48, 70),
            (62, 14, 64, 5),
        ] {
            let setup = |base: u64| {
                let mut state = CpuState::new();
                state.x[0] = x0;
                state.x[1] = x1;
                state.x[2] = data_pointer(base);
                state.x[3] = data_pointer(base) + 0x100;
                state.x[4] = x4;
                state.x[6] = x6;
                state.x[19] = 0x1919;
                state.x[20] = 0x2020;
                state
            };
            let label = format!("gtu loop {name} {x0} {x1} {x4} {x6}");
            let on = common::check_with_config(&label, GTU_LOOP, image, &setup, superblocks(true));
            assert!(
                on.stats.skips >= 2,
                "{label}: both ifs stay inside the block"
            );
            assert!(
                on.stats.loop_blocks >= 1,
                "{label}: the body is a self-loop"
            );
            common::check_with_config(&label, GTU_LOOP, image, &setup, superblocks(false));
            common::check_with_config(&label, GTU_LOOP, image, &setup, with_loops(false));
            common::check_unchained(&label, GTU_LOOP, image, &setup);
        }
    }
}

/// cbz x9, 1f ; mov x1, #5 ; mov x19, #7 ; hlt ; 1: hlt
///
/// Unchained, a block moves only the homes it touches. x1 and x19 are written before they are
/// read, but the side exit can leave first, so their homes must still be loaded at entry.
const SIDE_BEFORE_WRITE: &[u32] = &[0xb4000089, 0xd28000a1, 0xd28000f3, 0xd4400000, 0xd4400000];

#[test]
fn a_side_exit_before_a_write_keeps_the_entry_value() {
    for w9 in [0u64, 1] {
        let setup = |_| {
            let mut state = CpuState::new();
            state.x[1] = 0x1111;
            state.x[9] = w9;
            state.x[19] = 0x1919;
            state
        };
        common::check_unchained("side before write", SIDE_BEFORE_WRITE, &[], &setup);
        common::check_with_config(
            "side before write",
            SIDE_BEFORE_WRITE,
            &[],
            &setup,
            superblocks(true),
        );
    }
}

/// mov x9, #0 ; 1: add x5, x5, x0 ; add x6, x6, x1 ; eor x7, x7, x2 ; add x8, x8, x3
/// add x10, x10, x4 ; eor x11, x11, x19 ; add x12, x12, x20 ; add x13, x13, x5
/// add x9, x9, #1 ; cmp x9, #20 ; b.ne 1b ; hlt
///
/// Every static home is in use, so the loop borrows `r10`, the SP home (the loop never
/// touches SP) and the call-frame pointer for its unmapped accumulators.
const WIDE_LOOP: &[u32] = &[
    0xd2800009, 0x8b0000a5, 0x8b0100c6, 0xca0200e7, 0x8b030108, 0x8b04014a, 0xca13016b, 0x8b14018c,
    0x8b0501ad, 0x91000529, 0xf100513f, 0x54fffec1, 0xd4400000,
];

#[test]
fn a_wide_loop_borrows_the_sp_home_and_the_frame_pointer() {
    let setup = |base: u64| {
        let mut state = CpuState::new();
        for (reg, value) in state.x.iter_mut().enumerate() {
            *value = (reg as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        state.sp = base + 0x4000;
        state
    };
    let on = common::check_with_config("wide loop", WIDE_LOOP, &[], &setup, with_loops(true));
    assert!(
        on.stats.loop_regs >= 3,
        "r10, the SP home and the frame pointer"
    );
    common::check_with_config("wide loop (off)", WIDE_LOOP, &[], &setup, with_loops(false));
}

/// mov x9, #0 ; cmp x0, x1 ; b 1f ; 1: csel x2, x3, x4, ls ; add x3, x3, x2 ; cinc x6, x6, vs
/// add x9, x9, #1 ; cmp x9, x5 ; b.ne 1b ; hlt
///
/// The loop reads the flags at its entry (the BST-search shape: the compare of one iteration
/// steers the select of the next), so its back-edge carries them in EFLAGS to a head after the
/// entry unpack instead of packing them for its own entry.
const FLAG_LOOP: &[u32] = &[
    0xd2800009, 0xeb01001f, 0x14000001, 0x9a849062, 0x8b020063, 0x9a8674c6, 0x91000529, 0xeb05013f,
    0x54ffff61, 0xd4400000,
];

#[test]
fn a_loop_that_reads_flags_at_its_entry_carries_them_across_the_back_edge() {
    for (x0, x1, x5) in [
        (1u64, 2u64, 7u64),
        (5, 3, 9),
        (0x8000_0000_0000_0000, 1, 4),
        (3, 3, 0x7fff_ffff_ffff_fff0),
    ] {
        let x5 = x5.min(20);
        let setup = |_| {
            let mut state = CpuState::new();
            state.x[0] = x0;
            state.x[1] = x1;
            state.x[3] = 0x10;
            state.x[4] = 0x7fff_ffff_ffff_ff00;
            state.x[5] = x5;
            state
        };
        let on = common::check_with_config("flag loop", FLAG_LOOP, &[], &setup, with_loops(true));
        assert!(
            on.stats.restores >= 1,
            "the loop unpacks the flags once at its entry"
        );
        common::check_with_config("flag loop (off)", FLAG_LOOP, &[], &setup, with_loops(false));
        common::check_unchained("flag loop (unchained)", FLAG_LOOP, &[], &setup);
    }
}

/// mov x9, #0 ; cmp x0, x1 ; b 1f ; 1: b.mi 2f ; add x9, x9, #3 ; cmp x9, x5 ; b.ne 1b ; hlt
/// 2: mov x7, #1 ; hlt
///
/// The loop's only entry read is a side-exit `B.cond`, which would normally be decided from
/// the parked tuple (and cost a pack on every back-edge); as a self-loop it unpacks once.
const PARKED_LOOP: &[u32] = &[
    0xd2800009, 0xeb01001f, 0x14000001, 0x540000a4, 0x91000d29, 0xeb05013f, 0x54ffffa1, 0xd4400000,
    0xd2800027, 0xd4400000,
];

#[test]
fn a_parked_entry_self_loop_carries_its_flags() {
    for (x0, x1, x5) in [(5u64, 1u64, 30u64), (1, 5, 30), (0, 0, 3), (9, 2, 12)] {
        let setup = |_| {
            let mut state = CpuState::new();
            state.x[0] = x0;
            state.x[1] = x1;
            state.x[5] = x5;
            state
        };
        common::check_with_config("parked loop", PARKED_LOOP, &[], &setup, with_loops(true));
        common::check_with_config(
            "parked loop (off)",
            PARKED_LOOP,
            &[],
            &setup,
            with_loops(false),
        );
        common::check_unchained("parked loop (unchained)", PARKED_LOOP, &[], &setup);
    }
}

/// mov x8, #0 ; mov x9, #0
/// 1: ldrb w10, [x2, x9] ; cmp w10, #128 ; b.hs 2f ; add x8, x8, x10 ; eor x11, x8, x7
///    cbz x11, 3f ; add x9, x9, #1 ; cmp x9, x4 ; b.hs 3f ; b 1b
/// 2: sub x8, x8, x10 ; lsl x12, x8, #1 ; add x9, x9, #2 ; cmp x9, x4 ; b.hs 3f ; b 1b
/// 3: cset w13, hs ; hlt
///
/// The binary-tree walk shape (xz/zstd match finders): an if/else body whose arms both jump
/// back to the head. The loop form decodes past the first `b 1b` into the second arm, the
/// `b.hs 2f` hops over the first arm inside the block, and the leaving exits hand a flag reader
/// live flags.
const IF_ELSE_LOOP: &[u32] = &[
    0xd2800008, 0xd2800009, 0x3869684a, 0x7102015f, 0x54000102, 0x8b0a0108, 0xca07010b, 0xb400016b,
    0x91000529, 0xeb04013f, 0x54000102, 0x17fffff7, 0xcb0a0108, 0xd37ff90c, 0x91000929, 0xeb04013f,
    0x54000042, 0x17fffff1, 0x1a9f37ed, 0xd4400000,
];

fn bytes_with_high(seed: u8) -> Vec<u8> {
    let mut data = vec![0u8; 0x200];
    for (k, byte) in data.iter_mut().enumerate() {
        *byte = (k as u8).wrapping_mul(73).wrapping_add(seed) ^ ((k as u8) >> 2);
    }
    data
}

#[test]
fn an_if_else_loop_body_is_one_block() {
    for seed in [0u8, 17, 200] {
        let image = bytes_with_high(seed);
        for x4 in [1u64, 7, 40, 300] {
            let setup = |base: u64| {
                let mut state = CpuState::new();
                state.x[2] = data_pointer(base);
                state.x[4] = x4;
                state.x[7] = 0x7777_0000_0000;
                state.x[19] = 0x1919;
                state.x[20] = 0x2020;
                state
            };
            let label = format!("if/else loop seed {seed} n {x4}");
            let on =
                common::check_with_config(&label, IF_ELSE_LOOP, &image, &setup, superblocks(true));
            if x4 >= 40 {
                assert!(
                    on.stats.hops >= 1,
                    "{label}: the else arm stays inside the block"
                );
            }
            common::check_with_config(&label, IF_ELSE_LOOP, &image, &setup, superblocks(false));
            common::check_with_config(&label, IF_ELSE_LOOP, &image, &setup, with_loops(false));
            common::check_unchained(&label, IF_ELSE_LOOP, &image, &setup);
        }
    }
}

/// mov x9, #0 ; mov x8, #0
/// 1: ldrb w10, [x2, x9] ; ldrb w11, [x3, x9] ; cmp w10, w11 ; ccmp w10, <op>, #nzcv, <cond>
///    b.<cc> 4f ; cmp x9, x5 ; b.cs 2f ; add x8, x8, x10 ; cmp x8, x6 ; b.hi 5f
/// 2: add x9, x9, #1 ; cmp x9, x4 ; b.ne 1b ; mov w0, #1 ; hlt
/// 4: cset w12, eq ; cset w13, hs ; cset w14, mi ; cset w15, vs ; hlt
/// 5: add x7, x7, #1 ; hlt
///
/// A: `#20, #2, ne` / `b.lo`; B: `w7, #0, eq` / `b.lo`; C: `w7, #8, ge` / `b.lt`;
/// D: `#9, #0, lo` / `b.eq`. The CCMP decides the branch by itself; the taken arm's successor
/// reads all four flags, so the arm rebuilds them. `b.cs 2f` hops over three instructions
/// that contain a side exit of their own.
const CCMP_HOP_A: &[u32] = &[
    0xd2800009, 0xd2800008, 0x3869684a, 0x3869686b, 0x6b0b015f, 0x7a541942, 0x54000163, 0xeb05013f,
    0x54000082, 0x8b0a0108, 0xeb06011f, 0x54000168, 0x91000529, 0xeb04013f, 0x54fffe81, 0x52800020,
    0xd4400000, 0x1a9f17ec, 0x1a9f37ed, 0x1a9f57ee, 0x1a9f77ef, 0xd4400000, 0x910004e7, 0xd4400000,
];
const CCMP_HOP_B: &[u32] = &[
    0xd2800009, 0xd2800008, 0x3869684a, 0x3869686b, 0x6b0b015f, 0x7a470140, 0x54000163, 0xeb05013f,
    0x54000082, 0x8b0a0108, 0xeb06011f, 0x54000168, 0x91000529, 0xeb04013f, 0x54fffe81, 0x52800020,
    0xd4400000, 0x1a9f17ec, 0x1a9f37ed, 0x1a9f57ee, 0x1a9f77ef, 0xd4400000, 0x910004e7, 0xd4400000,
];
const CCMP_HOP_C: &[u32] = &[
    0xd2800009, 0xd2800008, 0x3869684a, 0x3869686b, 0x6b0b015f, 0x7a47a148, 0x5400016b, 0xeb05013f,
    0x54000082, 0x8b0a0108, 0xeb06011f, 0x54000168, 0x91000529, 0xeb04013f, 0x54fffe81, 0x52800020,
    0xd4400000, 0x1a9f17ec, 0x1a9f37ed, 0x1a9f57ee, 0x1a9f77ef, 0xd4400000, 0x910004e7, 0xd4400000,
];
const CCMP_HOP_D: &[u32] = &[
    0xd2800009, 0xd2800008, 0x3869684a, 0x3869686b, 0x6b0b015f, 0x7a493940, 0x54000160, 0xeb05013f,
    0x54000082, 0x8b0a0108, 0xeb06011f, 0x54000168, 0x91000529, 0xeb04013f, 0x54fffe81, 0x52800020,
    0xd4400000, 0x1a9f17ec, 0x1a9f37ed, 0x1a9f57ee, 0x1a9f77ef, 0xd4400000, 0x910004e7, 0xd4400000,
];

#[test]
fn a_fused_ccmp_branch_rebuilds_flags_for_a_reader() {
    let mut a = vec![0u8; 0x200];
    for (k, byte) in a.iter_mut().enumerate() {
        *byte = ((k * 29) % 97) as u8;
    }
    // The second string, in the upper half, differs from the first at every fifth byte.
    let mut b = a.clone();
    for k in 0..0x100 {
        b[0x100 + k] = if k % 5 == 0 {
            a[k].wrapping_add((k % 3) as u8)
        } else {
            a[k]
        };
    }
    for (name, program) in [
        ("A", CCMP_HOP_A),
        ("B", CCMP_HOP_B),
        ("C", CCMP_HOP_C),
        ("D", CCMP_HOP_D),
    ] {
        // The loop block exists once the loop iterates; some inputs leave on the first pass.
        let mut hops = 0;
        for (x4, x5, x6, x7) in [
            (200u64, 0u64, u64::MAX, 30u64),
            (200, 1000, 400, 50),
            (90, 40, 1500, 0),
            (255, 255, 700, 96),
        ] {
            let setup = |base: u64| {
                let mut state = CpuState::new();
                state.x[2] = data_pointer(base);
                state.x[3] = data_pointer(base) + 0x100;
                state.x[4] = x4;
                state.x[5] = x5;
                state.x[6] = x6;
                state.x[7] = x7;
                state.x[19] = 0x1919;
                state.x[20] = 0x2020;
                state
            };
            let label = format!("ccmp {name} {x4} {x5} {x6} {x7}");
            let on = common::check_with_config(&label, program, &b, &setup, superblocks(true));
            assert!(
                on.stats.ccmp_fused >= 1,
                "{label}: the CCMP decides the branch"
            );
            hops += on.stats.hops;
            common::check_with_config(&label, program, &b, &setup, superblocks(false));
            common::check_with_config(&label, program, &b, &setup, with_loops(false));
            common::check_unchained(&label, program, &b, &setup);
        }
        assert!(
            hops >= 1,
            "ccmp {name}: the hop stays inside the loop block"
        );
    }
}

/// cmp w1, w2 ; sub x10, x3, w4, uxtw ; add x11, x3, w4, sxtw #2 ; sub w12, w3, w4, uxtb
/// add x16, x3, x4, uxtx #3 ; cset w13, lt ; csel w14, w1, w2, hi ; cset w15, vs ; hlt
const EXTENDED_LEA: &[u32] = &[
    0x6b02003f, 0xcb24406a, 0x8b24c86b, 0x4b24006c, 0x8b246c70, 0x1a9fa7ed, 0x1a82802e, 0x1a9f77ef,
    0xd4400000,
];

#[test]
fn extended_add_sub_between_a_compare_and_its_readers() {
    for &(w1, w2) in PAIRS {
        for (x3, x4) in [
            (0x1234_5678_9abc_def0u64, 0x8000_00f1u64),
            (5, 0xffff_ffff_ffff_fff0),
            (0, 0x7fff_ffff),
        ] {
            let setup = |_| {
                let mut state = CpuState::new();
                state.x[1] = w1;
                state.x[2] = w2;
                state.x[3] = x3;
                state.x[4] = x4;
                state
            };
            common::check("extended lea", EXTENDED_LEA, &[], &setup);
            common::check_with_config("extended lea", EXTENDED_LEA, &[], &setup, with_loops(false));
        }
    }
}
