//! Memory-operand folding: guest registers used straight from their CpuState home instead of
//! being loaded into a scratch register first, plus the conservative fallbacks for the shapes
//! that cannot be folded.
//!
//! Each program below is a single block (no branches until the HLT), so the folding templates
//! run back to back and the flags have to survive between them where the guest reads them.

mod common;

use common::{DATA_OFF, check};
use rox_state::CpuState;

/// A varied register value for index `reg`, so no two inputs are silently equal.
fn value(reg: usize, seed: u64) -> u64 {
    seed ^ (reg as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

const SEEDS: [u64; 5] = [0, 1, u64::MAX, 0x8000_0000_0000_0000, 0x0000_0000_ffff_ffff];

fn state_with_regs(base: u64, seed: u64, count: usize) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    for reg in 1..=count {
        state.x[reg] = value(reg, seed);
    }
    state
}

#[test]
fn in_place_64_bit_alu_folds() {
    // adds x1,x1,#1 ; cset x0,cs ; subs x2,x2,#1 ; cset x3,cs ; cmn x4,#1 ; cset x5,cs
    // cmp x6,#1 ; cset x7,cs ; ands x8,x8,#0xff ; cset x9,eq ; tst x10,#1 ; cset x11,eq
    // orr x12,x12,#0xf0 ; and x13,x13,x14 ; sub x15,x15,x16 ; add x17,x17,x18 ; hlt
    const WORDS: &[u32] = &[
        0xb1000421, 0x9a9f37e0, 0xf1000442, 0x9a9f37e3, 0xb100049f, 0x9a9f37e5, 0xf10004df,
        0x9a9f37e7, 0xf2401d08, 0x9a9f17e9, 0xf240015f, 0x9a9f17eb, 0xb27c0d8c, 0x8a0e01ad,
        0xcb1001ef, 0x8b120231, 0xd4400000,
    ];
    for seed in SEEDS {
        check("fold64", WORDS, &[], &|base| {
            state_with_regs(base, seed, 18)
        });
    }
}

#[test]
fn in_place_32_bit_alu_does_not_fold_the_memory_destination() {
    // The same shapes at 32 bits: the memory forms would leave the upper half of the guest
    // register stale, so these must keep the load/ALU/store form.
    // adds w1,w1,#1 ; cset x0,cs ; subs w2,w2,#1 ; cset x3,cs ; cmn w4,#1 ; cset x5,cs
    // cmp w6,#1 ; cset x7,cs ; ands w8,w8,#0xff ; cset x9,eq ; tst w10,#1 ; cset x11,eq
    // orr w12,w12,#0xf0 ; and w13,w13,w14 ; sub w15,w15,w16 ; add w17,w17,w18 ; hlt
    const WORDS: &[u32] = &[
        0x31000421, 0x9a9f37e0, 0x71000442, 0x9a9f37e3, 0x3100049f, 0x9a9f37e5, 0x710004df,
        0x9a9f37e7, 0x72001d08, 0x9a9f17e9, 0x7200015f, 0x9a9f17eb, 0x321c0d8c, 0x0a0e01ad,
        0x4b1001ef, 0x0b120231, 0xd4400000,
    ];
    for seed in SEEDS {
        let outcome = check("fold32", WORDS, &[], &|base| {
            state_with_regs(base, seed, 18)
        });
        // 32-bit results are zero-extended into the 64-bit guest register.
        // Only the registers an instruction actually writes are zero-extended; CMP/CMN/TST
        // leave their operands untouched.
        for reg in [1usize, 2, 8, 12, 13, 15, 17] {
            assert_eq!(
                outcome.t1.x[reg] >> 32,
                0,
                "x{reg} must be zero-extended (seed {seed:#x})"
            );
        }
    }
}

#[test]
fn folded_alu_ops_preserve_live_flags() {
    // cmp x6,#1 ; add x17,x17,x18 ; cset x7,cs ; cmp x8,#1 ; sub x15,x15,x16 ; cset x9,cs
    // cmp x10,#1 ; and x13,x13,x14 ; cset x11,cs ; cmp x19,#1 ; orr x12,x12,x20
    // cset x21,cs ; hlt
    // The non-flag ALU ops sit between a compare and its reader, so the folded memory form has
    // to be wrapped in a pushfq/popfq pair.
    const WORDS: &[u32] = &[
        0xf10004df, 0x8b120231, 0x9a9f37e7, 0xf100051f, 0xcb1001ef, 0x9a9f37e9, 0xf100055f,
        0x8a0e01ad, 0x9a9f37eb, 0xf100067f, 0xaa14018c, 0x9a9f37f5, 0xd4400000,
    ];
    for seed in SEEDS {
        check("fold_live_flags", WORDS, &[], &|base| {
            state_with_regs(base, seed, 21)
        });
    }
}

#[test]
fn compare_and_test_branch_edge_registers() {
    // mov x2,#1 ; cbz xzr,L1 ; mov x2,#9 ; L1: tbz x1,#40,L2 ; add x2,x2,#1
    // L2: tbnz x1,#63,L3 ; add x2,x2,#2 ; L3: cbnz xzr,L4 ; add x2,x2,#4
    // L4: mov x3,#7 ; hlt
    // xzr forms never read a register (CBZ is always taken, CBNZ never), and the high bits
    // exercise the test-branch fallback that cannot use a 32-bit immediate mask.
    const WORDS: &[u32] = &[
        0xd2800022, 0xb400005f, 0xd2800122, 0xb6400041, 0x91000442, 0xb7f80041, 0x91000842,
        0xb500005f, 0x91001042, 0xd28000e3, 0xd4400000,
    ];
    for bits in [0u64, 1 << 40, 1 << 63, (1 << 40) | (1 << 63)] {
        let outcome = check("branch_edges", WORDS, &[], &|base| {
            let mut state = CpuState::new();
            state.sp = base + DATA_OFF as u64 + 0x400;
            state.x[1] = bits;
            state
        });
        // x2 = 1 + (bit40 == 0) * 1 + (bit63 == 0) * 2 + 4.
        // CBZ xzr falls through to L1, TBZ takes L2 when bit 40 is clear (skipping the +1),
        // TBNZ skips the +2 only when bit 63 is set, and CBNZ xzr never skips the +4.
        let expected =
            1 + u64::from(bits & (1 << 40) != 0) + 2 * u64::from(bits & (1 << 63) == 0) + 4;
        assert_eq!(outcome.t1.x[2], expected, "bits {bits:#x}");
        assert_eq!(outcome.t1.x[3], 7);
    }
}

#[test]
fn stores_of_xzr_and_displacements() {
    // str xzr,[x2,#8] ; ldr x3,[x2,#8] ; stp xzr,x1,[x2,#16] ; ldp x4,x5,[x2,#16]
    // str w1,[x2,#8]! ; ldrb w6,[x2,#-1] ; hlt
    const WORDS: &[u32] = &[
        0xf900045f, 0xf9400443, 0xa901045f, 0xa9411444, 0xb8008c41, 0x385ff046, 0xd4400000,
    ];
    let data = {
        let mut data = vec![0x5au8; 0x200];
        data[0x100..0x108].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        data
    };
    for offset in [0x100usize, 0x101] {
        let outcome = check("store_displacement", WORDS, &data, &|base| {
            let mut state = CpuState::new();
            state.sp = base + DATA_OFF as u64 + 0x400;
            state.x[1] = 0xdead_beef_cafe_f00d;
            state.x[2] = base + (DATA_OFF + offset) as u64;
            state
        });
        assert_eq!(outcome.t1.x[3], 0, "str xzr then ldr must read zero");
        assert_eq!(outcome.t1.x[4], 0);
        assert_eq!(outcome.t1.x[5], 0xdead_beef_cafe_f00d);
    }
}
