//! Load/store coverage: widths, sign extension, pre/post-index writeback, pairs and unaligned
//! accesses, all compared against T0 including the final memory image.

mod common;

use common::{DATA_OFF, check};
use rox_state::CpuState;

/// Data area contents: a recognisable pattern with a negative word at +4.
fn data() -> Vec<u8> {
    let mut data = vec![0x5au8; 0x200];
    data[4..8].copy_from_slice(&0x8000_0001u32.to_le_bytes());
    // The wide-access tests put x2 at DATA_OFF + 0x100, so seed a negative word there too.
    data[0x104..0x108].copy_from_slice(&0x8000_0001u32.to_le_bytes());
    data
}

fn with_x2(base: u64, offset: usize, regs: &[(usize, u64)]) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state.x[2] = base + (DATA_OFF + offset) as u64;
    for &(reg, value) in regs {
        state.x[reg] = value;
    }
    state
}

#[test]
fn load_store_64() {
    // str x1,[x2] ; ldr x3,[x2] ; str x4,[x2,#8] ; ldr x5,[x2,#8] ; hlt
    const WORDS: &[u32] = &[0xf9000041, 0xf9400043, 0xf9000444, 0xf9400445, 0xd4400000];
    for &(a, b) in &[
        (0u64, u64::MAX),
        (0x1234_5678_9abc_def0, 0x8000_0000_0000_0001),
    ] {
        check("ldr_str_64", WORDS, &data(), &|base| {
            with_x2(base, 0x100, &[(1, a), (4, b)])
        });
    }
}

#[test]
fn load_store_64_unaligned() {
    // Same program, but the base points one byte into the data area: unaligned accesses are
    // architecturally allowed and must not be split or reordered.
    const WORDS: &[u32] = &[0xf9000041, 0xf9400043, 0xf9000444, 0xf9400445, 0xd4400000];
    check("ldr_str_unaligned", WORDS, &data(), &|base| {
        with_x2(
            base,
            0x101,
            &[(1, 0x0102_0304_0506_0708), (4, 0xf0e0_d0c0_b0a0_9080)],
        )
    });
}

#[test]
fn narrow_widths_and_sign_extension() {
    // str w1,[x2] ; ldrb w3,[x2] ; strb w4,[x2,#1] ; ldrh w5,[x2,#2] ; strh w6,[x2,#2]
    // ldrsw x7,[x2,#4] ; strb w1,[x2,#3] ; ldr w8,[x2] ; ldrb w9,[x2,#3]
    // ldrh w10,[x2,#2] ; hlt
    const WORDS: &[u32] = &[
        0xb9000041, 0x39400043, 0x39000444, 0x79400445, 0x79000446, 0xb9800447, 0x39000c41,
        0xb9400048, 0x39400c49, 0x7940044a, 0xd4400000,
    ];
    let outcome = check("narrow", WORDS, &data(), &|base| {
        with_x2(
            base,
            0x100,
            &[
                (1, 0x1122_3344_5566_7788),
                (4, 0x99aa_bbcc),
                (6, 0xddee_ff00),
            ],
        )
    });
    // Sign extension of the pre-seeded 0x8000_0001 word.
    assert_eq!(outcome.t0.x[7], 0xffff_ffff_8000_0001);
    assert_eq!(outcome.t1.x[3], 0x88, "ldrb must zero-extend");
    assert_eq!(outcome.t1.x[9], 0x88);
    assert_eq!(outcome.t1.x[10], 0x8800);
}

#[test]
fn sign_extending_byte_and_half_loads() {
    // ldrb w0,[x2] ; ldrsb x1,[x2] ; ldrsb w3,[x2] ; ldrh w4,[x2] ; ldrsh x5,[x2]
    // ldrsh w6,[x2] ; ldrsw x7,[x2] ; hlt   -- x2 stays the base register throughout.
    let words = assemble(&[
        (0x39400040u32, "ldrb w0,[x2]"),
        (0x39800041, "ldrsb x1,[x2]"),
        (0x39c00043, "ldrsb w3,[x2]"),
        (0x79400044, "ldrh w4,[x2]"),
        (0x79800045, "ldrsh x5,[x2]"),
        (0x79c00046, "ldrsh w6,[x2]"),
        (0xb9800447, "ldrsw x7,[x2,#4]"),
        (0xd4400000, "hlt"),
    ]);
    let mut data = vec![0u8; 8];
    // Halfword 0x8001 with a negative low byte (0x81), so every signed form has a sign to
    // extend and every unsigned form has high bits to clear.
    data[0] = 0x81;
    data[1] = 0x80;
    data[4..8].copy_from_slice(&0x8000_0001u32.to_le_bytes());
    let outcome = check("sign_extend", &words, &data, &|base| with_x2(base, 0, &[]));
    assert_eq!(outcome.t1.x[0], 0x81);
    assert_eq!(outcome.t1.x[1], 0xffff_ffff_ffff_ff81);
    assert_eq!(outcome.t1.x[3], 0xffff_ff81);
    assert_eq!(outcome.t1.x[4], 0x8081);
    assert_eq!(outcome.t1.x[5], 0xffff_ffff_ffff_8081);
    assert_eq!(outcome.t1.x[6], 0xffff_8081);
    assert_eq!(outcome.t1.x[7], 0xffff_ffff_8000_0001);
}

#[test]
fn pre_and_post_index() {
    // ldr x1,[x2,#8]! ; str x1,[x2],#-8 ; ldr w3,[x4],#4 ; str w3,[x4,#-4]!
    // ldrb w5,[x6,#1]! ; hlt
    const WORDS: &[u32] = &[
        0xf8408c41, 0xf81f8441, 0xb8404483, 0xb81fcc83, 0x38401cc5, 0xd4400000,
    ];
    check("pre_post_index", WORDS, &data(), &|base| {
        with_x2(
            base,
            0x100,
            &[
                (1, 0xdead_beef_0bad_f00d),
                (4, base + (DATA_OFF + 0x140) as u64),
                (6, base + (DATA_OFF + 0x180) as u64),
            ],
        )
    });
}

#[test]
fn pairs() {
    // stp x1,x2,[x3] ; ldp x4,x5,[x3] ; stp x6,x7,[x3,#16] ; ldp x8,x9,[x3,#16]
    // stp w10,w11,[x3,#32] ; ldp w12,w13,[x3,#32] ; hlt
    const WORDS: &[u32] = &[
        0xa9000861, 0xa9401464, 0xa9011c66, 0xa9412468, 0x29042c6a, 0x2944346c, 0xd4400000,
    ];
    check("pairs", WORDS, &data(), &|base| {
        let mut state = with_x2(base, 0x100, &[]);
        for (index, reg) in (1..=13usize).enumerate() {
            if reg == 2 || reg == 3 {
                continue;
            }
            state.x[reg] = 0x1111_0000_0000_0000u64.wrapping_mul(index as u64 + 1);
        }
        state.x[3] = base + (DATA_OFF + 0x100) as u64;
        state
    });
}

#[test]
fn pair_writeback() {
    // ldp x1,x2,[x3],#16 ; stp x1,x2,[x3,#-16]! ; hlt
    const WORDS: &[u32] = &[0xa8c10861, 0xa9bf0861, 0xd4400000];
    check("pair_writeback", WORDS, &data(), &|base| {
        let mut state = with_x2(base, 0, &[]);
        state.x[3] = base + (DATA_OFF + 0x180) as u64;
        state
    });
}

#[test]
fn pair_with_zero_registers() {
    // stp xzr,x1,[x2,#8] ; ldp xzr,x1,[x2] ; hlt
    const WORDS: &[u32] = &[0xa900845f, 0xa940045f, 0xd4400000];
    check("pair_zr", WORDS, &data(), &|base| {
        with_x2(base, 0x100, &[(1, 7)])
    });
}

#[test]
fn store_zero_register() {
    // strb wzr,[x5] ; hlt  -- Rt = 31 stores a zero byte and reads no register.
    const WORDS: &[u32] = &[0x390000bf, 0xd4400000];
    check("store_zr", WORDS, &data(), &|base| {
        let mut state = with_x2(base, 0, &[]);
        state.x[5] = base + (DATA_OFF + 0x20) as u64;
        state
    });
}

#[test]
fn stack_pointer_relative() {
    // mov x1,sp ; add x2,sp,#8 ; str x3,[sp,#8] ; ldr x4,[sp] ; ldr x5,[sp,#8]! ; hlt
    const WORDS: &[u32] = &[
        0x910003e1, 0x910023e2, 0xf90007e3, 0xf94003e4, 0xf8408fe5, 0xd4400000,
    ];
    check("sp_relative", WORDS, &data(), &|base| {
        let mut state = CpuState::new();
        state.sp = base + (DATA_OFF + 0x200) as u64;
        state.x[3] = 0xcafe_f00d_dead_beef;
        state
    });
}

/// Turn (encoding, mnemonic) pairs into words, keeping the mnemonic as documentation.
fn assemble(items: &[(u32, &str)]) -> Vec<u32> {
    items.iter().map(|&(word, _)| word).collect()
}
