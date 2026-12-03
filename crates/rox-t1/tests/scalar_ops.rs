//! Scalar templates added for the benchmark suite: SDIV/UDIV and `MRS TPIDR_EL0`.
//!
//! Every program runs on T0 and T1 and is compared field for field (NZCV included). The
//! division operands cover the two cases x86 traps on (a zero divisor and `INT_MIN / -1`),
//! negative operands, and both widths.

mod common;

use rox_state::CpuState;

/// udiv x0, x1, x2 ; sdiv x3, x1, x2 ; udiv w4, w1, w2 ; sdiv w5, w1, w2 ; hlt
const DIVS: &[u32] = &[0x9ac20820, 0x9ac20c23, 0x1ac20824, 0x1ac20c25, 0xd4400000];

/// cmp x1, x2 ; udiv x0, x1, x2 ; cset w6, lo ; hlt -- the division clobbers EFLAGS while the
/// compare's flags are still live.
const DIV_FLAGS: &[u32] = &[0xeb02003f, 0x9ac20820, 0x1a9f27e6, 0xd4400000];

/// mrs x3, tpidr_el0 ; mrs x19, tpidr_el0 ; add x4, x3, #8 ; hlt
const TPIDR: &[u32] = &[0xd53bd043, 0xd53bd053, 0x91002064, 0xd4400000];

#[test]
fn division_matches_t0_including_the_trapping_cases() {
    let values: [u64; 9] = [
        0,
        1,
        7,
        u64::MAX,
        i64::MIN as u64,
        0x8000_0000,
        0xffff_ffff,
        0x1234_5678_9abc_def0,
        (-5i64) as u64,
    ];
    for &a in &values {
        for &b in &values {
            let setup = |_| {
                let mut state = CpuState::new();
                state.x[1] = a;
                state.x[2] = b;
                state
            };
            common::check(&format!("div {a:#x} / {b:#x}"), DIVS, &[], &setup);
            common::check(
                &format!("div flags {a:#x} / {b:#x}"),
                DIV_FLAGS,
                &[],
                &setup,
            );
        }
    }
}

#[test]
fn mrs_tpidr_el0_reads_the_thread_pointer() {
    let setup = |_| {
        let mut state = CpuState::new();
        state.tpidr_el0 = 0x7fff_1234_5000;
        state
    };
    let outcome = common::check("mrs tpidr_el0", TPIDR, &[], &setup);
    assert_eq!(outcome.t1.x[3], 0x7fff_1234_5000);
    assert_eq!(outcome.t1.x[19], 0x7fff_1234_5000);
}

/// rbit x1, x0 ; clz x1, x1 ; rbit w2, w0 ; clz w2, w2 ; rev x3, x0 ; rev x3, x3 ; rev w4, w0
/// mov x5, #0x0101010101010101 ; mov w6, #0xff00ff00 ; adr x9, . ; add x7, x9, w0, sxtb #2
/// hlt -- the fused trailing-zero count (both widths, including a zero input), in-place
/// `bswap`, ORR-immediate constant moves, and an `adr` constant fed straight to its user.
const SHAPES: &[u32] = &[
    0xdac00001, 0xdac01021, 0x5ac00002, 0x5ac01042, 0xdac00c03, 0xdac00c63, 0x5ac00804, 0xb200c3e5,
    0x32089fe6, 0x10000009, 0x8b208927, 0xd4400000,
];

/// cmp x0, #5 ; rev x3, x0 ; mov x5, #0x0101010101010101 ; cset w8, lo ; hlt -- the flag-free
/// shapes sit between a compare and its reader without a flag save.
const SHAPES_FLAGS: &[u32] = &[0xf100141f, 0xdac00c03, 0xb200c3e5, 0x1a9f27e8, 0xd4400000];

/// ror x10, x0, #11 ; ror w11, w0, #6 ; extr w12, w0, w0, #0 ; mov x13, x0 ; ror x13, x13, #63
/// ror w0, w0, #25 ; hlt -- EXTR with equal sources as one `ror`, in place and into homes.
const RORS: &[u32] = &[
    0x93c02c0a, 0x1380180b, 0x1380000c, 0xaa0003ed, 0x93cdfdad, 0x13806400, 0xd4400000,
];

#[test]
fn ctz_rev_and_constant_shapes_match_t0() {
    for value in [
        0u64,
        1,
        0x80,
        0x8000_0000,
        0x1_0000_0000,
        0x8000_0000_0000_0000,
        0x1234_5678_9abc_def0,
        0xffff_ffff_ffff_ff7f,
    ] {
        let setup = |_| {
            let mut state = CpuState::new();
            state.x[0] = value;
            state
        };
        common::check(&format!("shapes {value:#x}"), SHAPES, &[], &setup);
        common::check(
            &format!("shapes flags {value:#x}"),
            SHAPES_FLAGS,
            &[],
            &setup,
        );
        common::check(&format!("rors {value:#x}"), RORS, &[], &setup);
    }
}

/// ldxr x2, [x0] ; add x2, x2, #1 ; stxr w3, x2, [x0] ; stxr w4, x2, [x0] ; ldaxrb w5, [x1]
/// add w5, w5, #7 ; stlxrb w6, w5, [x1] ; ldxrh w7, [x1] ; stxrh w8, w7, [x0] ; ldxr w9, [x1]
/// mov w10, #0x55 ; strb w10, [x1] ; stxr w11, w9, [x1] ; ldaxr x12, [x0] ; stlxr w13, x12, [x0]
/// mrs x14, dczid_el0 ; dc zva, x0 ; ldr x15, [x0, #8] ; hlt
///
/// Exclusive success, a second store after the monitor cleared, a byte pair, a store to
/// another address, a store after the memory changed, the acquire/release forms, then the
/// DC ZVA block size and the zeroing itself.
const EXCLUSIVES: &[u32] = &[
    0xc85f7c02, 0x91000442, 0xc8037c02, 0xc8047c02, 0x085ffc25, 0x11001ca5, 0x0806fc25, 0x485f7c27,
    0x48087c07, 0x885f7c29, 0x52800aaa, 0x3900002a, 0x880b7c29, 0xc85ffc0c, 0xc80dfc0c, 0xd53b00ee,
    0xd50b7420, 0xf940040f, 0xd4400000,
];

#[test]
fn exclusives_and_dc_zva_match_t0() {
    let mut data = vec![0u8; 0x200];
    for (i, byte) in data.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(29) ^ 0x3c;
    }
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = base + common::DATA_OFF as u64 + 0x40;
        state.x[1] = base + common::DATA_OFF as u64 + 0x100;
        state
    };
    let outcome = common::check("exclusives", EXCLUSIVES, &data, &setup);
    assert_eq!(outcome.t1.x[3], 0, "the first store-exclusive succeeds");
    assert_eq!(
        outcome.t1.x[4], 1,
        "the monitor is cleared by the first store"
    );
    assert_eq!(outcome.t1.x[14], 4, "64-byte DC ZVA blocks");
}

#[test]
fn a_misaligned_exclusive_hands_the_instruction_to_t0() {
    // mov x5, #9 ; ldxr x2, [x0] ; hlt -- the load is misaligned, so the block must stop at it
    // (with x5 already written) and report it as a helper fault for T0 to execute.
    const WORDS: &[u32] = &[0xd2800125, 0xc85f7c02, 0xd4400000];
    let mut mem = common::GuestMem::new();
    mem.install_words(common::CODE_OFF, WORDS);
    let mut state = CpuState::new();
    state.pc = mem.addr(common::CODE_OFF);
    state.x[0] = mem.addr(common::DATA_OFF) + 4;
    let mut cache = common::new_cache();
    let mut jit = rox_t1::T1::new(rox_t1::T1Config::default());
    let block = jit
        .compile(
            &mut cache,
            &state,
            &mem,
            state.pc,
            rox_a64::Persona::baseline(),
        )
        .expect("the block compiles");
    let ldxr_pc = mem.addr(common::CODE_OFF + 4);
    match jit.run_block_with_mem(&block, &mut state, &mut mem) {
        Err(rox_t1::T1Error::HelperFault { pc, .. }) => assert_eq!(pc, ldxr_pc),
        other => panic!("expected a helper fault at the LDXR ({ldxr_pc:#x}), got {other:x?}"),
    }
    assert_eq!(state.x[5], 9, "the instruction before the fault retired");
    assert_eq!(state.x[2], 0, "the faulting load did not retire");
}

/// The C `%` shape at both widths and signednesses, with the MSUB's multiplicands in both
/// orders: `div q, a, d; msub r, q, d, a`. T1 takes the remainder `div` leaves in RDX, so the
/// zero-divisor (r = a) and `INT_MIN / -1` (r = 0) guard paths must leave it there too.
///
/// udiv x0, x1, x2 ; msub x3, x0, x2, x1 ; sdiv x4, x1, x2 ; msub x5, x2, x4, x1
/// udiv w6, w1, w2 ; msub w7, w6, w2, w1 ; sdiv w8, w1, w2 ; msub w9, w8, w2, w1 ; hlt
const DIV_REM: &[u32] = &[
    0x9ac20820, 0x9b028403, 0x9ac20c24, 0x9b048445, 0x1ac20826, 0x1b0284c7, 0x1ac20c28, 0x1b028509,
    0xd4400000,
];

/// Euclid's step, as GCC emits `x % y` in a loop: the MSUB waits across two plain ALU
/// instructions, and the loop exit is a CCMP after the remainder test.
///
/// mov x1, x10 ; mov x2, x11 ; mov w3, #0
/// 1: udiv x13, x1, x2 ; mov x4, x2 ; add w3, w3, #1 ; msub x2, x13, x2, x1 ; mov x1, x4
///    cmp x2, #0 ; ccmp w3, #4, #4, ne ; b.ne 1b
/// hlt
const EUCLID: &[u32] = &[
    0xaa0a03e1, 0xaa0b03e2, 0x52800003, 0x9ac2082d, 0xaa0203e4, 0x11000463, 0x9b0285a2, 0xaa0403e1,
    0xf100005f, 0x7a441864, 0x54ffff21, 0xd4400000,
];

/// An instruction between the division and the MSUB rewrites the dividend, so the MSUB is
/// not the remainder any more and must be computed from the new value.
///
/// udiv x0, x1, x2 ; add x1, x1, #3 ; msub x3, x0, x2, x1 ; hlt
const DIV_REM_CLOBBERED: &[u32] = &[0x9ac20820, 0x91000c21, 0x9b028403, 0xd4400000];

/// TST flags live across a division and its remainder, read by CNEG afterwards.
///
/// tst x1, #0x10000 ; sdiv x4, x1, x2 ; msub x5, x4, x2, x1 ; cneg x6, x2, ne ; hlt
const DIV_REM_FLAGS: &[u32] = &[0xf270003f, 0x9ac20c24, 0x9b028485, 0xda820446, 0xd4400000];

#[test]
fn division_remainder_fusion_matches_t0() {
    let values: [u64; 10] = [
        0,
        1,
        7,
        u64::MAX,
        i64::MIN as u64,
        0x8000_0000,
        0xffff_ffff,
        0x1234_5678_9abc_def0,
        (-5i64) as u64,
        0x1_0001_0000,
    ];
    for &a in &values {
        for &b in &values {
            let setup = |_| {
                let mut state = CpuState::new();
                state.x[1] = a;
                state.x[2] = b;
                state.x[10] = a;
                state.x[11] = b;
                state
            };
            for (name, words) in [
                ("rem", DIV_REM),
                ("euclid", EUCLID),
                ("rem clobbered", DIV_REM_CLOBBERED),
                ("rem flags", DIV_REM_FLAGS),
            ] {
                common::check(&format!("{name} {a:#x} / {b:#x}"), words, &[], &setup);
            }
        }
    }
}
