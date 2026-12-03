//! Native atomics and barriers (docs/design/PARALLEL-THREADS.md, milestone M1): every LSE
//! read-modify-write, CAS/CASP, the exclusive pairs, `DMB`/`DSB`/`CLREX` and the
//! `store_release_xchg` STLR form, differentially against T0 (registers, flags, memory), plus
//! alignment hand-off and the kill switch.

mod common;

use common::{CODE_OFF, DATA_OFF, check, check_with_config};
use rox_state::CpuState;
use rox_t1::T1Config;

const HLT: u32 = 0xd440_0000;
/// `cmp x9, x10`: sets flags the atomics must preserve.
const CMP_X9_X10: u32 = 0xeb0a_013f;

/// LSE read-modify-write `LD<op>{A}{L}{B,H,} Rs, Rt, [Rn]` (Rt = 31 is the `ST<op>` alias).
fn lse(size_log2: u32, opc: u32, acquire: bool, release: bool, rs: u32, rt: u32, rn: u32) -> u32 {
    (size_log2 << 30)
        | 0x3820_0000
        | (u32::from(acquire) << 23)
        | (u32::from(release) << 22)
        | (rs << 16)
        | (opc << 12)
        | (rn << 5)
        | rt
}

/// `CAS{A}{L}{B,H,} Rs, Rt, [Rn]`.
fn cas(size_log2: u32, acquire: bool, release: bool, rs: u32, rt: u32, rn: u32) -> u32 {
    (size_log2 << 30)
        | 0x08a0_7c00
        | (u32::from(acquire) << 22)
        | (rs << 16)
        | (u32::from(release) << 15)
        | (rn << 5)
        | rt
}

/// `CASP{A}{L} Rs, Rs+1, Rt, Rt+1, [Rn]` (sz = 1: X registers).
fn casp(sz: u32, rs: u32, rt: u32, rn: u32) -> u32 {
    0x0820_7c00 | (sz << 30) | (rs << 16) | (rn << 5) | rt
}

/// `LD{A}XP Rt, Rt2, [Rn]`.
fn ldxp(sz: u32, acquire: bool, rt: u32, rt2: u32, rn: u32) -> u32 {
    0x887f_0000 | (sz << 30) | (u32::from(acquire) << 15) | (rt2 << 10) | (rn << 5) | rt
}

/// `ST{L}XP Ws, Rt, Rt2, [Rn]`.
fn stxp(sz: u32, release: bool, rs: u32, rt: u32, rt2: u32, rn: u32) -> u32 {
    0x8820_0000
        | (sz << 30)
        | (rs << 16)
        | (u32::from(release) << 15)
        | (rt2 << 10)
        | (rn << 5)
        | rt
}

/// Interesting memory/operand pairs: signs, zero, all-ones, equal values.
const VALUES: [(u64, u64); 6] = [
    (0x0000_0000_0000_0005, 0x0000_0000_0000_0003),
    (0x8000_0000_8000_8080, 0x0000_0000_0000_0001),
    (0xffff_ffff_ffff_ffff, 0x7fff_ffff_7fff_7f7f),
    (0x1234_5678_9abc_def0, 0x1234_5678_9abc_def0),
    (0x0000_0000_0000_0000, 0xffff_ffff_ffff_ff80),
    (0x7f7f_7f7f_7f7f_7f7f, 0x8080_8080_8080_8080),
];

fn data_with(value: u64) -> Vec<u8> {
    let mut data = vec![0u8; 0x100];
    data[0x40..0x48].copy_from_slice(&value.to_le_bytes());
    data[0x48..0x50].copy_from_slice(&(!value).rotate_left(13).to_le_bytes());
    data
}

/// x0 points at the 16-byte aligned test word; x1/x2 are operands; x9/x10 set the flags.
fn setup_for(operand: u64, other: u64) -> impl Fn(u64) -> CpuState {
    move |base: u64| {
        let mut state = CpuState::new();
        state.x[0] = base + DATA_OFF as u64 + 0x40;
        state.x[1] = operand;
        state.x[2] = other;
        state.x[3] = 0x5555_aaaa_3333_cccc;
        state.x[4] = operand.rotate_left(7);
        state.x[5] = other.rotate_right(9);
        state.x[6] = 0x0102_0304_0506_0708;
        state.x[7] = 0x1112_1314_1516_1718;
        state.x[9] = operand;
        state.x[10] = other;
        state
    }
}

#[test]
fn every_lse_read_modify_write_matches_t0() {
    for size_log2 in 0..4 {
        for opc in 0..9 {
            for (index, &(memory, operand)) in VALUES.iter().enumerate() {
                let acquire = index & 1 != 0;
                let release = index & 2 != 0;
                // The value-returning form, then the ST alias, then a read-back of both results.
                let words = [
                    CMP_X9_X10,
                    lse(size_log2, opc, acquire, release, 1, 2, 0),
                    lse(size_log2, opc, false, release, 3, 31, 0),
                    lse(size_log2, opc, acquire, false, 2, 4, 0),
                    HLT,
                ];
                check(
                    &format!("lse size={size_log2} opc={opc} case={index}"),
                    &words,
                    &data_with(memory),
                    &setup_for(operand, memory),
                );
            }
        }
    }
}

#[test]
fn cas_matches_t0_on_success_and_failure() {
    for size_log2 in 0..4 {
        for (index, &(memory, operand)) in VALUES.iter().enumerate() {
            // x2 = memory makes the first CAS succeed; x1 = operand makes the second one
            // compare against the new value.
            let words = [
                CMP_X9_X10,
                cas(size_log2, index & 1 != 0, false, 2, 1, 0),
                cas(size_log2, false, index & 2 != 0, 1, 3, 0),
                cas(size_log2, true, true, 31, 4, 0),
                HLT,
            ];
            check(
                &format!("cas size={size_log2} case={index}"),
                &words,
                &data_with(memory),
                &setup_for(operand, memory),
            );
        }
    }
}

#[test]
fn casp_matches_t0_for_both_widths() {
    for sz in 0..2 {
        for (index, &(memory, operand)) in VALUES.iter().enumerate() {
            // casp x2,x3,x4,x5 then casp x6,x7,x2,x3: the first succeeds when x2:x3 holds the
            // memory pair, the second compares against what the first wrote.
            let setup = move |base: u64| {
                let mut state = setup_for(operand, memory)(base);
                if index % 2 == 0 {
                    // Make the first CASP succeed.
                    let hi = (!memory).rotate_left(13);
                    if sz == 1 {
                        state.x[2] = memory;
                        state.x[3] = hi;
                    } else {
                        state.x[2] = memory & 0xffff_ffff;
                        state.x[3] = memory >> 32;
                    }
                }
                state
            };
            let words = [CMP_X9_X10, casp(sz, 2, 4, 0), casp(sz, 6, 2, 0), HLT];
            check(
                &format!("casp sz={sz} case={index}"),
                &words,
                &data_with(memory),
                &setup,
            );
        }
    }
}

#[test]
fn exclusive_pairs_match_t0() {
    for sz in 0..2 {
        for (index, &(memory, operand)) in VALUES.iter().enumerate() {
            // ldaxp x2,x3 ; add x2,x2,#1 ; stlxp w4,x2,x3 (succeeds) ; stxp w5 (monitor gone)
            // ; ldxp x6,x7 ; str x1,[x0] (changes memory unless equal) ; stxp w8,x6,x7
            let add = if sz == 1 { 0x9100_0442 } else { 0x1100_0442 };
            let str_x1 = 0xf900_0001;
            let words = [
                CMP_X9_X10,
                ldxp(sz, true, 2, 3, 0),
                add,
                stxp(sz, true, 4, 2, 3, 0),
                stxp(sz, false, 5, 2, 3, 0),
                ldxp(sz, false, 6, 7, 0),
                str_x1,
                stxp(sz, false, 8, 6, 7, 0),
                HLT,
            ];
            let outcome = check(
                &format!("exclusive pair sz={sz} case={index}"),
                &words,
                &data_with(memory),
                &setup_for(operand, memory),
            );
            assert_eq!(
                outcome.t1.x[4], 0,
                "the first store-exclusive pair succeeds"
            );
            assert_eq!(outcome.t1.x[5], 1, "the monitor was cleared");
        }
    }
}

#[test]
fn barriers_clrex_and_ordered_accesses_match_t0() {
    // cmp ; ldaxr x2,[x0] ; dmb ish ; clrex ; stlxr w4,x2,[x0] (fails: CLREX) ; dmb ishld ;
    // dsb sy ; stlr x1,[x0] ; ldar x3,[x0] ; hlt
    let words = [
        CMP_X9_X10,
        0xc85f_fc02,
        0xd503_3bbf,
        0xd503_3f5f,
        0xc804_fc02,
        0xd503_39bf,
        0xd503_3f9f,
        0xc89f_fc01,
        0xc8df_fc03,
        HLT,
    ];
    for config in [
        T1Config::default(),
        T1Config {
            store_release_xchg: true,
            ..T1Config::default()
        },
    ] {
        let outcome = check_with_config(
            "barriers",
            &words,
            &data_with(0x77),
            &setup_for(0x1234, 0x5678),
            config,
        );
        assert_eq!(outcome.t1.x[4], 1, "CLREX cleared the monitor");
        assert_eq!(outcome.t1.x[3], 0x1234, "LDAR sees the STLR");
        assert!(outcome.stats.blocks <= 1, "one block: nothing left the JIT");
    }
}

#[test]
fn the_kill_switch_still_matches_t0() {
    // With native_atomics off the exclusive single-register path is the old template, and
    // the harness refuses LSE (T1 would split the block); check the exclusives only.
    let words = [CMP_X9_X10, 0xc85f_fc02, 0xc804_fc02, HLT];
    check_with_config(
        "kill switch",
        &words,
        &data_with(0x99),
        &setup_for(1, 2),
        T1Config {
            native_atomics: false,
            ..T1Config::default()
        },
    );
}

#[test]
fn a_misaligned_atomic_hands_the_instruction_to_t0() {
    // mov x5, #9 ; ldadd x1, x2, [x0] ; hlt with x0 misaligned.
    for word in [
        lse(3, 0, false, false, 1, 2, 0),
        cas(3, false, false, 1, 2, 0),
        casp(1, 2, 4, 0),
        stxp(1, false, 4, 2, 3, 0),
    ] {
        let words = [0xd280_0125, word, HLT];
        let mut mem = common::GuestMem::new();
        mem.install_words(CODE_OFF, &words);
        let mut state = CpuState::new();
        state.pc = mem.addr(CODE_OFF);
        state.x[0] = mem.addr(DATA_OFF) + 4;
        // A valid monitor, so the STXP reaches its alignment check's address.
        state.exclusive_valid = true;
        state.exclusive_addr = state.x[0];
        state.exclusive_size = 16;
        let mut cache = common::new_cache();
        let mut jit = rox_t1::T1::new(T1Config::default());
        let block = jit
            .compile(
                &mut cache,
                &state,
                &mem,
                state.pc,
                rox_a64::Persona::baseline(),
            )
            .expect("the block compiles");
        let pc = mem.addr(CODE_OFF + 4);
        match jit.run_block_with_mem(&block, &mut state, &mut mem) {
            Err(rox_t1::T1Error::HelperFault { pc: at, .. }) => assert_eq!(at, pc, "{word:#x}"),
            other => panic!("{word:#x}: expected a helper fault at {pc:#x}, got {other:x?}"),
        }
        assert_eq!(state.x[5], 9, "the instruction before the fault retired");
    }
}

/// The lazy release barrier (`T1Config::lazy_release`, docs/design/PARALLEL-THREADS.md
/// section 25) against T0: registers, flags and memory match for every shape, and
/// `CpuState::rel_pending` ends in the state the protocol says.
#[test]
fn the_lazy_release_barrier_matches_t0() {
    const STLR: u32 = 0xc89f_fc01; // stlr x1, [x0]
    const LDAR: u32 = 0xc8df_fc03; // ldar x3, [x0]
    const LDAPR: u32 = 0xf8bf_c003; // ldapr x3, [x0]
    const STLUR: u32 = 0xd900_0001; // stlur x1, [x0]
    const STR: u32 = 0xf900_0001; // str x1, [x0]
    const B_SKIP: u32 = 0x1400_0002; // b .+8
    const NOP: u32 = 0xd503_201f;
    const CSET: u32 = 0x9a9f_17e6; // cset x6, eq (reads the flags the barrier must keep)
    let lazy = T1Config {
        lazy_release: true,
        ..T1Config::default()
    };
    // (label, program, mark before, mark after in T1)
    let cases: &[(&str, &[u32], bool, bool)] = &[
        // A store-release alone stays a plain store and leaves the mark.
        ("stlr", &[CMP_X9_X10, STLR, CSET, HLT], false, true),
        ("stlur", &[CMP_X9_X10, STLUR, CSET, HLT], false, true),
        (
            "stlr twice",
            &[CMP_X9_X10, STLR, STLUR, CSET, HLT],
            false,
            true,
        ),
        // Store then load in one block: the store is the fence, nothing is left pending.
        (
            "stlr ldar",
            &[CMP_X9_X10, STLR, LDAR, CSET, HLT],
            false,
            false,
        ),
        (
            "stlr str ldar",
            &[CMP_X9_X10, STLR, STR, LDAR, CSET, HLT],
            false,
            false,
        ),
        // An earlier store of the block marked; the fenced one clears.
        (
            "stlr stlr ldar",
            &[CMP_X9_X10, STLUR, STLR, LDAR, CSET, HLT],
            false,
            false,
        ),
        (
            "stlr ldar ldar",
            &[CMP_X9_X10, STLR, LDAR, LDAR, CSET, HLT],
            false,
            false,
        ),
        // A mark from an earlier block survives a fenced store that does not know about it,
        // and the load right after drains it.
        (
            "marked stlr ldar",
            &[CMP_X9_X10, STLR, LDAR, CSET, HLT],
            true,
            false,
        ),
        // The load in another block: the mark crosses the branch and the load drains it.
        (
            "stlr b ldar",
            &[CMP_X9_X10, STLR, B_SKIP, NOP, LDAR, CSET, HLT],
            false,
            false,
        ),
        // A load-acquire drains a mark it finds, and only an RCsc one does.
        ("marked ldar", &[CMP_X9_X10, LDAR, CSET, HLT], true, false),
        ("clear ldar", &[CMP_X9_X10, LDAR, CSET, HLT], false, false),
        ("marked ldapr", &[CMP_X9_X10, LDAPR, CSET, HLT], true, true),
        (
            "ldar stlr",
            &[CMP_X9_X10, LDAR, STLR, CSET, HLT],
            true,
            true,
        ),
    ];
    for &(label, words, before, after) in cases {
        for chain in [true, false] {
            let setup = setup_for(0x1234_5678_9abc_def0, 0x1234_5678_9abc_def0);
            let outcome = check_with_config(
                label,
                words,
                &data_with(0x77),
                &move |base| {
                    let mut state = setup(base);
                    state.rel_pending = before;
                    state
                },
                T1Config { chain, ..lazy },
            );
            assert_eq!(
                outcome.t1.rel_pending, after,
                "{label} chain={chain}: T1 mark"
            );
            assert_eq!(outcome.t1.x[6], 1, "{label}: the flags survived");
            if words.contains(&LDAR) {
                // T0 fences its own store-release at once and drains a mark it is handed.
                assert!(!outcome.t0.rel_pending, "{label}: T0 mark");
            }
        }
    }
    // Every width, with the flags live across the pair.
    for size in 0..4u32 {
        let stlr = 0x089f_fc01 | size << 30;
        let ldar = 0x08df_fc03 | size << 30;
        for words in [
            &[CMP_X9_X10, stlr, ldar, CSET, HLT][..],
            &[CMP_X9_X10, stlr, B_SKIP, NOP, ldar, CSET, HLT][..],
        ] {
            let outcome = check_with_config(
                "widths",
                words,
                &data_with(0x7766_5544_3322_1100),
                &setup_for(0xa1b2_c3d4_e5f6_0718, 3),
                lazy,
            );
            let mask = u64::MAX >> (64 - (8 << size));
            assert_eq!(outcome.t1.x[3], 0xa1b2_c3d4_e5f6_0718 & mask, "size {size}");
            assert!(!outcome.t1.rel_pending, "size {size}");
        }
    }
}

fn run_strict(words: &[u32]) {
    common::run_with_config(
        words,
        &data_with(0x99),
        &setup_for(1, 2),
        T1Config {
            strict_exclusive: true,
            ..T1Config::default()
        },
    );
}

/// `T1Config::strict_exclusive` compiles no exclusive and no LSE atomic: the translator
/// refuses them, so the dispatcher runs each one in T0 (under the reservation-granule
/// monitor). The harness has no T0 fallback and reports the refusal.
#[test]
#[should_panic(expected = "unsupported load/store exclusive")]
fn strict_exclusives_refuse_ldxr() {
    // ldxr x2,[x0] ; stxr w4,x2,[x0] ; hlt
    run_strict(&[0xc85f_7c02, 0xc804_7c02, HLT]);
}

#[test]
#[should_panic(expected = "unsupported LSE atomic")]
fn strict_exclusives_refuse_lse() {
    // ldaddal x1, x2, [x0] ; hlt
    run_strict(&[0xf8e1_0002, HLT]);
}
