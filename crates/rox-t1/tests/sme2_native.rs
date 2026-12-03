//! Native T1 SME2 permute, rounding-shift and select templates.
//!
//! Every case runs the same one-instruction program on T0 (the reference interpreter), on T1
//! with the native template and on T1 with [T1Config::native_sve] off (the single-instruction
//! helper), and compares the complete architectural state. The counters prove which path was
//! taken: a native run reports one native site and no helper site, the helper run the reverse.
//!
//! The sweeps cover every shape of the three families at SVL 128, 256 and 512: both permute
//! classes and the 8/16/32/64-bit and 128-bit element forms, all three saturating rounding
//! shift classes in their two-register, four-register and interleaved forms, and the SEL
//! two- and four-register groups under the whole predicate-as-counter edge set.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::{Persona, Sme2PermuteOp, Sme2RshrOp, SveSize};
use rox_interp::Trap;
use rox_state::{CpuState, PReg, SVCR_SM, ZReg};
use rox_t1::{T1, T1Config, T1Error, TranslatedBlock};

/// SME2 needs the maximum persona for decoding.
const PERSONA: Persona = Persona::MAX;
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;
/// The streaming vector lengths the implementation supports.
const VLS: [u32; 3] = [128, 256, 512];

// ---------------------------------------------------------------------------
// Instruction words
// ---------------------------------------------------------------------------

/// SEL {Zd...}, PN8+pn, {Zn...}, {Zm...}.
fn sel_word(size: SveSize, pn: u32, nreg4: bool, zd: u32, zn: u32, zm: u32) -> u32 {
    let mut word = 0xC120_0000 | (size.log2_bytes() << 22) | 0x8000 | (pn << 10);
    if nreg4 {
        word |= (1 << 16) | ((zm / 4) << 18) | ((zn / 4) << 7) | ((zd / 4) << 2);
    } else {
        word |= ((zm / 2) << 17) | ((zn / 2) << 6) | ((zd / 2) << 1);
    }
    word
}

/// ZIP/UZP in the two-register class.
fn permute2_word(op: Sme2PermuteOp, size: SveSize, quad: bool, zd: u32, zn: u32, zm: u32) -> u32 {
    let uzp = u32::from(op == Sme2PermuteOp::Uzp);
    0xC120_0000
        | (size.log2_bytes() << 22)
        | (zm << 16)
        | (0b11010 << 11)
        | (u32::from(quad) << 10)
        | (zn << 5)
        | ((zd / 2) << 1)
        | uzp
}

/// ZIP/UZP in the four-register class.
fn permute4_word(op: Sme2PermuteOp, size: SveSize, quad: bool, zd: u32, zn: u32) -> u32 {
    let uzp = u32::from(op == Sme2PermuteOp::Uzp);
    0xC120_0000
        | (size.log2_bytes() << 22)
        | (1 << 20)
        | (0b011 << 17)
        | (u32::from(quad) << 16)
        | (0b111000 << 10)
        | ((zn / 4) << 7)
        | ((zd / 4) << 2)
        | (uzp << 1)
}

fn rshr_op_bits(op: Sme2RshrOp) -> (u32, u32) {
    match op {
        Sme2RshrOp::Sq => (0, 0),
        Sme2RshrOp::SqU => (1, 0),
        Sme2RshrOp::Uq => (0, 1),
    }
}

/// The two-register .S-to-.H class.
fn rshr2_word(op: Sme2RshrOp, shift: u32, zd: u32, zn: u32) -> u32 {
    let (squ, uq) = rshr_op_bits(op);
    0xC120_0000
        | (0b11 << 22)
        | (0b110101 << 10)
        | ((16 - shift) << 16)
        | (squ << 20)
        | (uq << 5)
        | ((zn / 2) << 6)
        | zd
}

/// The four-register and interleaved classes: .S-to-.B and .D-to-.H.
fn rshr4_word(
    op: Sme2RshrOp,
    src: SveSize,
    interleaved: bool,
    shift: u32,
    zd: u32,
    zn: u32,
) -> u32 {
    let (squ, uq) = rshr_op_bits(op);
    let (tsize, imm5) = if src == SveSize::D {
        if shift > 32 {
            (2, 64 - shift)
        } else {
            (3, 32 - shift)
        }
    } else {
        (1, 32 - shift)
    };
    0xC120_0000
        | (tsize << 22)
        | (0b11011 << 11)
        | (imm5 << 16)
        | (squ << 6)
        | (uq << 5)
        | (u32::from(interleaved) << 10)
        | ((zn / 4) << 7)
        | zd
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Outcome {
    state: CpuState,
    native: u64,
    helpers: u64,
    fallbacks: u64,
}

fn pattern_z(reg: usize) -> ZReg {
    let mut bytes = [0u8; Z_BYTES];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = (index as u8)
            .wrapping_mul(37)
            .wrapping_add(reg as u8)
            .wrapping_add(11);
    }
    ZReg::from_bytes(&bytes)
}

fn pattern_p(reg: usize) -> PReg {
    PReg::from_words([
        0xA5A5_5A5A_3C3C_C3C3 ^ (reg as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        0x0F0F_F0F0_1234_5678 ^ (reg as u64),
        0xFFFF_0000_AAAA_5555,
        0x8000_0001_0000_0002,
    ])
}

/// A streaming state at the requested SVL with distinct Z and P patterns everywhere.
fn seed(vl: u32) -> CpuState {
    let mut state = CpuState::new();
    state.svcr = SVCR_SM;
    state.set_svl_bits(vl).expect("supported SVL");
    // ZCR_EL1 differs from the SVL so a template reading it would produce a different shape.
    state.zcr_el1 = 15;
    for reg in 0..32 {
        state.z[reg] = pattern_z(reg);
    }
    for reg in 0..16 {
        state.p[reg] = pattern_p(reg);
    }
    state.ffr = pattern_p(16);
    for reg in 0..31 {
        state.x[reg] = 0x0102_0304_0506_0708u64
            .wrapping_mul(reg as u64 + 1)
            .wrapping_add(0x11);
    }
    state.sp = 0x7000;
    state
}

fn run_t0(words: &[u32], setup: &dyn Fn(u64) -> CpuState) -> CpuState {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut steps = 0;
    loop {
        match rox_interp::step_with(&mut state, &mut mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 1_000_000, "T0 did not stop");
    }
    // Each run has its own memory, so compare the PC relative to it: two runs only share a
    // base when the allocator happens to reuse the block, which parallel tests break.
    state.pc = state.pc.wrapping_sub(mem.base());
    state
}

fn run_t1(words: &[u32], setup: &dyn Fn(u64) -> CpuState, config: T1Config) -> Outcome {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut compiled = 0usize;
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, PERSONA)
                    .unwrap_or_else(|error| panic!("T1 refused a block at {pc:#x}: {error}"));
                compiled += 1;
                assert!(compiled < 10_000, "T1 did not stop");
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .unwrap_or_else(|error| panic!("block at {pc:#x} failed: {error}"));
        if !exit.is_continue() {
            break;
        }
    }
    let stats = jit.stats();
    state.pc = state.pc.wrapping_sub(mem.base());
    Outcome {
        state,
        native: stats.native_sve_sites,
        helpers: stats.helper_sites,
        fallbacks: stats.native_sve_fallbacks,
    }
}

fn assert_same(label: &str, t0: &CpuState, t1: &CpuState) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t1.x[reg], "{label}: x{reg}");
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp");
    assert_eq!(t0.pc, t1.pc, "{label}: pc");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv");
    assert_eq!(t0.fpcr, t1.fpcr, "{label}: fpcr");
    assert_eq!(t0.fpsr, t1.fpsr, "{label}: fpsr");
    assert_eq!(t0.z, t1.z, "{label}: z registers");
    for reg in 0..32 {
        assert_eq!(
            t0.v[reg], t1.v[reg],
            "{label}: v{reg} (a Z write must refresh the low V view)"
        );
    }
    assert_eq!(t0.p, t1.p, "{label}: p registers");
    assert_eq!(t0.ffr, t1.ffr, "{label}: ffr");
    assert_eq!(t0.zcr_el1, t1.zcr_el1, "{label}: zcr_el1");
    assert_eq!(t0.svcr, t1.svcr, "{label}: svcr");
    assert_eq!(t0.za, t1.za, "{label}: ZA");
    assert_eq!(t0.smcr_el1, t1.smcr_el1, "{label}: smcr_el1");
    assert_eq!(t0.smcr_el3, t1.smcr_el3, "{label}: smcr_el3");
}

fn native_config() -> T1Config {
    T1Config {
        helper_memory: true,
        ..T1Config::default()
    }
}

fn helper_config() -> T1Config {
    T1Config {
        native_sve: false,
        helper_memory: true,
        ..T1Config::default()
    }
}

/// Run T0, the native template and the helper fallback, and compare all three.
fn check(label: &str, words: &[u32], state: CpuState) {
    let setup = |_base: u64| state;
    let covered = words.iter().take_while(|word| **word != SVC).count() as u64;
    let t0 = run_t0(words, &setup);
    let native = run_t1(words, &setup, native_config());
    assert_same(label, &t0, &native.state);
    assert_eq!(
        native.native, covered,
        "{label}: every instruction is native"
    );
    assert_eq!(native.helpers, 0, "{label}: no helper site");
    // The cold helper copy is part of every needs-helper template, so one fallback site is
    // emitted whether or not it executes; the state comparison proves the fast path produced
    // the architectural result.
    assert_eq!(
        native.fallbacks, covered,
        "{label}: one cold fallback site each"
    );
    let helper = run_t1(words, &setup, helper_config());
    assert_same(&format!("{label} helper"), &t0, &helper.state);
    assert_eq!(helper.native, 0, "{label} helper: no native site");
    assert_eq!(
        helper.helpers, covered,
        "{label} helper: one helper site each"
    );
}

fn run_t1_error(
    words: &[u32],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> (T1Error, rox_t1::T1Stats) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the block must translate");
    let error = jit
        .run_block_with_mem(&block, &mut state, &mut mem)
        .expect_err("the trap must reach the caller");
    (error, jit.stats())
}

fn t0_trap(words: &[u32], state: CpuState) -> Trap {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state;
    state.pc = mem.addr(CODE_OFF);
    rox_interp::step_with(&mut state, &mut mem, &PERSONA).expect_err("T0 must trap")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn permute_two_register_matches_t0_at_every_shape() {
    for vl in VLS {
        for op in [Sme2PermuteOp::Zip, Sme2PermuteOp::Uzp] {
            for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
                for quad in [false, true] {
                    if quad && size != SveSize::B {
                        continue;
                    }
                    let esize = if quad { 128 } else { size.bits() };
                    if vl < 2 * esize {
                        continue;
                    }
                    let label = format!("permute2 {op:?} {size:?} quad={quad} vl{vl}");
                    let words = [
                        permute2_word(op, size, quad, 0, 2, 3),
                        permute2_word(op, size, quad, 8, 10, 11),
                        SVC,
                    ];
                    check(&label, &words, seed(vl));
                }
            }
        }
    }
}

#[test]
fn permute_four_register_matches_t0_at_every_shape() {
    for vl in VLS {
        for op in [Sme2PermuteOp::Zip, Sme2PermuteOp::Uzp] {
            for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
                for quad in [false, true] {
                    if quad && size != SveSize::B {
                        continue;
                    }
                    let esize = if quad { 128 } else { size.bits() };
                    if vl < 4 * esize {
                        continue;
                    }
                    let label = format!("permute4 {op:?} {size:?} quad={quad} vl{vl}");
                    let words = [
                        permute4_word(op, size, quad, 0, 4),
                        permute4_word(op, size, quad, 8, 12),
                        SVC,
                    ];
                    check(&label, &words, seed(vl));
                }
            }
        }
    }
}

#[test]
fn rshr_matches_t0_at_every_shape() {
    for vl in VLS {
        for op in [Sme2RshrOp::Sq, Sme2RshrOp::SqU, Sme2RshrOp::Uq] {
            for shift in [1u32, 3, 8, 16] {
                let label = format!("rshr2 {op:?} #{shift} vl{vl}");
                check(&label, &[rshr2_word(op, shift, 0, 2), SVC], seed(vl));
            }
            for interleaved in [false, true] {
                for shift in [1u32, 5, 9, 16, 24, 32] {
                    let label =
                        format!("rshr4 {op:?} .S-.B interleaved={interleaved} #{shift} vl{vl}");
                    check(
                        &label,
                        &[rshr4_word(op, SveSize::S, interleaved, shift, 0, 8), SVC],
                        seed(vl),
                    );
                }
                for shift in [1u32, 9, 32, 33, 40, 64] {
                    let label =
                        format!("rshr4 {op:?} .D-.H interleaved={interleaved} #{shift} vl{vl}");
                    check(
                        &label,
                        &[rshr4_word(op, SveSize::D, interleaved, shift, 0, 8), SVC],
                        seed(vl),
                    );
                }
            }
        }
    }
}

/// The predicate-as-counter edge set, including the values that cross into the second member
/// of a two-register SEL group at SVL 128 with 8-bit elements.
const COUNTERS: [u32; 12] = [
    0x0000, 0x8000, 0x0001, 0x0002, 0x0003, 0x0007, 0x000f, 0x0010, 0x00f8, 0xffff, 0x0038, 0x8038,
];

#[test]
fn sel_matches_t0_at_every_svl_size_group_and_pn() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            for nreg4 in [false, true] {
                for pn in 0..8u32 {
                    let counters: &[u32] = if pn == 0 {
                        &COUNTERS
                    } else {
                        &[0x0000, 0x0003, 0x00f8, 0x8038]
                    };
                    for counter in counters {
                        let mut state = seed(vl);
                        state.set_pr(8 + pn as u8, *counter);
                        let label = format!(
                            "sel {size:?} nreg4={nreg4} pn{pn} counter={counter:#06x} vl{vl}"
                        );
                        let word = if nreg4 {
                            sel_word(size, pn, true, 0, 4, 8)
                        } else {
                            sel_word(size, pn, false, 0, 2, 4)
                        };
                        check(&label, &[word, SVC], state);
                    }
                }
            }
        }
    }
}

/// Regression for the predicate-as-counter prefix: at SVL 128 with 8-bit elements the group
/// holds 32 elements, so a counter that expands to 24 active elements must split the second
/// member (8 of 16 active), not make it fully active or fully inactive.
#[test]
fn sel_counter_prefix_crosses_into_the_second_member() {
    for counter in [0x0038u32, 0x0028, 0x0048, 0x8038, 0x8028, 0x8048] {
        let mut state = seed(128);
        state.set_pr(8, counter);
        let label = format!("sel prefix counter={counter:#06x} vl128 .B 2reg");
        check(
            &label,
            &[sel_word(SveSize::B, 0, false, 0, 2, 4), SVC],
            state,
        );
    }
}

#[test]
fn aliasing_destinations_match_t0() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            // SEL writes the destination group that also feeds it.
            let mut state = seed(vl);
            state.set_pr(8, 0x0038);
            check(
                &format!("sel alias {size:?} vl{vl}"),
                &[sel_word(size, 0, false, 4, 4, 5), SVC],
                state,
            );
            // ZIP with the destination group equal to the source group.
            check(
                &format!("zip alias {size:?} vl{vl}"),
                &[permute2_word(Sme2PermuteOp::Zip, size, false, 2, 2, 3), SVC],
                seed(vl),
            );
            // UZP with one destination equal to a source.
            check(
                &format!("uzp alias {size:?} vl{vl}"),
                &[permute2_word(Sme2PermuteOp::Uzp, size, false, 2, 3, 2), SVC],
                seed(vl),
            );
        }
        // RSHR destination equal to the first source register.
        check(
            &format!("rshr alias vl{vl}"),
            &[rshr2_word(Sme2RshrOp::Sq, 5, 2, 2), SVC],
            seed(vl),
        );
        // Four-register ZIP with a destination group overlapping the source group.
        if vl >= 256 {
            check(
                &format!("zip4 alias vl{vl}"),
                &[
                    permute4_word(Sme2PermuteOp::Zip, SveSize::B, false, 4, 4),
                    SVC,
                ],
                seed(vl),
            );
        }
    }
}

#[test]
fn permute_below_its_group_width_traps_through_the_helper() {
    // SVL = 128 bits: the four-register 64-bit form needs 256 bits and is UNDEFINED.
    let words = [
        permute4_word(Sme2PermuteOp::Uzp, SveSize::D, false, 0, 4),
        SVC,
    ];
    let trap = t0_trap(&words, seed(128));
    assert!(matches!(trap, Trap::Undefined { .. }), "{trap:?}");
    let (error, stats) = run_t1_error(&words, &|_base| seed(128), native_config());
    match error {
        T1Error::HelperFault {
            trap: Some(Trap::Undefined { .. }),
            ..
        } => {}
        other => panic!("expected the interpreter's Undefined trap, got {other:?}"),
    }
    assert_eq!(stats.native_sve_sites, 1, "the template is selected");
    assert_eq!(stats.native_sve_fallbacks, 1, "the guard takes the helper");
}

#[test]
fn non_streaming_sme2_traps_through_the_helper() {
    let mut state = seed(256);
    state.svcr = 0;
    let words = [sel_word(SveSize::H, 0, false, 0, 2, 4), SVC];
    let trap = t0_trap(&words, state);
    assert!(matches!(trap, Trap::Undefined { .. }), "{trap:?}");
    let (error, stats) = run_t1_error(&words, &|_base| state, native_config());
    match error {
        T1Error::HelperFault {
            trap: Some(Trap::Undefined { .. }),
            ..
        } => {}
        other => panic!("expected the interpreter's Undefined trap, got {other:?}"),
    }
    assert_eq!(stats.native_sve_fallbacks, 1);
}
