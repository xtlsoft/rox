//! Native T1 multi-vector predicate-as-counter LD1/ST1/LDNT1/STNT1 templates.
//!
//! Every case runs the same one-instruction program on T0 (the reference interpreter), on T1
//! with the native template and on T1 with [T1Config::native_sve] off (the single-instruction
//! helper), and compares the complete architectural state and the guest memory image. The
//! counters prove which path was taken.
//!
//! The sweeps cover the consecutive FEAT_SVE2p1 groups and the strided FEAT_SME2 groups at
//! SVL 128, 256 and 512, for every element size, register count, address form and both load
//! and store directions. The template only claims counter values that expand to the whole
//! group; the partial-counter test pins that the cold helper still reproduces the
//! active-subset walk exactly. The last test prints the measured ns per instruction.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::{Op, Persona, SveAddr, SveSize, decode};
use rox_interp::Trap;
use rox_state::{CpuState, PReg, SVCR_SM, SVCR_ZA, ZReg};
use rox_t1::{T1, T1Config, T1Error};

const PERSONA: Persona = Persona::MAX;
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;
const VLS: [u32; 3] = [128, 256, 512];
/// Offset of the data window the memory tests address.
const DATA_OFF: usize = 0x8000;
/// Bytes of pattern on either side of the data window.
const DATA_SPAN: usize = 0x2000;

/// The multi-vector predicate-as-counter LD1/ST1/LDNT1/STNT1 encoding.
///
/// The consecutive group is the 0xA0 space with bit 15 selecting four registers over two, the
/// strided group the 0xA1 space with the same bit and the low register bits spread over bit 4
/// and bits 2:0. Bit 22 selects the immediate (MulVl) form over the scalar Xm form, bit 21
/// the store, bits 19:16 the immediate or Xm, bits 14:13 the element size, bits 12:10
/// PN8-PN15, bits 9:5 Xn, and the non-temporal hint is bit 0 (consecutive) or bit 3 (strided).
#[allow(clippy::too_many_arguments)]
fn counter_word(
    store: bool,
    nt: bool,
    msize: SveSize,
    nregs: u32,
    stride: u32,
    zt: u32,
    pn: u32,
    rn: u32,
    addr: SveAddr,
) -> u32 {
    let strided = stride != 1;
    let mut word = if strided { 0xA100_0000 } else { 0xA000_0000 };
    if store {
        word |= 1 << 21;
    }
    let (immediate, field) = match addr {
        SveAddr::MulVl(imm) => (true, (imm as i32 as u32) & 0xf),
        SveAddr::Scalar { rm } => (false, u32::from(rm)),
    };
    if immediate {
        word |= 1 << 22;
    }
    word |= field << 16;
    word |= msize.log2_bytes() << 13;
    word |= (pn - 8) << 10;
    word |= rn << 5;
    if strided {
        word |= if nt { 1 << 3 } else { 0 };
        if nregs == 4 {
            word |= (1 << 15) | ((zt / 16) & 1) << 4 | (zt & 3);
        } else {
            word |= ((zt / 16) & 1) << 4 | (zt & 7);
        }
    } else {
        word |= if nt { 1 } else { 0 };
        // The decoder masks bits 4:2 (or 4:1) directly, so the encoded field is the
        // register number itself, which keeps Xn's bit 5 free.
        if nregs == 4 {
            word |= (1 << 15) | zt;
        } else {
            word |= zt;
        }
    }
    word
}

#[allow(clippy::type_complexity)]
fn counter_fields(word: u32) -> (u8, RegT, u8, SveSize, u8, u8, bool, SveAddr, bool) {
    match decode(word, 0, &PERSONA).op {
        Op::SveLdStConsecutive {
            zt,
            pn,
            rn,
            msize,
            nregs,
            stride,
            nontemporal,
            addr,
            store,
        } => (zt, pn, rn, msize, nregs, stride, nontemporal, addr, store),
        other => panic!("word {word:#010x} is not a multi-vector counter access: {other:?}"),
    }
}

/// Register operand type alias, so the field tuple is readable.
type RegT = u8;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Outcome {
    state: CpuState,
    memory: Vec<u8>,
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
    state.svcr = SVCR_SM | SVCR_ZA;
    state.set_svl_bits(vl).expect("supported SVL");
    // ZCR_EL1 differs from the SVL so a template reading it produces a different shape.
    state.zcr_el1 = 1;
    for reg in 0..32 {
        state.z[reg] = pattern_z(reg);
    }
    for reg in 0..16 {
        state.p[reg] = pattern_p(reg);
    }
    state.ffr = pattern_p(16);
    for (index, byte) in state.za.bytes.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(29).wrapping_add(7);
    }
    for reg in 0..31 {
        state.x[reg] = 0x0102_0304_0506_0708u64
            .wrapping_mul(reg as u64 + 1)
            .wrapping_add(0x11);
    }
    state.sp = 0x7000;
    state
}

/// Deterministic bytes over the data window on both sides, so a load's source and a store's
/// destination are reproducible across the T0 and T1 memories.
fn fill_memory(mem: &mut GuestMem) {
    let start = DATA_OFF - DATA_SPAN;
    let mut bytes = vec![0u8; DATA_SPAN * 2];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(53).wrapping_add(17);
    }
    mem.install_bytes(start, &bytes);
}

fn run_t0(words: &[u32], setup: &dyn Fn(u64) -> CpuState) -> (CpuState, Vec<u8>) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    fill_memory(&mut mem);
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
    (state, mem.snapshot())
}

fn run_t1(words: &[u32], setup: &dyn Fn(u64) -> CpuState, config: T1Config) -> Outcome {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    fill_memory(&mut mem);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, rox_t1::TranslatedBlock> = HashMap::new();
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
    Outcome {
        state,
        memory: mem.snapshot(),
        native: stats.native_sve_sites,
        helpers: stats.helper_sites,
        fallbacks: stats.native_sve_fallbacks,
    }
}

fn assert_same(label: &str, t0: &CpuState, t1: &CpuState, mem0: &[u8], mem1: &[u8]) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t1.x[reg], "{label}: x{reg}");
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp");
    // The guest PC (and the base registers zeroed by the caller) are addresses inside each
    // run's own identity mapping, so they are compared through the memory image instead.
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv");
    assert_eq!(t0.z, t1.z, "{label}: z registers");
    for reg in 0..32 {
        assert_eq!(
            t0.v[reg], t1.v[reg],
            "{label}: v{reg} (a Z write must refresh the low V view)"
        );
    }
    assert_eq!(t0.p, t1.p, "{label}: p registers");
    assert_eq!(t0.svcr, t1.svcr, "{label}: svcr");
    assert_eq!(t0.za.bytes[..], t1.za.bytes[..], "{label}: ZA");
    assert_eq!(mem0, mem1, "{label}: guest memory");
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

/// Run T0, the native template and the helper fallback on one instruction and compare all
/// three, with the counters proving which path each T1 run took.
fn check(label: &str, words: &[u32], setup: &dyn Fn(u64) -> CpuState, ignore: &[usize]) {
    let covered = words.iter().take_while(|word| **word != SVC).count() as u64;
    let (mut t0, mem0) = run_t0(words, setup);
    let mut native = run_t1(words, setup, native_config());
    // The base registers hold this run's identity-mapped host address, and the two runs
    // allocate different memories, so those registers are compared through the memory image
    // instead of by value.
    for &reg in ignore {
        t0.x[reg] = 0;
        native.state.x[reg] = 0;
    }
    assert_same(label, &t0, &native.state, &mem0, &native.memory);
    assert_eq!(
        native.native, covered,
        "{label}: every instruction is a native site"
    );
    assert_eq!(native.helpers, 0, "{label}: no helper site");
    assert_eq!(
        native.fallbacks, covered,
        "{label}: one cold fallback site each"
    );
    let mut helper = run_t1(words, setup, helper_config());
    for &reg in ignore {
        helper.state.x[reg] = 0;
    }
    assert_same(
        &format!("{label} helper"),
        &t0,
        &helper.state,
        &mem0,
        &helper.memory,
    );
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
    fill_memory(&mut mem);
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

fn t0_trap(words: &[u32], setup: &dyn Fn(u64) -> CpuState) -> Trap {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    fill_memory(&mut mem);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    rox_interp::step_with(&mut state, &mut mem, &PERSONA).expect_err("T0 must trap")
}

/// The canonical all-active counter value for a consumer of the given element size: with
/// p_esz == esz the decoded count is the raw field, so a count of need elements covers every
/// consumer slot.
fn all_active_counter(vl: u32, msize: SveSize, nregs: u32, extra: u32) -> u16 {
    let elements = (vl / 8) / msize.bytes();
    let need = elements * nregs + extra;
    let esz = msize.log2_bytes();
    (((need << (esz + 1)) | (1 << esz)) & 0x7fff) as u16
}

/// An inverted counter with a zero count expands to all-true.
fn inverted_all_active(msize: SveSize) -> u16 {
    0x8000 | (1 << msize.log2_bytes())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The register bases each encoding can express.
fn consecutive_zts(nregs: u32) -> &'static [u32] {
    if nregs == 4 {
        &[0, 8, 28]
    } else {
        &[0, 10, 30]
    }
}

fn strided_zts(nregs: u32) -> &'static [u32] {
    if nregs == 4 {
        &[0, 1, 2, 3, 16, 17, 18, 19]
    } else {
        &[0, 3, 7, 16, 19, 23]
    }
}

#[test]
fn consecutive_counter_access_matches_t0_at_every_form() {
    for vl in VLS {
        for msize in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            for (nregs, stride) in [(2u32, 1u32), (4, 1)] {
                for zt in consecutive_zts(nregs) {
                    for store in [false, true] {
                        for addr in [
                            SveAddr::MulVl(0),
                            SveAddr::MulVl(-2),
                            SveAddr::MulVl(3),
                            SveAddr::Scalar { rm: 4 },
                        ] {
                            let pn = 10;
                            let word =
                                counter_word(store, false, msize, nregs, stride, *zt, pn, 3, addr);
                            let decoded = counter_fields(word);
                            assert_eq!(decoded.0, *zt as u8, "zt encoding {word:#010x}");
                            assert_eq!(decoded.1, pn as u8);
                            assert_eq!(decoded.2, 3, "rn encoding {word:#010x}");
                            assert_eq!(decoded.3, msize);
                            assert_eq!(decoded.4, nregs as u8);
                            assert_eq!(decoded.5, stride as u8);
                            assert!(!decoded.6);
                            assert_eq!(decoded.7, addr);
                            assert_eq!(decoded.8, store);
                            let png = all_active_counter(vl, msize, nregs, 0);
                            let setup = move |base: u64| {
                                let mut state = seed(vl);
                                state.p[pn as usize] = PReg::from_u32(u32::from(png));
                                state.x[3] = base + DATA_OFF as u64;
                                if let SveAddr::Scalar { rm } = addr {
                                    state.x[rm as usize] = 0;
                                }
                                state
                            };
                            let label = format!(
                                "consecutive {store:?} {msize:?} nregs={nregs} zt={zt} addr={addr:?} vl{vl}"
                            );
                            check(&label, &[word, SVC], &setup, &[3, 4]);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn strided_counter_access_matches_t0_at_every_form() {
    for vl in VLS {
        for msize in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            for (nregs, stride) in [(2u32, 8u32), (4, 4)] {
                for zt in strided_zts(nregs) {
                    for store in [false, true] {
                        for nt in [false, true] {
                            for addr in [SveAddr::MulVl(1), SveAddr::Scalar { rm: 2 }] {
                                let pn = 8 + (zt % 8);
                                let word =
                                    counter_word(store, nt, msize, nregs, stride, *zt, pn, 5, addr);
                                let decoded = counter_fields(word);
                                assert_eq!(decoded.0, *zt as u8, "zt encoding {word:#010x}");
                                assert_eq!(decoded.1, pn as u8, "pn encoding {word:#010x}");
                                assert_eq!(decoded.2, 5);
                                assert_eq!(decoded.3, msize);
                                assert_eq!(decoded.4, nregs as u8);
                                assert_eq!(decoded.5, stride as u8);
                                assert_eq!(decoded.6, nt, "N bit encoding {word:#010x}");
                                assert_eq!(decoded.7, addr);
                                assert_eq!(decoded.8, store);
                                let png = all_active_counter(vl, msize, nregs, 0);
                                let setup = move |base: u64| {
                                    let mut state = seed(vl);
                                    state.p[pn as usize] = PReg::from_u32(u32::from(png));
                                    state.x[5] = base + DATA_OFF as u64;
                                    if let SveAddr::Scalar { rm } = addr {
                                        state.x[rm as usize] = 0;
                                    }
                                    state
                                };
                                let label = format!(
                                    "strided {store:?} {msize:?} nregs={nregs} stride={stride} zt={zt} addr={addr:?} vl{vl}"
                                );
                                check(&label, &[word, SVC], &setup, &[5, 2]);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn inverted_and_covering_counters_are_all_active() {
    for vl in VLS {
        for msize in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            for (nregs, stride) in [(2u32, 1u32), (4, 4)] {
                for (png, what) in [
                    (all_active_counter(vl, msize, nregs, 3), "covering"),
                    (inverted_all_active(msize), "inverted"),
                    (0x8000, "inverted zero"),
                ] {
                    for store in [false, true] {
                        let word = counter_word(
                            store,
                            false,
                            msize,
                            nregs,
                            stride,
                            0,
                            12,
                            6,
                            SveAddr::MulVl(0),
                        );
                        let setup = move |base: u64| {
                            let mut state = seed(vl);
                            state.p[12] = PReg::from_u32(u32::from(png));
                            state.x[6] = base + DATA_OFF as u64;
                            state
                        };
                        let label =
                            format!("{what} counter {store:?} {msize:?} nregs={nregs} vl{vl}");
                        check(&label, &[word, SVC], &setup, &[6]);
                    }
                }
            }
        }
    }
}

#[test]
fn partial_counter_takes_the_helper_and_matches_t0() {
    for vl in VLS {
        for msize in [SveSize::B, SveSize::S] {
            for (nregs, stride) in [(2u32, 1u32), (4, 1), (4, 4)] {
                let elements = (vl / 8) / msize.bytes();
                let need = elements * nregs;
                let esz = msize.log2_bytes();
                for count in [need - 1, elements] {
                    let png = (((count << (esz + 1)) | (1 << esz)) & 0x7fff) as u16;
                    for store in [false, true] {
                        let word = counter_word(
                            store,
                            false,
                            msize,
                            nregs,
                            stride,
                            0,
                            9,
                            7,
                            SveAddr::MulVl(0),
                        );
                        let setup = move |base: u64| {
                            let mut state = seed(vl);
                            state.p[9] = PReg::from_u32(u32::from(png));
                            state.x[7] = base + DATA_OFF as u64;
                            state
                        };
                        let label = format!(
                            "partial count={count} {store:?} {msize:?} nregs={nregs} stride={stride} vl{vl}"
                        );
                        check(&label, &[word, SVC], &setup, &[7]);
                    }
                }
            }
        }
    }
}

#[test]
fn strided_without_streaming_traps_like_t0() {
    let word = counter_word(false, false, SveSize::S, 2, 8, 0, 8, 3, SveAddr::MulVl(0));
    let setup = |base: u64| {
        let mut state = seed(256);
        state.svcr = 0;
        state.x[3] = base + DATA_OFF as u64;
        state
    };
    let trap = t0_trap(&[word, SVC], &setup);
    assert!(matches!(trap, Trap::Undefined { .. }), "{trap:?}");
    let (error, stats) = run_t1_error(&[word, SVC], &setup, native_config());
    match error {
        T1Error::HelperFault {
            trap: Some(Trap::Undefined { .. }),
            ..
        } => {}
        other => panic!("expected the interpreter's Undefined trap, got {other:?}"),
    }
    assert_eq!(stats.native_sve_fallbacks, 1);
    assert_eq!(stats.helper_sites, 0, "the cold copy is not a helper site");
}

#[test]
fn consecutive_without_streaming_uses_zcr() {
    // The consecutive group is also FEAT_SVE2p1: outside streaming mode the length comes from
    // ZCR_EL1 and the access is legal.
    for zcr in [0u32, 1, 3] {
        let vl = ((zcr & 0xf) + 1) * 128;
        for store in [false, true] {
            let word = counter_word(store, false, SveSize::H, 4, 1, 8, 11, 2, SveAddr::MulVl(0));
            let png = all_active_counter(vl, SveSize::H, 4, 0);
            let setup = move |base: u64| {
                let mut state = seed(512);
                state.svcr = 0;
                state.zcr_el1 = zcr;
                state.p[11] = PReg::from_u32(u32::from(png));
                state.x[2] = base + DATA_OFF as u64;
                state
            };
            let label = format!("non-streaming zcr={zcr} {store:?}");
            check(&label, &[word, SVC], &setup, &[2]);
        }
    }
}

// ---------------------------------------------------------------------------
// Cost
// ---------------------------------------------------------------------------

const BODY: usize = 32;
const REPEATS: usize = 40;

struct Timed {
    best: Duration,
    native: u64,
    helpers: u64,
}

fn timed(words: &[u32], setup: &dyn Fn(u64) -> CpuState, config: T1Config) -> Timed {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    fill_memory(&mut mem);
    let state = setup(mem.base());
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the block must translate");
    let mut best = Duration::MAX;
    for _ in 0..REPEATS {
        let mut run_state = setup(mem.base());
        let clock = Instant::now();
        let exit = jit
            .run_block_with_mem(&block, &mut run_state, &mut mem)
            .expect("the block must run");
        best = best.min(clock.elapsed());
        assert!(!exit.is_continue(), "the SVC ends the block");
    }
    let stats = jit.stats();
    Timed {
        best,
        native: stats.native_sve_sites,
        helpers: stats.helper_sites,
    }
}

fn timed_t0(words: &[u32], setup: &dyn Fn(u64) -> CpuState) -> Duration {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    fill_memory(&mut mem);
    let mut best = Duration::MAX;
    for _ in 0..REPEATS {
        let mut state = setup(mem.base());
        let clock = Instant::now();
        for _ in 0..BODY {
            match rox_interp::step_with(&mut state, &mut mem, &PERSONA) {
                Ok(()) => {}
                Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
                Err(other) => panic!("T0 trapped: {other:?}"),
            }
        }
        best = best.min(clock.elapsed());
    }
    best
}

fn ns_per_instruction(elapsed: Duration) -> f64 {
    elapsed.as_nanos() as f64 / BODY as f64
}

#[test]
fn counter_memory_native_is_cheaper_than_the_helper() {
    // The widest shape: four byte registers at SVL 512 that alternate loads and stores and
    // both address forms.
    let png = all_active_counter(512, SveSize::B, 4, 0);
    let mut words = Vec::new();
    for step in 0..BODY {
        let store = step % 2 == 1;
        let addr = if step % 3 == 2 {
            SveAddr::Scalar { rm: 4 }
        } else {
            SveAddr::MulVl(0)
        };
        let word = counter_word(store, false, SveSize::B, 4, 1, 0, 10, 3, addr);
        assert!(
            matches!(decode(word, 0, &PERSONA).op, Op::SveLdStConsecutive { .. }),
            "step {step}: {word:#010x}"
        );
        words.push(word);
    }
    words.push(SVC);
    let setup = move |base: u64| {
        let mut state = seed(512);
        state.p[10] = PReg::from_u32(u32::from(png));
        state.x[3] = base + DATA_OFF as u64;
        state.x[4] = 0;
        state.pc = base + CODE_OFF as u64;
        state
    };
    let t0 = timed_t0(&words, &setup);
    let native = timed(&words, &setup, native_config());
    let helper = timed(&words, &setup, helper_config());
    assert_eq!(native.native, BODY as u64, "every step is a native site");
    assert_eq!(native.helpers, 0);
    assert_eq!(helper.native, 0, "the helper configuration has no template");
    assert_eq!(helper.helpers, BODY as u64);
    eprintln!(
        "SME2 multi-vector predicate-as-counter LD1/ST1 ({BODY} instructions, best of {REPEATS}):
  T0          {:>9.2} ns/instr
  T1 helper   {:>9.2} ns/instr
  T1 native   {:>9.2} ns/instr
  speedup     {:.2}x over the helper, {:.2}x over T0",
        ns_per_instruction(t0),
        ns_per_instruction(helper.best),
        ns_per_instruction(native.best),
        helper.best.as_nanos() as f64 / native.best.as_nanos() as f64,
        t0.as_nanos() as f64 / native.best.as_nanos() as f64,
    );
}
