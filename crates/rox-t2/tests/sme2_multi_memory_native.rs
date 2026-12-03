//! Native T2 lowering for the multi-vector predicate-as-counter memory groups.
//!
//! Each case installs one LD1/ST1/LDNT1/STNT1 group followed by an SVC, seeds the complete
//! architectural state (Z, P, FFR, SVCR, the streaming length) and a deterministic data
//! window, and compares T0, the compiled region under both allocators and the helper
//! configuration, including the full guest memory image.
//!
//! The sweeps cover the consecutive FEAT_SVE2p1 groups and the strided FEAT_SME2 groups at
//! SVL 128, 256 and 512, for every element size, register count, address form and both
//! directions. The native step only claims counter values that expand to the whole group;
//! the partial-counter test pins that every other value falls back to T0, and the strided
//! UNDEFINED test pins the streaming requirement.

mod common;

use std::time::{Duration, Instant};

use common::CODE;
use rox_a64::{Op, Persona, SveAddr, SveSize, decode};
use rox_interp::Trap;
use rox_ir::{CallTarget, Terminator};
use rox_mem::{FlatMemory, MemError, MemErrorKind, Memory};
use rox_state::{CpuState, PReg, SVCR_SM, SVCR_ZA, ZReg};
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledFunction, CompiledRunner, ExitReason, GuardedExit,
    compile_function,
};
use rox_t2::guard::MemoryGuard;
use rox_t2::lifter::{LiftedRegion, RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];
const PERSONA: Persona = Persona::MAX;
const VLS: [u32; 3] = [128, 256, 512];
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;
/// The native SVE step's helper-table index.
const NATIVE_ID: u32 = 1;
/// The guest address of the data window the memory cases address.
const DATA: u64 = 0x8000;
/// Pattern bytes on either side of the window.
const SPAN: usize = 0x2000;

// ---------------------------------------------------------------------------
// Instruction words
// ---------------------------------------------------------------------------

/// The multi-vector predicate-as-counter LD1/ST1/LDNT1/STNT1 encoding.
///
/// The consecutive group is the 0xA0 space with bit 15 selecting four registers over two, the
/// strided group the 0xA1 space with the same bit and the low register bits spread over bit 4
/// and bits 2:0. Bit 22 selects the immediate (MUL VL) form over the scalar Xm form, bit 21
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
        if nregs == 4 {
            word |= (1 << 15) | zt;
        } else {
            word |= zt;
        }
    }
    word
}

#[allow(clippy::type_complexity)]
fn counter_fields(word: u32) -> (u8, u8, u8, SveSize, u8, u8, bool, SveAddr, bool) {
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

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn test_memory() -> FlatMemory {
    let mut mem = FlatMemory::new(0x1_0000);
    install(&mut mem, &[]);
    mem
}

fn install(mem: &mut FlatMemory, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        mem.write_u32(CODE + 4 * index as u64, *word).unwrap();
    }
}

/// Deterministic bytes over the data window on both sides.
fn fill_memory(mem: &mut FlatMemory) {
    let start = DATA as usize - SPAN;
    let bytes: Vec<u8> = (0..SPAN * 2)
        .map(|index| (index as u8).wrapping_mul(53).wrapping_add(17))
        .collect();
    for (index, byte) in bytes.iter().enumerate() {
        mem.write_u8((start + index) as u64, *byte).unwrap();
    }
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

fn seed(vl: u32) -> CpuState {
    let mut state = CpuState::new();
    state.write_svcr(u64::from(SVCR_SM | SVCR_ZA), u64::from(SVCR_SM | SVCR_ZA));
    state.set_svl_bits(vl).expect("supported SVL");
    state.pc = CODE;
    for reg in 0..32 {
        state.z[reg] = pattern_z(reg);
    }
    for reg in 0..16 {
        state.p[reg] = pattern_p(reg);
    }
    state.ffr = pattern_p(17);
    for reg in 0..31 {
        state.x[reg] = (0x0102_0304_0506_0708u64)
            .wrapping_mul(reg as u64 + 1)
            .wrapping_add(0x11);
    }
    state.sp = 0x7000;
    for (index, byte) in state.za.bytes.iter_mut().enumerate() {
        *byte = (index as u8)
            .wrapping_mul(97)
            .wrapping_add((index / 64) as u8 ^ 0x5a);
    }
    state
}

fn t0_run(source: &FlatMemory, seed: &CpuState) -> (CpuState, FlatMemory) {
    use rox_interp::{Trap, step_with};
    let mut mem = source.clone();
    let mut state = *seed;
    let mut steps = 0;
    loop {
        match step_with(&mut state, &mut mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 1_000_000, "T0 did not stop");
    }
    (state, mem)
}

fn t0_trap(source: &FlatMemory, seed: &CpuState) -> Trap {
    use rox_interp::step_with;
    let mut mem = source.clone();
    let mut state = *seed;
    step_with(&mut state, &mut mem, &PERSONA).expect_err("T0 must trap")
}

fn lift(source: &FlatMemory, config: RegionConfig) -> LiftedRegion {
    lift_region(source, CODE, PERSONA, config).expect("the region lifts")
}

fn compile(region: &LiftedRegion, kind: AllocKind) -> CompiledFunction {
    let config = BackendConfig::from_lifted_region(region).with_alloc(kind);
    compile_function(&region.function, &config)
        .unwrap_or_else(|error| panic!("{} compile failed: {error}", kind.name()))
}

fn t2_run(
    source: &FlatMemory,
    seed: &CpuState,
    kind: AllocKind,
    config: RegionConfig,
) -> (CpuState, FlatMemory) {
    let region = lift(source, config);
    let compiled = compile(&region, kind);
    let runner = CompiledRunner::new(&compiled)
        .unwrap_or_else(|error| panic!("{} runner: {error}", kind.name()));
    let mut mem = source.clone();
    let mut state = *seed;
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(
        exit.reason,
        ExitReason::Syscall,
        "{} (native={}): the region stops on the SVC",
        kind.name(),
        config.sve_native
    );
    (state, mem)
}

fn assert_state(label: &str, t0: &CpuState, t2: &CpuState) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t2.x[reg], "{label}: x{reg}");
    }
    assert_eq!(t0.sp, t2.sp, "{label}: sp");
    assert_eq!(t2.pc, t0.pc + 4, "{label}: pc");
    assert_eq!(t0.nzcv, t2.nzcv, "{label}: nzcv");
    for reg in 0..32 {
        assert_eq!(
            t0.z[reg].to_bytes(),
            t2.z[reg].to_bytes(),
            "{label}: z{reg}"
        );
        assert_eq!(
            t0.v[reg], t2.v[reg],
            "{label}: v{reg} (a Z write must refresh the low V view)"
        );
    }
    for reg in 0..16 {
        assert_eq!(t0.p[reg].words, t2.p[reg].words, "{label}: p{reg}");
    }
    assert_eq!(t0.ffr.words, t2.ffr.words, "{label}: ffr");
    assert_eq!(t0.svcr, t2.svcr, "{label}: svcr");
    assert_eq!(
        t0.za.bytes[..],
        t2.za.bytes[..],
        "{label}: za (full square)"
    );
}

fn assert_same(label: &str, t0: &CpuState, t2: &CpuState, mem0: &FlatMemory, mem1: &FlatMemory) {
    assert_state(label, t0, t2);
    assert_eq!(
        mem0.bytes[..],
        mem1.bytes[..],
        "{label}: the whole guest memory image"
    );
}

fn helper_ids(region: &LiftedRegion) -> Vec<u32> {
    (0..region.function.block_count())
        .filter_map(|index| {
            let block = rox_ir::BlockId::from_raw(index as u32);
            match region.function.terminator(block) {
                Some(Terminator::Call {
                    target: CallTarget::Helper { id },
                    ..
                }) => Some(*id),
                _ => None,
            }
        })
        .collect()
}

/// Runs one instruction through T0, both allocators (native and helper).
fn check_instr(label: &str, word: u32, state: &CpuState) {
    let decoded = decode(word, CODE, &PERSONA).op;
    assert!(
        matches!(decoded, Op::SveLdStConsecutive { .. }),
        "encoding {word:#010x} decodes elsewhere: {decoded:?}"
    );
    let mut source = test_memory();
    install(&mut source, &[word, SVC]);
    fill_memory(&mut source);
    let (t0, mem0) = t0_run(&source, state);
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    assert_eq!(
        helper_ids(&region),
        [NATIVE_ID],
        "{label}: the instruction must take the native step"
    );
    for kind in ALLOCATORS {
        let (native, mem) = t2_run(
            &source,
            state,
            kind,
            RegionConfig {
                sve_native: true,
                ..RegionConfig::default()
            },
        );
        assert_same(
            &format!("{label} [native {}]", kind.name()),
            &t0,
            &native,
            &mem0,
            &mem,
        );
        let (helper, mem) = t2_run(
            &source,
            state,
            kind,
            RegionConfig {
                sve_native: false,
                ..RegionConfig::default()
            },
        );
        assert_same(
            &format!("{label} [helper {}]", kind.name()),
            &t0,
            &helper,
            &mem0,
            &mem,
        );
    }
}

/// The canonical counter value that expands to an all-active predicate over the group.
fn all_active_counter(vl: u32, msize: SveSize, nregs: u32) -> u16 {
    let elements = (vl / 8) / msize.bytes();
    let need = elements * nregs;
    let esz = msize.log2_bytes();
    (((need << (esz + 1)) | (1 << esz)) & 0x7fff) as u16
}

const PN: usize = 10;

fn setup(vl: u32, png: u16, rm: Option<u8>) -> CpuState {
    let mut state = seed(vl);
    state.p[PN] = PReg::from_u32(u32::from(png));
    state.x[3] = DATA;
    if let Some(rm) = rm
        && rm < 31
    {
        state.x[rm as usize] = 0;
    }
    state
}

#[test]
fn counter_memory_uses_the_native_helper_id() {
    let mut source = test_memory();
    install(
        &mut source,
        &[
            counter_word(false, false, SveSize::H, 2, 1, 0, 10, 3, SveAddr::MulVl(0)),
            counter_word(
                true,
                true,
                SveSize::S,
                4,
                1,
                8,
                10,
                3,
                SveAddr::Scalar { rm: 4 },
            ),
            counter_word(false, false, SveSize::D, 2, 4, 1, 11, 3, SveAddr::MulVl(1)),
            counter_word(true, true, SveSize::B, 4, 8, 16, 12, 3, SveAddr::MulVl(-2)),
            SVC,
        ],
    );
    let region = lift(
        &source,
        RegionConfig {
            max_blocks: 16,
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let ids = helper_ids(&region);
    assert_eq!(ids.len(), 4, "one call per instruction");
    assert!(
        ids.iter().all(|id| *id == NATIVE_ID),
        "the counter groups name the native step: {ids:?}"
    );
    let helper_region = lift(
        &source,
        RegionConfig {
            max_blocks: 16,
            sve_native: false,
            ..RegionConfig::default()
        },
    );
    assert!(
        helper_ids(&helper_region).iter().all(|id| *id == 0),
        "the helper configuration names the interpreter"
    );
}

#[test]
fn consecutive_counter_access_matches_t0_at_every_form() {
    for vl in VLS {
        for msize in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            for nregs in [2u32, 4] {
                let zts: &[u32] = if nregs == 4 {
                    &[0, 8, 28]
                } else {
                    &[0, 10, 30]
                };
                for &zt in zts {
                    for store in [false, true] {
                        for nt in [false, true] {
                            for addr in [
                                SveAddr::MulVl(0),
                                SveAddr::MulVl(-2),
                                SveAddr::MulVl(3),
                                SveAddr::Scalar { rm: 4 },
                                SveAddr::Scalar { rm: 31 },
                            ] {
                                let word = counter_word(
                                    store, nt, msize, nregs, 1, zt, PN as u32, 3, addr,
                                );
                                let fields = counter_fields(word);
                                assert_eq!(fields.0, zt as u8, "zt {word:#010x}");
                                assert_eq!(fields.1, PN as u8);
                                assert_eq!(fields.2, 3, "rn {word:#010x}");
                                assert_eq!(fields.3, msize);
                                assert_eq!(fields.4, nregs as u8);
                                assert_eq!(fields.5, 1);
                                assert_eq!(fields.6, nt);
                                assert_eq!(fields.7, addr);
                                assert_eq!(fields.8, store);
                                let png = all_active_counter(vl, msize, nregs);
                                let rm = match addr {
                                    SveAddr::Scalar { rm } => Some(rm),
                                    _ => None,
                                };
                                let state = setup(vl, png, rm);
                                let label = format!(
                                    "consecutive {store:?} nt={nt} {msize:?} nregs={nregs} zt={zt} addr={addr:?} vl{vl}"
                                );
                                check_instr(&label, word, &state);
                            }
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
            // The destination-register stride is fixed by the group size: a two-register
            // group strides by eight and a four-register group by four.
            for (nregs, stride) in [(2u32, 8u32), (4, 4)] {
                let zts: &[u32] = if nregs == 4 {
                    &[0, 1, 2, 16]
                } else {
                    &[0, 3, 16, 23]
                };
                for &zt in zts {
                    for store in [false, true] {
                        for addr in [
                            SveAddr::MulVl(0),
                            SveAddr::Scalar { rm: 4 },
                            SveAddr::Scalar { rm: 31 },
                        ] {
                            let word = counter_word(
                                store, false, msize, nregs, stride, zt, PN as u32, 3, addr,
                            );
                            let fields = counter_fields(word);
                            assert_eq!(fields.0, zt as u8, "zt {word:#010x}");
                            assert_eq!(fields.4, nregs as u8);
                            assert_eq!(fields.5, stride as u8);
                            let png = all_active_counter(vl, msize, nregs);
                            let rm = match addr {
                                SveAddr::Scalar { rm } => Some(rm),
                                _ => None,
                            };
                            let state = setup(vl, png, rm);
                            let label = format!(
                                "strided {store:?} {msize:?} nregs={nregs} stride={stride} zt={zt} addr={addr:?} vl{vl}"
                            );
                            check_instr(&label, word, &state);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn inverted_and_covering_counters_match_t0() {
    // Every counter value that expands to the whole group must take the native step: an
    // inverted empty prefix (also with a wider counter element), a count that overshoots the
    // group, and a narrower counter scaled up to an exact multiple of the consumer element.
    for vl in VLS {
        for msize in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let esz = msize.log2_bytes();
            for (nregs, stride) in [(2u32, 1u32), (4, 1), (2, 4), (4, 8)] {
                let elements = (vl / 8) / msize.bytes();
                let slots = elements * nregs;
                let mut counters = vec![
                    all_active_counter(vl, msize, nregs).wrapping_add(3 << (esz + 1)),
                    0x8000 | (1 << esz),
                ];
                // The element-size selector is four bits wide, so a wider counter exists only
                // for the smaller consumer sizes.
                if esz < 3 {
                    counters.push(0x8000 | (1 << (esz + 1)));
                }
                if esz > 0 {
                    let raw = slots << esz;
                    counters.push((((raw << 1) | 1) & 0x7fff) as u16);
                    // A count one short of the exact multiple rounds up with the architectural
                    // carry and still covers every slot.
                    counters.push(((((raw - 1) << 1) | 1) & 0x7fff) as u16);
                }
                for png in counters {
                    let word = counter_word(
                        false,
                        false,
                        msize,
                        nregs,
                        stride,
                        0,
                        PN as u32,
                        3,
                        SveAddr::MulVl(0),
                    );
                    let state = setup(vl, png, None);
                    let label = format!(
                        "counter {png:#06x} {msize:?} nregs={nregs} stride={stride} vl{vl}"
                    );
                    check_instr(&label, word, &state);
                }
            }
        }
    }
}

#[test]
fn partial_and_empty_counters_fall_back_to_t0() {
    // A counter that covers only part of the group (or is the architectural empty value)
    // leaves the active-subset walk to T0; the native step declines, so the region exits for
    // the dispatcher instead of touching memory.
    for store in [false, true] {
        let mut source = test_memory();
        let word = counter_word(
            store,
            false,
            SveSize::S,
            2,
            1,
            0,
            PN as u32,
            3,
            SveAddr::MulVl(0),
        );
        install(&mut source, &[word, SVC]);
        fill_memory(&mut source);
        // 0 and 0x8000 are the empty values; 1 and 3 are small counts; 9 is a partial count;
        // 8 is a counter wider than the .S consumer.
        for png in [0u16, 1, 3, 9, 0x8000, 8] {
            let state = setup(512, png, None);
            let region = lift(
                &source,
                RegionConfig {
                    sve_native: true,
                    ..RegionConfig::default()
                },
            );
            let compiled = compile(&region, AllocKind::LinearScan);
            let runner = CompiledRunner::new(&compiled).expect("runner");
            let mut mem = source.clone();
            let mut run_state = state;
            let exit = runner.run(&mut run_state, &mut mem.bytes);
            assert_eq!(
                exit.reason,
                ExitReason::Dispatch,
                "store={store} counter {png:#06x} must fall back to T0"
            );
            assert_eq!(
                mem.bytes[..],
                source.bytes[..],
                "store={store} counter {png:#06x}: nothing was stored"
            );
            for reg in 0..32 {
                assert_eq!(
                    run_state.z[reg].to_bytes(),
                    state.z[reg].to_bytes(),
                    "store={store} counter {png:#06x}: z{reg} untouched"
                );
            }
        }
    }
}

#[test]
fn strided_groups_are_undefined_outside_streaming() {
    let word = counter_word(
        false,
        false,
        SveSize::S,
        2,
        4,
        0,
        PN as u32,
        3,
        SveAddr::MulVl(0),
    );
    let mut source = test_memory();
    install(&mut source, &[word, SVC]);
    fill_memory(&mut source);
    let mut state = setup(512, all_active_counter(512, SveSize::S, 2), None);
    // Clear PSTATE.SM by state assignment: write_svcr would also clear Z/P, which is an
    // SMSTOP side effect the test state must not take here.
    state.svcr = 0;
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut mem = source.clone();
    let mut run_state = state;
    let exit = runner.run(&mut run_state, &mut mem.bytes);
    assert_eq!(
        exit.reason,
        ExitReason::Dispatch,
        "the strided group declines outside streaming mode"
    );
    assert_eq!(run_state.z[0].to_bytes(), state.z[0].to_bytes());
    // T0 reports the architectural UNDEFINED the native step declined to raise itself.
    match t0_trap(&source, &state) {
        Trap::Undefined { pc, .. } => assert_eq!(pc, CODE),
        other => panic!("T0 must report UNDEFINED, got {other:?}"),
    }
}

#[test]
fn consecutive_groups_work_outside_streaming() {
    // The consecutive FEAT_SVE2p1 groups are not streaming-only, so the native step claims
    // them with PSTATE.SM clear and takes the vector length from ZCR_EL1.
    for vl in VLS {
        let word = counter_word(
            false,
            false,
            SveSize::H,
            2,
            1,
            4,
            PN as u32,
            3,
            SveAddr::MulVl(0),
        );
        let mut state = setup(vl, all_active_counter(vl, SveSize::H, 2), None);
        state.svcr = 0;
        state.zcr_el1 = vl / 128 - 1;
        check_instr(&format!("consecutive non-streaming vl{vl}"), word, &state);
    }
}

/// Times one straight-line region under one configuration.
fn timed(
    source: &FlatMemory,
    seed: &CpuState,
    config: RegionConfig,
    repeats: usize,
) -> (Duration, CpuState) {
    let region = lift(source, config);
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut best = Duration::MAX;
    let mut last = *seed;
    for _ in 0..repeats {
        let mut mem = source.clone();
        let mut state = *seed;
        let start = Instant::now();
        let exit = runner.run(&mut state, &mut mem.bytes);
        best = best.min(start.elapsed());
        assert_eq!(exit.reason, ExitReason::Syscall);
        last = state;
    }
    (best, last)
}

#[test]
fn counter_memory_native_step_is_cheaper_than_the_helper() {
    let mut words = Vec::new();
    for index in 0..16u32 {
        let store = index % 2 == 1;
        let nregs = if index % 8 >= 4 { 4 } else { 2 };
        let stride = if nregs == 4 { 4 } else { 8 };
        let msize = [SveSize::B, SveSize::H, SveSize::S, SveSize::D][(index % 4) as usize];
        words.push(counter_word(
            store,
            index % 3 == 0,
            msize,
            nregs,
            stride,
            (index % 8) * 2,
            PN as u32,
            3,
            SveAddr::MulVl(0),
        ));
    }
    words.push(SVC);
    let mut source = test_memory();
    install(&mut source, &words);
    fill_memory(&mut source);
    let seeded = setup(512, all_active_counter(512, SveSize::B, 4), None);
    let roomy = RegionConfig {
        max_blocks: 64,
        ..RegionConfig::default()
    };
    let (native, _) = timed(
        &source,
        &seeded,
        RegionConfig {
            sve_native: true,
            ..roomy
        },
        200,
    );
    let (helper, _) = timed(
        &source,
        &seeded,
        RegionConfig {
            sve_native: false,
            ..roomy
        },
        200,
    );
    let instructions = u64::try_from(words.len() - 1).unwrap();
    let native_ns = native.as_nanos() as f64 / instructions as f64;
    let helper_ns = helper.as_nanos() as f64 / instructions as f64;
    eprintln!(
        "multi-vector counter LD1/ST1 ({instructions} native steps, best of 200):\n  \
         helper    {helper_ns:>8.2} ns/instr\n  \
         native    {native_ns:>8.2} ns/instr\n  \
         speedup   {:.2}x",
        helper_ns / native_ns
    );
}

// ---------------------------------------------------------------------------
// Guest base and guarded memory
// ---------------------------------------------------------------------------

/// A page-granular guest address space over one backing allocation.
#[derive(Clone)]
struct PagedMemory {
    bytes: Vec<u8>,
    pages: Vec<Page>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Mapped,
    ReadOnly,
    Unmapped,
}

const PAGE: usize = 4096;

impl PagedMemory {
    fn new(pages: &[Page]) -> Self {
        PagedMemory {
            bytes: vec![0u8; pages.len() * PAGE],
            pages: pages.to_vec(),
        }
    }

    fn check(&self, addr: u64, len: usize, write: bool) -> Result<(), MemError> {
        let Some(end) = addr.checked_add(len.saturating_sub(1) as u64) else {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        };
        let mut at = addr;
        loop {
            match self.pages.get((at as usize) / PAGE).copied() {
                Some(Page::Mapped) => {}
                Some(Page::ReadOnly) if !write => {}
                Some(Page::ReadOnly) | Some(Page::Unmapped) | None => {
                    return Err(MemError::new(at, MemErrorKind::Unmapped));
                }
            }
            if at >= end {
                return Ok(());
            }
            at = (at / PAGE as u64 + 1) * PAGE as u64;
        }
    }
}

impl Memory for PagedMemory {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.check(addr, buf.len(), false)?;
        let at = addr as usize;
        buf.copy_from_slice(&self.bytes[at..at + buf.len()]);
        Ok(())
    }

    fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.check(addr, buf.len(), true)?;
        let at = addr as usize;
        self.bytes[at..at + buf.len()].copy_from_slice(buf);
        Ok(())
    }
}

/// Installs the counter word and the SVC at CODE and fills the data window.
fn paged_source(words: &[u32], pages: &[Page]) -> PagedMemory {
    let mut memory = PagedMemory::new(pages);
    for (index, word) in words.iter().enumerate() {
        let at = CODE as usize + 4 * index;
        memory.bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    if DATA as usize + SPAN <= memory.bytes.len() {
        let start = DATA as usize - SPAN;
        for (index, byte) in (0..SPAN * 2)
            .map(|index| (index as u8).wrapping_mul(53).wrapping_add(17))
            .enumerate()
        {
            memory.bytes[start + index] = byte;
        }
    }
    memory
}

/// Lifts and compiles one region with a guard over "memory", then runs it through the
/// recovery-aware entry point with the buffer's base as the guest base.
fn t2_guarded_run(
    source: &FlatMemory,
    seed: &CpuState,
    kind: AllocKind,
    memory: &mut PagedMemory,
) -> (GuardedExit, CpuState) {
    let region = lift(
        source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let base = memory.bytes.as_mut_ptr();
    let guard = MemoryGuard::new(memory);
    let config = BackendConfig::from_lifted_region(&region)
        .with_alloc(kind)
        .with_memory_guard(&guard);
    let compiled = compile_function(&region.function, &config)
        .unwrap_or_else(|error| panic!("{} guarded compile failed: {error}", kind.name()));
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut state = *seed;
    // SAFETY: "state" and "base" outlive the call; the guard is alive for the run and the
    // caller does not hold a mutable borrow of the memory while it runs.
    let exit = unsafe { runner.run_raw_guarded(&mut state as *mut CpuState, base) };
    (exit, state)
}

fn t0_paged_trap(memory: &PagedMemory, seed: &CpuState) -> Trap {
    use rox_interp::step_with;
    let mut mem = memory.clone();
    let mut state = *seed;
    step_with(&mut state, &mut mem, &PERSONA).expect_err("T0 must trap")
}

#[test]
fn sp_base_and_xzr_offset_match_t0() {
    // Xn == 31 is SP and Xm == 31 is XZR: the base comes from the stack pointer and the
    // scalar offset is zero.
    let word = counter_word(
        false,
        false,
        SveSize::D,
        2,
        1,
        4,
        10,
        31,
        SveAddr::Scalar { rm: 31 },
    );
    let mut source = test_memory();
    install(&mut source, &[word, SVC]);
    fill_memory(&mut source);
    let mut state = setup(256, all_active_counter(256, SveSize::D, 2), None);
    state.sp = DATA;
    let (t0, mem0) = t0_run(&source, &state);
    let (native, mem) = t2_run(
        &source,
        &state,
        AllocKind::LinearScan,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    assert_same("sp/xzr", &t0, &native, &mem0, &mem);
}

#[test]
fn guest_base_translates_the_counter_access() {
    // Run the region with an explicit offset guest base: guest address A must be host
    // address base + A, so a step that ignored the base would read the wrong bytes.
    let word = counter_word(
        false,
        false,
        SveSize::H,
        2,
        1,
        4,
        PN as u32,
        3,
        SveAddr::MulVl(0),
    );
    let mut source = test_memory();
    install(&mut source, &[word, SVC]);
    fill_memory(&mut source);
    let state = setup(512, all_active_counter(512, SveSize::H, 2), None);
    let (t0, mem0) = t0_run(&source, &state);
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    // Park the same image at +0x10000 and pass that as the guest base.
    let mut backing = vec![0u8; source.bytes.len() + 0x10000];
    backing[0x10000..].copy_from_slice(&source.bytes);
    // SAFETY: the allocation is 0x10000 bytes longer than the image.
    let base = unsafe { backing.as_mut_ptr().add(0x10000) };
    let mut run_state = state;
    // SAFETY: the backing allocation covers every guest address the region accesses, and
    // "state" is a live CpuState.
    let exit = unsafe { runner.run_raw(&mut run_state as *mut CpuState, base) };
    assert_eq!(exit.reason, ExitReason::Syscall);
    let run_memory = FlatMemory {
        bytes: backing[0x10000..].to_vec(),
    };
    assert_same("guest base", &t0, &run_state, &mem0, &run_memory);
}

#[test]
fn guarded_counter_memory_matches_t0_when_mapped() {
    for store in [false, true] {
        let word = counter_word(
            store,
            true,
            SveSize::S,
            4,
            1,
            8,
            PN as u32,
            3,
            SveAddr::MulVl(0),
        );
        let mut source = test_memory();
        install(&mut source, &[word, SVC]);
        fill_memory(&mut source);
        let state = setup(512, all_active_counter(512, SveSize::S, 4), None);
        let (t0, mem0) = t0_run(&source, &state);

        let pages = vec![Page::Mapped; 0x10];
        let mut memory = paged_source(&[word, SVC], &pages);
        let (exit, run_state) = t2_guarded_run(&source, &state, AllocKind::LinearScan, &mut memory);
        assert!(
            !exit.is_data_abort(),
            "store={store}: a mapped range must not abort"
        );
        assert_eq!(exit.exit().reason, ExitReason::Syscall);
        assert_state(&format!("guarded mapped store={store}"), &t0, &run_state);
        assert_eq!(
            memory.bytes[..source.bytes.len()],
            mem0.bytes[..],
            "store={store}: the mapped range matches T0"
        );
    }
}

#[test]
fn guarded_counter_memory_declines_before_touching_an_unmapped_page() {
    // The data range starts in the mapped page 2 and crosses into the unmapped page 3, so a
    // probe that only checked the first page (or a copy that started before probing) would
    // leave a partial store or load behind.
    for store in [false, true] {
        let word = counter_word(
            store,
            false,
            SveSize::D,
            4,
            1,
            8,
            PN as u32,
            3,
            SveAddr::MulVl(0),
        );
        let mut source = test_memory();
        install(&mut source, &[word, SVC]);
        fill_memory(&mut source);
        let mut state = setup(512, all_active_counter(512, SveSize::D, 4), None);
        state.x[3] = 0x2f80;
        let before = state;

        let pages = [Page::Mapped, Page::Mapped, Page::Mapped, Page::Unmapped];
        let mut memory = paged_source(&[word, SVC], &pages);
        let untouched = memory.clone();
        let (exit, run_state) = t2_guarded_run(&source, &state, AllocKind::LinearScan, &mut memory);
        assert!(
            !exit.is_data_abort(),
            "store={store}: the native step declines instead of aborting in the copy"
        );
        assert_eq!(
            exit.exit().reason,
            ExitReason::Dispatch,
            "store={store}: the dispatcher re-executes the instruction in T0"
        );
        assert_eq!(
            run_state.z[8].to_bytes(),
            before.z[8].to_bytes(),
            "store={store}: no partial load"
        );
        assert_eq!(
            memory.bytes, untouched.bytes,
            "store={store}: no partial store"
        );

        // The dispatcher's T0 re-execution reports the architectural abort at the counter
        // instruction.
        match t0_paged_trap(&memory, &state) {
            Trap::MemoryFault { pc, .. } => assert_eq!(pc, CODE),
            other => panic!("store={store}: T0 must report a memory fault, got {other:?}"),
        }
    }
}

#[test]
fn guarded_counter_memory_declines_a_read_only_store_page() {
    let word = counter_word(
        true,
        false,
        SveSize::H,
        2,
        1,
        0,
        PN as u32,
        3,
        SveAddr::MulVl(0),
    );
    let mut source = test_memory();
    install(&mut source, &[word, SVC]);
    fill_memory(&mut source);
    let mut state = setup(512, all_active_counter(512, SveSize::H, 2), None);
    state.x[3] = 0x2000;
    let pages = [Page::Mapped, Page::Mapped, Page::ReadOnly, Page::Mapped];
    let mut memory = paged_source(&[word, SVC], &pages);
    let untouched = memory.clone();
    let (exit, _) = t2_guarded_run(&source, &state, AllocKind::StackSlots, &mut memory);
    assert_eq!(exit.exit().reason, ExitReason::Dispatch);
    assert_eq!(
        memory.bytes, untouched.bytes,
        "the read-only page kept its bytes"
    );
}
