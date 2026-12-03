//! Native T2 lowering for the FEAT_SME2 permute, select and rounding-shift groups.
//!
//! Each case installs one instruction followed by an SVC, seeds the complete architectural
//! state (all Z and P registers, ZA, SVCR and the streaming length) and compares the per-lane
//! model, the test-only IR evaluator, T0 and the compiled region under both allocators. The
//! helper configuration is compared too, so the only difference between runs is which step the
//! lifted call names.

mod common;

use common::CODE;
use rox_a64::{Persona, Sme2PermuteOp, Sme2RshrOp, SveSize};
use rox_ir::{CallTarget, Terminator};
use rox_mem::{FlatMemory, Memory};
use rox_state::{CpuState, PReg, SVCR_SM, ZReg};
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledFunction, CompiledRunner, ExitReason, compile_function,
};
use rox_t2::lifter::{LiftedRegion, RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];
const PERSONA: Persona = Persona::MAX;
const VLS: [u32; 3] = [128, 256, 512];
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;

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
    size: SveSize,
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
    let _ = size;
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

fn test_memory() -> FlatMemory {
    FlatMemory::new(0x1_0000)
}

fn install(mem: &mut FlatMemory, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        mem.write_u32(CODE + 4 * index as u64, *word).unwrap();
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
    state.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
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
        state.x[reg] = 0x0102_0304_0506_0708u64
            .wrapping_mul(reg as u64 + 1)
            .wrapping_add(0x11);
    }
    state.sp = 0x7000;
    state
}

fn t0_run(source: &FlatMemory, seed: &CpuState) -> CpuState {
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
    state
}

fn lift(source: &FlatMemory, config: RegionConfig) -> LiftedRegion {
    lift_region(source, CODE, PERSONA, config).expect("the region lifts")
}

fn compile(region: &LiftedRegion, kind: AllocKind) -> CompiledFunction {
    let config = BackendConfig::from_lifted_region(region).with_alloc(kind);
    compile_function(&region.function, &config)
        .unwrap_or_else(|error| panic!("{} compile failed: {error}", kind.name()))
}

fn t2_run(source: &FlatMemory, seed: &CpuState, kind: AllocKind, config: RegionConfig) -> CpuState {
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
        "{}: the region stops on the SVC",
        kind.name()
    );
    state
}

fn assert_same(label: &str, t0: &CpuState, t2: &CpuState) {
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
    assert_eq!(t0.za, t2.za, "{label}: za");
}

/// Runs one instruction through the evaluator, T0 and both allocators, native and helper.
fn check_case(label: &str, words: &[u32], state: &CpuState) {
    let mut source = test_memory();
    install(&mut source, words);
    let t0 = t0_run(&source, state);

    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let mut evaluated = *state;
    let mut evaluated_mem = source.clone();
    common::run_ir(&region, &mut evaluated, &mut evaluated_mem).expect("the evaluator runs");
    for reg in 0..32 {
        assert_eq!(
            evaluated.z[reg].to_bytes(),
            t0.z[reg].to_bytes(),
            "{label}: evaluator z{reg}"
        );
    }

    for kind in ALLOCATORS {
        let native = t2_run(
            &source,
            state,
            kind,
            RegionConfig {
                sve_native: true,
                ..RegionConfig::default()
            },
        );
        assert_same(&format!("{label} [native {}]", kind.name()), &t0, &native);
        let helper = t2_run(
            &source,
            state,
            kind,
            RegionConfig {
                sve_native: false,
                ..RegionConfig::default()
            },
        );
        assert_same(&format!("{label} [helper {}]", kind.name()), &t0, &helper);
    }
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

#[test]
fn sme2_families_use_the_native_helper_id() {
    let mut source = test_memory();
    install(
        &mut source,
        &[
            sel_word(SveSize::H, 3, false, 0, 2, 4),
            permute2_word(Sme2PermuteOp::Zip, SveSize::S, false, 8, 12, 13),
            permute4_word(Sme2PermuteOp::Uzp, SveSize::B, false, 16, 20),
            rshr2_word(Sme2RshrOp::Sq, 5, 24, 26),
            SVC,
        ],
    );
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let ids = helper_ids(&region);
    assert!(
        ids.contains(&rox_t2::NATIVE_SVE_HELPER_ID),
        "the native id is used: {ids:?}"
    );
    assert!(!ids.contains(&0), "no interpreter helper: {ids:?}");

    let off = lift(
        &source,
        RegionConfig {
            sve_native: false,
            ..RegionConfig::default()
        },
    );
    assert!(
        helper_ids(&off).iter().all(|id| *id == 0),
        "the switch restores the interpreter: {:?}",
        helper_ids(&off)
    );
}

#[test]
fn sel_matches_t0_at_every_svl_and_group() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            for nreg4 in [false, true] {
                for pn in [0u32, 1, 5, 7] {
                    let label = format!("sel {size:?} nreg4={nreg4} pn{pn} vl{vl}");
                    let word = if nreg4 {
                        sel_word(size, pn, true, 0, 4, 8)
                    } else {
                        sel_word(size, pn, false, 0, 2, 4)
                    };
                    check_case(&label, &[word, SVC], &seed(vl));
                }
            }
        }
    }
}

#[test]
fn zip_uzp_match_t0_at_every_svl_and_shape() {
    for vl in VLS {
        for op in [Sme2PermuteOp::Zip, Sme2PermuteOp::Uzp] {
            for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
                for quad in [false, true] {
                    // A 128-bit element needs two registers' worth of SVL, so the two-register
                    // quad form is UNDEFINED at SVL = 128 and is not exercised here.
                    if quad && (vl < 256 || size != SveSize::B) {
                        continue;
                    }
                    let label = format!("permute {op:?} {size:?} quad={quad} vl{vl}");
                    let words = if nreg4(vl, size, quad) {
                        [
                            permute4_word(op, size, quad, 0, 4),
                            permute4_word(op, size, quad, 8, 12),
                            SVC,
                        ]
                    } else {
                        [
                            permute2_word(op, size, quad, 0, 2, 3),
                            permute2_word(op, size, quad, 8, 10, 11),
                            SVC,
                        ]
                    };
                    check_case(&label, &words, &seed(vl));
                }
            }
        }
    }
}

/// Whether the four-register form fits the current SVL.
fn nreg4(vl: u32, size: SveSize, quad: bool) -> bool {
    let esize = if quad { 128 } else { size.bits() };
    let four = vl >= 4 * esize;
    // Alternate the two- and four-register classes over the SVLs that admit both.
    four && (vl / esize).is_multiple_of(2)
}

#[test]
fn rshr_matches_t0_at_every_svl_and_class() {
    for vl in VLS {
        for op in [Sme2RshrOp::Sq, Sme2RshrOp::SqU, Sme2RshrOp::Uq] {
            for shift in [1u32, 3, 8, 16] {
                let label = format!("rshr {op:?} 2reg #{shift} vl{vl}");
                check_case(&label, &[rshr2_word(op, shift, 0, 2), SVC], &seed(vl));
            }
            for interleaved in [false, true] {
                for shift in [1u32, 5, 9, 16, 24, 32] {
                    let label =
                        format!("rshr {op:?} 4reg interleaved={interleaved} #{shift} vl{vl}");
                    check_case(
                        &label,
                        &[
                            rshr4_word(op, SveSize::B, SveSize::S, interleaved, shift, 0, 8),
                            SVC,
                        ],
                        &seed(vl),
                    );
                }
                for shift in [1u32, 9, 32, 33, 40, 64] {
                    let label =
                        format!("rshr {op:?} 4reg .D interleaved={interleaved} #{shift} vl{vl}");
                    check_case(
                        &label,
                        &[
                            rshr4_word(op, SveSize::H, SveSize::D, interleaved, shift, 0, 8),
                            SVC,
                        ],
                        &seed(vl),
                    );
                }
            }
        }
    }
}

#[test]
fn rshr_records_the_destination_v_alias() {
    let mut source = test_memory();
    install(&mut source, &[rshr2_word(Sme2RshrOp::Sq, 5, 6, 8), SVC]);
    let state = seed(512);
    let native = t2_run(
        &source,
        &state,
        AllocKind::LinearScan,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    assert_eq!(native.v[6], native.z[6].low_u128());
    assert!(native.v[5] != native.z[5].low_u128());
}

#[test]
fn aliasing_destinations_match_t0() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            // SEL writes the destination group that also feeds it.
            check_case(
                &format!("sel alias {size:?} vl{vl}"),
                &[sel_word(size, 2, false, 4, 4, 5), SVC],
                &seed(vl),
            );
            // ZIP with the destination group equal to the source group.
            check_case(
                &format!("zip alias {size:?} vl{vl}"),
                &[permute2_word(Sme2PermuteOp::Zip, size, false, 2, 2, 3), SVC],
                &seed(vl),
            );
            // UZP with one destination equal to a source.
            check_case(
                &format!("uzp alias {size:?} vl{vl}"),
                &[permute2_word(Sme2PermuteOp::Uzp, size, false, 2, 3, 2), SVC],
                &seed(vl),
            );
        }
        // RSHR destination equal to the first source register.
        check_case(
            &format!("rshr alias vl{vl}"),
            &[rshr2_word(Sme2RshrOp::Sq, 5, 2, 2), SVC],
            &seed(vl),
        );
    }
}

#[test]
fn sel_counter_expansion_covers_the_edge_values() {
    let counters: [u16; 10] = [
        0x0000, 0x8000, 0x0001, 0x0002, 0x0003, 0x0007, 0x000f, 0x0010, 0x00f8, 0xffff,
    ];
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            for (index, counter) in counters.iter().enumerate() {
                let mut state = seed(vl);
                state.set_pr(8, u32::from(*counter));
                let label = format!("sel counter {counter:#06x} {size:?} vl{vl} #{index}");
                check_case(&label, &[sel_word(size, 0, false, 0, 2, 4), SVC], &state);
            }
        }
    }
}
