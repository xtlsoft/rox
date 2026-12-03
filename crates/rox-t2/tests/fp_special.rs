//! Lifted floating-point special values pinned against rox-interp.
//!
//! These are the value bugs the `simd_fp` guest fixture and the operand fuzz below exposed:
//! FRECPS/FRSQRTS of infinity times zero (exactly 2.0 / 1.5, not a NaN), FRSQRTS with a product
//! beyond the binary range (one rounding of (3 - a*b) / 2, not an overflowed 3 - a*b),
//! FRSQRTE of negative infinity (the default NaN) and of a NaN (the quietened NaN, not the
//! default one), FRECPX of a zero (the largest normal exponent, not infinity), UCVTF .4S
//! (rounded once, not twice) and the SIMD&FP scalar FCVT* forms (the integer lands in V`d`,
//! not in X`d`). Each case seeds the operands directly and compares V0..V3, every GPR and the
//! cumulative FPSR flags after the lifted region with rox-interp, for both allocators (and
//! the values with the IR evaluator).

mod common;

use common::*;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const EXIT: u32 = 0x1400_0100; // b +0x400: leaves the region with a bound exit

const INF32: u32 = 0x7f80_0000;
const INF64: u64 = 0x7ff0_0000_0000_0000;

fn lanes32(values: [u32; 4]) -> u128 {
    values.iter().enumerate().fold(0, |acc, (index, &lane)| {
        acc | (u128::from(lane) << (32 * index))
    })
}

fn lanes64(values: [u64; 2]) -> u128 {
    u128::from(values[0]) | (u128::from(values[1]) << 64)
}

/// Runs `word` with V1/V2 seeded through rox-interp, the IR evaluator and generated code,
/// and returns every disagreement (V0..V3, the GPRs and FPSR).
fn compare(label: &str, word: u32, v1: u128, v2: u128) -> Vec<String> {
    let words = [word, EXIT];
    let seed = |state: &mut rox_state::CpuState| {
        state.fpcr = 0;
        state.fpsr = 0;
        state.x[0] = 0xdead_beef_dead_beef;
        state.set_vr(0, 0x1111_2222_3333_4444_5555_6666_7777_8888);
        state.set_vr(1, v1);
        state.set_vr(2, v2);
    };
    let mut errors = Vec::new();
    let mut reference_mem = code_memory(&words);
    let mut reference = initial_state(7);
    seed(&mut reference);
    run_interp(&mut reference, &mut reference_mem, 1)
        .unwrap_or_else(|error| panic!("{label}: interp: {error}"));

    let source = code_memory(&words);
    let region = lift_region(
        &source,
        CODE,
        rox_a64::Persona::BASELINE,
        RegionConfig::default(),
    )
    .unwrap_or_else(|error| panic!("{label}: lift: {error}"));

    let mut evaluated = initial_state(7);
    seed(&mut evaluated);
    let mut memory = source.clone();
    run_ir(&region, &mut evaluated, &mut memory)
        .unwrap_or_else(|error| panic!("{label}: evaluator: {error}"));
    if evaluated.vr(0) != reference.vr(0) || evaluated.x != reference.x {
        errors.push(format!(
            "{label} v1={v1:#034x} v2={v2:#034x}: evaluator v0 {:#034x}, interp {:#034x}",
            evaluated.vr(0),
            reference.vr(0)
        ));
    }

    for alloc in [AllocKind::StackSlots, AllocKind::LinearScan] {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(alloc);
        let compiled = compile_function(&region.function, &config)
            .unwrap_or_else(|error| panic!("{label}: {}: {error}", alloc.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut state = initial_state(7);
        seed(&mut state);
        let mut memory = source.clone();
        runner.run(&mut state, &mut memory.bytes);
        for reg in 0..4 {
            if state.vr(reg) != reference.vr(reg) {
                errors.push(format!(
                    "{label} v1={v1:#034x} v2={v2:#034x}: {}: v{reg} = {:#034x}, interp {:#034x}",
                    alloc.name(),
                    state.vr(reg),
                    reference.vr(reg)
                ));
            }
        }
        if state.x != reference.x {
            errors.push(format!("{label}: {}: x", alloc.name()));
        }
        if state.fpsr != reference.fpsr {
            errors.push(format!(
                "{label} v1={v1:#034x} v2={v2:#034x}: {}: fpsr {:#x}, interp {:#x}",
                alloc.name(),
                state.fpsr,
                reference.fpsr
            ));
        }
    }
    errors
}

/// [compare], panicking on the first disagreement.
fn check(label: &str, word: u32, v1: u128, v2: u128) {
    let errors = compare(label, word, v1, v2);
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

const SPECIAL32: [u32; 16] = [
    0,
    0x8000_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0xffc0_0001,
    0x7fa0_0000, // signalling
    0x0000_0003, // subnormal
    0x8040_0000, // subnormal
    0x3fc0_0000, // 1.5
    0xbfc0_0000,
    0x7f7f_ffff,
    0x0080_0000, // smallest normal
    0x4f00_0000, // 2^31
    0x3eaa_aaab, // 1/3
    0xcf80_0000, // -2^32
];

const SPECIAL64: [u64; 14] = [
    0,
    0x8000_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
    0x7ff4_0000_0000_0000, // signalling
    0x0000_0000_0000_0003,
    0x3ff8_0000_0000_0000,
    0xbff8_0000_0000_0000,
    0x7fef_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x43e0_0000_0000_0000, // 2^63
    0x3fd5_5555_5555_5555,
    0x41e0_0000_0000_0000, // 2^31
];

/// A deterministic xorshift stream.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// One lane: usually a special value, sometimes random bits near 1.0 or anywhere.
    fn lane(&mut self, double: bool) -> u64 {
        let choice = self.next();
        let random = self.next();
        match (choice % 8, double) {
            (0, true) => random,
            (0, false) => random & 0xffff_ffff,
            (1, true) => (random & 0x800f_ffff_ffff_ffff) | 0x3fe0_0000_0000_0000,
            (1, false) => (random & 0x807f_ffff) | 0x3f00_0000,
            (_, true) => SPECIAL64[(random % SPECIAL64.len() as u64) as usize],
            (_, false) => u64::from(SPECIAL32[(random % SPECIAL32.len() as u64) as usize]),
        }
    }

    fn lanes(&mut self, double: bool) -> u128 {
        if double {
            lanes64([self.lane(true), self.lane(true)])
        } else {
            lanes32([
                self.lane(false) as u32,
                self.lane(false) as u32,
                self.lane(false) as u32,
                self.lane(false) as u32,
            ])
        }
    }
}

#[test]
fn special_operands_raise_the_interpreter_fpsr_flags() {
    // sz/size bit 22 selects binary64 in every encoding below.
    let words: &[u32] = &[
        // Packed three-same: fadd, fsub, fmul, fdiv, fmax, fmin, fmaxnm, fminnm, fmulx,
        // fabd, faddp, fmla, fmls, frecps, frsqrts, fcmeq, fcmge, fcmgt, facge, facgt.
        0x4E22_D420,
        0x4EA2_D420,
        0x6E22_DC20,
        0x6E22_FC20,
        0x4E22_F420,
        0x4EA2_F420,
        0x4E22_C420,
        0x4EA2_C420,
        0x4E22_DC20,
        0x6EA2_D420,
        0x6E22_D420,
        0x4E22_CC20,
        0x4EA2_CC20,
        0x4E22_FC20,
        0x4EA2_FC20,
        0x4E22_E420,
        0x6E22_E420,
        0x6EA2_E420,
        0x6E22_EC20,
        0x6EA2_EC20,
        0x0E22_D420,
        0x2E22_FC20,
        0x0E22_F420,
        0x4E62_D420,
        0x6E62_FC20,
        0x4E62_F420,
        0x4EE2_C420,
        0x4E62_DC20,
        0x4E62_FC20,
        0x6E62_E420,
        // Packed two-register: fsqrt, frint{n,p,m,z,a,x,i}, frecpe, frsqrte, fcvt{ns,nu,
        // ps,pu,ms,mu,zs,zu,as,au}, scvtf, ucvtf, fcmgt/ge/eq/le/lt #0, fabs, fneg, fcvtn,
        // fcvtl, fcvtxn.
        0x6EA1_F820,
        0x4E21_8820,
        0x4EA1_8820,
        0x4E21_9820,
        0x4EA1_9820,
        0x6E21_8820,
        0x6E21_9820,
        0x6EA1_9820,
        0x4EA1_D820,
        0x6EA1_D820,
        0x4E21_A820,
        0x6E21_A820,
        0x4EA1_A820,
        0x6EA1_A820,
        0x4E21_B820,
        0x6E21_B820,
        0x4EA1_B820,
        0x6EA1_B820,
        0x4E21_C820,
        0x6E21_C820,
        0x4E21_D820,
        0x6E21_D820,
        0x4EA0_C820,
        0x6EA0_C820,
        0x4EA0_D820,
        0x6EA0_D820,
        0x4EA0_E820,
        0x4EA0_F820,
        0x6EA0_F820,
        0x2EA1_F820,
        0x6EE1_F820,
        0x4E61_8820,
        0x4E61_A820,
        0x6EE1_B820,
        0x0E61_6820,
        0x0E21_7820,
        0x2E61_6820,
        0x0E21_6820,
        0x4F3C_FC20,
        0x6F3C_FC20,
        0x4F3C_E420,
        // Scalar: fadd, fsub, fmul, fdiv, fmax, fmin, fmaxnm, fminnm, fnmul, fsqrt, frint*,
        // fcvt between widths, fcmp/fcmpe into flags, fmadd, fmulx, frecps, frecpe, frecpx,
        // fcvtzs/fcvtzu to a GPR and to a vector register.
        0x1E22_2820,
        0x1E22_3820,
        0x1E22_0820,
        0x1E22_1820,
        0x1E22_4820,
        0x1E22_5820,
        0x1E22_6820,
        0x1E22_7820,
        0x1E22_8820,
        0x1E21_C020,
        0x1E24_4020,
        0x1E25_C020,
        0x1E26_4020,
        0x1E27_4020,
        0x1E22_C020,
        0x1E62_4020,
        0x1E23_C020,
        0x1E62_2820,
        0x1E62_1820,
        0x1E62_4820,
        0x1E61_C020,
        0x1F02_0C20,
        0x1F42_0C20,
        0x5E22_DC20,
        0x5E22_FC20,
        0x5EA1_D820,
        0x5EA1_F820,
        0x1E38_0020,
        0x1E39_0020,
        0x9E78_0020,
        0x9E79_0020,
        0x1E78_0020,
        0x5EA1_B820,
        0x5EE1_B820,
        0x1E24_0020,
        0x1E20_C020,
    ];
    let mut stream = Stream(0x9e37_79b9_7f4a_7c15);
    let mut errors = Vec::new();
    for &word in words {
        // rox-interp is the oracle: an encoding it cannot execute is skipped (and listed).
        {
            let code = [word, EXIT];
            let mut mem = code_memory(&code);
            let mut probe = initial_state(7);
            if run_interp(&mut probe, &mut mem, 1).is_err() {
                eprintln!("skipping {word:#010x}: not executable by rox-interp");
                continue;
            }
        }
        // Bit 22 is sz for the packed/scalar-SIMD forms and type<0> for the scalar FP group.
        let double = word & (1 << 22) != 0;
        for round in 0..48 {
            let v1 = stream.lanes(double);
            let v2 = stream.lanes(double);
            errors.extend(compare(
                &format!("{word:#010x} round {round}"),
                word,
                v1,
                v2,
            ));
        }
    }
    assert!(
        errors.is_empty(),
        "{} disagreements:\n{}",
        errors.len(),
        errors.join("\n")
    );
}

#[test]
fn reciprocal_steps_of_infinity_times_zero_match_the_interpreter() {
    let a = lanes32([INF32, 0x8000_0000, 0x3f80_0000, 0x7fc0_0000]);
    let b = lanes32([0, 0xff80_0000, 0x4000_0000, INF32]);
    check("frecps.4s", 0x4E22_FC20, a, b);
    check("frsqrts.4s", 0x4EA2_FC20, a, b);
    check("frecps.2s", 0x0E22_FC20, a, b);
    let a = lanes64([INF64, 0x8000_0000_0000_0000]);
    let b = lanes64([0, 0xfff0_0000_0000_0000]);
    check("frecps.2d", 0x4E62_FC20, a, b);
    check("frsqrts.2d", 0x4EE2_FC20, a, b);
    check(
        "frecps.2d nan",
        0x4E62_FC20,
        lanes64([INF64, 0x7ff8_0000_0000_0001]),
        0,
    );
    // The scalar forms, both widths and both operand orders.
    check("frecps s", 0x5E22_FC20, u128::from(INF32), 0);
    check("frsqrts s", 0x5EA2_FC20, 0, u128::from(0xff80_0000u32));
    check("frecps d", 0x5E62_FC20, 0, u128::from(INF64));
    check("frsqrts d", 0x5EE2_FC20, u128::from(INF64 | 1 << 63), 0);
    check("frecps s nan", 0x5E22_FC20, u128::from(0x7fc0_0001u32), 0);
}

#[test]
fn estimate_special_values_match_the_interpreter() {
    let values = lanes32([0xff80_0000, INF32, 0x8000_0000, 0x4040_0000]);
    check("frsqrte.4s", 0x6EA1_D820, values, 0);
    check("frecpe.4s", 0x4EA1_D820, values, 0);
    check(
        "frsqrte.2d",
        0x6EE1_D820,
        lanes64([0xfff0_0000_0000_0000, 0x8000_0000_0000_0000]),
        0,
    );
    for value in [0x8000_0000u32, 0, 1, 0x8000_0001, INF32, 0xff80_0000] {
        check(
            &format!("frecpx s {value:#x}"),
            0x5EA1_F820,
            u128::from(value),
            0,
        );
    }
    for value in [0x8000_0000_0000_0000u64, 0, 3, INF64] {
        check(
            &format!("frecpx d {value:#x}"),
            0x5EE1_F820,
            u128::from(value),
            0,
        );
    }
}

#[test]
fn scalar_simd_conversions_write_the_vector_register() {
    for word in [
        0x5E21_A820u32, // fcvtns s0, s1
        0x7E21_A820,    // fcvtnu s0, s1
        0x5EA1_A820,    // fcvtps s0, s1
        0x5E21_B820,    // fcvtms s0, s1
        0x5EA1_B820,    // fcvtzs s0, s1
        0x7EA1_B820,    // fcvtzu s0, s1
        0x5E21_C820,    // fcvtas s0, s1
    ] {
        for value in [0x3fc0_0000u32, 0xbf00_0000, INF32, 0x7fc0_0000] {
            check(
                &format!("{word:#010x} {value:#x}"),
                word,
                u128::from(value),
                0,
            );
        }
    }
    for word in [
        0x5E61_A820u32, // fcvtns d0, d1
        0x5E61_B820,    // fcvtms d0, d1
        0x5EE1_B820,    // fcvtzs d0, d1
        0x7EE1_B820,    // fcvtzu d0, d1
    ] {
        for value in [0x3ff8_0000_0000_0000u64, 0xbfe0_0000_0000_0000, INF64] {
            check(
                &format!("{word:#010x} {value:#x}"),
                word,
                u128::from(value),
                0,
            );
        }
    }
}

#[test]
fn unsigned_integer_conversions_round_once() {
    // 0xC000017F: converting the low 31 bits first rounds 0x4000017F up to a tie that the
    // second rounding then breaks the wrong way (double rounding).
    let values = lanes32([0xC000_017F, 0xFFFF_FFFF, 0x8000_0081, 0x7FFF_FFC0]);
    check("ucvtf.4s", 0x6E21_D820, values, 0);
    check("ucvtf.2s", 0x2E21_D820, values, 0);
    check("scvtf.4s", 0x4E21_D820, values, 0);
    let values = lanes64([0xC000_0000_0000_17FF, 0xFFFF_FFFF_FFFF_FFFF]);
    check("ucvtf.2d", 0x6E61_D820, values, 0);
    check("scvtf.2d", 0x4E61_D820, values, 0);
    check(
        "ucvtf.2d b",
        0x6E61_D820,
        lanes64([0x8000_0000_0000_0401, 0x0020_0000_0000_0001]),
        0,
    );
}
