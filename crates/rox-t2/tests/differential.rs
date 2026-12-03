mod common;

use common::*;
use rox_a64::Persona;
use rox_t2::lifter::{RegionConfig, lift_region};

fn hand_cases() -> Vec<Vec<u32>> {
    vec![
        // Move-wide and immediate arithmetic.
        vec![
            movz(0, 0x1234, 0, true),
            movk(0, 0xabcd, 16, true),
            addsub_imm(0, 0, 1, false, false, false, true),
            exit_branch(),
        ],
        vec![
            movn(0, 0, 0, false),
            addsub_imm(0, 0, 3, false, false, false, false),
            exit_branch(),
        ],
        // ADDS/SUBS and CMP/CMN aliases.
        vec![
            movz(1, 0xffff, 0, true),
            addsub_imm(2, 1, 1, false, false, true, true),
            exit_branch(),
        ],
        vec![
            movz(1, 7, 0, true),
            movz(2, 7, 0, true),
            addsub_reg(31, 1, 2, 0, 0, true, true, true),
            exit_branch(),
        ],
        vec![
            movz(0, 5, 0, false),
            movz(1, 9, 0, false),
            addsub_reg(2, 0, 1, 0, 2, false, true, false),
            exit_branch(),
        ],
        // Shifted-register variants.
        vec![
            movz(0, 0x8000, 0, true),
            movz(1, 3, 0, true),
            addsub_reg(2, 0, 1, 0, 4, false, false, true),
            exit_branch(),
        ],
        vec![
            movz(0, 0x8000, 0, true),
            movz(1, 3, 0, true),
            addsub_reg(2, 0, 1, 1, 4, true, false, true),
            exit_branch(),
        ],
        // AND/ORR/EOR (immediate) with Rd = 31 write SP; ANDS (TST) discards. The `mov x3, sp`
        // makes the new SP visible in a GPR too.
        vec![
            movz(1, 0x1234, 16, true),
            movk(1, 0x5678, 0, true),
            logical_imm(31, 1, 0xffff_ffff_ffff_ff80, 0, true),
            addsub_imm(3, 31, 0, false, false, false, true),
            logical_imm(31, 1, 0x40, 1, true),
            addsub_imm(4, 31, 0, false, false, false, true),
            logical_imm(31, 1, 0x80, 3, true),
            logical_imm(31, 1, 0xffff_fff0, 0, false),
            addsub_imm(5, 31, 0, false, false, false, true),
            exit_branch(),
        ],
        // Logical immediate and shifted register, with TST.
        vec![
            movz(0, 0x1234, 0, true),
            logical_imm(0, 0, 0xff, 0, true),
            logical_imm(0, 0, 0xf0, 1, true),
            exit_branch(),
        ],
        vec![
            movz(0, 0x1234, 0, true),
            movz(1, 0x00ff, 0, true),
            logical_reg(2, 0, 1, 0, 0, 0, true),
            logical_reg(3, 0, 1, 0, 0, 1, true),
            logical_reg(4, 0, 1, 0, 0, 2, true),
            logical_reg(5, 0, 1, 0, 0, 4, true),
            exit_branch(),
        ],
        vec![
            movz(4, 0xff, 0, false),
            logical_imm(31, 4, 0x0f, 3, false),
            exit_branch(),
        ],
        // Conditional selects.
        vec![
            movz(0, 1, 0, true),
            movz(1, 2, 0, true),
            movz(2, 3, 0, true),
            addsub_reg(31, 0, 1, 0, 0, true, true, true),
            cond_select(3, 1, 2, 10, 0, true),
            cond_select(4, 1, 2, 10, 1, true),
            cond_select(5, 1, 2, 10, 2, true),
            cond_select(6, 1, 2, 10, 3, true),
            exit_branch(),
        ],
        // Memory: unsigned offset.
        vec![
            movz(0, 0x1234, 0, true),
            ldst_unsigned(0, 20, 8, 16, false, false, true),
            ldst_unsigned(1, 20, 8, 16, true, false, true),
            exit_branch(),
        ],
        // Memory: narrow loads with sign extension.
        vec![
            movz(0, 0x00ff, 0, true),
            ldst_unsigned(0, 20, 1, 3, false, false, false),
            ldst_unsigned(1, 20, 1, 3, true, true, true),
            ldst_unsigned(2, 20, 1, 3, true, true, false),
            ldst_unsigned(3, 20, 1, 3, true, false, false),
            exit_branch(),
        ],
        // Memory: pre/post index and SP base.
        vec![
            movz(0, 0xbeef, 0, true),
            ldst_indexed(0, 20, 8, 8, false, false, true, true),
            ldst_indexed(1, 20, 8, -8, true, false, true, false),
            exit_branch(),
        ],
        vec![
            movz(0, 0x55, 0, true),
            ldst_indexed(0, 31, 8, -8, false, false, true, true),
            ldst_indexed(1, 31, 8, 8, true, false, true, false),
            exit_branch(),
        ],
        // Same register as base and destination for a post-index load, then a pre-index
        // store from the same register.
        vec![
            movz(0, 0x1357, 0, true),
            ldst_indexed(20, 20, 8, 8, true, false, true, false),
            ldst_indexed(20, 20, 8, 8, false, false, true, true),
            exit_branch(),
        ],
        // XZR as a store value, and a zero-extending W load.
        vec![
            movz(0, 0xaaaa, 0, true),
            ldst_unsigned(31, 20, 8, 0, false, false, true),
            ldst_unsigned(0, 20, 4, 0, true, false, false),
            exit_branch(),
        ],
        // W-form SP arithmetic and the ADD (immediate) Rd=31 -> SP quirk.
        vec![
            movz(1, 0x100, 0, true),
            addsub_imm(31, 31, 16, false, false, false, false),
            addsub_imm(31, 1, 1, false, false, false, true),
            exit_branch(),
        ],
        // Equal-operand SUBS: architecturally C = 1.
        vec![
            movz(1, 0x55, 0, true),
            addsub_reg(0, 1, 1, 0, 0, true, true, true),
            exit_branch(),
        ],
        // MOVK to XZR reads zero and discards the write.
        vec![movk(31, 1, 0, true), exit_branch()],
        // Branch: unconditional.
        vec![exit_branch()],
        // Branch: compare and branch (taken; the branch is the last instruction).
        vec![cbz(1, 8, false, true)],
        // Branch: B.cond taken and not taken.
        vec![addsub_reg(31, 1, 2, 0, 0, true, true, true), b_cond(0, 8)],
        // Branch: test bit.
        vec![tbz(1, 3, 8, true)],
        // A direct call is a dispatch exit to the callee. Indirect calls and returns have no
        // statically known target, so they are covered by the dispatcher tests in lifter.rs
        // (differential_dispatch), which finish them with one T0 step exactly as the CLI does.
        vec![bl(8)],
    ]
}

#[test]
fn hand_written_sequences_match_interp() {
    for (index, words) in hand_cases().iter().enumerate() {
        let seed = index as u64 + 1;
        let steps = words.len();
        differential(words, seed, steps).unwrap();
    }
}

fn random_shift(rng: &mut Rng, is64: bool) -> u32 {
    let slots = if is64 { 4 } else { 2 };
    16 * rng.below(slots) as u32
}

fn random_arith(seed: u64, count: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed ^ 0x5a5a_1234);
    let mut words = Vec::new();
    for _ in 0..count {
        let is64 = rng.below(2) == 0;
        let rd = rng.below(19) as u32;
        let rn = rng.below(19) as u32;
        let rm = rng.below(19) as u32;
        words.push(match rng.below(15) {
            0 => movz(
                rd,
                rng.next() as u16 as u32,
                random_shift(&mut rng, is64),
                is64,
            ),
            1 => movn(
                rd,
                rng.next() as u16 as u32,
                random_shift(&mut rng, is64),
                is64,
            ),
            2 => movk(
                rd,
                rng.next() as u16 as u32,
                random_shift(&mut rng, is64),
                is64,
            ),
            3 => addsub_imm(
                rd,
                rn,
                rng.below(0x1000) as u32,
                rng.below(2) == 0,
                rng.below(2) == 0,
                rng.below(2) == 0,
                is64,
            ),
            4 => addsub_reg(
                rd,
                rn,
                rm,
                rng.below(3) as u32,
                rng.below(32) as u32,
                rng.below(2) == 0,
                rng.below(2) == 0,
                is64,
            ),
            5 => {
                let tables: [&[u64]; 2] = [
                    &[0xff, 0xffff, 0x5555_5555, 0x0f0f_0f0f, 0xaaaa_aaaa],
                    &[
                        0xff,
                        0xffff,
                        0x5555_5555_5555_5555,
                        0x0f0f_0f0f_0f0f_0f0f,
                        0xaaaa_aaaa_aaaa_aaaa,
                    ],
                ];
                let table = tables[usize::from(is64)];
                let mask = table[rng.below(table.len() as u64) as usize];
                logical_imm(rd, rn, mask, rng.below(4) as u32, is64)
            }
            6 => logical_reg(
                rd,
                rn,
                rm,
                rng.below(4) as u32,
                rng.below(32) as u32,
                rng.below(8) as u32,
                is64,
            ),
            7 => cond_select(rd, rn, rm, rng.below(16) as u32, rng.below(4) as u32, is64),
            8 => addsub_imm(
                rd,
                rn,
                rng.below(0x1000) as u32,
                false,
                rng.below(2) == 0,
                true,
                is64,
            ),
            9 => NOP,
            10 => logical_imm(rd, rn, 0xff, 3, is64),
            11 => {
                let bits = if is64 { 64u32 } else { 32u32 };
                bitfield(
                    rd,
                    rn,
                    rng.below(u64::from(bits)) as u32,
                    rng.below(u64::from(bits)) as u32,
                    rng.below(3) as u32,
                    is64,
                )
            }
            12 => {
                let bits = if is64 { 64u32 } else { 32u32 };
                extract(rd, rn, rm, rng.below(u64::from(bits)) as u32, is64)
            }
            13 => {
                // Every image the IR can materialise.
                let images = [
                    0u32, 0b0010, 0b0011, 0b0100, 0b0110, 0b0111, 0b1000, 0b1001, 0b1010,
                ];
                let image = images[rng.below(images.len() as u64) as usize];
                cond_compare(
                    rn,
                    rm,
                    rng.below(32) as u32,
                    rng.below(16) as u32,
                    image,
                    rng.below(2) == 0,
                    is64,
                    rng.below(2) == 0,
                )
            }
            _ => movz(rd, rng.next() as u16 as u32, 0, is64),
        });
    }
    words.push(exit_branch());
    words
}

fn random_memory(seed: u64, count: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed ^ 0x1234_9999);
    let mut words = Vec::new();
    for _ in 0..count {
        let base = 20 + rng.below(4) as u32;
        let rt = rng.below(20) as u32;
        let size = [1u8, 2, 4, 8][rng.below(4) as usize];
        let load = rng.below(2) == 0;
        let signed = size < 8 && rng.below(2) == 0;
        let reg64 = size == 8 || rng.below(2) == 0;
        let (prefix, word) = match rng.below(5) {
            0 => {
                let offset = (rng.below(16) * u64::from(size)) as i64;
                (
                    None,
                    ldst_unsigned(rt, base, size, offset, load, signed, reg64),
                )
            }
            1 => {
                let offset = rng.below(33) as i64 - 16;
                (
                    None,
                    ldst_indexed(rt, base, size, offset, load, signed, reg64, true),
                )
            }
            2 => {
                let offset = rng.below(33) as i64 - 16;
                (
                    None,
                    ldst_indexed(rt, base, size, offset, load, signed, reg64, false),
                )
            }
            3 => {
                // A pair in a random mode; 32-bit pairs need no sign extension.
                let rt2 = 20 + rng.below(4) as u32;
                let mode = rng.below(3) as u32;
                let offset = (rng.below(5) * u64::from(size)) as i64;
                (None, ldst_pair(rt, rt2, base, size, offset, load, mode))
            }
            _ => {
                // A register-offset access with a small index built just before it.
                let index = 2 + rng.below(10) as u32;
                let amount = (rng.below(8) * u64::from(size) + 1) as u32;
                let options = [
                    (0b011u32, false),
                    (0b011, true),
                    (0b010, true),
                    (0b110, true),
                    (0b111, false),
                ];
                let (option, s) = options[rng.below(5) as usize];
                let reg64 = size == 8 || rng.below(2) == 0;
                (
                    Some(movz(index, amount, 0, true)),
                    ldst_reg(rt, base, index, size, load, signed, reg64, option, s),
                )
            }
        };
        if let Some(prefix) = prefix {
            words.push(prefix);
        }
        words.push(word);
    }
    words.push(exit_branch());
    words
}

#[test]
fn random_arithmetic_sequences_match_interp() {
    for seed in 0..64u64 {
        let count = 1 + (seed as usize % 8);
        let words = random_arith(seed, count);
        let steps = words.len();
        differential(&words, seed, steps).unwrap();
    }
}

#[test]
fn random_memory_sequences_match_interp() {
    for seed in 0..40u64 {
        let count = 1 + (seed as usize % 6);
        let words = random_memory(seed, count);
        let steps = words.len();
        differential(&words, seed, steps).unwrap();
    }
}

/// Materialises an immediate in one register, low half first.
fn load_imm(rd: u32, value: u64, is64: bool) -> Vec<u32> {
    let halves = if is64 { 4 } else { 2 };
    let mut words = Vec::new();
    for half in 0..halves {
        let part = ((value >> (16 * half)) & 0xffff) as u32;
        let shift = 16 * half;
        words.push(if half == 0 {
            movz(rd, part, shift, is64)
        } else {
            movk(rd, part, shift, is64)
        });
    }
    words
}

fn divide_sequence(lhs: u64, rhs: u64, signed: bool, is64: bool) -> Vec<u32> {
    let mut words = load_imm(1, lhs, is64);
    words.extend(load_imm(2, rhs, is64));
    words.push(divide(0, 1, 2, signed, is64));
    // A second divide with the operands reversed covers swapped sources and a different dest.
    words.push(divide(3, 2, 1, signed, is64));
    words.push(exit_branch());
    words
}

/// A counted loop whose body divides the induction variable and accumulates the quotient.
///
/// Layout (index, not address): 0..=3 setup, 4 add, 5 divide, 6 accumulate, 7 SUBS counter,
/// 8 B.NE back to 4, 9 out-of-region exit. The back-edge makes the divide loop-carried guest
/// state rather than a single straight-line operation.
fn divide_loop_words(iterations: u32, divisor: u64, signed: bool, is64: bool) -> Vec<u32> {
    let mut words = vec![movz(0, 0, 0, is64), movz(1, iterations, 0, is64)];
    words.extend(load_imm(2, divisor, is64));
    words.push(movz(3, 0, 0, is64));
    words.push(addsub_imm(0, 0, 1, false, false, false, is64));
    words.push(divide(4, 0, 2, signed, is64));
    words.push(addsub_reg(3, 3, 4, 0, 0, false, false, is64));
    words.push(addsub_imm(1, 1, 1, false, true, true, is64));
    words.push(b_cond(1, -16));
    words.push(exit_branch());
    words
}

#[test]
fn divide_sequences_match_interp() {
    // Positive, zero, negative, minimum and all-ones operands at both widths.
    let pairs: [(u64, u64); 12] = [
        (7, 3),
        (0, 3),
        (3, 0),
        (0, 0),
        (1, 1),
        (0x8000_0000_0000_0000, 0xffff_ffff_ffff_ffff),
        (0xffff_ffff_ffff_fffe, 3),
        (0xffff_ffff_ffff_fffa, 7),
        (u64::MAX, 1),
        (123_456_789, 1_000),
        (0x7fff_ffff_ffff_ffff, 2),
        (0x8000_0000, 0xffff_ffff_ffff_ffff),
    ];
    let mut cases = 0usize;
    for signed in [false, true] {
        for is64 in [false, true] {
            for &(lhs, rhs) in &pairs {
                let (lhs, rhs) = if is64 {
                    (lhs, rhs)
                } else {
                    (lhs & 0xffff_ffff, rhs & 0xffff_ffff)
                };
                let words = divide_sequence(lhs, rhs, signed, is64);
                for seed in 1..=2 {
                    differential_region(&words, seed, 32).unwrap();
                }
                cases += 1;
            }
        }
    }

    // Loops at both widths and signednesses, including a zero divisor (which must not trap and
    // must yield zero on every iteration) and a negative divisor.
    let loops = [
        (9, 7, false, false),
        (9, 7, true, false),
        (9, 0, false, false),
        (9, u64::MAX, true, false),
        (9, 7, false, true),
        (9, 7, true, true),
        (9, 0, true, true),
        (9, u64::MAX, true, true),
    ];
    for (iterations, divisor, signed, is64) in loops {
        let words = divide_loop_words(iterations, divisor, signed, is64);
        for seed in 1..=2 {
            differential_region(&words, seed, 512).unwrap();
        }
        cases += 1;
    }
    assert!(cases >= 40, "only {cases} divide cases");
}

/// A CLZ/CLS/RBIT/REV sequence over `value`; a second destination register covers a distinct
/// destination and keeps the first result live in the exit state.
fn count_sequence(value: u64, selector: u32, is64: bool) -> Vec<u32> {
    let mut words = load_imm(1, value, is64);
    words.push(count_op(0, 1, selector, is64));
    words.push(count_op(2, 1, selector, is64));
    words.push(exit_branch());
    words
}

#[test]
fn count_and_reverse_sequences_match_interp() {
    let values: [u64; 8] = [
        0,
        1,
        0x8000_0000_0000_0000,
        u64::MAX,
        0x0123_4567_89ab_cdef,
        0x0000_0000_8000_0001,
        0xff00_ff00_ff00_ff00,
        0x0000_0000_0000_ffff,
    ];
    let mut cases = 0usize;
    // RBIT (0x0000), REV16 (0x0400), REV32 (0x0800) and CLZ (0x1000) all have W and X forms.
    for selector in [0x0000u32, 0x0400, 0x0800, 0x1000] {
        for is64 in [false, true] {
            for value in values {
                let value = if is64 { value } else { value & 0xffff_ffff };
                let words = count_sequence(value, selector, is64);
                for seed in 1..=2 {
                    differential_region(&words, seed, 16).unwrap();
                }
                cases += 1;
            }
        }
    }
    // REV64 X has no W form.
    for value in values {
        let words = count_sequence(value, 0x0c00, true);
        for seed in 1..=2 {
            differential_region(&words, seed, 16).unwrap();
        }
        cases += 1;
    }
    assert_eq!(cases, 4 * 2 * 8 + 8);
}

#[test]
fn high_multiply_sequences_match_interp() {
    let pairs: [(u64, u64); 10] = [
        (0, 0),
        (1, 1),
        (0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff),
        (0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
        (0x7fff_ffff_ffff_ffff, 2),
        (0xffff_ffff_ffff_fffe, 3),
        (0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
        (0x0000_0001_0000_0000, 0x0000_0000_0001_0000),
        (0x1234_5678, 0x9abc_def0),
        (u64::MAX, 0x8000_0000),
    ];
    let mut cases = 0usize;
    // SMULH/UMULH are 64-bit only; the 32-bit high-multiply encodings are long-multiply
    // aliases that decode as MADD and are covered by the multiply differential tests.
    for signed in [false, true] {
        for &(lhs, rhs) in &pairs {
            let mut words = load_imm(1, lhs, true);
            words.extend(load_imm(2, rhs, true));
            words.push(mul_high(0, 1, 2, signed, true));
            words.push(mul_high(3, 2, 1, signed, true));
            words.push(exit_branch());
            for seed in 1..=2 {
                differential_region(&words, seed, 16).unwrap();
            }
            cases += 1;
        }
    }
    assert_eq!(cases, 2 * 10);
}

/// A TLS-style region: read the thread pointer, index into it, load and combine.
#[test]
fn tls_style_mrs_tpidr_matches_interp() {
    let words = vec![
        mrs_tpidr_el0(0),
        addsub_imm(0, 0, 8, false, false, false, true),
        ldst_unsigned(1, 0, 8, 0, true, false, true),
        addsub_reg(2, 1, 0, 0, 0, false, false, true),
        exit_branch(),
    ];
    for seed in 1..=4 {
        let region = lift_region(
            &code_memory(&words),
            CODE,
            Persona::BASELINE,
            RegionConfig::default(),
        )
        .unwrap();
        let mut ir_mem = code_memory(&words);
        let mut ir_state = initial_state(seed);
        ir_state.tpidr_el0 = DATA;
        let ir_pc = run_ir(&region, &mut ir_state, &mut ir_mem).unwrap();

        let mut interp_mem = code_memory(&words);
        let mut interp_state = initial_state(seed);
        interp_state.tpidr_el0 = DATA;
        let mut steps = 0;
        while interp_state.pc != ir_pc {
            assert!(steps < 16, "interp did not reach the exit");
            rox_interp::step(&mut interp_state, &mut interp_mem).unwrap();
            steps += 1;
        }
        let context = format!("seed {seed} words {words:08x?}");
        assert_same_state(&interp_state, &ir_state, interp_state.pc, ir_pc, &context);
        assert_same_memory(&interp_mem, &ir_mem, &context);
        assert_eq!(ir_state.tpidr_el0, DATA, "{context}");
    }
}

// ---------------------------------------------------------------------------
// System registers and cache maintenance
// ---------------------------------------------------------------------------

#[test]
fn identification_register_sequences_match_interp() {
    // rox-interp implements these four MRS registers, so the lifted constants can be compared
    // against T0 directly: each value is stored, reloaded, incremented and stored again, so the
    // exact width and the interaction with a live register are both covered.
    let t0_implemented = [
        rox_a64::SysReg::MIDR_EL1,
        rox_a64::SysReg::CTR_EL0,
        rox_a64::SysReg::DCZID_EL0,
        rox_a64::SysReg::CNTFRQ_EL0,
    ];
    for reg in t0_implemented {
        let words = vec![
            mrs(0, reg),
            ldst_unsigned(0, 20, 8, 0, false, false, true),
            ldst_unsigned(1, 20, 8, 0, true, false, true),
            addsub_imm(1, 1, 8, false, false, false, true),
            ldst_unsigned(1, 20, 8, 8, false, false, true),
            mrs(2, reg),
            addsub_reg(3, 1, 2, 0, 0, false, false, true),
            ldst_unsigned(3, 20, 8, 16, false, false, true),
            exit_branch(),
        ];
        for seed in 1..=4 {
            differential_region(&words, seed, 32).unwrap();
        }
    }
}

#[test]
fn dc_zva_matches_interp_at_aligned_and_unaligned_addresses() {
    // The block starts at DATA + offset for aligned and deliberately unaligned offsets, including
    // one that crosses a 64-byte boundary and one that ends exactly at the end of the data page.
    for offset in [0u32, 0x40, 0x100, 0x101, 0x103, 0x107, 0x10f, 0x13f, 0xfc0] {
        let words = vec![
            addsub_imm(20, 20, offset, false, false, false, true),
            dc_zva(20),
            exit_branch(),
        ];
        for seed in 1..=2 {
            differential_region(&words, seed, 16).unwrap();
        }
    }
}

#[test]
fn dc_zva_unrelated_memory_is_untouched() {
    // Zeroing is exactly 64 bytes: the differential memory comparison covers this, but assert it
    // directly against the interpreter's own memory image as well.
    let words = vec![dc_zva(20), exit_branch()];
    let source = code_memory(&words);
    let mut ir_mem = source.clone();
    let mut ir_state = initial_state(1);
    let region = lift_region(&ir_mem, CODE, Persona::BASELINE, RegionConfig::default()).unwrap();
    run_ir(&region, &mut ir_state, &mut ir_mem).unwrap();
    let start = DATA as usize;
    assert_eq!(&ir_mem.bytes[start..start + 64], &[0u8; 64]);
    for offset in 0..64usize {
        if source.bytes[start + offset] != 0 {
            assert_eq!(
                ir_mem.bytes[start + offset],
                0,
                "byte {offset} of the block"
            );
        }
    }
    assert_eq!(
        &ir_mem.bytes[start + 64..start + 0x100],
        &source.bytes[start + 64..start + 0x100],
        "bytes after the block must be untouched"
    );
}

#[test]
fn cache_maintenance_noops_match_interp() {
    // IC IVAU (and the barriers around it) have no observable effect in rox-interp either, so the
    // lifted no-op and T0 must agree on state and memory.
    let words = vec![
        movz(2, 0x8000, 0, true),
        ic_ivau(2),
        movz(3, 0x8100, 0, true),
        ic_ivau(3),
        NOP,
        movz(0, 0x1234, 0, true),
        ldst_unsigned(0, 20, 8, 0, false, false, true),
        exit_branch(),
    ];
    for seed in 1..=4 {
        differential_region(&words, seed, 16).unwrap();
    }
}

#[test]
fn random_branch_sequences_match_interp() {
    for seed in 0..40u64 {
        let mut rng = Rng::new(seed ^ 0xb0a7_c0de);
        let mut words = Vec::new();
        let kind = rng.below(4);
        let target_offset = 8i64;
        match kind {
            0 => {
                words.push(cbz(
                    rng.below(20) as u32,
                    target_offset,
                    rng.below(2) == 0,
                    rng.below(2) == 0,
                ));
            }
            1 => {
                words.push(tbz(
                    rng.below(20) as u32,
                    rng.below(64) as u32,
                    target_offset,
                    rng.below(2) == 0,
                ));
            }
            2 => {
                words.push(addsub_reg(
                    31,
                    rng.below(20) as u32,
                    rng.below(20) as u32,
                    0,
                    0,
                    true,
                    true,
                    true,
                ));
                words.push(b_cond(rng.below(16) as u32, target_offset));
            }
            _ => {
                words.push(b(target_offset));
            }
        }
        let steps = words.len();
        differential(&words, seed, steps).unwrap();
    }
}
