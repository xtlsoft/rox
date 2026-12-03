//! Differential coverage for the load/store addressing templates.
//!
//! Every addressing form the T1 templates lower is run against T0 with the full state and the
//! whole guest memory compared: unsigned/scaled/unscaled offsets, pre- and post-index with
//! positive and negative immediates, register offsets for all four A64 extend/scale options
//! and every S bit, narrow signed and unsigned widths, the pair forms, SP as the base, and the
//! aliasing cases where the transfer register is the base register (the writeback wins over the
//! loaded value). The matrix runs with the template-shape switch on (the scaled addressing
//! path) and off (the pre-change path).

mod common;

use common::{DATA_OFF, check, check_with_config};
use rox_a64::{Op, Persona, decode};
use rox_state::CpuState;
use rox_t1::T1Config;

/// Size of the data window the accesses address.
const DATA_LEN: usize = 0x1000;

fn setup() -> impl Fn(u64) -> CpuState {
    |base| {
        let mut state = CpuState::new();
        let data = base + DATA_OFF as u64;
        // Base registers around the middle of the data window, so a pre/post writeback of
        // either sign stays inside it, and transfer registers start with useful values.
        state.x[0] = data + 0x400;
        state.x[1] = data + 0x400;
        state.x[2] = data + 0x480;
        state.x[3] = data + 0x500;
        for reg in 5..30usize {
            state.x[reg] = 0x1111 * (reg as u64) + 0x0100_0000_0000_0000;
        }
        // Index registers: one per A64 extend option, each holding a value that exercises that
        // option (the upper half is junk for the 32-bit forms, and negative for the signed ones).
        state.x[4] = 0xdead_beef_0000_0008; // uxtw #0/scale: low 32 bits are +8
        state.x[11] = 8; // lsl: the whole register is the offset
        state.x[12] = 0xdead_beef_ffff_fff8; // sxtw: low 32 bits are -8
        state.x[13] = (-8i64) as u64; // sxtx: the whole register is -8
        state.sp = data + 0x800;
        state
    }
}

/// A pattern with every byte value and enough variation to make a wrong width or address show.
fn data() -> Vec<u8> {
    (0..DATA_LEN)
        .map(|index| (index.wrapping_mul(37).wrapping_add(index / 7)) as u8)
        .collect()
}

/// size 111 V 00 opc 0 imm9 op2 Rn Rt: unscaled, post-index or pre-index.
fn ldst_imm(size: u32, opc: u32, rn: u32, rt: u32, imm9: i32, op2: u32) -> u32 {
    (size << 30)
        | (0b111 << 27)
        | (opc << 22)
        | (((imm9 as u32) & 0x1ff) << 12)
        | (op2 << 10)
        | (rn << 5)
        | rt
}

/// size 111 V 00 opc 1 Rm option S 10 Rn Rt: register offset.
fn ldst_reg(size: u32, opc: u32, rn: u32, rt: u32, rm: u32, option: u32, scaled: bool) -> u32 {
    (size << 30)
        | (0b111 << 27)
        | (opc << 22)
        | (1 << 21)
        | (rm << 16)
        | (option << 13)
        | ((scaled as u32) << 12)
        | (0b10 << 10)
        | (rn << 5)
        | rt
}

/// opc 101 V mode L imm7 Rt2 Rn Rt: pair offset, pre or post index.
fn ldst_pair(opc: u32, load: bool, rn: u32, rt: u32, rt2: u32, imm7: i32, mode: u32) -> u32 {
    (opc << 30)
        | (0b101 << 27)
        | ((load as u32) << 22)
        | (mode << 23)
        | (((imm7 as u32) & 0x7f) << 15)
        | (rt2 << 10)
        | (rn << 5)
        | rt
}

/// The decoded operation, for the matrix builders to filter out unallocated encodings.
fn decode_load(word: u32) -> Op {
    decode(word, 0x1000, &Persona::baseline()).op
}

/// Batch instruction words into programs and run them through T0 and T1.
fn run_batches(label: &str, words: &[u32], config: T1Config) {
    const PER_PROGRAM: usize = 128;
    for (index, chunk) in words.chunks(PER_PROGRAM).enumerate() {
        let mut program = chunk.to_vec();
        program.push(0xd440_0000);
        check_with_config(
            &format!("{label} batch={index}"),
            &program,
            &data(),
            &setup(),
            config,
        );
    }
}

fn scaled_register_offset_matrix() -> Vec<u32> {
    let mut words = Vec::new();
    // option: 010 uxtw, 011 lsl, 110 sxtw, 111 sxtx.
    for size in 0..4u32 {
        for opc in [0u32, 1, 2, 3] {
            for option in [0b010u32, 0b011, 0b110, 0b111] {
                // The index register that holds a value meaningful for this extend option.
                let rm = match option {
                    0b010 => 4u32,
                    0b011 => 11,
                    0b110 => 12,
                    _ => 13,
                };
                for scaled in [false, true] {
                    for (rn, rt) in [(1u32, 5u32), (2, 6), (3, 7), (31, 8)] {
                        // Signed narrow loads need opc 2/3, which are not valid for every size.
                        let word = ldst_reg(size, opc, rn, rt, rm, option, scaled);
                        match decode_load(word) {
                            Op::LoadStore { size: got_size, .. } if got_size == 1 << size => {
                                words.push(word)
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    words
}

fn immediate_matrix() -> Vec<u32> {
    let mut words = Vec::new();
    for size in 0..4u32 {
        for opc in [0u32, 1, 2, 3] {
            for op2 in [0b00u32, 0b01, 0b11] {
                for imm9 in [-64i32, -16, -1, 0, 1, 16, 63] {
                    for (rn, rt) in [(1u32, 5u32), (2, 6), (3, 7), (31, 8)] {
                        let word = ldst_imm(size, opc, rn, rt, imm9, op2);
                        match decode_load(word) {
                            Op::LoadStore { size: got_size, .. } if got_size == 1 << size => {
                                words.push(word)
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    words
}

fn pair_matrix() -> Vec<u32> {
    let mut words = Vec::new();
    for opc in [0u32, 2] {
        for load in [false, true] {
            for mode in [0b00u32, 0b01, 0b11] {
                for imm7 in [-8i32, 0, 8] {
                    for (rn, rt, rt2) in [(1u32, 5u32, 6u32), (2, 7, 8), (31, 9, 10)] {
                        let word = ldst_pair(opc, load, rn, rt, rt2, imm7, mode);
                        match decode_load(word) {
                            Op::LoadStorePair { size, .. } if size == 4 || size == 8 => {
                                words.push(word)
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    words
}

#[test]
fn scaled_register_offset_addressing_matches_t0() {
    let words = scaled_register_offset_matrix();
    assert!(
        words.len() > 100,
        "the encoding matrix lost shapes: {}",
        words.len()
    );
    run_batches("ldst-reg", &words, T1Config::default());
    run_batches(
        "ldst-reg-kill-switch",
        &words,
        T1Config {
            template_shapes: false,
            ..T1Config::default()
        },
    );
}

#[test]
fn immediate_addressing_matches_t0() {
    let words = immediate_matrix();
    assert!(
        words.len() > 100,
        "the encoding matrix lost shapes: {}",
        words.len()
    );
    run_batches("ldst-imm", &words, T1Config::default());
    run_batches(
        "ldst-imm-kill-switch",
        &words,
        T1Config {
            template_shapes: false,
            ..T1Config::default()
        },
    );
}

#[test]
fn pair_addressing_matches_t0() {
    let words = pair_matrix();
    assert!(!words.is_empty(), "the pair matrix lost every shape");
    run_batches("ldst-pair", &words, T1Config::default());
    run_batches(
        "ldst-pair-kill-switch",
        &words,
        T1Config {
            template_shapes: false,
            ..T1Config::default()
        },
    );
}

/// The aliasing cases: the transfer register is the base, for every indexed form and width.
///
/// Each case gets its own program because the transfer corrupts the base for anything after it.
/// T0 is the oracle: the architectural writeback wins over the loaded value, and a store of the
/// base register stores the old value.
#[test]
fn base_aliasing_matches_t0() {
    let mut cases: Vec<(u32, &str)> = Vec::new();
    for size in 0..4u32 {
        for opc in [0u32, 1, 2, 3] {
            for op2 in [0b00u32, 0b01, 0b11] {
                for imm9 in [-16i32, 8] {
                    for rn in [1u32, 2, 31] {
                        let word = ldst_imm(size, opc, rn, rn, imm9, op2);
                        match decode_load(word) {
                            Op::LoadStore { size: got_size, .. } if got_size == 1 << size => {
                                cases.push((word, "imm-alias"))
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    for size in 0..4u32 {
        for opc in [0u32, 1, 2, 3] {
            for (option, rm) in [(0b010u32, 4u32), (0b011, 11), (0b110, 12), (0b111, 13)] {
                let word = ldst_reg(size, opc, 1, 1, rm, option, false);
                match decode_load(word) {
                    Op::LoadStore { size: got_size, .. } if got_size == 1 << size => {
                        cases.push((word, "reg-alias"))
                    }
                    _ => {}
                }
            }
        }
    }
    for opc in [0u32, 2] {
        for load in [false, true] {
            for mode in [0b01u32, 0b11] {
                let word = ldst_pair(opc, load, 1, 1, 2, 8, mode);
                match decode_load(word) {
                    Op::LoadStorePair { size, .. } if size == 4 || size == 8 => {
                        cases.push((word, "pair-alias"))
                    }
                    _ => {}
                }
            }
        }
    }
    assert!(
        cases.len() > 40,
        "the aliasing matrix lost shapes: {}",
        cases.len()
    );
    for (index, (word, label)) in cases.iter().enumerate() {
        check(
            &format!("{label} case={index}"),
            &[*word, 0xd440_0000],
            &data(),
            &setup(),
        );
    }
}
