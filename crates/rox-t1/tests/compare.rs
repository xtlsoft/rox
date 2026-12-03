//! Differential coverage for the shifted-register compare templates.
//!
//! CMP and CMN are the only flag-only register forms: they write no guest register, so the
//! template can compare straight from wherever the operands live instead of materialising
//! them. Every combination of home / CpuState / XZR operands, both widths, all three shift
//! kinds and a spread of shift amounts is checked against T0 through a compare followed by
//! four conditional selects, so the whole NZCV word (not just Z) has to match.

mod common;

use common::{DATA_OFF, check_with_config};
use rox_a64::Persona;
use rox_a64::decode;
use rox_state::CpuState;
use rox_t1::T1Config;

const SEEDS: [u64; 3] = [0, 0xffff_ffff_ffff_ffff, 0x1234_5678_9abc_def0];

fn setup(seed_index: usize) -> impl Fn(u64) -> CpuState {
    move |base| {
        let seed = SEEDS[seed_index];
        let mut state = CpuState::new();
        state.sp = base + DATA_OFF as u64 + 0x400;
        for reg in 0..30usize {
            state.x[reg] =
                seed ^ (reg as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (seed << (reg % 17));
        }
        state
    }
}

/// A shifted-register add/sub word with Rd = XZR: CMP (subtract) or CMN (add).
fn cmp_word(sf: u32, sub: bool, shift: u32, amount: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31)
        | ((sub as u32) << 30)
        | (1 << 29)
        | (0b01011 << 24)
        | (shift << 22)
        | (rm << 16)
        | (amount << 10)
        | (rn << 5)
        | 31
}

fn is_cmp(word: u32) -> bool {
    matches!(
        decode(word, 0x1000, &Persona::baseline()).op,
        rox_a64::Op::AddSubReg { rd: 31, .. }
    )
}

/// Run every case as cmp/cmn followed by four conditional selects, batched into programs.
fn run_cases(cases: &[u32], config: T1Config, label: &str) {
    let mut words = Vec::new();
    let mut batch = 0usize;
    for (index, word) in cases.iter().enumerate() {
        words.push(*word);
        // CSINC Wd, WZR, WZR, cond: six condition codes so the whole NZCV word has to match.
        for (offset, cond) in [1u32, 0, 2, 4, 6, 12].iter().enumerate() {
            let dest = 10 + ((index + offset) % 20) as u32;
            words.push(0x1a9f_07e0 | cond << 12 | dest);
        }
        if words.len() >= 512 {
            words.push(0xd440_0000);
            check_with_config(
                &format!("{label} batch={batch}"),
                &words,
                &[],
                &setup(index % SEEDS.len()),
                config,
            );
            words.clear();
            batch += 1;
        }
    }
    if !words.is_empty() {
        words.push(0xd440_0000);
        check_with_config(
            &format!("{label} batch={batch}"),
            &words,
            &[],
            &setup(0),
            config,
        );
    }
}

fn cases() -> Vec<u32> {
    let mut words = Vec::new();
    for sf in [0u32, 1] {
        let max_amount = if sf == 1 { 63 } else { 31 };
        for sub in [true, false] {
            for shift in [0u32, 1, 2] {
                for amount in [0u32, 1, 3, 7, 15, max_amount] {
                    if amount > max_amount {
                        continue;
                    }
                    for rn in [0u32, 5, 31] {
                        for rm in [0u32, 5, 31] {
                            let word = cmp_word(sf, sub, shift, amount, rn, rm);
                            if is_cmp(word) {
                                words.push(word);
                            }
                        }
                    }
                }
            }
        }
    }
    words
}

#[test]
fn shifted_compare_matches_t0() {
    let words = cases();
    assert!(
        words.len() > 200,
        "the compare matrix lost shapes: {}",
        words.len()
    );
    run_cases(&words, T1Config::default(), "cmp");
    run_cases(
        &words,
        T1Config {
            template_shapes: false,
            ..T1Config::default()
        },
        "cmp-kill-switch",
    );
}
