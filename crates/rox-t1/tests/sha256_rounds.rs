//! In-place rotates (`ror Rd, Rd, #n`, EXTR with Rd == Rn == Rm) whose result a later
//! instruction of the block reads, against T0.
//!
//! The rotate's destination is promoted into a value-cache slot because a later instruction
//! reads it; that slot must be loaded with the old value before the rotate, not handed out
//! empty (which made `xz -d` reject every stream: liblzma's SHA-256 self-check went wrong).

mod common;

use rox_state::CpuState;
use rox_t1::T1Config;

/// liblzma.so.5.8.3 0x17130..0x17230, then hlt.
const ROUNDS: &[u32] = &[
    0x4a000037, 0x0a0702f7, 0x13981b18, 0x0b1802d6, 0x138608c6, 0x0a000038, 0x0b160042, 0x0b1802f8,
    0x0b1600c6, 0x4acf09f6, 0x0b1800c6, 0x4acc2d97, 0x530a7df8, 0x4ad64716, 0x53037d98, 0x4a030099,
    0x4ad71f17, 0x4ac23858, 0xb9406d1a, 0x0a020339, 0x0b1e02d6, 0x0b0d02ed, 0x4ac624d7, 0x0b1601ad,
    0x4a040339, 0x4ad81458, 0x0b050339, 0x0b1a01b6, 0x4ad72cc5, 0x0b160336, 0x4a070017, 0x0a0602f7,
    0x13981b18, 0x0b1802d6, 0x138508a5, 0x0a070018, 0x0b160021, 0x0b1802f8, 0x0b1600a5, 0x4ace09d6,
    0x0b1800a5, 0x4acb2d77, 0x530a7dd8, 0x4ad64716, 0x53037d78, 0x4a020079, 0x4ad71f17, 0x4ac13838,
    0xb940711a, 0x0a010339, 0x0b1c02d6, 0x0b0c02ec, 0x4ac524b7, 0x0b16018c, 0x4a030339, 0x4ad81438,
    0x0b040339, 0x0b1a0196, 0x4ad72ca4, 0x0b160336, 0x4a0600f7, 0x0a0502f7, 0x13981b18, 0x0b1802d6,
    0xd4400000,
];

/// The register file the block saw in `xz -dc` (x8 points at the round constants).
const ENTRY: [u64; 31] = [
    0x27c1d6ea,
    0xe33b1d6,
    0xe7fc591d,
    0xba2b7cb6,
    0xc64c1d4b,
    0xb36da0a3,
    0x3f158f32,
    0xb1008432,
    0,
    0x6fec3619,
    0xd8413ebc,
    0xb0d2d2ee,
    0xe1a3717,
    0x13e27c46,
    0xc1de5f32,
    0xbcb3ffe9,
    0x5b687e05,
    0x1af84cdf,
    0x99582a9c,
    0x13d868ad,
    0x505ef105,
    0xf165806a,
    0xedf39034,
    0xa8580470,
    0x606cf016,
    0xa74cb8ee,
    0x84c87814,
    0xc61822ac,
    0xaef184ef,
    0x7ffeffffeb00,
    0x7768c4f7,
];

/// ror w24, w24, #6 ; add w22, w22, w24 ; ror x24, x24, #6 ; add x22, x22, x24 ; hlt
const IN_PLACE: &[u32] = &[0x13981b18, 0x0b1802d6, 0x93d81b18, 0x8b1802d6, 0xd4400000];

#[test]
fn an_in_place_rotate_read_later_keeps_its_source() {
    let setup = |_: u64| {
        let mut state = CpuState::new();
        state.x[22] = 0x1234_5678_9abc_def0;
        state.x[24] = 0xfedc_ba98_606c_f016;
        state
    };
    common::check("in-place ror", IN_PLACE, &[], &setup);
    common::check_unchained("in-place ror", IN_PLACE, &[], &setup);
}

#[test]
fn sha256_rounds_match_t0() {
    let data: Vec<u8> = (0..256u32)
        .map(|i| (i as u8).wrapping_mul(97) ^ 0x3c)
        .collect();
    for seed in 0..8u64 {
        let setup = move |base: u64| {
            let mut state = CpuState::new();
            for (reg, value) in ENTRY.iter().enumerate() {
                state.x[reg] = value
                    .wrapping_mul(seed * 2 + 1)
                    .rotate_left(seed as u32 * 7);
            }
            state.x[8] = base + common::DATA_OFF as u64;
            state.nzcv = 0x8000_0000;
            state
        };
        let label = format!("sha256 rounds (seed {seed})");
        common::check(&label, ROUNDS, &data, &setup);
        common::check_unchained(&label, ROUNDS, &data, &setup);
        let config = T1Config {
            helper_memory: true,
            sve_fast_memory: true,
            ..T1Config::default()
        };
        common::check_with_config(&label, ROUNDS, &data, &setup, config);
    }
}
