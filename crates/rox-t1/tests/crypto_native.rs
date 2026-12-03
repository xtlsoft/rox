//! The Armv8 crypto extensions (AES, SHA-1, SHA-256, PMULL) under T1, against T0.
//!
//! Every case is `<instruction>; svc #0` (or one longer block) run from identical vector state
//! on the reference interpreter and on T1; the whole register file must match and T1 must not
//! refuse the block.

mod common;

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_interp::Trap;
use rox_state::CpuState;
use rox_t1::{T1, T1Config, T1Stats};

/// The SVC the programs end with.
const SVC0: u32 = 0xD400_0001;

/// Vector patterns: boundaries and xorshift data, so a failure reproduces.
fn patterns() -> Vec<u128> {
    let mut patterns = vec![
        0u128,
        u128::MAX,
        0x0101_0101_0101_0101_0101_0101_0101_0101u128,
        0x8080_8080_8080_8080_8080_8080_8080_8080u128,
        0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FFu128,
    ];
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..19 {
        patterns.push((u128::from(next()) << 64) | u128::from(next()));
    }
    patterns
}

/// Every V register seeded from the patterns (through the accessor, so Z starts consistent).
fn seed(patterns: &[u128], index: usize) -> CpuState {
    let mut state = CpuState::new();
    for reg in 0..32u8 {
        state.set_vr(
            reg,
            patterns[(index * 17 + reg as usize * 3 + 1) % patterns.len()],
        );
    }
    state
}

/// Run `words` on T0 and on T1 (which must translate every block) and compare the state.
fn compare(label: &str, words: &[u32], setup: &dyn Fn(u64) -> CpuState) -> T1Stats {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let initial = mem.snapshot();

    let mut t0 = setup(mem.base());
    t0.pc = mem.addr(CODE_OFF);
    loop {
        match rox_interp::step_with(&mut t0, &mut mem, &Persona::MAX) {
            Ok(()) => {}
            Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("{label}: T0 trapped: {other:?}"),
        }
    }
    let mem0 = mem.snapshot();
    mem.restore(&initial);

    let mut t1 = setup(mem.base());
    t1.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    loop {
        let pc = t1.pc;
        let block = jit
            .compile(&mut cache, &t1, &mem, pc, Persona::MAX)
            .unwrap_or_else(|error| panic!("{label}: T1 refused the block at {pc:#x}: {error}"));
        let exit = jit
            .run_block_with_mem(&block, &mut t1, &mut mem)
            .unwrap_or_else(|error| panic!("{label}: block at {pc:#x} failed: {error}"));
        if !exit.is_continue() {
            break;
        }
    }
    assert_eq!(t0.x, t1.x, "{label}: x0..x30 differ");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv differs");
    assert_eq!(t0.fpsr, t1.fpsr, "{label}: fpsr differs");
    for reg in 0..32 {
        assert_eq!(
            t0.v[reg], t1.v[reg],
            "{label}: v{reg} differs (T0 {:#034x}, T1 {:#034x})",
            t0.v[reg], t1.v[reg]
        );
        assert_eq!(t0.z[reg], t1.z[reg], "{label}: z{reg} differs");
    }
    t1.assert_vz_alias();
    assert_eq!(mem0, mem.snapshot(), "{label}: guest memory differs");
    jit.stats()
}

/// The Armv8 crypto extensions stay in the JIT: AES on AES-NI templates (when the host has
/// them), SHA-1, SHA-256 and PMULL through the single-instruction helper call. They used to
/// refuse their block, one dispatcher round trip through T0 per instruction, which `go build`
/// (SHA-256 of every build-cache entry, AES hashing in every map) spent most of its time in.
#[test]
fn crypto_encodings_stay_in_the_jit_and_match_t0() {
    const AES: &[(&str, u32)] = &[
        ("aese v0.16b, v1.16b", 0x4E28_4820),
        ("aesd v0.16b, v1.16b", 0x4E28_5820),
        ("aesmc v0.16b, v1.16b", 0x4E28_6820),
        ("aesimc v0.16b, v1.16b", 0x4E28_7820),
        ("aese v2.16b, v2.16b", 0x4E28_4842),
        ("aesd v2.16b, v2.16b", 0x4E28_5842),
        ("aesmc v3.16b, v3.16b", 0x4E28_6863),
        ("aesimc v3.16b, v3.16b", 0x4E28_7863),
        ("aese v17.16b, v30.16b", 0x4E28_4BD1),
        ("aesmc v30.16b, v17.16b", 0x4E28_6A3E),
    ];
    const HELPED: &[(&str, u32)] = &[
        ("sha256h q0, q1, v2.4s", 0x5E02_4020),
        ("sha256h2 q0, q1, v2.4s", 0x5E02_5020),
        ("sha256su0 v0.4s, v1.4s", 0x5E28_2820),
        ("sha256su1 v0.4s, v1.4s, v2.4s", 0x5E02_6020),
        ("sha1c q0, s1, v2.4s", 0x5E02_0020),
        ("sha1p q0, s1, v2.4s", 0x5E02_1020),
        ("sha1m q0, s1, v2.4s", 0x5E02_2020),
        ("sha1su0 v0.4s, v1.4s, v2.4s", 0x5E02_3020),
        ("sha1h s0, s1", 0x5E28_0820),
        ("sha1su1 v0.4s, v1.4s", 0x5E28_1820),
        ("pmull v0.1q, v1.1d, v2.1d", 0x0EE2_E020),
        ("pmull2 v0.1q, v1.2d, v2.2d", 0x4EE2_E020),
        ("pmull v0.8h, v1.8b, v2.8b", 0x0E22_E020),
    ];
    let patterns = patterns();
    let aes_ni = std::arch::is_x86_feature_detected!("aes");
    for (cases, native) in [(AES, aes_ni), (HELPED, false)] {
        for (name, word) in cases {
            for index in 0..patterns.len() {
                let words = [*word, SVC0];
                let label = format!("{name} #{index}");
                let setup = |_base: u64| seed(&patterns, index);
                let stats = compare(&label, &words, &setup);
                assert_eq!(
                    (stats.native_neon_sites, stats.helper_sites),
                    if native { (1, 0) } else { (0, 1) },
                    "{label}: wrong path (native sites, helper sites)"
                );
            }
        }
    }
    // Two AES rounds, a decrypt round and SHA-256 rounds in one block with other vector
    // templates in between, so the vector register cache sees the crypto reads and writes.
    let block = [
        0x4E28_4820, // aese v0.16b, v1.16b
        0x4E28_6800, // aesmc v0.16b, v0.16b
        0x6E22_1C00, // eor v0.16b, v0.16b, v2.16b
        0x4E28_4860, // aese v0.16b, v3.16b
        0x4E28_6804, // aesmc v4.16b, v0.16b
        0x4E24_8405, // add v5.16b, v0.16b, v4.16b
        0x4E28_5825, // aesd v5.16b, v1.16b
        0x4E28_78A6, // aesimc v6.16b, v5.16b
        0x5E02_40C7, // sha256h q7, q6, v2.4s
        0x5E06_50E4, // sha256h2 q4, q7, v6.4s
        0x4EA4_1C88, // mov v8.16b, v4.16b
        SVC0,
    ];
    for index in 0..patterns.len() {
        let label = format!("crypto block #{index}");
        let setup = |_base: u64| seed(&patterns, index);
        compare(&label, &block, &setup);
    }
}
