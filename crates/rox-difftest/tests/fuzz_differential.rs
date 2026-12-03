//! End-to-end tests for the seeded A64/AdvSIMD/SVE differential fuzzer.
//!
//! These tests need aarch64-linux-gnu-gcc and qemu-aarch64. When either is missing they print a
//! skip message and return, matching the repository's fixture policy.

use std::path::{Path, PathBuf};

use rox_difftest::fuzz::{
    self, ARENA_BYTES, FuzzCase, FuzzOptions, Kind, Profile, SVE_VL_BYTES, parse_header,
};
use rox_difftest::runner::{self, Toolchain};

fn toolchain() -> bool {
    let tools = Toolchain::detect();
    if !tools.ready() {
        eprintln!(
            "skipping: need aarch64-linux-gnu-gcc and qemu-aarch64 (gcc={}, qemu={})",
            tools.gcc, tools.qemu
        );
        return false;
    }
    true
}

fn test_dir(name: &str) -> PathBuf {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/difftest-tests");
    base.join(format!("{name}-{}", std::process::id()))
}

fn base_case(kind: Kind) -> FuzzCase {
    let mut x = [0u64; 31];
    for (index, value) in x.iter_mut().enumerate() {
        *value = 0x0123_4567_89ab_cdefu64.wrapping_mul(index as u64 + 1);
    }
    let mut vinit = [0u128; 32];
    for (index, value) in vinit.iter_mut().enumerate() {
        *value = (0x1111_2222_3333_4444u128 << 64)
            | (0x5555_6666_7777_8888u128.wrapping_add(index as u128));
    }
    let mut zinit = [[0u8; SVE_VL_BYTES]; 32];
    for (index, z) in zinit.iter_mut().enumerate() {
        for (lane, byte) in z.iter_mut().enumerate() {
            *byte = (index * 37 + lane * 11 + 3) as u8;
        }
    }
    FuzzCase {
        seed: 0x5eed_0000_0000_0001,
        kind,
        x,
        nzcv: 0x4000_0000,
        fpcr: 0,
        fpsr: 0,
        vinit,
        zinit,
        pred_init: Vec::new(),
        items: Vec::new(),
        arena: vec![0x5a; ARENA_BYTES],
    }
}

#[test]
fn generated_sources_assemble_for_every_family() {
    if !toolchain() {
        return;
    }
    let dir = test_dir("fuzz-assemble");
    std::fs::create_dir_all(&dir).unwrap();
    for kind in [Kind::A64, Kind::AdvSimd, Kind::Sve] {
        for seed in 0..24u64 {
            let case = FuzzCase::generate(seed, Some(kind));
            let source = dir.join(format!("{}-{seed}.s", kind.name()));
            let elf = dir.join(format!("{}-{seed}.elf", kind.name()));
            std::fs::write(&source, case.source()).unwrap();
            runner::assemble_with_args(&source, &elf, &[kind.march()])
                .unwrap_or_else(|error| panic!("kind {} seed {seed}: {error}", kind.name()));
        }
    }
}

#[test]
fn extended_sources_assemble_for_every_family() {
    if !toolchain() {
        return;
    }
    let dir = test_dir("fuzz-assemble-extended");
    std::fs::create_dir_all(&dir).unwrap();
    for kind in [Kind::A64, Kind::AdvSimd, Kind::Sve] {
        for seed in 0..16u64 {
            let case = FuzzCase::generate_with_profile(seed, Some(kind), Profile::Extended);
            let source = dir.join(format!("{}-{seed}.s", kind.name()));
            let elf = dir.join(format!("{}-{seed}.elf", kind.name()));
            std::fs::write(&source, case.source()).unwrap();
            runner::assemble_with_args(&source, &elf, &[kind.march()])
                .unwrap_or_else(|error| panic!("kind {} seed {seed}: {error}", kind.name()));
        }
    }
}

#[test]
fn profiles_are_reproducible_and_distinct() {
    for seed in [1u64, 0xdead_beef] {
        let core_a = FuzzCase::generate_with_profile(seed, Some(Kind::Sve), Profile::Core);
        let core_b = FuzzCase::generate_with_profile(seed, Some(Kind::Sve), Profile::Core);
        assert_eq!(core_a.source(), core_b.source());
        let extended = FuzzCase::generate_with_profile(seed, Some(Kind::Sve), Profile::Extended);
        assert_eq!(extended.kind, Kind::Sve);
        assert_eq!(parse_header(&extended.source()).unwrap().0, Kind::Sve);
    }
}

#[test]
fn manual_a64_case_matches_qemu() {
    if !toolchain() {
        return;
    }
    let mut case = base_case(Kind::A64);
    case.items = vec![
        "add x0, x1, x2".into(),
        "sub x3, x4, x5".into(),
        "eor x6, x7, x8".into(),
        "madd x9, x10, x11, x12".into(),
        "lsl x13, x14, #7".into(),
        "str x15, [sp, #16]".into(),
        "ldr x16, [sp, #16]".into(),
    ];
    let dir = test_dir("fuzz-a64");
    let outcome = fuzz::run_case(&case, &dir, "a64").unwrap();
    assert!(outcome.pass, "{}", outcome.summary());
}

#[test]
fn manual_advsimd_case_matches_qemu() {
    if !toolchain() {
        return;
    }
    let mut case = base_case(Kind::AdvSimd);
    case.items = vec![
        "add v0.16b, v1.16b, v2.16b".into(),
        "mul v3.4s, v4.4s, v5.4s".into(),
        "zip1 v6.8h, v7.8h, v8.8h".into(),
        "ext v9.16b, v10.16b, v11.16b, #3".into(),
    ];
    let dir = test_dir("fuzz-advsimd");
    let outcome = fuzz::run_case(&case, &dir, "advsimd").unwrap();
    assert!(outcome.pass, "{}", outcome.summary());
}

#[test]
fn manual_sve_case_matches_qemu() {
    if !toolchain() {
        return;
    }
    let mut case = base_case(Kind::Sve);
    case.pred_init = vec!["ptrue p0.b, all".into(), "setffr".into()];
    case.items = vec![
        "add z0.s, p0/m, z0.s, z1.s".into(),
        "add z2.d, z3.d, z4.d".into(),
        "index z5.s, #1, #3".into(),
        "sel z6.b, p0, z7.b, z8.b".into(),
    ];
    let dir = test_dir("fuzz-sve");
    let outcome = fuzz::run_case(&case, &dir, "sve").unwrap();
    assert!(outcome.pass, "{}", outcome.summary());
}

#[test]
fn shrinker_reduces_a_known_mismatch() {
    if !toolchain() {
        return;
    }
    let mut case = base_case(Kind::A64);
    // MIDR_EL1 is deliberately different between qemu-user and rox's persona, so this is a
    // deterministic mismatch that does not depend on any suspected T0 instruction bug.
    case.items = vec![
        "mrs x0, midr_el1".into(),
        "add x1, x2, x3".into(),
        "eor x4, x5, x6".into(),
        "lsl x7, x8, #3".into(),
    ];
    let dir = test_dir("fuzz-shrink");
    let outcome = fuzz::run_case(&case, &dir, "before").unwrap();
    assert!(!outcome.pass, "MIDR must differ between qemu and rox");
    let shrunk = fuzz::shrink_case(&case, &dir, 64).unwrap();
    assert!(
        shrunk.case.items.len() <= case.items.len(),
        "shrink must not grow the sequence"
    );
    assert_eq!(parse_header(&shrunk.case.source()).unwrap().0, Kind::A64);
    let rerun = fuzz::run_case(&shrunk.case, &dir, "after").unwrap();
    assert!(!rerun.pass, "the minimized case must still fail");
}

#[test]
fn corpus_runner_replays_a_saved_case() {
    if !toolchain() {
        return;
    }
    let dir = test_dir("fuzz-corpus");
    let corpus = dir.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let mut case = base_case(Kind::A64);
    case.items = vec!["add x0, x1, x2".into()];
    std::fs::write(corpus.join("saved.s"), case.source()).unwrap();
    let report = fuzz::run_corpus(&corpus, &dir.join("work")).unwrap();
    assert_eq!(report.passed, 1, "{}", report.summary());
    assert_eq!(report.failed, 0, "{}", report.summary());
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

/// Opt-in long campaign. It is ignored by default because it runs thousands of cases; enable it
/// with cargo test -p rox-difftest --test fuzz_differential -- --ignored long_campaign.
///
/// ROX_FUZZ_LONG_CASES (default 2000), ROX_FUZZ_LONG_SEEDS (comma-separated, default four
/// stable seeds) and ROX_FUZZ_LONG_PROFILE (core|extended, default core) tune it. The core
/// profile is the green regression pool; extended deliberately reaches the forms tracked in
/// corpus/known-gaps and is expected to report a mismatch until those owners fix them.
#[test]
#[ignore = "opt-in long campaign; run with --ignored"]
fn long_campaign_matches_qemu() {
    if !toolchain() {
        return;
    }
    let cases: usize = std::env::var("ROX_FUZZ_LONG_CASES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2000);
    let profile = std::env::var("ROX_FUZZ_LONG_PROFILE")
        .ok()
        .and_then(|value| Profile::parse(&value))
        .unwrap_or(Profile::Core);
    let seeds: Vec<u64> = std::env::var("ROX_FUZZ_LONG_SEEDS")
        .ok()
        .map(|value| {
            value
                .split(',')
                .filter_map(|seed| {
                    let seed = seed.trim();
                    let seed = seed.strip_prefix("0x").unwrap_or(seed);
                    u64::from_str_radix(seed, 16).ok()
                })
                .collect()
        })
        .filter(|seeds: &Vec<u64>| !seeds.is_empty())
        .unwrap_or_else(|| {
            vec![
                0x0072_6f78_5f66_757a,
                0x0bad_1dea_0bad_1dea,
                0x5eed_5eed_5eed_5eed,
                0x0123_4567_89ab_cdef,
            ]
        });
    let per_seed = cases.div_ceil(seeds.len());
    let dir = test_dir("fuzz-long");
    let mut passed = 0usize;
    let mut failed = 0usize;
    for seed in seeds {
        let options = FuzzOptions {
            cases: per_seed,
            seed,
            profile,
            keep: false,
            shrink: false,
            max_failures: 1,
            dir: dir.join(format!("{seed:016x}")),
            ..FuzzOptions::default()
        };
        let report = fuzz::run(&options).expect("long campaign harness");
        passed += report.passed;
        failed += report.failed;
        if report.failed != 0 {
            eprintln!(
                "long campaign seed {seed:#018x} profile {}: {}",
                profile.name(),
                report.summary()
            );
        }
    }
    assert_eq!(
        failed, 0,
        "long campaign found {failed} mismatches after {passed} passes"
    );
}
