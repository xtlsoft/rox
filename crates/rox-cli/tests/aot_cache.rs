//! End-to-end tests for the persistent T1 cache (ROX_AOT_CACHE / ROX_AOT_DUMP).
//!
//! Each run spawns the real rox binary: only one identity-mapped HostSpace can exist per
//! process, the code cache lives at a fixed architectural base, and the CLI selection logic is
//! part of what is under test. Fixtures are produced by `cargo xtask guest-tests`; a missing
//! fixture skips its case, matching the other fixture-dependent tests in the workspace.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests")
}

fn fixture(name: &str) -> Option<PathBuf> {
    let path = fixtures().join(name);
    if path.is_file() {
        Some(path)
    } else {
        eprintln!(
            "skipping: {} is missing; run cargo xtask guest-tests",
            path.display()
        );
        None
    }
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

/// A fresh directory private to one test case.
fn scratch(name: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rox-aot-cli-{}-{id}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch directory");
    dir
}

/// Run `rox <command> <path>` with a clean AOT/T1/T2 environment plus `envs`.
fn run_with(command: &str, envs: &[(&str, &str)], path: &Path) -> Run {
    let mut process = Command::new(env!("CARGO_BIN_EXE_rox"));
    process.arg(command).arg(path);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_T2_VERBOSE",
        "ROX_JIT_VERBOSE",
        "ROX_AOT_CACHE",
        "ROX_AOT_DUMP",
        "ROX_PIE_BASE",
        "ROX_SYSROOT",
        "ROX_SVE_VL",
        // The transparent code cache would make the "uncached" baselines warm.
        "ROX_CODE_CACHE",
    ] {
        process.env_remove(name);
    }
    // It is on by default, so turn it off explicitly.
    process.env("ROX_CODE_CACHE", "0");
    // The fixtures run a few dozen instructions, which the dispatcher would otherwise leave to
    // T0 (a block is translated on its second visit); the baselines compare translation counts.
    process.env("ROX_T1_COLD", "1");
    for (name, value) in envs {
        process.env(name, value);
    }
    let output = process.output().expect("spawn rox");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// Read `translated: N` from the `rox jit: JitStats { ... }` debug line.
fn translated(stderr: &str) -> Option<u64> {
    let line = stderr.lines().find(|line| line.starts_with("rox jit: "))?;
    let rest = line.split_once("translated:")?.1;
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// Read `invalidations: N` from the same stats line.
fn invalidations(stderr: &str) -> Option<u64> {
    let line = stderr.lines().find(|line| line.starts_with("rox jit: "))?;
    let rest = line.split_once("invalidations:")?.1;
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// Read `aot_loaded: N` from the same stats line.
fn aot_loaded(stderr: &str) -> Option<u64> {
    let line = stderr.lines().find(|line| line.starts_with("rox jit: "))?;
    let rest = line.split_once("aot_loaded:")?.1;
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

fn assert_same_output(label: &str, expected: &Run, actual: &Run) {
    assert_eq!(expected.code, actual.code, "{label}: exit status differs");
    assert_eq!(expected.stdout, actual.stdout, "{label}: stdout differs");
}

#[test]
fn cache_round_trip_matches_and_removes_translation() {
    let mut tested = 0;
    for name in ["hello", "arith"] {
        let Some(path) = fixture(name) else {
            continue;
        };
        let dir = scratch(name);
        let cache = dir.join("cache.roxaot");
        let cache_arg = cache.to_string_lossy().into_owned();

        let uncached = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
        assert!(
            translated(&uncached.stderr).unwrap_or(0) > 0,
            "{name}: the baseline run translated nothing"
        );

        // Train: run T1 with the dump path set.
        let trained = run_with(
            "run",
            &[
                ("ROX_JIT", "1"),
                ("ROX_JIT_VERBOSE", "1"),
                ("ROX_AOT_DUMP", &cache_arg),
            ],
            &path,
        );
        assert_same_output(name, &uncached, &trained);
        assert!(cache.is_file(), "{name}: the dump did not create a file");
        assert!(
            std::fs::metadata(&cache).unwrap().len() > 0,
            "{name}: the dump is empty"
        );

        // Load: the same guest must run entirely from the image.
        let cached = run_with(
            "run",
            &[
                ("ROX_JIT", "1"),
                ("ROX_JIT_VERBOSE", "1"),
                ("ROX_AOT_CACHE", &cache_arg),
            ],
            &path,
        );
        assert_same_output(name, &uncached, &cached);
        assert_eq!(
            translated(&cached.stderr),
            Some(0),
            "{name}: a cached run must not translate: {}",
            cached.stderr
        );
        assert!(
            aot_loaded(&cached.stderr).unwrap_or(0) > 0,
            "{name}: no blocks were imported: {}",
            cached.stderr
        );
        assert!(
            cached.stderr.contains("rox aot: loaded"),
            "{name}: no load report: {}",
            cached.stderr
        );
        eprintln!(
            "{name}: cache {} bytes, {} blocks imported",
            std::fs::metadata(&cache).unwrap().len(),
            aot_loaded(&cached.stderr).unwrap_or(0)
        );
        let _ = std::fs::remove_dir_all(&dir);
        tested += 1;
    }
    if tested == 0 {
        eprintln!("skipping: no guest fixtures are built");
    }
}

#[test]
fn corrupt_and_version_mismatched_caches_fall_back_safely() {
    let Some(path) = fixture("arith") else {
        return;
    };
    let dir = scratch("corrupt");
    let cache = dir.join("cache.roxaot");
    let cache_arg = cache.to_string_lossy().into_owned();
    let uncached = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
    let trained = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_DUMP", &cache_arg),
        ],
        &path,
    );
    assert_same_output("arith", &uncached, &trained);
    let good = std::fs::read(&cache).expect("read trained cache");
    assert!(good.len() > 90, "the cache must have a payload to corrupt");

    // Corrupt a payload byte: the roster hash must reject it.
    let mut corrupt = good.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x55;
    let corrupt_path = dir.join("corrupt.roxaot");
    std::fs::write(&corrupt_path, &corrupt).unwrap();
    let corrupt_arg = corrupt_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &corrupt_arg),
        ],
        &path,
    );
    assert_same_output("arith", &uncached, &fallback);
    assert_eq!(
        translated(&fallback.stderr),
        translated(&uncached.stderr),
        "a corrupt cache must fall back to the same translation count"
    );
    assert!(
        fallback.stderr.contains("roster hash")
            && fallback.stderr.contains("falling back to T1 translation"),
        "a corrupt cache must warn and fall back: {}",
        fallback.stderr
    );

    // Bump the format version: it must be rejected before any code is touched.
    let mut version = good.clone();
    version[8..12].copy_from_slice(&99u32.to_le_bytes());
    let version_path = dir.join("version.roxaot");
    std::fs::write(&version_path, &version).unwrap();
    let version_arg = version_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &version_arg),
        ],
        &path,
    );
    assert_same_output("arith", &uncached, &fallback);
    assert_eq!(
        translated(&fallback.stderr),
        translated(&uncached.stderr),
        "a version-mismatched cache must fall back to translation"
    );
    assert!(
        fallback
            .stderr
            .contains("unsupported persistent cache version 99"),
        "the version warning is missing: {}",
        fallback.stderr
    );

    // Change the recorded guest image fingerprint: it must not run code trained for another
    // binary even though the cache itself is intact. The main image appears twice (the header
    // identity and image-table record 0), so both copies move to keep the file self-consistent.
    let mut guest = good.clone();
    let offset = 72;
    guest[offset..offset + 8].copy_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes());
    let main = image_records(&guest)[0];
    guest[main..main + 8].copy_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes());
    reseal(&mut guest);
    let guest_path = dir.join("guest.roxaot");
    std::fs::write(&guest_path, &guest).unwrap();
    let guest_arg = guest_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &guest_arg),
        ],
        &path,
    );
    assert_same_output("arith", &uncached, &fallback);
    assert_eq!(
        translated(&fallback.stderr),
        translated(&uncached.stderr),
        "a guest-image mismatch must fall back to translation"
    );
    assert!(
        fallback.stderr.contains("guest image"),
        "the guest-image warning is missing: {}",
        fallback.stderr
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn aot_trainer_command_writes_a_loadable_cache() {
    let Some(path) = fixture("hello") else {
        return;
    };
    let dir = scratch("trainer");
    let cache = dir.join("trained.roxaot");
    let cache_arg = cache.to_string_lossy().into_owned();
    let reference = run_with("run", &[("ROX_JIT", "1")], &path);
    let trained = run_with(
        "aot",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_DUMP", &cache_arg),
        ],
        &path,
    );
    assert_same_output("hello", &reference, &trained);
    assert!(
        trained.stderr.contains("rox aot: saved"),
        "{}",
        trained.stderr
    );
    assert!(cache.is_file(), "rox aot did not write the cache");
    let loaded = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &cache_arg),
        ],
        &path,
    );
    assert_same_output("hello", &reference, &loaded);
    assert_eq!(translated(&loaded.stderr), Some(0));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every fixture the PIE cache tests want, with the name `cargo xtask guest-tests` gives it.
fn pie_fixture(name: &str) -> Option<PathBuf> {
    fixture(&format!("pie_{name}"))
}

#[test]
fn static_pie_cache_round_trip_matches_and_removes_translation() {
    let mut tested = 0;
    for name in ["hello", "work", "tls"] {
        let Some(path) = pie_fixture(name) else {
            continue;
        };
        let dir = scratch(&format!("pie-{name}"));
        let cache = dir.join("cache.roxaot");
        let cache_arg = cache.to_string_lossy().into_owned();

        let uncached = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
        assert_eq!(uncached.code, 0, "pie_{name} failed: {}", uncached.stderr);
        assert!(
            translated(&uncached.stderr).unwrap_or(0) > 0,
            "pie_{name}: the baseline run translated nothing"
        );

        let trained = run_with(
            "run",
            &[
                ("ROX_JIT", "1"),
                ("ROX_JIT_VERBOSE", "1"),
                ("ROX_AOT_DUMP", &cache_arg),
            ],
            &path,
        );
        assert_same_output(&format!("pie_{name}"), &uncached, &trained);
        assert!(
            cache.is_file(),
            "pie_{name}: the dump did not create a file"
        );

        let cached = run_with(
            "run",
            &[
                ("ROX_JIT", "1"),
                ("ROX_JIT_VERBOSE", "1"),
                ("ROX_AOT_CACHE", &cache_arg),
            ],
            &path,
        );
        assert_same_output(&format!("pie_{name}"), &uncached, &cached);
        assert_eq!(cached.code, 0, "pie_{name}: {}", cached.stderr);
        assert_eq!(
            translated(&cached.stderr),
            Some(0),
            "pie_{name}: a cached PIE run must not translate: {}",
            cached.stderr
        );
        assert!(
            aot_loaded(&cached.stderr).unwrap_or(0) > 0,
            "pie_{name}: no blocks were imported: {}",
            cached.stderr
        );
        assert!(
            cached.stderr.contains("bias 0x10000"),
            "pie_{name}: the load report must name the recorded bias: {}",
            cached.stderr
        );
        assert!(
            !cached.stderr.contains("whose guest code changed"),
            "pie_{name}: nothing should have been filtered: {}",
            cached.stderr
        );
        eprintln!(
            "pie_{name}: cache {} bytes, {} blocks imported",
            std::fs::metadata(&cache).unwrap().len(),
            aot_loaded(&cached.stderr).unwrap_or(0)
        );
        let _ = std::fs::remove_dir_all(&dir);
        tested += 1;
    }
    if tested == 0 {
        eprintln!("skipping: no static-PIE fixtures are built");
    }
}

#[test]
fn a_cache_trained_at_another_bias_falls_back() {
    let Some(path) = pie_fixture("hello") else {
        return;
    };
    let dir = scratch("pie-bias");
    let cache = dir.join("cache.roxaot");
    let cache_arg = cache.to_string_lossy().into_owned();
    // A run with a persistent image keeps call inlining off (an image holds no regions), so
    // the reference whose translation count the fallback must reproduce runs without it too.
    let uncached = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_T1_INLINE_CALLS", "0"),
        ],
        &path,
    );
    let trained = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_DUMP", &cache_arg),
        ],
        &path,
    );
    assert_same_output("pie_hello train", &uncached, &trained);
    let good = std::fs::read(&cache).expect("read the trained cache");

    // The header records the bias at offset 80. A cache trained where the loader put the image
    // somewhere else must be rejected before a single block is imported: its guest PCs would
    // describe code that lives at other addresses in this run.
    let mut shifted = good.clone();
    let bias = u64::from_le_bytes(shifted[80..88].try_into().unwrap());
    assert_eq!(bias, 0x1_0000, "rox's loader maps a static PIE at DYN_BASE");
    shifted[80..88].copy_from_slice(&(bias + 0x10_0000).to_le_bytes());
    // The main image record repeats the header identity; move it too so the file decodes and
    // the mismatch is reported as a bias mismatch rather than as corruption.
    let main = image_records(&shifted)[0];
    shifted[main + 8..main + 16].copy_from_slice(&(bias + 0x10_0000).to_le_bytes());
    reseal(&mut shifted);
    let shifted_path = dir.join("bias.roxaot");
    std::fs::write(&shifted_path, &shifted).unwrap();
    let shifted_arg = shifted_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &shifted_arg),
        ],
        &path,
    );
    assert_same_output("pie_hello bias", &uncached, &fallback);
    assert_eq!(
        translated(&fallback.stderr),
        translated(&uncached.stderr),
        "a bias-mismatched cache must fall back to translation"
    );
    assert!(
        fallback.stderr.contains("trained at guest bias")
            && fallback.stderr.contains("falling back to T1 translation"),
        "the bias warning is missing: {}",
        fallback.stderr
    );

    // An explicit ROX_PIE_BASE that disagrees with the loader's choice disables the cache too.
    let pinned = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &cache_arg),
            ("ROX_PIE_BASE", "0x200000"),
        ],
        &path,
    );
    assert_same_output("pie_hello ROX_PIE_BASE", &uncached, &pinned);
    assert!(
        pinned.stderr.contains("ROX_PIE_BASE=0x200000"),
        "the ROX_PIE_BASE warning is missing: {}",
        pinned.stderr
    );
    assert_eq!(
        translated(&pinned.stderr),
        translated(&uncached.stderr),
        "a cache must not be used when ROX_PIE_BASE names another bias"
    );

    // The matching form is a normal cached run.
    let pinned_ok = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &cache_arg),
            ("ROX_PIE_BASE", "0x10000"),
        ],
        &path,
    );
    assert_same_output("pie_hello ROX_PIE_BASE ok", &uncached, &pinned_ok);
    assert_eq!(translated(&pinned_ok.stderr), Some(0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_v1_cache_is_rejected_as_an_old_format() {
    let Some(path) = fixture("arith") else {
        return;
    };
    let dir = scratch("v1");
    let cache = dir.join("cache.roxaot");
    let cache_arg = cache.to_string_lossy().into_owned();
    let uncached = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
    run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_DUMP", &cache_arg),
        ],
        &path,
    );
    let mut old = std::fs::read(&cache).expect("read the trained cache");
    old[8..12].copy_from_slice(&1u32.to_le_bytes());
    let old_path = dir.join("v1.roxaot");
    std::fs::write(&old_path, &old).unwrap();
    let old_arg = old_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &old_arg),
        ],
        &path,
    );
    assert_same_output("arith v1", &uncached, &fallback);
    assert!(
        fallback
            .stderr
            .contains("unsupported persistent cache version 1"),
        "a v1 cache must be reported as an old format: {}",
        fallback.stderr
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn self_modifying_code_is_invalidated_with_and_without_a_cache() {
    let Some(path) = fixture("smc") else {
        return;
    };
    let dir = scratch("smc");
    let cache = dir.join("cache.roxaot");
    let cache_arg = cache.to_string_lossy().into_owned();

    // The T0 reference: rox's interpreter executes one instruction at a time and never caches, so
    // it defines the expected output.
    let reference = run_with("run", &[("ROX_ENGINE", "interp")], &path);
    assert_eq!(reference.code, 0, "T0 smc failed: {}", reference.stderr);
    assert_eq!(reference.stdout, "smc 11 12 13\n");

    let jit = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
    assert_same_output("smc jit", &reference, &jit);
    assert!(
        invalidations(&jit.stderr).unwrap_or(0) > 0,
        "the JIT run must report its invalidations: {}",
        jit.stderr
    );

    let trained = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_DUMP", &cache_arg),
        ],
        &path,
    );
    assert_same_output("smc train", &reference, &trained);
    assert!(
        trained.stderr.contains("invalidation(s) dropped"),
        "the trainer must report the invalidation: {}",
        trained.stderr
    );

    let cached = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &cache_arg),
        ],
        &path,
    );
    assert_same_output("smc cached", &reference, &cached);
    assert_eq!(cached.code, 0, "cached smc failed: {}", cached.stderr);
    // The image contains blocks for the guest's JIT page, generated during the training run. At
    // load time that page does not exist yet, so those blocks cannot be verified and are dropped.
    assert!(
        cached.stderr.contains("dropped") && cached.stderr.contains("whose guest code changed"),
        "the load must drop unverifiable JIT-page blocks: {}",
        cached.stderr
    );
    let loaded = aot_loaded(&cached.stderr).unwrap_or(0);
    assert!(loaded > 0, "the main image still comes from the cache");
    // ... and the run itself invalidates the JIT page's blocks as the guest rewrites it.
    assert!(
        invalidations(&cached.stderr).unwrap_or(0) > 0,
        "the cached run must invalidate the guest's rewritten code: {}",
        cached.stderr
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ic_iallu_drops_every_translation() {
    let Some(path) = fixture("smc_iallu") else {
        return;
    };
    // IC IALLU is trapped at EL0 by Linux, so qemu and rox's T0 both fault on it; the T1
    // dispatcher is the tier that implements the invalidation contract for it.
    let jit = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
    assert_eq!(jit.code, 0, "T1 smc_iallu failed: {}", jit.stderr);
    assert_eq!(jit.stdout, "smc iallu 21 24\n");

    let dir = scratch("iallu");
    let cache = dir.join("cache.roxaot");
    let cache_arg = cache.to_string_lossy().into_owned();
    let trained = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_DUMP", &cache_arg),
        ],
        &path,
    );
    assert_same_output("smc_iallu train", &jit, &trained);
    let cached = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &cache_arg),
        ],
        &path,
    );
    assert_same_output("smc_iallu cached", &jit, &cached);
    assert_eq!(cached.code, 0, "cached smc_iallu failed: {}", cached.stderr);
    let _ = std::fs::remove_dir_all(&dir);
}

/// FNV-1a 64-bit, the cache's roster hash, for tests that rewrite the payload.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Recompute the roster hash after a test mutated the payload (everything after the header).
fn reseal(bytes: &mut [u8]) {
    let hash = fnv1a(&bytes[128..]);
    bytes[48..56].copy_from_slice(&hash.to_le_bytes());
}

/// The start offset of every image-table record in a version-3 cache.
fn image_records(bytes: &[u8]) -> Vec<usize> {
    let count = u32::from_le_bytes(bytes[128..132].try_into().unwrap()) as usize;
    let mut at = 132;
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = u32::from_le_bytes(bytes[at + 40..at + 44].try_into().unwrap()) as usize;
        let path_len = u32::from_le_bytes(bytes[at + 44..at + 48].try_into().unwrap()) as usize;
        records.push(at);
        at += 48 + name_len + path_len;
    }
    records
}

/// The offset of the image record whose display name is the given one.
fn image_record(bytes: &[u8], name: &str) -> Option<usize> {
    for start in image_records(bytes) {
        let name_len =
            u32::from_le_bytes(bytes[start + 40..start + 44].try_into().unwrap()) as usize;
        if &bytes[start + 48..start + 48 + name_len] == name.as_bytes() {
            return Some(start);
        }
    }
    None
}

/// The start of the block table: one past the image table.
fn block_table(bytes: &[u8]) -> usize {
    let mut at = 132;
    for start in image_records(bytes) {
        debug_assert_eq!(start, at);
        let name_len = u32::from_le_bytes(bytes[at + 40..at + 44].try_into().unwrap()) as usize;
        let path_len = u32::from_le_bytes(bytes[at + 44..at + 48].try_into().unwrap()) as usize;
        at += 48 + name_len + path_len;
    }
    at
}

fn aot_images(stderr: &str) -> Option<u64> {
    let line = stderr.lines().find(|line| line.starts_with("rox jit: "))?;
    let rest = line.split_once("aot_images:")?.1;
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

#[test]
fn a_dynamic_cache_names_every_image_and_warms_up_without_translation() {
    let mut tested = 0;
    for name in ["dyn_hello", "dyn_work"] {
        let Some(path) = fixture(name) else {
            continue;
        };
        let dir = scratch(name);
        let cache = dir.join("cache.roxaot");
        let cache_arg = cache.to_string_lossy().into_owned();

        let uncached = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
        assert!(
            translated(&uncached.stderr).unwrap_or(0) > 0,
            "{name}: the baseline run translated nothing"
        );
        let trained = run_with(
            "run",
            &[
                ("ROX_JIT", "1"),
                ("ROX_JIT_VERBOSE", "1"),
                ("ROX_AOT_DUMP", &cache_arg),
            ],
            &path,
        );
        assert_same_output(name, &uncached, &trained);
        assert!(
            trained.stderr.contains("saved"),
            "{name}: the dump must report its image table: {}",
            trained.stderr
        );

        let cached = run_with(
            "run",
            &[
                ("ROX_JIT", "1"),
                ("ROX_JIT_VERBOSE", "1"),
                ("ROX_AOT_CACHE", &cache_arg),
            ],
            &path,
        );
        assert_same_output(name, &uncached, &cached);
        assert_eq!(
            cached.code, 0,
            "{name}: the cached dynamic run failed: {}",
            cached.stderr
        );
        assert!(
            cached.stderr.contains("deferred"),
            "{name}: the shared libraries cannot be mapped at load time: {}",
            cached.stderr
        );
        assert!(
            cached.stderr.contains("image libc.so.6") && cached.stderr.contains("published"),
            "{name}: libc must be published when the guest enters it: {}",
            cached.stderr
        );
        assert_eq!(
            translated(&cached.stderr),
            Some(0),
            "{name}: a warm dynamic run must not translate: {}",
            cached.stderr
        );
        assert!(
            aot_loaded(&cached.stderr).unwrap_or(0) > 0,
            "{name}: no blocks were imported: {}",
            cached.stderr
        );
        assert!(
            aot_images(&cached.stderr).unwrap_or(0) >= 2,
            "{name}: more than one image must come from the cache: {}",
            cached.stderr
        );
        eprintln!(
            "{name}: {} blocks, {} bytes",
            aot_loaded(&cached.stderr).unwrap_or(0),
            std::fs::metadata(&cache).unwrap().len()
        );
        let _ = std::fs::remove_dir_all(&dir);
        tested += 1;
    }
    if tested == 0 {
        eprintln!("skipping: no dynamic guest fixtures are built");
    }
}

#[test]
fn a_changed_library_or_a_mismatched_bias_falls_back_for_that_image() {
    let Some(path) = fixture("dyn_hello") else {
        return;
    };
    let sysroot = std::env::var("ROX_SYSROOT").unwrap_or_else(|_| "/usr/aarch64-linux-gnu".into());
    let libc = [
        Path::new(&sysroot).join("lib/aarch64-linux-gnu/libc.so.6"),
        Path::new(&sysroot).join("lib/libc.so.6"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file());
    let Some(libc) = libc else {
        eprintln!("skipping: no arm64 libc under {sysroot}");
        return;
    };
    let dir = scratch("changed-lib");
    let cache = dir.join("cache.roxaot");
    let cache_arg = cache.to_string_lossy().into_owned();
    let uncached = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
    let trained = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_DUMP", &cache_arg),
        ],
        &path,
    );
    assert_same_output("dyn_hello train", &uncached, &trained);
    let good = std::fs::read(&cache).expect("read the trained cache");

    // A library whose file differs (one appended byte is enough: the mapped segments are
    // identical, so only the ELF fingerprint changes) must not be executed from the cache.
    let libs = dir.join("libs");
    std::fs::create_dir_all(&libs).unwrap();
    let mut changed_bytes = std::fs::read(&libc).unwrap();
    changed_bytes.push(0);
    std::fs::write(libs.join("libc.so.6"), &changed_bytes).unwrap();
    let libs_arg = libs.to_string_lossy().into_owned();
    let changed = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &cache_arg),
            ("LD_LIBRARY_PATH", &libs_arg),
        ],
        &path,
    );
    assert_same_output("dyn_hello changed libc", &uncached, &changed);
    assert_eq!(changed.code, 0, "{}", changed.stderr);
    assert!(
        changed.stderr.contains("does not match this run")
            && changed.stderr.contains("falling back to T1 translation"),
        "a changed library must be reported and translated: {}",
        changed.stderr
    );
    assert!(
        translated(&changed.stderr).unwrap_or(0) > 0,
        "the changed library's blocks must be translated: {}",
        changed.stderr
    );
    assert!(
        aot_loaded(&changed.stderr).unwrap_or(0) > 0,
        "the main image must still come from the cache: {}",
        changed.stderr
    );

    // A recorded library bias that the loader did not use is refused the same way.
    let mut shifted = good.clone();
    let Some(record) = image_record(&shifted, "libc.so.6") else {
        eprintln!("skipping: the trained cache has no libc image record");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let bias = u64::from_le_bytes(shifted[record + 8..record + 16].try_into().unwrap());
    shifted[record + 8..record + 16].copy_from_slice(&(bias + 0x10_0000).to_le_bytes());
    reseal(&mut shifted);
    let shifted_path = dir.join("bias.roxaot");
    std::fs::write(&shifted_path, &shifted).unwrap();
    let shifted_arg = shifted_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &shifted_arg),
        ],
        &path,
    );
    assert_same_output("dyn_hello libc bias", &uncached, &fallback);
    assert_eq!(fallback.code, 0, "{}", fallback.stderr);
    assert!(
        fallback.stderr.contains("cache recorded bias")
            && fallback.stderr.contains("falling back to T1 translation"),
        "a mismatched library bias must be reported and translated: {}",
        fallback.stderr
    );
    assert!(
        translated(&fallback.stderr).unwrap_or(0) > 0,
        "the mismatched image must be translated: {}",
        fallback.stderr
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupt_image_table_falls_back_safely() {
    let Some(path) = fixture("arith") else {
        return;
    };
    let dir = scratch("corrupt-image");
    let cache = dir.join("cache.roxaot");
    let cache_arg = cache.to_string_lossy().into_owned();
    let uncached = run_with("run", &[("ROX_JIT", "1"), ("ROX_JIT_VERBOSE", "1")], &path);
    run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_DUMP", &cache_arg),
        ],
        &path,
    );
    let good = std::fs::read(&cache).expect("read the trained cache");
    assert!(good.len() > 200);

    // A payload byte flip is caught by the roster hash before any image is read.
    let mut corrupt = good.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x55;
    let corrupt_path = dir.join("payload.roxaot");
    std::fs::write(&corrupt_path, &corrupt).unwrap();
    let corrupt_arg = corrupt_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &corrupt_arg),
        ],
        &path,
    );
    assert_same_output("arith corrupt payload", &uncached, &fallback);
    assert!(
        fallback.stderr.contains("roster hash")
            && fallback.stderr.contains("falling back to T1 translation"),
        "{}",
        fallback.stderr
    );

    // A structurally corrupt image record with a valid roster hash must be rejected by the
    // decoder, not trusted because the checksum happens to match.
    let mut bad_name = good.clone();
    let first = image_records(&bad_name)[0];
    bad_name[first + 48] = 0xff;
    reseal(&mut bad_name);
    let bad_name_path = dir.join("bad-name.roxaot");
    std::fs::write(&bad_name_path, &bad_name).unwrap();
    let bad_name_arg = bad_name_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &bad_name_arg),
        ],
        &path,
    );
    assert_same_output("arith bad image name", &uncached, &fallback);
    assert_eq!(
        translated(&fallback.stderr),
        translated(&uncached.stderr),
        "a corrupt image name must fall back to translation"
    );
    assert!(
        fallback.stderr.contains("image name is not UTF-8")
            && fallback.stderr.contains("falling back to T1 translation"),
        "{}",
        fallback.stderr
    );

    // A block that names an image index outside the table is refused too.
    let mut bad_index = good.clone();
    let first_block = block_table(&bad_index);
    bad_index[first_block + 34..first_block + 36].copy_from_slice(&60000u16.to_le_bytes());
    reseal(&mut bad_index);
    let bad_index_path = dir.join("bad-index.roxaot");
    std::fs::write(&bad_index_path, &bad_index).unwrap();
    let bad_index_arg = bad_index_path.to_string_lossy().into_owned();
    let fallback = run_with(
        "run",
        &[
            ("ROX_JIT", "1"),
            ("ROX_JIT_VERBOSE", "1"),
            ("ROX_AOT_CACHE", &bad_index_arg),
        ],
        &path,
    );
    assert_same_output("arith bad image index", &uncached, &fallback);
    assert!(
        fallback.stderr.contains("block names an unknown image")
            && fallback.stderr.contains("falling back to T1 translation"),
        "{}",
        fallback.stderr
    );
    let _ = std::fs::remove_dir_all(&dir);
}
