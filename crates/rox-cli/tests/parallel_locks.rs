//! Lock contention work of the parallel runtime (docs/design/PARALLEL-THREADS.md §26): a
//! translation that does not hold the space lock is discarded when the code changes under it,
//! syscalls that keep the memory map run next to the mapping calls, and `ROX_LOCK_STATS`
//! prints its table. A missing cross compiler skips the tests.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const LIMIT: Duration = Duration::from_secs(120);
/// The translation of the guest's function pauses for 400 ms before it checks what it read
/// (and every block is translated on its first visit, so that the first call is the one).
const HOOK: &[(&str, &str)] = &[
    ("ROX_TEST_SNAP_DELAY", "566660000:400"),
    ("ROX_T1_COLD", "1"),
    // The changer warms its own code up; a visit it interpreted would need the translator
    // during the race.
    ("ROX_BUSY_INTERPRET", "0"),
];

fn toolchain() -> bool {
    let found = Command::new("sh")
        .args(["-c", &format!("command -v {CROSS_CC} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false);
    if !found {
        eprintln!("skipping parallel lock test: {CROSS_CC} is missing");
    }
    found
}

fn compile(name: &str, source: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-locks-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-pthread", "-static"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// Run `image` under parallel threads with the lock table on; (exit code, stdout, stderr).
fn run(
    image: &Path,
    engine: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> (Option<i32>, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command
        .args(["--engine", engine, "--threads=parallel"])
        .arg(image)
        .args(args)
        .env_remove("ROX_THREADS")
        .env("ROX_CODE_CACHE", "0")
        .env("ROX_LOCK_STATS", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    for (key, value) in env {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("spawn rox");
    let started = Instant::now();
    loop {
        match child.try_wait().expect("wait for rox") {
            Some(_) => break,
            None if started.elapsed() > LIMIT => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("{engine} {}: no exit after {LIMIT:?}", image.display());
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    let output = child.wait_with_output().expect("collect rox output");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The value of `key=` on the table's counter line.
fn counter(stderr: &str, key: &str) -> u64 {
    stderr
        .lines()
        .filter(|line| line.starts_with("lockstat "))
        .flat_map(|line| line.split_whitespace())
        .find_map(|word| word.strip_prefix(&format!("{key}=")))
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("no {key}= in the lock table:\n{stderr}"))
}

/// A sibling rewrites a function while its first translation is in flight: the translation
/// read the old words without holding the space lock, finds them changed before the block is
/// used, and is made again from the new words.
#[test]
fn a_translation_is_discarded_when_its_code_is_rewritten_meanwhile() {
    if !toolchain() {
        return;
    }
    let image = compile("snap_race", include_str!("guests/par/snap_race.c"));
    for engine in ["t1", "t2"] {
        let (code, stdout, stderr) = run(&image, engine, &[], HOOK);
        assert_eq!(code, Some(0), "{engine}: {stderr}");
        assert_eq!(
            stdout, "warm=ok,2 first=ok second=2 third=0\n",
            "{engine}: {stderr}"
        );
        // (The tier-up may drop the changer's warmed blocks, so only T1 is held to it.)
        assert!(
            engine != "t1" || counter(&stderr, "snap_discards") >= 1,
            "{engine}: the rewrite did not land in the translation:\n{stderr}"
        );
        // Without the hook the race is the host's; the answer is still one of the two.
        let (code, stdout, stderr) = run(&image, engine, &[], &[]);
        assert_eq!(code, Some(0), "{engine}: {stderr}");
        assert_eq!(
            stdout, "warm=ok,2 first=ok second=2 third=0\n",
            "{engine}: {stderr}"
        );
    }
}

/// The same with a `munmap`: the mapping call no longer waits for the translation, the block
/// compiled from the vanished page is discarded, the caller takes the fault, and new code
/// mapped at the same address later runs as itself.
#[test]
fn a_translation_is_discarded_when_its_code_is_unmapped_meanwhile() {
    if !toolchain() {
        return;
    }
    let image = compile("snap_race_unmap", include_str!("guests/par/snap_race.c"));
    for engine in ["t1", "t2"] {
        let started = Instant::now();
        let (code, stdout, stderr) = run(&image, engine, &["unmap"], HOOK);
        assert_eq!(code, Some(0), "{engine}: {stderr}");
        assert_eq!(
            stdout, "warm=ok,-1 first=ok second=-1 third=3\n",
            "{engine}: {stderr}"
        );
        assert!(
            engine != "t1" || counter(&stderr, "snap_discards") >= 1,
            "{engine}: the unmap did not land in the translation:\n{stderr}"
        );
        assert!(started.elapsed() < Duration::from_secs(60));
    }
}

/// File, pipe, clock and descriptor calls run under the shared space lock next to threads
/// that map, protect and unmap memory and one that keeps translating fresh code: every
/// thread reads what it expects, and no call broke the promise the shared lock relies on
/// (the map generation check prints `rox: internal:`). `ROX_SHARED_SPACE=0`, the old
/// exclusive lock, agrees.
#[test]
fn map_keeping_syscalls_run_next_to_mapping_calls() {
    if !toolchain() {
        return;
    }
    let image = compile("map_io_stress", include_str!("guests/par/map_io_stress.c"));
    for engine in ["t1", "t2"] {
        for env in [
            &[][..],
            &[("ROX_SHARED_SPACE", "0"), ("ROX_BUSY_INTERPRET", "0")][..],
        ] {
            for pass in 0..3 {
                let (code, stdout, stderr) = run(&image, engine, &[], env);
                assert_eq!(code, Some(0), "{engine} pass {pass}: {stderr}");
                assert_eq!(stdout, "bad=0\n", "{engine} pass {pass}: {stderr}");
                assert!(
                    !stderr.contains("rox: internal"),
                    "{engine} pass {pass}: {stderr}"
                );
                // The table itself: every lock that was taken has a line.
                assert!(counter(&stderr, "acquired") > 0, "{stderr}");
                assert!(stderr.contains("lock=process"), "{stderr}");
                assert!(stderr.contains("lock=space.read"), "{stderr}");
                if env.is_empty() {
                    assert!(
                        counter(&stderr, "fast_clock") >= 6000,
                        "{engine}: clock_gettime took the process lock:\n{stderr}"
                    );
                }
            }
        }
    }
}

/// Eight threads translate four thousand functions at the same time: each block is prepared
/// under the translator lock, emitted without it and published under it again
/// (`rox_t1::CompileJob`), every thread computes what one thread computes, and holding the
/// lock for the whole translation (`ROX_PAR_COMPILE=0`) gives the same answer.
#[test]
fn threads_translate_at_the_same_time() {
    if !toolchain() {
        return;
    }
    let image = compile("warmup", include_str!("guests/par/warmup.c"));
    let expected = "functions=4096 threads=8 bad=0 sum=2daccb32cbaad0f9\n";
    // `always`: also when nobody was seen waiting for the lock (the default emits outside
    // the lock only then). `ROX_T1_COLD=1`: every block on its first visit, so that all of
    // them are translated by whichever thread gets there first.
    let always = ("ROX_PAR_COMPILE", "always");
    for engine in ["t1", "t2"] {
        for env in [&[always][..], &[always, ("ROX_T1_COLD", "1")][..]] {
            let (code, stdout, stderr) = run(&image, engine, &["8", "2"], env);
            assert_eq!(code, Some(0), "{engine}: {stderr}");
            assert_eq!(stdout, expected, "{engine}: {stderr}");
            assert!(
                !stderr.contains("rox: internal"),
                "{engine}: an invariant check fired:\n{stderr}"
            );
            assert!(
                counter(&stderr, "par_compiled") >= 1000,
                "{engine}: blocks were not emitted outside the lock:\n{stderr}"
            );
            // A profile slot is reserved when a block is prepared, so emissions are only
            // thrown away around a tier-up (a window that opens or closes, a region that
            // replaces blocks): a few, not one for every block translated at the same time.
            assert!(
                counter(&stderr, "par_stale") * 10 <= counter(&stderr, "par_compiled"),
                "{engine}: too many emissions were thrown away:\n{stderr}"
            );
        }
        // The default (emit outside the lock once a thread was seen waiting) and the lock
        // held throughout agree.
        let (code, stdout, stderr) = run(&image, engine, &["8", "2"], &[("ROX_T1_COLD", "1")]);
        assert_eq!(code, Some(0), "{engine}: {stderr}");
        assert_eq!(stdout, expected, "{engine}: {stderr}");
        let (code, stdout, stderr) = run(&image, engine, &["8", "2"], &[("ROX_PAR_COMPILE", "0")]);
        assert_eq!(code, Some(0), "{engine}: {stderr}");
        assert_eq!(stdout, expected, "{engine}: {stderr}");
        assert_eq!(counter(&stderr, "par_compiled"), 0, "{engine}:\n{stderr}");
    }
}
