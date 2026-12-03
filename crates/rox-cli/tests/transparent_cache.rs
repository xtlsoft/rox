//! The transparent code cache (on by default; `ROX_CODE_CACHE=0` turns it off;
//! docs/design/11-code-cache.md), end to end.
//!
//! Each case runs the real rox binary on a cross-compiled static guest with a private cache
//! directory: a cold run that fills the cache, then warm runs that must print exactly what
//! the uncached run prints while taking their blocks from the file. The guest has one mode
//! per mechanism: a compute loop with many functions (blocks, a T2 region), a fork whose
//! child execs the same image, threads, and a fault taken inside a hot function.
//!
//! A file younger than two seconds has no cache identity (its timestamps cannot tell two
//! writes apart), so the guests are built once and the tests wait for them to age. A missing
//! cross compiler skips every case, like the other cross-compiled CLI tests.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

/// The guest: `work`, `long`, `forkexec`, `threads` and `segv` modes. `SALT` makes a second build
/// with the same size and layout but different code and output.
const GUEST: &str = r#"
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef SALT
#define SALT 17
#endif

#define F(n) __attribute__((noinline)) static unsigned f##n(unsigned x) { \
    return (x * (2 * n + SALT) + n) ^ (x >> ((n % 7) + 1)); }
F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
F(16) F(17) F(18) F(19) F(20) F(21) F(22) F(23) F(24) F(25) F(26) F(27) F(28) F(29) F(30) F(31)
static unsigned (*const table[32])(unsigned) = {
    f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15,
    f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31 };

__attribute__((noinline)) static unsigned work(unsigned seed, int rounds) {
    unsigned acc = seed;
    for (int r = 0; r < rounds; r++) {
        for (int i = 0; i < 32; i++) acc = table[(acc + i) & 31](acc + r);
        /* a hot counted loop: the tier-up makes a region of it */
        for (int i = 0; i < 2000; i++) acc = acc * 1103515245u + 12345u + (acc >> 7);
    }
    return acc;
}

static void *thread_main(void *arg) {
    unsigned *slot = arg;
    *slot = work(*slot, 300);
    return NULL;
}

static sigjmp_buf env;
static void on_segv(int sig) { (void)sig; siglongjmp(env, 1); }
__attribute__((noinline)) static int peek(volatile int *p, int i) { return *p + i; }

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "work";
    if (!strcmp(mode, "work")) {
        printf("work %08x\n", work(1, 400));
    } else if (!strcmp(mode, "long")) {
        /* enough block entries to end a tier-up profile window */
        printf("long %08x\n", work(3, 12000));
    } else if (!strcmp(mode, "forkexec")) {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            execl(argv[0], argv[0], "work", (char *)NULL);
            _exit(127);
        }
        unsigned mine = work(7, 300);
        int status = 0;
        waitpid(pid, &status, 0);
        /* a child that works without an exec */
        fflush(stdout);
        pid = fork();
        if (pid == 0) { printf("child %08x\n", work(9, 300)); fflush(stdout); _exit(3); }
        int second = 0;
        waitpid(pid, &second, 0);
        printf("parent %08x child %d %d\n", mine, WEXITSTATUS(status), WEXITSTATUS(second));
    } else if (!strcmp(mode, "threads")) {
        pthread_t threads[4];
        unsigned slots[4];
        for (int i = 0; i < 4; i++) { slots[i] = 100 + i; pthread_create(&threads[i], NULL, thread_main, &slots[i]); }
        for (int i = 0; i < 4; i++) pthread_join(threads[i], NULL);
        printf("threads %08x %08x %08x %08x\n", slots[0], slots[1], slots[2], slots[3]);
    } else if (!strcmp(mode, "segv")) {
        signal(SIGSEGV, on_segv);
        volatile int value = 5;
        long sum = 0;
        for (int i = 0; i < 5000; i++) sum += peek(&value, i);
        volatile int caught = 0;
        for (int round = 0; round < 3; round++) {
            if (sigsetjmp(env, 1) == 0) sum += peek((volatile int *)(long)(round * 8), 1);
            else caught++;
        }
        printf("segv sum %ld caught %d\n", sum, caught);
    }
    return 0;
}
"#;

fn have_cross_cc() -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {CROSS_CC} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-xcache-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn build(dir: &Path, name: &str, salt: u32) -> PathBuf {
    let source = dir.join("guest.c");
    std::fs::write(&source, GUEST).unwrap();
    let exe = dir.join(name);
    let status = Command::new(CROSS_CC)
        .args(["-O2", "-static", "-pthread"])
        .arg(format!("-DSALT={salt}"))
        .arg("-o")
        .arg(&exe)
        .arg(&source)
        .status()
        .expect("run the cross compiler");
    assert!(status.success(), "cross compile failed");
    exe
}

/// Longer than the cache's racy-timestamp window.
fn age() {
    std::thread::sleep(Duration::from_millis(2300));
}

/// The guest, built once and old enough to have a cache identity.
fn guest() -> Option<&'static Path> {
    static GUEST_EXE: OnceLock<Option<PathBuf>> = OnceLock::new();
    GUEST_EXE
        .get_or_init(|| {
            if !have_cross_cc() {
                eprintln!("skipping: {CROSS_CC} is not installed");
                return None;
            }
            let exe = build(&scratch("guest"), "guest", 17);
            age();
            Some(exe)
        })
        .as_deref()
}

struct Run {
    stdout: String,
    stderr: String,
}

impl Run {
    /// A counter of the `rox jit: JitStats { ... }` line.
    fn stat(&self, name: &str) -> u64 {
        let line = self
            .stderr
            .lines()
            .find(|line| line.starts_with("rox jit: "))
            .unwrap_or_else(|| panic!("no JitStats line in: {}", self.stderr));
        let rest = line
            .split_once(&format!(" {name}: "))
            .unwrap_or_else(|| panic!("no {name} in: {line}"))
            .1;
        rest.split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap()
    }

    /// The cache's own verbose notes that contain `what`.
    fn notes(&self, what: &str) -> usize {
        self.stderr
            .lines()
            .filter(|line| line.starts_with("rox code cache: ") && line.contains(what))
            .count()
    }
}

/// Run `exe mode` on `engine`; `cache` is the cache directory, or `None` for an uncached run.
fn run(exe: &Path, mode: &str, engine: &str, cache: Option<&Path>, extra: &[&str]) -> Run {
    run_env(exe, mode, engine, cache, extra, &[])
}

/// [`run`] with extra environment variables for the child.
fn run_env(
    exe: &Path,
    mode: &str,
    engine: &str,
    cache: Option<&Path>,
    extra: &[&str],
    env: &[(&str, &str)],
) -> Run {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_AOT_CACHE",
        "ROX_AOT_DUMP",
        "ROX_SYSROOT",
        "ROX_CODE_CACHE",
        "ROX_CODE_CACHE_DIR",
        "ROX_T1_COLD",
    ] {
        command.env_remove(name);
    }
    command.env("ROX_JIT_VERBOSE", "1");
    match cache {
        Some(dir) => {
            command
                .env("ROX_CODE_CACHE", "1")
                .env("ROX_CODE_CACHE_DIR", dir)
                .env("ROX_CODE_CACHE_VERBOSE", "1");
        }
        // The cache is on by default: an uncached run says so.
        None => {
            command.env("ROX_CODE_CACHE", "0");
        }
    }
    for (name, value) in env {
        command.env(name, value);
    }
    command.args(["--engine", engine]).args(extra);
    command.arg(exe).arg(mode);
    let output = command.output().expect("spawn rox");
    let run = Run {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    };
    assert!(
        output.status.success(),
        "rox {engine} {mode} failed ({:?}): {}",
        output.status,
        run.stderr
    );
    run
}

/// The cache files of `dir`, and whether a writer left a temporary file behind.
fn cache_files(dir: &Path) -> (Vec<PathBuf>, bool) {
    let mut files = Vec::new();
    let mut temporary = false;
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".roxcc") {
            files.push(entry.path());
        } else if name.contains(".tmp.") {
            temporary = true;
        }
    }
    files.sort();
    (files, temporary)
}

#[test]
fn a_warm_run_takes_its_blocks_from_the_cache_and_prints_the_same() {
    let Some(exe) = guest() else { return };
    let reference = run(exe, "work", "interp", None, &[]).stdout;
    assert!(reference.starts_with("work "), "{reference}");
    for engine in ["t1", "t2"] {
        let dir = scratch(&format!("warm-{engine}"));
        let plain = run(exe, "work", engine, None, &[]);
        assert_eq!(plain.stdout, reference, "{engine} without the cache");
        assert_eq!(plain.stat("aot_loaded"), 0);
        let cold = run(exe, "work", engine, Some(&dir), &[]);
        assert_eq!(cold.stdout, reference, "{engine}, cold cache");
        assert_eq!(cold.stat("aot_loaded"), 0, "{}", cold.stderr);
        assert_eq!(cold.notes("saved"), 1, "{}", cold.stderr);
        let (files, temporary) = cache_files(&dir);
        assert_eq!(files.len(), 1, "one file per program and configuration");
        assert!(!temporary);
        for round in 0..2 {
            let warm = run(exe, "work", engine, Some(&dir), &[]);
            assert_eq!(warm.stdout, reference, "{engine}, warm run {round}");
            assert!(
                warm.stat("aot_loaded") * 2 >= cold.stat("translated"),
                "warm run {round} replayed too little: {}",
                warm.stderr
            );
            assert!(
                warm.stat("translated") * 4 <= cold.stat("translated"),
                "warm run {round} translated too much: {}",
                warm.stderr
            );
            // A warm run that adds nothing does not rewrite the file.
            assert_eq!(warm.notes("saved"), 0, "{}", warm.stderr);
        }
        // The off switch wins over the environment.
        let off = run(exe, "work", engine, Some(&dir), &["--no-code-cache"]);
        assert_eq!(off.stdout, reference);
        assert_eq!(off.stat("aot_loaded"), 0);
    }
}

#[test]
fn a_warm_run_rebuilds_the_regions_of_the_cold_one() {
    let Some(exe) = guest() else { return };
    let dir = scratch("regions");
    let cold = run(exe, "long", "t2", Some(&dir), &[]);
    assert!(cold.stat("regions") >= 1, "no region: {}", cold.stderr);
    let warm = run(exe, "long", "t2", Some(&dir), &[]);
    assert_eq!(warm.stdout, cold.stdout);
    assert!(
        warm.notes("replayed a window") >= 1,
        "the recorded window was not replayed: {}",
        warm.stderr
    );
    assert!(
        warm.stat("regions") >= 1,
        "the warm run has no region: {}",
        warm.stderr
    );
}

#[test]
fn a_changed_program_is_never_served_the_old_code() {
    if guest().is_none() {
        return;
    }
    let dir = scratch("changed");
    let cache = dir.join("cache");
    let exe = build(&dir, "prog", 17);
    let other = build(&dir, "other", 23);
    age();
    let first = run(&exe, "work", "t2", Some(&cache), &[]);
    assert_eq!(first.notes("saved"), 1, "{}", first.stderr);
    let warm = run(&exe, "work", "t2", Some(&cache), &[]);
    assert!(warm.stat("aot_loaded") > 0);
    // The same path, the same size, other code: rewritten in place.
    let replacement = std::fs::read(&other).unwrap();
    assert_eq!(
        replacement.len(),
        std::fs::metadata(&exe).unwrap().len() as usize,
        "the two builds differ only in a constant"
    );
    std::fs::write(&exe, &replacement).unwrap();
    // Right after the write the file has no identity at all: nothing is loaded or saved.
    let racy = run(&exe, "work", "t2", Some(&cache), &[]);
    let expected = run(&other, "work", "interp", None, &[]).stdout;
    assert_ne!(expected, first.stdout, "the builds print different sums");
    assert_eq!(racy.stdout, expected);
    assert_eq!(racy.stat("aot_loaded"), 0, "{}", racy.stderr);
    assert_eq!(racy.notes("saved"), 0, "{}", racy.stderr);
    age();
    // With an identity again it is a different program: a new file, not the old one's blocks.
    let changed = run(&exe, "work", "t2", Some(&cache), &[]);
    assert_eq!(changed.stdout, expected);
    assert_eq!(changed.stat("aot_loaded"), 0, "{}", changed.stderr);
    assert_eq!(changed.notes("saved"), 1, "{}", changed.stderr);
    assert_eq!(cache_files(&cache).0.len(), 2);
    let again = run(&exe, "work", "t2", Some(&cache), &[]);
    assert_eq!(again.stdout, expected);
    assert!(again.stat("aot_loaded") > 0);
}

#[test]
fn a_damaged_cache_file_is_rejected_not_executed() {
    let Some(exe) = guest() else { return };
    let dir = scratch("damaged");
    let reference = run(exe, "work", "t2", Some(&dir), &[]).stdout;
    let (files, _) = cache_files(&dir);
    let file = files[0].clone();
    let good = std::fs::read(&file).unwrap();
    let rewrite = |bytes: &[u8]| {
        // Replace the file the way a writer does, keeping its private mode.
        let temp = file.with_extension("damaged");
        std::fs::write(&temp, bytes).unwrap();
        std::fs::set_permissions(&temp, std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .unwrap();
        std::fs::rename(&temp, &file).unwrap();
    };
    let check = |what: &str, bytes: &[u8], may_load: bool| {
        rewrite(bytes);
        let run = run(exe, "work", "t2", Some(&dir), &[]);
        assert_eq!(run.stdout, reference, "{what}");
        if !may_load {
            assert_eq!(run.stat("aot_loaded"), 0, "{what}: {}", run.stderr);
        }
        run
    };
    // Structural damage: the file is refused whole, removed, and written again.
    check("truncated", &good[..good.len() / 2], false);
    check("empty", &[], false);
    check("zeros", &vec![0u8; good.len()], false);
    let mut header = good.clone();
    header[20] ^= 0x40;
    let run_header = check("a flipped header bit", &header, false);
    assert!(run_header.notes("removed") >= 1, "{}", run_header.stderr);
    assert_eq!(run_header.notes("saved"), 1, "{}", run_header.stderr);
    let mut longer = good.clone();
    longer.extend_from_slice(&[0u8; 64]);
    check("trailing bytes", &longer, false);
    // Damage inside the records: each damaged block is refused by its own checksum and
    // translated instead; the others still replay.
    let records = good.len() / 3;
    let mut flipped = good.clone();
    for at in (records..good.len()).step_by(4099) {
        flipped[at] ^= 0x01;
    }
    let partial = check("flipped record bytes", &flipped, true);
    let intact = check("the intact file", &good, true);
    assert!(intact.stat("aot_loaded") > 0);
    assert!(
        partial.stat("translated") > intact.stat("translated"),
        "damaged records must be translated again: {} vs {}",
        partial.stderr,
        intact.stderr
    );
    // An index that points nowhere: every lookup misses.
    let mut index = good.clone();
    for at in (88 + 8..records.min(88 + 16 * 64)).step_by(16) {
        index[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    }
    check("a broken index", &index, true);
    // A file somebody else could have written is not executable content.
    rewrite(&good);
    std::fs::set_permissions(&file, std::os::unix::fs::PermissionsExt::from_mode(0o666)).unwrap();
    let open = run(exe, "work", "t2", Some(&dir), &[]);
    assert_eq!(open.stdout, reference);
    assert_eq!(open.stat("aot_loaded"), 0, "{}", open.stderr);
}

#[test]
fn concurrent_writers_leave_one_valid_file() {
    let Some(exe) = guest() else { return };
    let dir = scratch("writers");
    let reference = run(exe, "work", "t2", None, &[]).stdout;
    let outputs: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..12)
            .map(|_| scope.spawn(|| run(exe, "work", "t2", Some(&dir), &[]).stdout))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });
    for output in &outputs {
        assert_eq!(output, &reference);
    }
    let (files, temporary) = cache_files(&dir);
    assert_eq!(files.len(), 1, "every writer renamed onto the same name");
    assert!(!temporary, "no writer left a temporary file");
    let warm = run(exe, "work", "t2", Some(&dir), &[]);
    assert_eq!(warm.stdout, reference);
    assert!(warm.stat("aot_loaded") > 0, "{}", warm.stderr);
}

#[test]
fn fork_children_and_exec_images_use_the_cache() {
    let Some(exe) = guest() else { return };
    for threads in ["coop", "parallel"] {
        let dir = scratch(&format!("forkexec-{threads}"));
        let flag = format!("--threads={threads}");
        let reference = run(exe, "forkexec", "t2", None, &[&flag]).stdout;
        assert!(reference.contains("parent ") && reference.contains("child 0 3"));
        let cold = run(exe, "forkexec", "t2", Some(&dir), &[&flag]);
        assert_eq!(cold.stdout, reference, "{threads}, cold");
        // The parent, the exec'd image and the fork child each ended a generation.
        assert!(cold.notes("saved") >= 2, "{threads}: {}", cold.stderr);
        let warm = run(exe, "forkexec", "t2", Some(&dir), &[&flag]);
        assert_eq!(warm.stdout, reference, "{threads}, warm");
        // The parent, the child after its exec, and the child that only forked.
        assert!(warm.notes("opened") >= 3, "{threads}: {}", warm.stderr);
        assert!(warm.stat("aot_loaded") > 0, "{threads}: {}", warm.stderr);
    }
}

/// Every `holds N block(s), M replayed` note of `run`: what each process generation held
/// when it considered a save, and how much of it came from the file.
fn generations(run: &Run) -> Vec<(u64, u64)> {
    run.stderr
        .lines()
        .filter_map(|line| line.strip_prefix("rox code cache: pid "))
        .filter_map(|line| line.split_once(" holds "))
        .filter_map(|(_, rest)| {
            let (total, rest) = rest.split_once(" block(s), ")?;
            let replayed = rest.strip_suffix(" replayed")?;
            Some((total.parse().ok()?, replayed.parse().ok()?))
        })
        .collect()
}

#[test]
fn a_fork_child_and_an_exec_image_replay_what_the_file_has() {
    // A fork child inherits its parent's visit counts and an exec'd image of the same
    // program revisits the same PCs, so their translations come before the dispatcher's
    // usual replay visit; and call pairing translates callees the dispatcher never asked
    // for. Both must take the recorded blocks too.
    let Some(exe) = guest() else { return };
    for threads in ["coop", "parallel"] {
        let dir = scratch(&format!("forkexec-replay-{threads}"));
        let flag = format!("--threads={threads}");
        let reference = run(exe, "forkexec", "t2", None, &[&flag]).stdout;
        run(exe, "forkexec", "t2", Some(&dir), &[&flag]);
        run(exe, "forkexec", "t2", Some(&dir), &[&flag]);
        let warm = run(exe, "forkexec", "t2", Some(&dir), &[&flag]);
        assert_eq!(warm.stdout, reference, "{threads}, warm");
        let generations = generations(&warm);
        assert!(generations.len() >= 3, "{threads}: {}", warm.stderr);
        for (total, replayed) in generations {
            assert!(
                total - replayed <= (total / 4).max(16),
                "{threads}: a generation translated {} of {total} blocks: {}",
                total - replayed,
                warm.stderr
            );
        }
    }
}

#[test]
fn a_warm_run_replays_its_call_inlining_regions() {
    let Some(exe) = guest() else { return };
    // T1 inlines from the start (T2 not while a profile window is open, which in this
    // guest lasts the whole run); the replay is the same code for both.
    let (engine, mode) = ("t1", "work");
    // The guest's leaf callees are libc string routines, which run natively by default
    // (ROX_THUNKS) and are then never inlined: this test is about inlining, so thunks are off.
    let no_thunks = [("ROX_THUNKS", "0")];
    let reference = run(exe, mode, "interp", None, &[]).stdout;
    for threads in ["coop", "parallel"] {
        let flag = format!("--threads={threads}");
        let dir = scratch(&format!("inline-{threads}"));
        let cold = run_env(exe, mode, engine, Some(&dir), &[&flag], &no_thunks);
        assert_eq!(cold.stdout, reference, "{threads}, cold");
        let inlined = cold.stat("inlined_calls");
        assert!(
            inlined > 0,
            "{threads}: the guest inlines nothing: {}",
            cold.stderr
        );
        for round in 0..2 {
            let warm = run_env(exe, mode, engine, Some(&dir), &[&flag], &no_thunks);
            assert_eq!(warm.stdout, reference, "{threads}, warm run {round}");
            assert!(
                warm.stat("inlined_calls") * 4 <= inlined,
                "{threads}: warm run {round} inlined {} calls again (cold: {inlined}): {}",
                warm.stat("inlined_calls"),
                warm.stderr
            );
        }
    }
}

#[test]
fn threads_use_the_cache_in_both_thread_modes() {
    let Some(exe) = guest() else { return };
    let reference = run(exe, "threads", "interp", None, &[]).stdout;
    assert!(reference.starts_with("threads "), "{reference}");
    for threads in ["coop", "parallel"] {
        let dir = scratch(&format!("threads-{threads}"));
        let flag = format!("--threads={threads}");
        let cold = run(exe, "threads", "t2", Some(&dir), &[&flag]);
        assert_eq!(cold.stdout, reference, "{threads}, cold");
        // The solo phase and the threaded phase are different configurations: two files.
        assert_eq!(cache_files(&dir).0.len(), 2, "{threads}: {}", cold.stderr);
        for round in 0..3 {
            let warm = run(exe, "threads", "t2", Some(&dir), &[&flag]);
            assert_eq!(warm.stdout, reference, "{threads}, warm run {round}");
            assert!(warm.notes("opened") >= 2, "{threads}: {}", warm.stderr);
            assert!(warm.stat("aot_loaded") > 0, "{threads}: {}", warm.stderr);
        }
    }
}

#[test]
fn a_fault_in_a_replayed_block_reaches_the_guest_handler() {
    let Some(exe) = guest() else { return };
    let reference = run(exe, "segv", "interp", None, &[]).stdout;
    assert!(reference.contains("caught 3"), "{reference}");
    for engine in ["t1", "t2"] {
        let dir = scratch(&format!("segv-{engine}"));
        let cold = run(exe, "segv", engine, Some(&dir), &[]);
        assert_eq!(cold.stdout, reference, "{engine}, cold");
        let warm = run(exe, "segv", engine, Some(&dir), &[]);
        assert_eq!(warm.stdout, reference, "{engine}, warm");
        assert!(warm.stat("aot_loaded") > 0, "{}", warm.stderr);
    }
}

#[test]
fn the_cache_is_on_by_default_and_rox_cache_shows_and_clears_it() {
    let Some(exe) = guest() else { return };
    let dir = scratch("default-on");
    let rox = |args: &[&str], env: &[(&str, &str)]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
        command
            .env_remove("ROX_CODE_CACHE")
            .env_remove("ROX_CODE_CACHE_MAX")
            .env("ROX_CODE_CACHE_DIR", &dir)
            .args(args);
        for (name, value) in env {
            command.env(name, value);
        }
        let output = command.output().expect("spawn rox");
        assert!(output.status.success(), "rox {args:?}: {output:?}");
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    // Off by request: nothing is written.
    rox(&[exe.to_str().unwrap(), "work"], &[("ROX_CODE_CACHE", "0")]);
    rox(&["--no-code-cache", exe.to_str().unwrap(), "work"], &[]);
    assert!(cache_files(&dir).0.is_empty(), "an off cache wrote a file");
    assert!(rox(&["cache"], &[("ROX_CODE_CACHE", "0")]).starts_with("code cache: off"));
    // Neither the command line nor the environment says: the run fills the cache.
    rox(&[exe.to_str().unwrap(), "work"], &[]);
    let (files, temporary) = cache_files(&dir);
    assert!(!files.is_empty() && !temporary, "the default run left {files:?}");
    let status = rox(&["cache", "status"], &[]);
    assert!(status.starts_with("code cache: on"), "{status}");
    assert!(status.contains(dir.to_str().unwrap()), "{status}");
    assert!(status.contains(&format!("{} files", files.len())), "{status}");
    // `rox cache clear` empties it.
    let cleared = rox(&["cache", "clear"], &[]);
    assert!(cleared.starts_with(&format!("removed {} files", files.len())), "{cleared}");
    assert!(cache_files(&dir).0.is_empty());
    assert!(rox(&["cache"], &[]).contains("0 files"));
}
