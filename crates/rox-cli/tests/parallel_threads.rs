//! End-to-end tests for `--threads=parallel` (milestones M4b to M5 of
//! docs/design/PARALLEL-THREADS.md):
//! every guest thread on its own host thread.
//!
//! Each guest in `guests/par` is a static aarch64 pthread program that prints only
//! scheduling-independent values. It runs through the real `rox` binary on T1 and T2 with
//! `--threads=parallel`, several times (the interleaving is the host's, so one pass proves
//! little), and its output must match the expected text and the cooperative run. A missing
//! cross compiler skips the tests.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
/// Parallel runs of each guest per engine.
const REPEATS: usize = 5;
/// A run that takes longer than this is a hang.
const LIMIT: Duration = Duration::from_secs(120);

fn toolchain() -> bool {
    let found = Command::new("sh")
        .args(["-c", &format!("command -v {CROSS_CC} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false);
    if !found {
        eprintln!("skipping parallel thread test: {CROSS_CC} is missing");
    }
    found
}

fn compile(name: &str, source: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-par-{name}-{}", std::process::id()));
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

/// Run `image` and return (exit code, stdout, stderr); a run past [LIMIT] is killed and fails.
fn run(image: &Path, engine: &str, mode: &str, args: &[&str]) -> (Option<i32>, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_rox"))
        .args(["--engine", engine])
        .arg(format!("--threads={mode}"))
        .arg(image)
        .args(args)
        .env_remove("ROX_THREADS")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn rox");
    let started = Instant::now();
    loop {
        match child.try_wait().expect("wait for rox") {
            Some(_) => break,
            None if started.elapsed() > LIMIT => {
                let _ = child.kill();
                let _ = child.wait();
                panic!(
                    "{engine} --threads={mode} {}: no exit after {LIMIT:?}",
                    image.display()
                );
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

/// The guest prints `expected` and exits 0 under parallel threads on T1 and T2, every time;
/// with `coop`, the cooperative scheduler agrees.
fn check(name: &str, source: &str, args: &[&str], expected: &str, coop: bool) {
    if !toolchain() {
        return;
    }
    let image = compile(name, source);
    for engine in ["t1", "t2"] {
        if coop {
            let (code, stdout, stderr) = run(&image, engine, "coop", args);
            assert_eq!(code, Some(0), "{name} {engine} coop failed: {stderr}");
            assert_eq!(stdout, expected, "{name} {engine} coop output");
        }
        for pass in 0..REPEATS {
            let (code, stdout, stderr) = run(&image, engine, "parallel", args);
            assert_eq!(
                code,
                Some(0),
                "{name} {engine} parallel pass {pass} failed: {stderr}"
            );
            assert_eq!(
                stdout, expected,
                "{name} {engine} parallel pass {pass} output"
            );
        }
    }
}

#[test]
fn threads_sum_disjoint_slices_of_one_array() {
    check(
        "sum",
        include_str!("guests/par/sum.c"),
        &["4", "50"],
        "threads=4 total=34948433a19ca421\n",
        true,
    );
}

#[test]
fn a_mutex_and_an_atomic_counter_lose_no_increment() {
    check(
        "mutex_counter",
        include_str!("guests/par/mutex_counter.c"),
        &[],
        "counter=800000 atomic=2400000\n",
        true,
    );
}

#[test]
fn a_condvar_queue_delivers_every_item_once() {
    check(
        "condvar_queue",
        include_str!("guests/par/condvar_queue.c"),
        &[],
        "total=72001800010000\n",
        true,
    );
}

#[test]
fn raw_futex_waits_and_wakes_hand_a_token_back_and_forth() {
    check(
        "futex_pingpong",
        include_str!("guests/par/futex_pingpong.c"),
        &[],
        "handoffs=20000,20000\n",
        true,
    );
}

#[test]
fn a_thousand_threads_are_created_and_joined() {
    check(
        "churn",
        include_str!("guests/par/churn.c"),
        &[],
        "sum=1002000\n",
        true,
    );
}

/// The host kernel walks a dead thread's robust list, so only the parallel runtime reports
/// `EOWNERDEAD` (the cooperative scheduler and qemu-user leave the next locker waiting).
#[test]
fn a_robust_mutex_reports_its_dead_owner() {
    check(
        "robust",
        include_str!("guests/par/robust.c"),
        &[],
        "uncontended waiter: 0\nafter owner death: EOWNERDEAD\nrelock: 0\nafter child death: EOWNERDEAD\n",
        false,
    );
}

/// M4c: a thread blocked in the kernel (read, futex, nanosleep, epoll_wait) runs a handler
/// for a sibling's `pthread_kill` within 50 ms, and the call ends as on Linux with and
/// without `SA_RESTART`. (The cooperative scheduler does not restart the futex wait, so it is
/// not compared.)
#[test]
fn a_blocked_thread_takes_a_signal_promptly() {
    check(
        "kick",
        include_str!("guests/par/kick.c"),
        &[],
        "read restart=0 prompt=1 outcome=ok\n\
         futex restart=0 prompt=1 outcome=ok\n\
         nanosleep restart=0 prompt=1 outcome=ok\n\
         epoll restart=0 prompt=1 outcome=ok\n\
         read restart=1 prompt=1 outcome=ok\n\
         futex restart=1 prompt=1 outcome=ok\n\
         nanosleep restart=1 prompt=1 outcome=ok\n\
         epoll restart=1 prompt=1 outcome=ok\n",
        false,
    );
}

/// M4c: a timed futex wait or nanosleep that is kicked again and again without a signal for
/// its thread still ends at its own deadline.
#[test]
fn a_kicked_timed_wait_keeps_its_deadline() {
    check(
        "kick_timed",
        include_str!("guests/par/kick_timed.c"),
        &[],
        "futex result=ok full=1 bounded=1 pending=1\n\
         nanosleep result=ok full=1 bounded=1 pending=1\n",
        true,
    );
}

/// M4d: timers and signals reach compute-bound threads, `pthread_kill` and
/// `SIGEV_THREAD_ID` hit the named thread, a process-directed signal goes to a thread that
/// does not block it, and the per-thread CPU-time clocks are the threads' own. (The
/// cooperative scheduler has one host thread, so its CPU clocks differ: not compared.)
#[test]
fn signals_and_timers_are_routed_to_the_right_thread() {
    check(
        "sigroute",
        include_str!("guests/par/sigroute.c"),
        &[],
        "itimer fired=1\n\
         pthread_kill fired=1 on_worker=1\n\
         kill fired=1 on_worker=1\n\
         thread_id created=1 fired=1 on_target=1\n\
         thread_id created=1 fired=1 on_target=1\n\
         cpuclock have=1 worker_ran=1 sleeper_idle=1\n",
        false,
    );
}

/// M4c: `execve` while siblings are blocked in the kernel (a futex wait, a `read`, a
/// `nanosleep`) and one computes: their host calls are ended and the new image starts alone.
#[test]
fn an_exec_ends_blocked_siblings() {
    check(
        "exec_blocked",
        include_str!("guests/par/exec_blocked.c"),
        &[],
        "before exec\nafter exec: pid==tid 1 sum=10\n",
        true,
    );
}

/// M5: `fork` from a thread, fifty times, while four siblings hammer a mutex and malloc. The
/// child holds only the forking thread, and every lock a sibling could have held at the fork
/// (the runtime's own, and through the stop-the-world none of the guest's is mid-update for
/// the emulator) is usable in it: the child allocates, prints and exits 0.
#[test]
fn a_fork_while_siblings_hammer_a_mutex_and_malloc() {
    let mut expected = String::new();
    for child in 0..50 {
        expected.push_str(&format!("child {child} allocated 741100 tid==pid 1\n"));
    }
    expected.push_str("50 of 50 children exited 0, hammers ran 1\n");
    check(
        "fork_hammer",
        include_str!("guests/par/fork_hammer.c"),
        &[],
        &expected,
        true,
    );
}

/// A fork child of a process whose threads come and go can start a thread and can exit.
/// The emulator's host threads used to be `std::thread`s, and std takes a private mutex when
/// one starts or ends (and in `process::exit`); a fork that found it held by a starting or
/// ending sibling made a child that never exited. Found by the soak (PARALLEL-THREADS.md
/// §20) as a rare hang of `spawn_threads` on a loaded host. (The cooperative scheduler has
/// one host thread and takes six seconds for this guest: not compared.)
#[test]
fn a_fork_while_sibling_threads_start_and_end() {
    check(
        "fork_churn",
        include_str!("guests/par/fork_churn.c"),
        &["60"],
        "60 of 60 children exited with their code, 15 ran a thread, churn 1\n",
        false,
    );
}

/// M5: `execve` from a thread that is not the leader. The new image's `getpid()` and
/// `gettid()` are the old leader's (also for the host kernel: a contended PI mutex works),
/// in a forked child whose leader is blocked and in the top-level process whose leader has
/// called `pthread_exit`.
#[test]
fn an_exec_from_a_non_leader_thread_takes_the_leaders_tid() {
    check(
        "exec_nonleader",
        include_str!("guests/par/exec_nonleader.c"),
        &[],
        "child: pid kept 1, tid is the leader's 1, execer was not the leader 1, sum 10, pi mutex 1\n\
         parent: reaped the child's pid 1, status 7\n\
         top: pid kept 1, tid is the leader's 1, execer was not the leader 1, sum 10, pi mutex 1\n",
        true,
    );
}

/// M8: an `execve` that stops the world while siblings wait for the translator to finish a
/// profile window. A waiter that the exec ended used to go on and run a block it remembered,
/// in a code cache the exec had replaced: SIGSEGV at a code-cache address, the
/// `exec_nonleader` crash of the soak (2 in 778 under load; this guest hit it in 4 of 10
/// runs of 40 execs on T2).
#[test]
fn an_exec_ends_siblings_that_wait_for_the_translator() {
    check(
        "exec_window",
        include_str!("guests/par/exec_window.c"),
        &["60"],
        "every exec left a working image, pid is tid 1\n",
        false,
    );
}

/// M5: `posix_spawn` and `vfork` from three threads at once while two more compute. Every
/// child is reaped with its own status, and a vfork suspends only the thread that called it.
#[test]
fn posix_spawn_and_vfork_from_a_threaded_process() {
    check(
        "spawn_threads",
        include_str!("guests/par/spawn_threads.c"),
        &[],
        "48 of 48 children returned their code, siblings ran during a vfork 1\n",
        true,
    );
}

/// M5: a full code cache with four threads running. With a 64 KiB cache the run flushes
/// hundreds of times; each flush stops the world, and a thread that ran on in stale code
/// would compute a wrong sum or crash. The sums must match the interpreter's.
#[test]
fn a_tiny_code_cache_flushes_under_running_threads() {
    if !toolchain() {
        return;
    }
    let image = compile("cache_flush", include_str!("guests/par/cache_flush.c"));
    let (code, expected, stderr) = run(&image, "interp", "coop", &[]);
    assert_eq!(code, Some(0), "interp failed: {stderr}");
    assert!(expected.ends_with("4 of 4 match the single-threaded pass\n"));
    for engine in ["t1", "t2"] {
        for pass in 0..REPEATS {
            let output = Command::new(env!("CARGO_BIN_EXE_rox"))
                .args(["--engine", engine, "--threads=parallel", "--stats=json"])
                .arg(&image)
                .env_remove("ROX_THREADS")
                .env("ROX_CODE_CACHE_SIZE", "64k")
                .stdin(std::process::Stdio::null())
                .output()
                .expect("spawn rox");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.code(),
                Some(0),
                "{engine} pass {pass} failed: {stderr}"
            );
            assert_eq!(
                String::from_utf8_lossy(&output.stdout),
                expected,
                "{engine} pass {pass} output"
            );
            let flushes: u64 = stderr
                .split("\"code_flushes\":")
                .nth(1)
                .map(|rest| rest.chars().take_while(char::is_ascii_digit).collect())
                .and_then(|digits: String| digits.parse().ok())
                .unwrap_or_else(|| panic!("no code_flushes in the stats: {stderr}"));
            assert!(flushes >= 10, "{engine} pass {pass}: {flushes} flushes");
        }
    }
}

/// M5: a `SIGCHLD` handler runs within a second of a child's exit while every thread of the
/// process sits in a futex wait (the host `SIGCHLD` kicks a thread, which harvests the child).
#[test]
fn a_sigchld_handler_runs_while_every_thread_sleeps() {
    check(
        "sigchld",
        include_str!("guests/par/sigchld.c"),
        &[],
        "handler ran 3 times, promptly 3, reaped 3\n",
        true,
    );
}

/// M5: `ITIMER_PROF` and `ITIMER_VIRTUAL` run on the process's CPU time: SIGPROF arrives
/// while threads compute, stands still while every thread sleeps, and a one-shot
/// `ITIMER_VIRTUAL` fires once. (The cooperative scheduler has no CPU-time timers.)
#[test]
fn cpu_time_interval_timers_fire_while_threads_compute() {
    check(
        "cpu_itimers",
        include_str!("guests/par/cpu_itimers.c"),
        &[],
        "prof while busy 1, getitimer 1, quiet while idle 1, old value 1, disarmed 1, \
         none after 1, vtalrm once 1\n",
        false,
    );
}

/// The cooperative scheduler's slice timer is not lost when a slice expires right after it was
/// armed. On a loaded host the dispatcher can lose the CPU for longer than a slice between
/// arming the timer for the next thread and running it; the old code then cleared the
/// expiry it had just armed, and a thread that never leaves generated code (the guest's
/// spinning thread) kept the CPU for good: the run hung before its exec. A 20 microsecond
/// slice (`ROX_COOP_SLICE_US`) makes that window the common case.
#[test]
fn a_coop_slice_that_expires_at_once_is_not_lost() {
    if !toolchain() {
        return;
    }
    let image = compile(
        "exec_blocked_slice",
        include_str!("guests/par/exec_blocked.c"),
    );
    for engine in ["t1", "t2"] {
        for pass in 0..10 {
            let mut child = Command::new(env!("CARGO_BIN_EXE_rox"))
                .args(["--engine", engine, "--threads=coop"])
                .arg(&image)
                .env_remove("ROX_THREADS")
                .env("ROX_COOP_SLICE_US", "20")
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
                .expect("spawn rox");
            let started = Instant::now();
            while child.try_wait().expect("wait for rox").is_none() {
                if started.elapsed() > Duration::from_secs(30) {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("{engine} coop pass {pass}: the spinning thread kept the CPU");
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let output = child.wait_with_output().expect("collect rox output");
            assert_eq!(output.status.code(), Some(0), "{engine} coop pass {pass}");
            assert_eq!(
                String::from_utf8_lossy(&output.stdout),
                "before exec\nafter exec: pid==tid 1 sum=10\n",
                "{engine} coop pass {pass}"
            );
        }
    }
}

/// Parallel threads use the cores: four compute-bound threads finish well ahead of the
/// cooperative scheduler's one-at-a-time run of the same work.
#[test]
fn compute_bound_threads_run_at_the_same_time() {
    if !toolchain() {
        return;
    }
    if std::thread::available_parallelism().map_or(1, |n| n.get()) < 4 {
        eprintln!("skipping the scaling check: fewer than four host CPUs");
        return;
    }
    let image = compile("scale", include_str!("guests/par/sum.c"));
    let time = |mode: &str| {
        let started = Instant::now();
        let (code, stdout, stderr) = run(&image, "t1", mode, &["4", "400"]);
        assert_eq!(code, Some(0), "sum {mode} failed: {stderr}");
        (started.elapsed(), stdout)
    };
    let (coop, coop_out) = time("coop");
    // The best of three: the test machine runs other tests at the same time.
    let mut parallel = Duration::MAX;
    for _ in 0..3 {
        let (elapsed, stdout) = time("parallel");
        assert_eq!(stdout, coop_out);
        parallel = parallel.min(elapsed);
    }
    assert!(
        parallel.as_secs_f64() < coop.as_secs_f64() * 0.7,
        "four threads took {parallel:?} in parallel and {coop:?} cooperatively"
    );
}

/// `ROX_THREADS_SHUFFLE=1` (random yields and sleeps of up to 200 µs at the runtime's safe
/// points, lock hand-overs, thread starts and exits and before blocking calls) widens the
/// runtime's race windows without changing what a guest computes: thread creation and exit, a
/// contended mutex, signals to blocked threads and a fork beside running siblings give the
/// same output under three seeds.
#[test]
fn shuffled_schedules_change_no_result() {
    if !toolchain() {
        return;
    }
    let guests: [(&str, &str, &[&str], &str); 4] = [
        (
            "mutex_counter",
            include_str!("guests/par/mutex_counter.c"),
            &[],
            "counter=800000 atomic=2400000\n",
        ),
        ("sum", include_str!("guests/par/sum.c"), &["4", "20"], ""),
        (
            "kick_timed",
            include_str!("guests/par/kick_timed.c"),
            &[],
            "futex result=ok full=1 bounded=1 pending=1\nnanosleep result=ok full=1 bounded=1 pending=1\n",
        ),
        (
            "fork_churn",
            include_str!("guests/par/fork_churn.c"),
            &["12"],
            "12 of 12 children exited with their code, 3 ran a thread, churn 1\n",
        ),
    ];
    for (name, source, args, expected) in guests {
        // A directory of its own: other tests of this binary build the same guests, and
        // `compile` starts by removing the directory.
        let image = compile(&format!("shuffled_{name}"), source);
        let plain = run(&image, "t2", "parallel", args);
        assert_eq!(plain.0, Some(0), "{name} failed: {}", plain.2);
        if !expected.is_empty() {
            assert_eq!(plain.1, expected, "{name} output");
        }
        for seed in ["1", "2", "77"] {
            let output = Command::new(env!("CARGO_BIN_EXE_rox"))
                .args(["--engine", "t2", "--threads=parallel"])
                .arg(&image)
                .args(args)
                .env_remove("ROX_THREADS")
                .env("ROX_THREADS_SHUFFLE", "1")
                .env("ROX_THREADS_SHUFFLE_SEED", seed)
                .stdin(std::process::Stdio::null())
                .output()
                .expect("run rox");
            assert_eq!(
                output.status.code(),
                Some(0),
                "{name} shuffled with seed {seed} failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&output.stdout),
                plain.1,
                "{name} shuffled with seed {seed}"
            );
        }
    }
}
