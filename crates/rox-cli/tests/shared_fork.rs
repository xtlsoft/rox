//! T1/T2 differential test for guest `MAP_SHARED` memory across a host fork.
//!
//! The T1 and T2 dispatchers give a guest process a real host process, so a guest `fork` is a
//! host `fork`. Guest pages are private host mappings and are therefore copy-on-write across
//! that fork, which is exactly what a private guest mapping wants but not what `MAP_SHARED`
//! means. This test compiles one glibc guest that exercises both sides:
//!
//! * a `MAP_ANONYMOUS | MAP_SHARED` page the child writes its pid into and the parent reads
//!   back (the shape of LTP's `getpid02`),
//! * a file-backed `MAP_SHARED` page holding result counters the child increments and the
//!   parent observes, with an `msync` write-back to the file (the shape of LTP's `mmap01`
//!   result counters),
//! * a second fork from the parent over the same already-shared ranges,
//! * a private `MAP_PRIVATE` control page that must stay private.
//!
//! The guest is run under T0 (the reference model), T1, T2 and qemu-aarch64, and all four must
//! print the same lines and exit zero. A missing cross compiler or qemu skips the test, like the
//! other cross-compiled CLI tests.

use std::path::{Path, PathBuf};
use std::process::Command;

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping shared-fork test: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    Some(())
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-shared-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-static", "-Wno-unused-result"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tier {
    T0,
    T1,
    T2,
}

impl Tier {
    fn label(self) -> &'static str {
        match self {
            Tier::T0 => "T0",
            Tier::T1 => "T1",
            Tier::T2 => "T2",
        }
    }
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_with(path: &Path, tier: Tier) -> Run {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.arg("run").arg(path);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_T2_VERBOSE",
        "ROX_JIT_VERBOSE",
        "ROX_T2_CHAIN",
        "ROX_AOT_CACHE",
        "ROX_AOT_DUMP",
        "ROX_PIE_BASE",
        "ROX_SVE_VL",
        "ROX_SYSROOT",
    ] {
        command.env_remove(name);
    }
    match tier {
        Tier::T0 => {
            command.env("ROX_ENGINE", "interp");
        }
        Tier::T1 => {
            command.env("ROX_JIT", "1");
        }
        Tier::T2 => {
            command.env("ROX_T2", "1");
        }
    }
    let output = command.output().expect("spawn rox");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

const SHARED_FORK: &str = r#"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#define PAGE 4096

static int failures;

static void check(const char *name, int ok) {
    printf("%s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) failures++;
}

int main(void) {
    int status = 0;

    /* getpid02 shape: a MAP_SHARED anonymous page exchanged across fork. */
    volatile pid_t *shared = mmap(0, PAGE, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared == MAP_FAILED) return 90;
    shared[0] = 0;
    pid_t child = fork();
    if (child == 0) {
        shared[0] = getpid();
        _exit(0);
    }
    if (child < 0 || waitpid(child, &status, 0) != child) return 91;
    check("anon-shared-child-pid",
          shared[0] == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);

    /* mmap01 shape: file-backed MAP_SHARED counters, plus a private control page. */
    char path[] = "/tmp/rox-shared-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return 92;
    unlink(path);
    if (ftruncate(fd, PAGE) != 0) return 93;
    volatile long *counter = mmap(0, PAGE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    unsigned char *priv = mmap(0, PAGE, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (counter == MAP_FAILED || priv == MAP_FAILED) return 94;
    counter[0] = 0;
    counter[1] = 0;
    priv[0] = 1;
    child = fork();
    if (child == 0) {
        counter[0] += 1;
        counter[1] = getpid();
        priv[0] = 2;
        _exit(0);
    }
    if (child < 0 || waitpid(child, &status, 0) != child) return 95;
    check("file-shared-counter", counter[0] == 1 && counter[1] == child);
    check("private-cow", priv[0] == 1);

    /* msync must write the shared page back over the file. */
    counter[0] = 41;
    counter[1] = 0;
    if (msync((void *)counter, PAGE, MS_SYNC) != 0) return 96;
    unsigned char buf[PAGE];
    if (pread(fd, buf, sizeof buf, 0) != (ssize_t)sizeof buf) return 97;
    check("msync-writeback", ((volatile long *)buf)[0] == 41);

    /* A second fork over the already-shared mapping must exchange both ways. */
    counter[0] = 7;
    child = fork();
    if (child == 0) {
        long seen = counter[0];
        counter[1] = seen * 2;
        _exit(0);
    }
    if (child < 0 || waitpid(child, &status, 0) != child) return 98;
    check("second-fork-shared", counter[1] == 14);

    printf("shared fork %s\n", failures ? "fail" : "ok");
    close(fd);
    return failures ? 1 : 0;
}
"#;

const EXPECTED: &str = "anon-shared-child-pid ok
file-shared-counter ok
private-cow ok
msync-writeback ok
second-fork-shared ok
shared fork ok
";

#[test]
fn map_shared_survives_the_host_fork() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("basic");
    let image = compile(&dir, "shared_fork", SHARED_FORK);

    let t0 = run_with(&image, Tier::T0);
    assert_eq!(t0.code, 0, "T0 failed: {}", t0.stderr);
    assert_eq!(t0.stdout, EXPECTED, "T0 output: {}", t0.stderr);

    for tier in [Tier::T1, Tier::T2] {
        let run = run_with(&image, tier);
        assert_eq!(
            run.code,
            0,
            "{} failed: {}stdout: {}",
            tier.label(),
            run.stderr,
            run.stdout
        );
        assert_eq!(
            run.stdout,
            EXPECTED,
            "{} output differs from T0: {}",
            tier.label(),
            run.stderr
        );
    }

    if have("qemu-aarch64") {
        let output = Command::new("qemu-aarch64")
            .arg(&image)
            .output()
            .expect("spawn qemu-aarch64");
        assert_eq!(
            output.status.code(),
            Some(0),
            "qemu failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            EXPECTED,
            "qemu output differs: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
