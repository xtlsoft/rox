//! Code-cache exhaustion: with a tiny forced cache (`ROX_CODE_CACHE_SIZE`) the T1 and T2
//! dispatchers must flush the cache when it fills up and keep translating, with output identical
//! to the interpreter's.
//!
//! The guest has hundreds of distinct functions reached through a table (many blocks), a hot
//! loop with direct calls (a T2 region with inlined calls), and deep recursion whose frames span
//! several flushes (BL/RET pairs whose host return addresses must not survive a flush). Each run
//! must report at least one flush in `--stats=json`, otherwise the test would pass vacuously. A
//! missing cross compiler skips the test, like the other cross-compiled CLI tests.

use std::path::{Path, PathBuf};
use std::process::Command;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-cache-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Functions in the guest's table.
const FUNCS: usize = 400;

fn guest_source() -> String {
    let mut src = String::from(
        "#include <stdio.h>\n#include <sys/wait.h>\n#include <unistd.h>\ntypedef unsigned long u64;\n",
    );
    for i in 0..FUNCS {
        src.push_str(&format!(
            "__attribute__((noinline)) static u64 f{i}(u64 x) {{\n\
             \tfor (int j = 0; j < {loops}; j++) {{\n\
             \t\tif (x & {bit}ul) x = x * {mul}ul + {i}; else x = (x >> 3) ^ {xor}ul;\n\
             \t}}\n\
             \treturn x ^ (x >> {shift});\n}}\n",
            loops = 2 + i % 3,
            bit = 1u64 << (i % 13),
            mul = 31 + 2 * i,
            xor = 0x9e37_u64.wrapping_mul(i as u64 + 1),
            shift = 7 + i % 11,
        ));
    }
    src.push_str("static u64 (*const table[])(u64) = {");
    for i in 0..FUNCS {
        src.push_str(&format!("f{i},"));
    }
    src.push_str(&format!(
        "}};\n#define N {FUNCS}\n{}",
        r#"
__attribute__((noinline)) static u64 leaf_a(u64 x) { return x * 3 + 1; }
__attribute__((noinline)) static u64 leaf_b(u64 x) { return (x >> 1) ^ 0x55; }

/* A hot loop with direct calls: the tier-up promotes it to a region (calls inlined or paired). */
__attribute__((noinline)) static u64 hot(u64 x) {
    for (int i = 0; i < 300000; i++) {
        x = leaf_a(x) + leaf_b((u64)i);
        if (x & 0x100) x ^= (u64)i;
    }
    return x;
}

/* Deep recursion: every level calls a different table function on the way down and on the
 * way up, so new blocks are translated (and the cache flushed) while hundreds of guest
 * frames, and their BL/RET pairs, are pending. */
__attribute__((noinline)) static u64 rec(int depth, u64 acc) {
    if (depth == 0) return acc;
    acc = table[(depth * 7) % N](acc);
    u64 r = rec(depth - 1, acc + (u64)depth);
    return r ^ table[(depth * 13 + 1) % N](r);
}

int main(void) {
    u64 t = 1;
    for (int round = 0; round < 4; round++) {
        t += hot(t);
        for (int i = 0; i < N; i++) t = table[(i * 17 + round) % N](t);
        t += rec(350, t);
        printf("round %d %lu\n", round, t);
        if (round == 1) {
            /* A fork child starts from a private, empty cache at the same base; both
             * processes keep translating (and flushing) without touching each other. */
            fflush(stdout);
            pid_t pid = fork();
            if (pid == 0) {
                u64 c = t;
                for (int i = 0; i < N; i++) c = table[(i * 5) % N](c);
                c += rec(200, c);
                printf("child %lu\n", c);
                return 0;
            }
            int status = 0;
            waitpid(pid, &status, 0);
            printf("parent saw child exit %d\n", WEXITSTATUS(status));
        }
    }
    return 0;
}
"#
    ));
    src
}

fn compile(dir: &Path) -> PathBuf {
    let src = dir.join("many_blocks.c");
    std::fs::write(&src, guest_source()).unwrap();
    let exe = dir.join("many_blocks");
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-static", "-fno-inline-functions"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// Run `exe` under `engine`, returning stdout, stderr and the exit code.
fn run(exe: &Path, engine: &str, cache: Option<&str>) -> (String, String, i32) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_T2_LEGACY",
        "ROX_T2_STATS",
        "ROX_JIT_VERBOSE",
        "ROX_CODE_CACHE_SIZE",
    ] {
        command.env_remove(name);
    }
    if let Some(size) = cache {
        command.env("ROX_CODE_CACHE_SIZE", size);
    }
    command
        .args(["--engine", engine, "--stats=json"])
        .arg(exe);
    let out = command.output().expect("spawn rox");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.code().unwrap_or(-1),
    )
}

/// The value of `"key":N` in the `--stats=json` line.
fn stat(stderr: &str, key: &str) -> u64 {
    let needle = format!("\"{key}\":");
    let at = stderr
        .find(&needle)
        .unwrap_or_else(|| panic!("no {key} in stats: {stderr}"))
        + needle.len();
    stderr[at..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse()
        .unwrap()
}

#[test]
fn tiny_code_cache_flushes_and_matches_the_interpreter() {
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} not found");
        return;
    }
    let dir = scratch("flush");
    let exe = compile(&dir);
    let (expected, stderr, code) = run(&exe, "interp", None);
    assert_eq!(code, 0, "interp: {stderr}");
    assert_eq!(expected.lines().count(), 6, "{expected}");

    for engine in ["t1", "t2"] {
        // 64 KiB holds a few hundred blocks: the run flushes many times, including in the
        // middle of the recursion and of the hot loop's region compile.
        let (stdout, stderr, code) = run(&exe, engine, Some("64k"));
        assert_eq!(code, 0, "{engine}: {stderr}");
        assert_eq!(stdout, expected, "{engine} diverged: {stderr}");
        assert_eq!(stat(&stderr, "code_capacity"), 64 << 10, "{stderr}");
        let flushes = stat(&stderr, "code_flushes");
        assert!(flushes >= 2, "{engine}: expected flushes: {stderr}");
        assert!(
            stat(&stderr, "code_bytes_total") > stat(&stderr, "code_capacity"),
            "{engine}: {stderr}"
        );
        if engine == "t2" {
            assert!(stat(&stderr, "regions") >= 1, "no region promoted: {stderr}");
        }
    }

    // The default cache is large enough that this program never flushes.
    let (stdout, stderr, code) = run(&exe, "t2", None);
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stdout, expected);
    assert_eq!(stat(&stderr, "code_flushes"), 0, "{stderr}");
    assert_eq!(stat(&stderr, "code_capacity"), 512 << 20, "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_code_cache_size_falls_back_to_the_default() {
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} not found");
        return;
    }
    let dir = scratch("knob");
    let src = dir.join("hello.c");
    std::fs::write(
        &src,
        "#include <stdio.h>\nint main(void){ puts(\"hi\"); return 0; }\n",
    )
    .unwrap();
    let exe = dir.join("hello");
    let ok = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .arg("-static")
        .status()
        .expect("run cross compiler")
        .success();
    assert!(ok);
    let (stdout, stderr, code) = run(&exe, "t1", Some("lots"));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stdout, "hi\n");
    assert!(stderr.contains("ROX_CODE_CACHE_SIZE"), "{stderr}");
    assert_eq!(stat(&stderr, "code_capacity"), 512 << 20, "{stderr}");
    // Sizes are clamped: 1 byte becomes the 64 KiB minimum.
    let (_, stderr, code) = run(&exe, "t1", Some("1"));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(stat(&stderr, "code_capacity"), 64 << 10, "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}
