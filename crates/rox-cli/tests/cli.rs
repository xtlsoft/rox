//! The `rox` command line: help, version, implicit run, verbatim guest arguments, guest
//! environment options, engine selection and the friendly error messages / exit codes.
//!
//! Cases that need a guest compile a tiny C program with the aarch64 cross compiler (skipped
//! when it is missing, like the other cross-compiled tests) or use the `cargo xtask
//! guest-tests` fixtures (skipped when they are not built).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

const PROBE_SOURCE: &str = r#"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
extern char **environ;
int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "raise") == 0) { raise(atoi(argv[2])); return 0; }
    if (argc > 1 && strcmp(argv[1], "exec") == 0) {
        execl(argv[2], argv[2], "after-exec", (char *)0);
        return 99;
    }
    for (int i = 0; i < argc; i++) printf("argv[%d]=%s\n", i, argv[i]);
    for (char **e = environ; *e; e++)
        if (strncmp(*e, "ROX", 3) == 0 || strncmp(*e, "CLI_", 4) == 0) printf("env %s\n", *e);
    return 7;
}
"#;

fn scratch() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/cli-test");
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn have_cc() -> bool {
    Command::new(CROSS_CC)
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
}

fn compile(name: &str, static_link: bool) -> Option<PathBuf> {
    if !have_cc() {
        eprintln!("skipping: {CROSS_CC} is not installed");
        return None;
    }
    let dir = scratch();
    let source = dir.join("probe.c");
    std::fs::write(&source, PROBE_SOURCE).ok()?;
    let out = dir.join(name);
    let mut cc = Command::new(CROSS_CC);
    if static_link {
        cc.arg("-static");
    }
    let status = cc
        .arg("-O1")
        .arg("-o")
        .arg(&out)
        .arg(&source)
        .status()
        .ok()?;
    status.success().then_some(out)
}

fn probe() -> Option<&'static Path> {
    static PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();
    PROBE.get_or_init(|| compile("probe", true)).as_deref()
}

fn dynamic_probe() -> Option<&'static Path> {
    static PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();
    PROBE.get_or_init(|| compile("probe-dyn", false)).as_deref()
}

/// A rox command that inherits no ROX_* variable from the invoking shell.
fn rox() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn run(args: &[&str]) -> Output {
    rox().args(args).output().expect("run rox")
}

#[test]
fn help_documents_commands_options_engines_and_environment() {
    for flag in ["--help", "-h"] {
        let output = run(&[flag]);
        assert_eq!(output.status.code(), Some(0), "{flag}");
        let help = text(&output.stdout);
        for needle in [
            "Usage:",
            "rox [OPTIONS] <PROGRAM> [ARGS]...",
            "run",
            "aot",
            "info",
            "disasm",
            "system",
            "--engine",
            "--sysroot",
            "--persona",
            "--set-env",
            "--unset-env",
            "--argv0",
            "--stats",
            "--strace",
            "--version",
            "Engines:",
            "interp",
            "Environment:",
            "ROX_ENGINE",
            "ROX_SYSROOT",
            "ROX_AOT_CACHE",
            "Exit status:",
            "Examples:",
        ] {
            assert!(help.contains(needle), "{flag}: missing {needle:?}:\n{help}");
        }
    }
    for command in ["run", "aot", "info", "disasm", "system"] {
        let output = run(&[command, "--help"]);
        assert_eq!(output.status.code(), Some(0), "{command} --help");
        assert!(text(&output.stdout).contains("Usage: rox"), "{command}");
    }
}

#[test]
fn version_prints_build_information() {
    let short = run(&["-V"]);
    assert_eq!(short.status.code(), Some(0));
    assert_eq!(
        text(&short.stdout).trim(),
        format!("rox {}", env!("CARGO_PKG_VERSION"))
    );
    let long = run(&["--version"]);
    assert_eq!(long.status.code(), Some(0));
    let long = text(&long.stdout);
    for needle in ["target:", "profile:", "T1 codegen:", "engines:"] {
        assert!(long.contains(needle), "{long}");
    }
}

#[test]
fn usage_errors_exit_125() {
    let none = run(&[]);
    assert_eq!(none.status.code(), Some(125));
    assert!(text(&none.stderr).contains("Usage:"));
    for args in [
        vec!["--engine", "warp", "x"],
        vec!["--bogus", "x"],
        vec!["run"],
        vec!["-E", "NOEQUALS", "/bin/true"],
        vec!["--sysroot", "/nonexistent/rox-sysroot", "x"],
        vec!["system"],
    ] {
        let output = run(&args);
        assert_eq!(
            output.status.code(),
            Some(125),
            "{args:?}: {}",
            text(&output.stderr)
        );
    }
    let output = rox()
        .args(["x"])
        .env("ROX_ENGINE", "warp")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(125));
    assert!(text(&output.stderr).contains("ROX_ENGINE"));
}

#[test]
fn unrunnable_programs_get_one_line_errors() {
    let dir = scratch();
    let missing = run(&["/nonexistent/rox-guest"]);
    assert_eq!(missing.status.code(), Some(127));
    assert_eq!(
        text(&missing.stderr).trim(),
        "rox: /nonexistent/rox-guest: no such file or directory"
    );
    let bare = run(&["rox-no-such-guest"]);
    assert_eq!(bare.status.code(), Some(127));
    assert!(text(&bare.stderr).contains("command not found in PATH"));
    assert!(text(&bare.stderr).contains("hint: use ./rox-no-such-guest"));

    let host = run(&[env!("CARGO_BIN_EXE_rox")]);
    assert_eq!(host.status.code(), Some(126));
    let stderr = text(&host.stderr);
    if cfg!(target_arch = "x86_64") {
        assert!(stderr.contains("x86_64 program, not AArch64"), "{stderr}");
        assert!(stderr.contains("run it directly"), "{stderr}");
    }

    let text_file = dir.join("notes.txt");
    std::fs::write(&text_file, "hello\n").unwrap();
    let output = run(&[text_file.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(126));
    assert!(text(&output.stderr).contains("not an ELF program"));

    let script = dir.join("script.sh");
    std::fs::write(&script, "#!/bin/sh\necho hi\n").unwrap();
    let output = run(&[script.to_str().unwrap()]);
    // The script's interpreter is resolved (sysroot first, then the host) and checked like a
    // program: the host's /bin/sh is not an AArch64 program.
    assert_eq!(output.status.code(), Some(126));
    assert!(
        text(&output.stderr).contains("#! interpreter /bin/sh"),
        "{}",
        text(&output.stderr)
    );

    let output = run(&[dir.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(126));
    assert!(text(&output.stderr).contains("is a directory"));
}

#[test]
fn dynamic_program_without_its_loader_hints_at_sysroot() {
    let Some(exe) = dynamic_probe() else {
        return;
    };
    let empty = scratch().join("empty-sysroot");
    std::fs::create_dir_all(&empty).unwrap();
    let output = run(&["--sysroot", empty.to_str().unwrap(), exe.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(127));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("dynamic loader"), "{stderr}");
    assert!(stderr.contains("hint: pass --sysroot"), "{stderr}");
}

#[test]
fn implicit_run_passes_arguments_verbatim() {
    let Some(exe) = probe() else {
        return;
    };
    let exe = exe.to_str().unwrap();
    for prefix in [vec![], vec!["run"], vec!["run", "--"]] {
        let mut args = prefix.clone();
        args.extend([exe, "--help", "--engine", "x", "-E", "A=1", "--"]);
        let output = run(&args);
        assert_eq!(
            output.status.code(),
            Some(7),
            "{prefix:?}: {}",
            text(&output.stderr)
        );
        assert_eq!(
            text(&output.stdout),
            format!(
                "argv[0]={exe}\nargv[1]=--help\nargv[2]=--engine\nargv[3]=x\nargv[4]=-E\n\
                 argv[5]=A=1\nargv[6]=--\n"
            ),
            "{prefix:?}"
        );
    }
}

#[test]
fn guest_environment_and_argv0_options() {
    let Some(exe) = probe() else {
        return;
    };
    let output = rox()
        .args(["-E", "CLI_SET=1", "-U", "CLI_GONE", "--argv0", "renamed"])
        .args(["run", "--set-env", "CLI_LATER=x=y"])
        .arg(exe)
        .env("CLI_GONE", "1")
        .env("CLI_KEPT", "2")
        .env("ROX_ENGINE", "t1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(7), "{}", text(&output.stderr));
    let stdout = text(&output.stdout);
    assert!(stdout.starts_with("argv[0]=renamed\n"), "{stdout}");
    assert!(stdout.contains("env CLI_SET=1\n"), "{stdout}");
    assert!(stdout.contains("env CLI_LATER=x=y\n"), "{stdout}");
    assert!(stdout.contains("env CLI_KEPT=2\n"), "{stdout}");
    assert!(!stdout.contains("CLI_GONE"), "{stdout}");
    assert!(
        !stdout.contains("env ROX"),
        "ROX_* leaked to the guest: {stdout}"
    );
}

/// Which engine ran, as told by the `--stats` output.
fn engine_of(stderr: &str) -> &'static str {
    let engine = stderr
        .lines()
        .find_map(|line| line.trim().strip_prefix("engine:"))
        .map(str::trim);
    match engine {
        Some("interp") => "interp",
        Some("t2-legacy") => "t2-legacy",
        Some("t2") => "t2",
        Some("t1") => "t1",
        _ => "unknown",
    }
}

/// The value of one `--stats` summary line.
fn stat<'a>(stderr: &'a str, key: &str) -> Option<&'a str> {
    stderr
        .lines()
        .find_map(|line| line.trim().strip_prefix(&format!("{key}:")))
        .map(str::trim)
}

fn hello() -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests/hello");
    if path.is_file() {
        Some(path)
    } else {
        eprintln!("skipping: target/guests/hello is missing; run cargo xtask guest-tests");
        None
    }
}

/// CLI arguments, environment, and the engine expected to run.
type EngineCase = (
    &'static [&'static str],
    &'static [(&'static str, &'static str)],
    &'static str,
);

#[test]
fn engine_selection_and_precedence() {
    let Some(exe) = hello() else {
        return;
    };
    let cases: &[EngineCase] = &[
        (&[], &[], "t2"),
        (&["--engine", "t1"], &[], "t1"),
        (&["--engine", "interp"], &[], "interp"),
        (&["--engine", "t2-legacy"], &[], "t2-legacy"),
        (&[], &[("ROX_ENGINE", "t1")], "t1"),
        (&[], &[("ROX_ENGINE", "interp")], "interp"),
        (&["--engine", "t2"], &[("ROX_ENGINE", "interp")], "t2"),
        (&[], &[("ROX_ENGINE", "t1"), ("ROX_T2", "1")], "t1"),
        (&[], &[("ROX_JIT", "1")], "t1"),
        (&[], &[("ROX_T2", "1")], "t2"),
        (&[], &[("ROX_T2", "1"), ("ROX_T2_LEGACY", "1")], "t2-legacy"),
        (&[], &[("ROX_JIT", "0"), ("ROX_T2", "0")], "interp"),
        (&[], &[("ROX_T2_LEGACY", "1")], "t2"),
    ];
    for (args, envs, expected) in cases {
        let mut command = rox();
        command.args(*args).arg("--stats").arg(&exe);
        for (key, value) in *envs {
            command.env(key, value);
        }
        let output = command.output().unwrap();
        assert_eq!(output.status.code(), Some(0), "{args:?} {envs:?}");
        assert_eq!(text(&output.stdout), "hello\n", "{args:?} {envs:?}");
        let stderr = text(&output.stderr);
        assert_eq!(engine_of(&stderr), *expected, "{args:?} {envs:?}: {stderr}");
    }
    // --strace traces the guest's syscalls in every engine, qemu-style.
    for engine in ["t2", "t1", "interp"] {
        let output = run(&["--strace", "--engine", engine, exe.to_str().unwrap()]);
        assert_eq!(output.status.code(), Some(0), "{engine}");
        assert_eq!(text(&output.stdout), "hello\n", "{engine}");
        let stderr = text(&output.stderr);
        assert!(
            stderr.contains(" write(1,\"hello\\n\",6) = 6\n"),
            "{engine}: {stderr}"
        );
        assert!(
            stderr.contains(" exit_group(0)\n") || stderr.contains(" exit(0)\n"),
            "{engine}: {stderr}"
        );
    }
}

#[test]
fn exit_status_and_signals_pass_through_in_every_engine() {
    let Some(exe) = probe() else {
        return;
    };
    for engine in ["t2", "t1", "interp"] {
        let output = run(&["--engine", engine, exe.to_str().unwrap()]);
        assert_eq!(output.status.code(), Some(7), "{engine}");
        let output = run(&["--engine", engine, exe.to_str().unwrap(), "raise", "15"]);
        assert_eq!(
            output.status.code(),
            Some(128 + 15),
            "{engine}: {}",
            text(&output.stderr)
        );
    }
}

#[test]
fn exec_stays_in_the_selected_engine() {
    let Some(exe) = probe() else {
        return;
    };
    let exe = exe.to_str().unwrap();
    // A guest execve is performed in place by the same dispatcher, so the JIT statistics count
    // it and the new image's output follows.
    for engine in ["t2", "t1"] {
        let output = run(&["--engine", engine, "--stats", exe, "exec", exe]);
        assert_eq!(
            output.status.code(),
            Some(7),
            "{engine}: {}",
            text(&output.stderr)
        );
        assert!(
            text(&output.stdout).contains("argv[1]=after-exec"),
            "{engine}"
        );
        let stderr = text(&output.stderr);
        assert_eq!(stat(&stderr, "execs"), Some("1"), "{engine}: {stderr}");
    }
}
