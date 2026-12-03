//! `cargo xtask dist [--deb] [--dynamic] [--skip-build] [--out DIR]`: release tarball (and .deb).
//!
//! Output goes to `<target dir>/dist/`: `rox-<version>-<triple>.tar.gz` holding `bin/rox`,
//! a man page, bash/zsh/fish completions, README.md and LICENSE; with `--deb` also
//! `rox_<version>_amd64.deb`. On `x86_64-unknown-linux-gnu` with `libc.a` installed, `dist`
//! builds a static-PIE binary by default so `rox binfmt install` works inside containers without
//! host shared libraries; pass `--dynamic` to keep a dynamically linked release binary.
//! `--skip-build` packages an existing `<target dir>/release/rox` (or the binary named by
//! `ROX_DIST_BIN`). `ROX_BUILD_ID` overrides the build id and `SOURCE_DATE_EPOCH` the archive
//! mtime.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::workspace_root;

const DEFAULT_MTIME: &str = "1704067200";

const STATIC_PIE_TARGET: &str = "x86_64-unknown-linux-gnu";
const STATIC_PIE_FLAGS: &str =
    "-C target-feature=+crt-static -C relocation-model=pie -C link-arg=-static-pie";

fn has_static_libc() -> bool {
    [
        "/usr/lib/x86_64-linux-gnu/libc.a",
        "/usr/lib64/libc.a",
        "/usr/lib/libc.a",
    ]
    .iter()
    .any(|path| Path::new(path).is_file())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut deb = false;
    let mut dynamic = false;
    let mut skip_build = false;
    let mut out: Option<PathBuf> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--deb" => deb = true,
            "--dynamic" => dynamic = true,
            "--skip-build" => skip_build = true,
            "--out" => out = Some(it.next().ok_or("--out needs a directory")?.into()),
            other => {
                return Err(format!(
                    "dist: unknown option {other}\nusage: cargo xtask dist [--deb] [--dynamic] [--skip-build] [--out DIR]"
                ));
            }
        }
    }
    let root = workspace_root();
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .map(|p| if p.is_absolute() { p } else { root.join(p) })
        .unwrap_or_else(|| root.join("target"));
    let use_static_pie =
        !dynamic && host_triple().as_deref() == Ok(STATIC_PIE_TARGET) && has_static_libc();
    if !skip_build {
        let id = build_id(&root);
        let mut cmd = Command::new("cargo");
        cmd.args(["build", "--release", "-p", "rox-cli", "--bin", "rox"])
            .env("ROX_BUILD_ID", &id)
            .current_dir(&root);
        if use_static_pie {
            println!("dist: building static-PIE release rox (build id {id})");
            let flags = match std::env::var("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS") {
                Ok(existing) if !existing.trim().is_empty() => {
                    format!("{existing} {STATIC_PIE_FLAGS}")
                }
                _ => STATIC_PIE_FLAGS.to_string(),
            };
            cmd.args(["--target", STATIC_PIE_TARGET])
                .env("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", flags);
        } else {
            println!("dist: building release rox (build id {id})");
        }
        let status = cmd.status().map_err(|e| format!("cargo: {e}"))?;
        if !status.success() {
            return Err("release build failed".into());
        }
    }
    let default_bin = if !skip_build && use_static_pie {
        target_dir.join(format!("{STATIC_PIE_TARGET}/release/rox"))
    } else {
        target_dir.join("release/rox")
    };
    let bin = std::env::var_os("ROX_DIST_BIN")
        .map(PathBuf::from)
        .unwrap_or(default_bin);
    if !bin.is_file() {
        return Err(format!(
            "{} not found (run without --skip-build)",
            bin.display()
        ));
    }
    let out = out.unwrap_or_else(|| target_dir.join("dist"));
    let files = package(&root, &bin, &out, deb)?;
    for f in files {
        println!("dist: wrote {}", f.display());
    }
    Ok(())
}

fn capture(cmd: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(cmd).args(args).output().ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn build_id(root: &Path) -> String {
    if let Some(id) = std::env::var("ROX_BUILD_ID").ok().filter(|s| !s.is_empty()) {
        return id;
    }
    let date = capture("date", &["-u", "+%Y%m%d"]).unwrap_or_else(|| "unknown".into());
    let rev = if root.join(".git").exists() {
        capture(
            "git",
            &[
                "-C",
                &root.to_string_lossy(),
                "rev-parse",
                "--short",
                "HEAD",
            ],
        )
        .map(|h| format!("+g{h}"))
    } else {
        capture("cobuild", &["--version"])
            .and_then(|v| v.split_whitespace().last().map(|v| format!("+cobuild-{v}")))
    };
    format!("{date}{}", rev.unwrap_or_default())
}

fn workspace_version(root: &Path) -> Result<String, String> {
    let text = fs::read_to_string(root.join("Cargo.toml")).map_err(|e| e.to_string())?;
    let section = text
        .split("[workspace.package]")
        .nth(1)
        .ok_or("no [workspace.package]")?;
    section
        .lines()
        .find_map(|l| {
            let l = l.trim();
            l.strip_prefix("version")
                .and_then(|r| r.trim_start().strip_prefix('='))
                .map(|v| v.trim().trim_matches('"').to_string())
        })
        .ok_or_else(|| "workspace version not found".into())
}

fn host_triple() -> Result<String, String> {
    capture("rustc", &["-vV"])
        .and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("host: ").map(str::to_string))
        })
        .ok_or_else(|| "cannot determine host triple from rustc -vV".into())
}

fn write(path: &Path, content: &str, mode: u32) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    fs::write(path, content).map_err(|e| format!("{}: {e}", path.display()))?;
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).map_err(|e| e.to_string())
}

fn run_cmd(cmd: &mut Command) -> Result<(), String> {
    let status = cmd
        .status()
        .map_err(|e| format!("{:?}: {e}", cmd.get_program()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{:?} failed", cmd.get_program()))
    }
}

/// Lay out the install tree (relative to `prefix_dir`, with `usr/` when `usr` is set).
fn install_tree(bin: &Path, dir: &Path, usr: bool) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let base = if usr {
        dir.join("usr")
    } else {
        dir.to_path_buf()
    };
    let bindir = base.join("bin");
    fs::create_dir_all(&bindir).map_err(|e| e.to_string())?;
    fs::copy(bin, bindir.join("rox")).map_err(|e| format!("copy {}: {e}", bin.display()))?;
    fs::set_permissions(bindir.join("rox"), fs::Permissions::from_mode(0o755))
        .map_err(|e| e.to_string())?;
    write(&base.join("share/man/man1/rox.1"), MAN_PAGE, 0o644)?;
    write(
        &base.join("share/bash-completion/completions/rox"),
        BASH_COMPLETION,
        0o644,
    )?;
    write(
        &base.join("share/zsh/site-functions/_rox"),
        ZSH_COMPLETION,
        0o644,
    )?;
    write(
        &base.join("share/fish/vendor_completions.d/rox.fish"),
        FISH_COMPLETION,
        0o644,
    )?;
    Ok(())
}

fn package(root: &Path, bin: &Path, out: &Path, deb: bool) -> Result<Vec<PathBuf>, String> {
    let version = workspace_version(root)?;
    let triple = host_triple()?;
    let mtime = std::env::var("SOURCE_DATE_EPOCH").unwrap_or_else(|_| DEFAULT_MTIME.into());
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let stage = out.join(format!("stage-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    let mut written = Vec::new();

    // Tarball.
    let name = format!("rox-{version}-{triple}");
    let top = stage.join(&name);
    install_tree(bin, &top, false)?;
    let readme = fs::read_to_string(root.join("README.md")).unwrap_or_else(|_| "rox\n".into());
    write(&top.join("README.md"), &readme, 0o644)?;
    let license = ["LICENSE", "LICENSE.md", "LICENSE-MIT", "COPYING"]
        .iter()
        .find_map(|n| fs::read_to_string(root.join(n)).ok())
        .unwrap_or_else(|| {
            eprintln!("dist: no LICENSE file at the repository root; writing a placeholder note");
            format!("rox {version}\nNo license file was present in the source tree when this archive was built.\n")
        });
    write(&top.join("LICENSE"), &license, 0o644)?;
    let tarball = out.join(format!("{name}.tar.gz"));
    let tar = out.join(format!("{name}.tar"));
    run_cmd(
        Command::new("tar")
            .args(["--sort=name", "--owner=0", "--group=0", "--numeric-owner"])
            .arg(format!("--mtime=@{mtime}"))
            .arg("-cf")
            .arg(&tar)
            .arg("-C")
            .arg(&stage)
            .arg(&name),
    )?;
    let gz = Command::new("gzip")
        .args(["-n", "-9", "-c"])
        .arg(&tar)
        .output()
        .map_err(|e| format!("gzip: {e}"))?;
    if !gz.status.success() {
        return Err("gzip failed".into());
    }
    fs::write(&tarball, gz.stdout).map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&tar);
    written.push(tarball);

    if deb {
        let pkg = stage.join("deb");
        install_tree(bin, &pkg, true)?;
        // Debian wants compressed man pages.
        let man = pkg.join("usr/share/man/man1/rox.1");
        run_cmd(Command::new("gzip").args(["-n", "-9"]).arg(&man))?;
        let size_kb = fs::metadata(bin).map(|m| m.len() / 1024).unwrap_or(0);
        let control = format!(
            "Package: rox\nVersion: {version}\nArchitecture: amd64\nMaintainer: rox developers <rox@localhost>\n\
             Installed-Size: {size_kb}\nSection: utils\nPriority: optional\n\
             Description: AArch64 Linux binary translator for x86-64\n \
             rox runs AArch64 (arm64) Linux programs on x86-64 hosts using a tiered JIT.\n"
        );
        write(&pkg.join("DEBIAN/control"), &control, 0o644)?;
        let debfile = out.join(format!("rox_{version}_amd64.deb"));
        run_cmd(
            Command::new("dpkg-deb")
                .args(["--build", "--root-owner-group"])
                .arg(&pkg)
                .arg(&debfile),
        )?;
        written.push(debfile);
    }
    let _ = fs::remove_dir_all(&stage);
    Ok(written)
}

const MAN_PAGE: &str = r#".TH ROX 1 "" "rox" "User Commands"
.SH NAME
rox \- run AArch64 (arm64) Linux programs on x86-64
.SH SYNOPSIS
.B rox
[\fIOPTIONS\fR] \fIPROGRAM\fR [\fIARGS\fR]...
.br
.B rox
\fICOMMAND\fR [\fIOPTIONS\fR] [\fIARGS\fR]...
.SH DESCRIPTION
.B rox
is a binary translator that runs AArch64 Linux user-space programs on x86-64 Linux hosts.
It translates guest code with a tiered JIT and emulates the Linux system call interface.
Arguments after \fIPROGRAM\fR are passed to it unchanged.
.SH COMMANDS
.TP
.B run
Run an AArch64 Linux program. This is the default: \fBrox PROGRAM\fR means \fBrox run PROGRAM\fR.
.TP
.B aot
Run a program once and save its translated code to \fIPROGRAM\fR.roxaot.
.TP
.B info \fIELF\fR
Show the ELF header and load segments of a program.
.TP
.B disasm \fIHEXWORD\fR...
Decode AArch64 instruction words given in hex.
.TP
.B system
Boot a full system image (not implemented yet).
.TP
.B doctor
Check the host: CPU features, sysroot, binfmt, code cache and qemu.
.SH OPTIONS
.TP
\fB\-\-engine\fR \fIENGINE\fR
Execution engine: \fBt2\fR (tiered JIT with hot-loop re-optimisation, the default),
\fBt1\fR (baseline JIT) or \fBinterp\fR (reference interpreter).
.TP
\fB\-L\fR, \fB\-\-sysroot\fR \fIDIR\fR
Root filesystem for dynamically linked programs.
.TP
\fB\-\-persona\fR \fINAME\fR, \fB\-\-cpu\fR \fINAME\fR
CPU persona: baseline (default), sve, sve2, sme, sme2, max.
.TP
\fB\-E\fR, \fB\-\-set\-env\fR \fIVAR=VALUE\fR
Set VAR in the guest environment (repeatable).
.TP
\fB\-U\fR, \fB\-\-unset\-env\fR \fIVAR\fR
Remove VAR from the guest environment (repeatable).
.TP
\fB\-0\fR, \fB\-\-argv0\fR \fINAME\fR
Pass NAME to the program as argv[0].
.TP
\fB\-\-stats\fR[=\fIFORMAT\fR]
Print a summary when the program exits: blocks translated, T2 regions, translation time,
system calls and signals. FORMAT is text (default) or json.
.TP
\fB\-\-strace\fR, \fB\-\-trace\-syscalls\fR
Log system calls to stderr in qemu style, name(args) = result, with every engine.
.TP
\fB\-\-strace\-file\fR \fIFILE\fR
Write the system call log to FILE instead of stderr (implies \-\-strace).
.TP
\fB\-g\fR \fIPORT\fR, \fB\-\-gdb\fR [\fIHOST\fR:]\fIPORT\fR
Wait for gdb (gdb\-multiarch: target remote :PORT) before the first instruction.
Works with the t2 and t1 engines: breakpoints, watchpoints, single step, threads.
.TP
\fB\-h\fR, \fB\-\-help\fR
Print help.
.TP
\fB\-V\fR, \fB\-\-version\fR
Print version information.
.SH ENVIRONMENT
.TP
.B ROX_ENGINE
Engine when \-\-engine is not given.
.TP
.B ROX_SYSROOT
Same as \-\-sysroot (default /usr/aarch64\-linux\-gnu).
.TP
.B ROX_PERSONA
Same as \-\-persona.
.TP
.B ROX_AOT_CACHE
Load a code cache saved by \fBrox aot\fR.
.TP
.B ROX_AOT_DUMP
Where \fBrox aot\fR saves the cache.
.TP
.B ROX_STEP_BUDGET
Fail after N guest instructions.
.TP
.B ROX_PROC_TRACE
Log guest fork/exec/exit events.
.TP
.B ROX_TRACE
Same as \-\-strace.
.SH EXIT STATUS
The program's exit status, or 128+N if it was killed by signal N.
125 if rox failed, 126 if the program cannot be run, 127 if it was not found.
.SH EXAMPLES
.nf
rox ./hello
rox \-L /srv/arm64\-root ./app \-v
rox \-\-engine t1 \-\-stats ./bench
rox aot ./app && ROX_AOT_CACHE=./app.roxaot rox ./app
.fi
"#;

const BASH_COMPLETION: &str = r#"# bash completion for rox
_rox() {
    local cur prev cmds opts
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    cmds="run aot info disasm system doctor"
    opts="--engine -L --sysroot --persona --cpu -E --set-env -U --unset-env -0 --argv0 --stats --strace --trace-syscalls --strace-file -g --gdb -h --help -V --version"
    case "$prev" in
        --engine) COMPREPLY=($(compgen -W "t2 t1 interp" -- "$cur")); return ;;
        --persona|--cpu) COMPREPLY=($(compgen -W "baseline sve sve2 sme sme2 max" -- "$cur")); return ;;
        -L|--sysroot) COMPREPLY=($(compgen -d -- "$cur")); return ;;
        --strace-file) COMPREPLY=($(compgen -f -- "$cur")); return ;;
        -E|--set-env|-U|--unset-env|-0|--argv0|-g|--gdb) return ;;
    esac
    if [[ $COMP_CWORD -eq 1 && "$cur" != -* ]]; then
        COMPREPLY=($(compgen -W "$cmds" -- "$cur") $(compgen -f -- "$cur"))
    elif [[ "$cur" == -* ]]; then
        COMPREPLY=($(compgen -W "$opts" -- "$cur"))
    else
        COMPREPLY=($(compgen -f -- "$cur"))
    fi
}
complete -o filenames -F _rox rox
"#;

const ZSH_COMPLETION: &str = r#"#compdef rox
_arguments -s \
  '--engine=[execution engine]:engine:(t2 t1 interp)' \
  '(-L --sysroot)'{-L,--sysroot=}'[root filesystem for dynamic programs]:dir:_files -/' \
  '(--persona --cpu)'{--persona=,--cpu=}'[CPU persona]:persona:(baseline sve sve2 sme sme2 max)' \
  '*'{-E,--set-env=}'[set a guest environment variable]:VAR=VALUE:' \
  '*'{-U,--unset-env=}'[remove a guest environment variable]:VAR:' \
  '(-0 --argv0)'{-0,--argv0=}'[argv[0] for the program]:name:' \
  '--stats=-[print a summary at exit]::format:(text json)' \
  '(--strace --trace-syscalls)'{--strace,--trace-syscalls}'[log system calls]' \
  '--strace-file=[write the system call log to a file]:file:_files' \
  '(-g --gdb)'{-g,--gdb=}'[wait for a GDB connection]:address:' \
  '(-h --help)'{-h,--help}'[print help]' \
  '(-V --version)'{-V,--version}'[print version]' \
  '1:command or program:((run\:"run a program" aot\:"save translated code" info\:"show ELF header" disasm\:"decode instruction words" system\:"boot a system image" doctor\:"check the host")|_files)' \
  '*:arguments:_files'
"#;

const FISH_COMPLETION: &str = r#"# fish completion for rox
complete -c rox -f -n '__fish_use_subcommand' -a 'run' -d 'Run an AArch64 program'
complete -c rox -f -n '__fish_use_subcommand' -a 'aot' -d 'Save translated code'
complete -c rox -f -n '__fish_use_subcommand' -a 'info' -d 'Show ELF header'
complete -c rox -f -n '__fish_use_subcommand' -a 'disasm' -d 'Decode instruction words'
complete -c rox -f -n '__fish_use_subcommand' -a 'system' -d 'Boot a system image'
complete -c rox -f -n '__fish_use_subcommand' -a 'doctor' -d 'Check the host'
complete -c rox -l engine -x -a 't2 t1 interp' -d 'Execution engine'
complete -c rox -s L -l sysroot -r -a '(__fish_complete_directories)' -d 'Root filesystem'
complete -c rox -l persona -l cpu -x -a 'baseline sve sve2 sme sme2 max' -d 'CPU persona'
complete -c rox -s E -l set-env -x -d 'Set guest environment variable'
complete -c rox -s U -l unset-env -x -d 'Remove guest environment variable'
complete -c rox -s 0 -l argv0 -x -d 'argv[0] for the program'
complete -c rox -l stats -d 'Print engine statistics at exit'
complete -c rox -l strace -l trace-syscalls -d 'Log system calls'
complete -c rox -l strace-file -r -d 'Write the system call log to a file'
complete -c rox -s g -l gdb -x -d 'Wait for a GDB connection'
complete -c rox -s h -l help -d 'Print help'
complete -c rox -s V -l version -d 'Print version'
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs a built rox binary: `ROX_DIST_BIN=target/debug/rox cargo test -p xtask`.
    #[test]
    fn tarball_and_deb_contain_a_working_rox() {
        let Some(bin) = std::env::var_os("ROX_DIST_BIN").map(PathBuf::from) else {
            eprintln!("skipped: set ROX_DIST_BIN to a built rox binary to run this test");
            return;
        };
        let bin = bin.canonicalize().expect("ROX_DIST_BIN exists");
        let root = workspace_root();
        let tmp = root
            .join("target/tmp")
            .join(format!("dist-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let out = tmp.join("out");
        let files = package(
            &root,
            &bin,
            &out,
            Command::new("dpkg-deb").arg("--version").output().is_ok(),
        )
        .unwrap();
        let tarball = &files[0];
        let unpack = tmp.join("unpack");
        fs::create_dir_all(&unpack).unwrap();
        run_cmd(
            Command::new("tar")
                .arg("-xzf")
                .arg(tarball)
                .arg("-C")
                .arg(&unpack),
        )
        .unwrap();
        let top = fs::read_dir(&unpack)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        for f in [
            "bin/rox",
            "share/man/man1/rox.1",
            "share/bash-completion/completions/rox",
            "share/zsh/site-functions/_rox",
            "share/fish/vendor_completions.d/rox.fish",
            "README.md",
            "LICENSE",
        ] {
            assert!(top.join(f).exists(), "missing {f}");
        }
        let o = Command::new(top.join("bin/rox"))
            .arg("--version")
            .output()
            .unwrap();
        assert!(o.status.success());
        assert!(String::from_utf8_lossy(&o.stdout).starts_with("rox ") || !o.stdout.is_empty());
        if let Some(deb) = files.get(1) {
            assert!(deb.is_file());
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
