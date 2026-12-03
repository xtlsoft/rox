//! Developer tasks: cargo xtask <task>.
//!
//! Implemented:
//!   doctor        print toolchain, cross-compiler, qemu and host feature availability
//!   guest-tests   build aarch64 fixtures from tests/guests into target/guests
//!   run-guest     run one built fixture under qemu-aarch64 (reference behaviour)
//!   bench         run the benchmark groups across T0/T1/T2 and qemu-aarch64
//!   aot-bench     train the persistent T1 cache and time T0 / T1 / warm start per fixture
//!   dist          build a release tarball (and --deb) with man page and completions
//!   difftest      stub for the RISU-style differential runner (added by the harness wave)
//!
//! Planned: gen-decoder (AARCHMRS -> rox-a64), rootfs (fetch a Debian arm64 rootfs).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

mod aotbench;
mod bench;
mod coremark;
mod dist;
mod rootfs;

fn main() {
    let mut args = std::env::args().skip(1);
    let task = args.next();
    let rest: Vec<String> = args.collect();
    let result = match task.as_deref() {
        Some("doctor") => doctor(),
        Some("guest-tests") => guest_tests(),
        Some("run-guest") => run_guest(&rest),
        Some("coremark") => coremark::run(&rest),
        Some("bench") => bench::run(&rest),
        Some("aot-bench") => aotbench::run(&rest),
        Some("rootfs") => rootfs::run(&rest),
        Some("dist") => dist::run(&rest),
        Some("difftest") => difftest(&rest),
        Some(other) => Err(format!(
            "unknown task: {other}\nusage: cargo xtask <doctor|guest-tests|run-guest|coremark|bench|aot-bench|rootfs|dist|difftest>"
        )),
        None => Err(
            "usage: cargo xtask <doctor|guest-tests|run-guest|coremark|bench|aot-bench|rootfs|dist|difftest>"
                .into(),
        ),
    };
    if let Err(err) = result {
        eprintln!("xtask: {err}");
        std::process::exit(1);
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is inside the workspace")
        .to_path_buf()
}

fn have(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn doctor() -> Result<(), String> {
    let root = workspace_root();
    println!("workspace: {}", root.display());
    println!("rustc: {}", version_of("rustc"));
    println!("cargo: {}", version_of("cargo"));
    for tool in [
        "aarch64-linux-gnu-gcc",
        "qemu-aarch64",
        "qemu-system-aarch64",
    ] {
        println!(
            "{tool}: {}",
            if have(tool) {
                version_of(tool)
            } else {
                "missing".into()
            }
        );
    }
    let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    for feat in [
        "avx2", "avx512f", "sha_ni", "sha512", "sm3", "sm4", "amx_tile",
    ] {
        println!("cpu {feat}: {}", cpuinfo.contains(feat));
    }
    Ok(())
}

fn version_of(cmd: &str) -> String {
    Command::new(cmd)
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.lines().next().map(str::to_owned))
        .unwrap_or_else(|| "unavailable".into())
}

fn guest_tests() -> Result<(), String> {
    let root = workspace_root();
    let src_dir = root.join("tests/guests");
    let out_dir = root.join("target/guests");
    fs::create_dir_all(&out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let mut entries: Vec<PathBuf> = fs::read_dir(&src_dir)
        .map_err(|e| format!("read {}: {e}", src_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|e| e.to_str()),
                Some("s") | Some("c")
            )
        })
        .collect();
    entries.sort();
    if entries.is_empty() {
        return Err(format!("no fixtures in {}", src_dir.display()));
    }
    let mut manifest = String::new();
    for src in entries {
        let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("guest");
        let out = out_dir.join(stem);
        let mut cmd = Command::new("aarch64-linux-gnu-gcc");
        cmd.args([
            "-nostdlib",
            "-static",
            "-O2",
            "-fno-builtin",
            "-fno-stack-protector",
            "-Wl,--build-id=none",
            "-o",
        ])
        .arg(&out)
        .arg(&src);
        let status = cmd
            .status()
            .map_err(|e| format!("spawn cross compiler: {e}"))?;
        if !status.success() {
            return Err(format!("building {} failed", src.display()));
        }
        let size = fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
        println!("built {} ({size} bytes)", out.display());
        // rox-specific T1 invalidation fixture: qemu-user SIGILLs on IC IALLU, while rox's T1
        // dispatcher emulates the flush. It is exercised by rox-cli's AOT tests, not by the
        // qemu-compared e2e sweep.
        //
        // bench_* fixtures are built for `cargo xtask bench` only. Their work sizes are tuned for
        // timing rather than the e2e checksum sweep, and bench_fork_exec needs a child path
        // argument, so the e2e manifest must not pick them up.
        if stem == "smc_iallu" || stem.starts_with("bench_") {
            continue;
        }
        manifest.push_str(&format!("{stem}\n"));
    }
    fs::write(out_dir.join("MANIFEST"), manifest).map_err(|e| e.to_string())?;

    // Dynamically linked glibc fixtures, compared against qemu -L <sysroot>.
    let dyn_dir = src_dir.join("dynamic");
    let mut dynamic = String::new();
    if dyn_dir.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&dyn_dir)
            .map_err(|e| format!("read {}: {e}", dyn_dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("c"))
            .collect();
        entries.sort();
        for src in entries {
            let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("guest");
            let out = out_dir.join(format!("dyn_{stem}"));
            let status = Command::new("aarch64-linux-gnu-gcc")
                .args(["-O2", "-Wl,--build-id=none", "-o"])
                .arg(&out)
                .arg(&src)
                .status()
                .map_err(|e| format!("spawn cross compiler: {e}"))?;
            if !status.success() {
                return Err(format!("building dynamic {} failed", src.display()));
            }
            println!("built {} (dynamic)", out.display());
            dynamic.push_str(&format!("{stem}\n"));
        }
        fs::write(out_dir.join("DYNAMIC_MANIFEST"), dynamic).map_err(|e| e.to_string())?;
    }

    // Static-PIE glibc fixtures: self-relocation and TLS, but no interpreter.
    let pie_dir = src_dir.join("pie");
    let mut pie = String::new();
    if pie_dir.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&pie_dir)
            .map_err(|e| format!("read {}: {e}", pie_dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("c"))
            .collect();
        entries.sort();
        for src in entries {
            let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("guest");
            let out = out_dir.join(format!("pie_{stem}"));
            let status = Command::new("aarch64-linux-gnu-gcc")
                .args(["-O2", "-static-pie", "-fPIE", "-Wl,--build-id=none", "-o"])
                .arg(&out)
                .arg(&src)
                .status()
                .map_err(|e| format!("spawn cross compiler: {e}"))?;
            if !status.success() {
                return Err(format!("building static-PIE {} failed", src.display()));
            }
            println!("built {} (static-PIE)", out.display());
            pie.push_str(&format!("{stem}\n"));
        }
        fs::write(out_dir.join("PIE_MANIFEST"), pie).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run_guest(args: &[String]) -> Result<(), String> {
    let name = args
        .first()
        .ok_or("usage: cargo xtask run-guest <fixture> [args...]")?;
    let root = workspace_root();
    let exe = root.join("target/guests").join(name);
    if !exe.exists() {
        return Err(format!(
            "{} does not exist; run cargo xtask guest-tests",
            exe.display()
        ));
    }
    let status = Command::new("qemu-aarch64")
        .arg(&exe)
        .args(&args[1..])
        .status()
        .map_err(|e| format!("spawn qemu-aarch64: {e}"))?;
    println!("qemu exit: {:?}", status.code());
    Ok(())
}

fn difftest(args: &[String]) -> Result<(), String> {
    // The harness lives in rox-difftest so other teams can reuse it from tests. Running its
    // binary through cargo keeps xtask's own manifest free of harness dependencies.
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = Command::new(cargo)
        .current_dir(workspace_root())
        .args(["run", "-q", "-p", "rox-difftest", "--bin", "difftest", "--"])
        .args(args)
        .status()
        .map_err(|error| format!("spawn cargo run -p rox-difftest --bin difftest: {error}"))?;
    if !status.success() {
        return Err(format!(
            "difftest reported a mismatch or harness error (exit {:?})",
            status.code()
        ));
    }
    Ok(())
}
