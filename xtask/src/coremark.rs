//! Build and (optionally) run the vendored CoreMark benchmark for aarch64, and (with
//! `--native`) the same sources for the host as the "% of native" baseline.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::workspace_root;

/// Build target/guests/coremark with the requested iteration count and return its path.
pub fn build(iterations: &str) -> Result<PathBuf, String> {
    let out_dir = workspace_root().join("target/guests");
    build_with(
        "aarch64-linux-gnu-gcc",
        iterations,
        &out_dir.join("coremark"),
    )
}

/// Build the same sources for the host as target/bench/coremark-native, the "% of native"
/// baseline: the port's three syscalls (write, clock_gettime, exit) have x86-64 forms.
pub fn build_native(iterations: &str) -> Result<PathBuf, String> {
    let out_dir = workspace_root().join("target/bench");
    build_with("gcc", iterations, &out_dir.join("coremark-native"))
}

fn build_with(compiler: &str, iterations: &str, out: &Path) -> Result<PathBuf, String> {
    let root = workspace_root();
    let src = root.join("benchmarks/coremark");
    if let Some(dir) = out.parent() {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let out = out.to_path_buf();
    let mut cmd = Command::new(compiler);
    cmd.current_dir(&root)
        .args([
            "-O2",
            "-static",
            "-nostdlib",
            "-fno-builtin",
            "-fno-stack-protector",
        ])
        .arg("-I")
        .arg(&src)
        .arg("-I")
        .arg(src.join("port"))
        .arg(format!("-DITERATIONS={iterations}"))
        .arg("-DTOTAL_DATA_SIZE=2000")
        .args([
            "benchmarks/coremark/core_list_join.c",
            "benchmarks/coremark/core_main.c",
            "benchmarks/coremark/core_matrix.c",
            "benchmarks/coremark/core_state.c",
            "benchmarks/coremark/core_util.c",
            "benchmarks/coremark/port/core_portme.c",
            "benchmarks/coremark/port/ee_printf.c",
            "benchmarks/coremark/port/start.S",
        ])
        .arg("-o")
        .arg(&out);
    let status = cmd
        .status()
        .map_err(|e| format!("spawn cross compiler: {e}"))?;
    if !status.success() {
        return Err(format!("building coremark with {compiler} failed"));
    }
    let size = fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    println!(
        "built {} ({size} bytes, {iterations} iterations)",
        out.display()
    );
    Ok(out)
}

/// Run target/guests/coremark. With --run, compare the CRC report against qemu-aarch64.
pub fn run(args: &[String]) -> Result<(), String> {
    let root = workspace_root();
    let iterations = args
        .iter()
        .position(|a| a == "--iterations")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .unwrap_or("20");
    let out = build(iterations)?;
    if args.iter().any(|a| a == "--native") {
        build_native(iterations)?;
    }

    if !args.iter().any(|a| a == "--run") {
        return Ok(());
    }
    let qemu = Command::new("qemu-aarch64")
        .arg(&out)
        .output()
        .map_err(|e| format!("run qemu: {e}"))?;
    let rox_bin = root.join("target/debug/rox");
    if !Path::new(&rox_bin).exists() {
        return Err("target/debug/rox is missing; run cargo build -p rox-cli".into());
    }
    let rox = Command::new(&rox_bin)
        .env("ROX_ENGINE", "interp")
        .arg("run")
        .arg(&out)
        .output()
        .map_err(|e| format!("run rox: {e}"))?;
    let rox_t1 = Command::new(&rox_bin)
        .env("ROX_JIT", "1")
        .arg("run")
        .arg(&out)
        .output()
        .map_err(|e| format!("run rox T1: {e}"))?;
    let qtext = String::from_utf8_lossy(&qemu.stdout);
    let rtext = String::from_utf8_lossy(&rox.stdout);
    let ttext = String::from_utf8_lossy(&rox_t1.stdout);
    println!("qemu exit: {:?}", qemu.status.code());
    println!("rox  exit: {:?}", rox.status.code());
    println!("rox T1 exit: {:?}", rox_t1.status.code());
    let qcrc = crc_lines(&qtext);
    let rcrc = crc_lines(&rtext);
    let tcrc = crc_lines(&ttext);
    println!("--- qemu ---\n{}", qtext.trim_end());
    if qcrc.is_empty() || qcrc != rcrc || qcrc != tcrc {
        println!("--- rox ---\n{}", rtext.trim_end());
        println!("--- rox T1 ---\n{}", ttext.trim_end());
        println!(
            "--- rox stderr ---\n{}",
            String::from_utf8_lossy(&rox.stderr).trim_end()
        );
        return Err("coremark CRC report differs".into());
    }
    println!("coremark CRC report matches: {qcrc:?}");
    Ok(())
}

fn crc_lines(text: &str) -> Vec<String> {
    text.lines()
        .filter(|line| line.contains("seedcrc") || line.contains("crc"))
        .map(|line| line.trim().to_string())
        .collect()
}
