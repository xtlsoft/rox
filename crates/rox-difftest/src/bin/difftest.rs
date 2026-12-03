//! Command-line entry point for the RISU-lite differential runner.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rox_difftest::difftest::{self, Options};

fn main() -> ExitCode {
    match main_inner() {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("difftest: {error}");
            ExitCode::from(2)
        }
    }
}

fn main_inner() -> Result<u8, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut options = Options::default();
    let mut trace_elf: Option<std::path::PathBuf> = None;
    let mut trace_steps = 200_000usize;
    let mut deterministic_clock = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--iters" => {
                index += 1;
                let value = args.get(index).ok_or("--iters needs a value")?;
                options.iters = value
                    .parse()
                    .map_err(|_| format!("invalid --iters value: {value}"))?;
            }
            "--seed" => {
                index += 1;
                let value = args.get(index).ok_or("--seed needs a value")?;
                options.seed = parse_u64(value)?;
            }
            "--keep" => options.keep = true,
            "--deterministic-clock" => deterministic_clock = true,
            "--trace" => {
                index += 1;
                let value = args.get(index).ok_or("--trace needs an ELF path")?;
                trace_elf = Some(value.into());
            }
            "--trace-steps" => {
                index += 1;
                let value = args.get(index).ok_or("--trace-steps needs a value")?;
                trace_steps = value
                    .parse()
                    .map_err(|_| format!("invalid --trace-steps value: {value}"))?;
            }
            "-h" | "--help" => {
                usage();
                return Ok(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        index += 1;
    }
    if let Some(elf) = trace_elf {
        return trace_mode(&elf, trace_steps, deterministic_clock);
    }
    if deterministic_clock {
        return Err("--deterministic-clock requires --trace <elf>".into());
    }
    let base = workspace_root()?.join("target/difftest");
    println!(
        "difftest: iters={} seed={:#018x} keep={} output={}",
        options.iters,
        options.seed,
        options.keep,
        base.display()
    );
    let report = difftest::run(&options, &base)?;
    if let Some(reason) = &report.skipped {
        println!("difftest: SKIP: {reason}");
        return Ok(0);
    }
    for failure in &report.failures {
        println!(
            "difftest: FAIL iter {:03} seed={:#018x}: {}",
            failure.iter, failure.seed, failure.summary
        );
        for line in failure.detail.lines() {
            println!("  {line}");
        }
        println!(
            "  reproduce: cargo run -p rox-difftest --bin difftest -- --iters 1 --seed {:#x} --keep",
            failure.seed
        );
    }
    println!("difftest: {}", report.summary());
    Ok(report.exit_code() as u8)
}

fn trace_mode(
    elf: &std::path::Path,
    steps: usize,
    deterministic_clock: bool,
) -> Result<u8, String> {
    if !elf.is_file() {
        return Err(format!("{} is not a file", elf.display()));
    }
    println!(
        "difftest: trace {} (steps={}{})",
        elf.display(),
        steps,
        if deterministic_clock {
            ", deterministic clock"
        } else {
            ""
        }
    );
    let comparison = if deterministic_clock {
        let preload = rox_difftest::runner::build_clock_preload(
            &workspace_root()?.join("target/difftest/preload"),
        )?;
        rox_difftest::trace::compare_elf_with_qemu_deterministic(
            elf,
            &[],
            50_000_000,
            if steps == 0 { 50_000_000 } else { steps },
            std::time::Duration::from_secs(20),
            &preload,
        )?
    } else if steps == 0 {
        rox_difftest::trace::compare_elf_with_qemu(elf, &[], 50_000_000)?
    } else {
        rox_difftest::trace::compare_elf_with_qemu_limited(
            elf,
            &[],
            50_000_000,
            steps,
            std::time::Duration::from_secs(20),
        )?
    };
    let Some(comparison) = comparison else {
        println!("difftest: SKIP: qemu-aarch64 is not installed");
        return Ok(0);
    };
    println!(
        "trace: qemu {} snapshots, rox {} snapshots, rox exit {}{}",
        comparison.qemu.len(),
        comparison.rox.trace.len(),
        comparison.rox.exit.code,
        if comparison.limited { " (prefix)" } else { "" }
    );
    if comparison.divergence.is_none() {
        println!("trace: {}", comparison.report());
        return Ok(0);
    }
    println!("trace: FAIL: {}", comparison.report());
    let diff = rox_difftest::trace::compare(&comparison.qemu, &comparison.rox.trace);
    for mismatch in diff.mismatches.iter().take(8) {
        println!(
            "  {}",
            rox_difftest::trace::describe_mismatch(
                mismatch,
                &comparison.qemu,
                &comparison.rox.trace
            )
        );
    }
    if let Some(snapshot) = comparison.rox.trace.snapshots.first() {
        println!(
            "  rox entry: pc={:#x} sp={:#x} nzcv={:#x}",
            snapshot.pc, snapshot.sp, snapshot.nzcv
        );
    }
    if let Some(mismatch) = &comparison.divergence {
        let (index, expected_pc, actual_pc) = match mismatch {
            rox_difftest::trace::Mismatch::Length { .. } => (None, None, None),
            rox_difftest::trace::Mismatch::Pc {
                index,
                expected,
                actual,
            } => (Some(*index), Some(*expected), Some(*actual)),
            rox_difftest::trace::Mismatch::Gpr { index, .. }
            | rox_difftest::trace::Mismatch::Sp { index, .. }
            | rox_difftest::trace::Mismatch::Nzcv { index, .. } => (
                Some(*index),
                comparison.qemu.snapshots.get(*index).map(|s| s.pc),
                comparison.rox.trace.snapshots.get(*index).map(|s| s.pc),
            ),
        };
        if let Some(pc) = expected_pc.or(actual_pc)
            && let Some(word) = rox_difftest::elf::read_word_at(elf, pc.wrapping_sub(4))?
        {
            let inst = rox_a64::decode(word, pc.wrapping_sub(4), &rox_a64::Persona::baseline());
            let mut text = String::new();
            let _ = rox_a64::disasm::write_inst(&inst, &mut text);
            println!(
                "  previous instruction at {:#x}: {word:#010x}  {text}",
                pc.wrapping_sub(4)
            );
            if text.contains("svc") {
                println!(
                    "  note: the previous instruction is a syscall; time/random/pid results are host-dependent"
                );
            }
        }
        println!(
            "  reproduce: cargo run -p rox-difftest --bin difftest -- --trace {} --trace-steps {}",
            elf.display(),
            steps
        );
        let _ = index;
    }
    Ok(1)
}

fn parse_u64(text: &str) -> Result<u64, String> {
    let text = text.trim();
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex number: {text}"))
    } else {
        text.parse().map_err(|_| format!("invalid number: {text}"))
    }
}

fn usage() {
    println!(
        "usage: difftest [--iters N] [--seed S] [--keep]\n\
         \n\
         Generates seeded AArch64 integer sequences, runs them under qemu-aarch64 and rox,\n\
         and compares the register dump byte-for-byte. S may be decimal or 0x-prefixed.\n\
         --keep leaves .s and .elf artifacts under target/difftest/<seed>/.\n\
         Without --keep, passing artifacts are removed and failing ones are kept.\n\
         \n\
         --trace <elf> [--trace-steps N] compares a full-program per-instruction trace\n\
         instead of random sequences. N defaults to 200000; 0 means run qemu to completion.\n\
         --deterministic-clock (trace mode only) fixes guest time at 1s for both qemu\n\
         (via a generated LD_PRELOAD .so) and rox; off by default because it changes\n\
         guest-visible time and needs host cc."
    );
}

fn workspace_root() -> Result<PathBuf, String> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest
        .parent()
        .and_then(Path::parent)
        .filter(|p| p.join("Cargo.toml").is_file())
    {
        return Ok(root.to_path_buf());
    }
    let mut current = std::env::current_dir().map_err(|error| format!("current dir: {error}"))?;
    loop {
        if current.join("Cargo.toml").is_file() && current.join("crates/rox-difftest").is_dir() {
            return Ok(current);
        }
        if !current.pop() {
            return Err("cannot locate the rox workspace root".into());
        }
    }
}
