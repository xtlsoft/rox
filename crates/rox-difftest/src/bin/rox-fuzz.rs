//! Command-line entry point for the seeded A64/AdvSIMD/SVE differential fuzzer.

use std::path::PathBuf;
use std::process::ExitCode;

use rox_difftest::fuzz::{self, FuzzOptions, Kind, Profile};

fn main() -> ExitCode {
    match main_inner() {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("rox-fuzz: {error}");
            ExitCode::from(2)
        }
    }
}

fn main_inner() -> Result<u8, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut options = FuzzOptions::default();
    let mut corpus: Option<PathBuf> = None;
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "--iters" | "--cases" => {
                index += 1;
                let value = args.get(index).ok_or("--iters needs a value")?;
                options.cases = value
                    .parse()
                    .map_err(|_| format!("invalid --iters value: {value}"))?;
            }
            "--skip" | "--offset" => {
                index += 1;
                let value = args.get(index).ok_or("--skip needs a value")?;
                options.skip = value
                    .parse()
                    .map_err(|_| format!("invalid --skip value: {value}"))?;
            }
            "--seed" => {
                index += 1;
                let value = args.get(index).ok_or("--seed needs a value")?;
                options.seed = parse_u64(value)?;
            }
            "--kind" => {
                index += 1;
                let value = args.get(index).ok_or("--kind needs a value")?;
                options.kind = Some(parse_kind(value)?);
            }
            "--profile" => {
                index += 1;
                let value = args.get(index).ok_or("--profile needs a value")?;
                options.profile = Profile::parse(value)
                    .ok_or_else(|| format!("unknown profile {value}; expected core or extended"))?;
            }
            "--keep" => options.keep = true,
            "--no-shrink" => options.shrink = false,
            "--shrink-max-runs" => {
                index += 1;
                let value = args.get(index).ok_or("--shrink-max-runs needs a value")?;
                options.max_shrink_runs = value
                    .parse()
                    .map_err(|_| format!("invalid --shrink-max-runs value: {value}"))?;
            }
            "--max-failures" => {
                index += 1;
                let value = args.get(index).ok_or("--max-failures needs a value")?;
                options.max_failures = value
                    .parse()
                    .map_err(|_| format!("invalid --max-failures value: {value}"))?;
            }
            "--out" => {
                index += 1;
                let value = args.get(index).ok_or("--out needs a directory")?;
                options.dir = PathBuf::from(value);
            }
            "--corpus" => {
                index += 1;
                let value = args.get(index).ok_or("--corpus needs a directory")?;
                corpus = Some(PathBuf::from(value));
            }
            "-h" | "--help" => {
                usage();
                return Ok(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        index += 1;
    }
    if let Some(dir) = corpus {
        println!(
            "rox-fuzz: corpus {} (work {})",
            dir.display(),
            options.dir.join("corpus-work").display()
        );
        let report = fuzz::run_corpus(&dir, &options.dir.join("corpus-work"))?;
        for error in &report.errors {
            println!("rox-fuzz: ERROR {error}");
        }
        println!("rox-fuzz: {}", report.summary());
        return Ok(report.exit_code() as u8);
    }
    println!(
        "rox-fuzz: cases={} skip={} seed={:#018x} kind={} profile={} shrink={} output={}",
        options.cases,
        options.skip,
        options.seed,
        options.kind.map(Kind::name).unwrap_or("mixed"),
        options.profile.name(),
        options.shrink,
        options.dir.display()
    );
    let report = fuzz::run(&options)?;
    if let Some(reason) = &report.skipped {
        println!("rox-fuzz: SKIP: {reason}");
        return Ok(0);
    }
    for failure in &report.failures {
        println!(
            "rox-fuzz: FAIL iter {:03} kind={} seed={:#018x}: {}",
            failure.iter,
            failure.kind.name(),
            failure.seed,
            failure.summary
        );
        for line in failure.detail.lines() {
            println!("  {line}");
        }
        println!(
            "  reproduce: cargo run -p rox-difftest --bin rox-fuzz -- --corpus {}",
            failure
                .repro
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .display()
        );
    }
    println!("rox-fuzz: {}", report.summary());
    Ok(report.exit_code() as u8)
}

fn parse_kind(text: &str) -> Result<Kind, String> {
    Kind::parse(text)
        .ok_or_else(|| format!("unknown kind {text}; expected a64, advsimd, sve or mixed"))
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
        "usage: rox-fuzz [--iters N] [--seed S] [--kind a64|advsimd|sve]\n\
         \n\
         Generates seeded A64, Advanced SIMD or SVE programs, runs each under qemu-aarch64 and\n\
         rox T0, compares GPR, SP, NZCV, FPCR, FPSR, V (or Z/P/FFR for SVE) and an 8 KiB memory\n\
         arena byte for byte, and shrinks a mismatch to a self-contained corpus entry.\n\
         \n\
         --iters N           number of cases (default 40)\n\
         --seed S            base seed, decimal or 0x-prefixed (default 0x...)\n\
         --kind K            restrict generation to one family (default mixed)\n\
         --profile P         instruction pool: core (default) or extended (long campaign)\n\
         --keep              keep passing .s/.elf artifacts\n\
         --no-shrink         skip delta debugging\n\
         --shrink-max-runs N execution budget for one shrink (default 96)\n\
         --max-failures N    stop after N failures (0 means no limit)\n\
         --out DIR           artifact directory (default target/fuzz)\n\
         --corpus DIR        run every *.s in DIR instead of generating new cases\n\
         \n\
         Failing cases are written to target/fuzz/corpus/ and can be replayed with --corpus."
    );
}
