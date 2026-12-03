//! Differential-test orchestration: generate, replay, compare, shrink and report.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::risu::{DEFAULT_ITERS, DEFAULT_SEED, Program};
use crate::runner::{self, Toolchain};

/// Knobs for one differential-test campaign.
#[derive(Clone, Debug)]
pub struct Options {
    /// Number of generated programs.
    pub iters: usize,
    /// Base seed; iteration i uses a deterministic derived seed.
    pub seed: u64,
    /// Keep generated sources and ELFs even when they pass.
    pub keep: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            iters: DEFAULT_ITERS,
            seed: DEFAULT_SEED,
            keep: false,
        }
    }
}

/// One failing iteration.
#[derive(Clone, Debug)]
pub struct Failure {
    /// Zero-based iteration number.
    pub iter: usize,
    /// Program seed.
    pub seed: u64,
    /// Short summary from the differential comparison.
    pub summary: String,
    /// Longer diagnostic block: exits, first byte, shrinking result and disassembly.
    pub detail: String,
}

/// Summary of a campaign.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Programs that matched byte-for-byte.
    pub passed: usize,
    /// Programs that differed.
    pub failed: usize,
    /// Set when the external toolchain is missing; no programs ran.
    pub skipped: Option<String>,
    /// Detailed failures.
    pub failures: Vec<Failure>,
    /// Base output directory.
    pub dir: PathBuf,
    /// Wall-clock duration.
    pub elapsed: Duration,
}

impl Report {
    /// Exit code the CLI should use.
    pub fn exit_code(&self) -> i32 {
        if self.failed == 0 { 0 } else { 1 }
    }

    /// Human-readable summary line.
    pub fn summary(&self) -> String {
        if let Some(reason) = &self.skipped {
            return format!("SKIP: {reason}");
        }
        format!(
            "{} passed, {} failed in {:.2}s (artifacts: {})",
            self.passed,
            self.failed,
            self.elapsed.as_secs_f64(),
            self.dir.display()
        )
    }
}

/// Derive the seed for iteration i. The golden-ratio increment decorrelates adjacent programs
/// while keeping the whole campaign reproducible from one base seed.
pub fn iteration_seed(base: u64, iter: usize) -> u64 {
    base.wrapping_add((iter as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn hex_dir(base: &Path, seed: u64) -> PathBuf {
    base.join(format!("{seed:016x}"))
}

/// Run a campaign. Errors are harness failures (bad paths, assembler/qemu missing in a way the
/// caller must know about); architectural mismatches are returned in the report instead.
pub fn run(options: &Options, base_dir: &Path) -> Result<Report, String> {
    let start = Instant::now();
    let mut report = Report {
        dir: base_dir.to_path_buf(),
        ..Default::default()
    };
    let toolchain = Toolchain::detect();
    if !toolchain.ready() {
        let reason = match toolchain {
            Toolchain { gcc: false, .. } => "aarch64-linux-gnu-gcc is not installed",
            Toolchain { qemu: false, .. } => "qemu-aarch64 is not installed",
            _ => "toolchain is incomplete",
        };
        report.skipped = Some(reason.to_string());
        report.elapsed = start.elapsed();
        return Ok(report);
    }
    std::fs::create_dir_all(base_dir)
        .map_err(|error| format!("create {}: {error}", base_dir.display()))?;

    for iter in 0..options.iters {
        let seed = iteration_seed(options.seed, iter);
        let program = Program::generate(seed);
        let dir = hex_dir(base_dir, options.seed);
        let name = format!("iter-{iter:03}");
        println!(
            "iter {iter:03} seed={seed:#018x} insns={} ...",
            program.instruction_count()
        );
        let outcome = match runner::run_program(&program, &dir, &name) {
            Ok(outcome) => outcome,
            Err(error) => {
                report.failed += 1;
                report.failures.push(Failure {
                    iter,
                    seed,
                    summary: "harness error".into(),
                    detail: error,
                });
                continue;
            }
        };
        if outcome.pass {
            report.passed += 1;
            println!("iter {iter:03} {}", outcome.summary());
            if !options.keep {
                let _ = std::fs::remove_file(&outcome.source);
                let _ = std::fs::remove_file(&outcome.elf);
            }
            continue;
        }

        report.failed += 1;
        let mut detail = String::new();
        detail.push_str(&format!(
            "qemu exit {} rox exit {}\n",
            outcome.qemu.exit, outcome.rox.exit
        ));
        if let Some(note) = &outcome.rox.note {
            detail.push_str(&format!("rox error: {note}\n"));
        }
        if !outcome.rox.stderr.is_empty() {
            detail.push_str(&format!(
                "rox stderr: {}\n",
                String::from_utf8_lossy(&outcome.rox.stderr).trim()
            ));
        }
        if outcome.qemu.stdout.len() == outcome.rox.stdout.len()
            && let Some(at) = outcome
                .qemu
                .stdout
                .iter()
                .zip(outcome.rox.stdout.iter())
                .position(|(a, b)| a != b)
        {
            detail.push_str(&format!(
                "first differing dump byte {at} (value {}), line {} of 33\n",
                at / 17,
                at % 17
            ));
            let line = at / 17;
            if let (Some(q), Some(r)) = (
                outcome.qemu.stdout.get(line * 17..line * 17 + 17),
                outcome.rox.stdout.get(line * 17..line * 17 + 17),
            ) {
                detail.push_str(&format!(
                    "  qemu: {}\n  rox:  {}\n",
                    String::from_utf8_lossy(q).trim_end(),
                    String::from_utf8_lossy(r).trim_end()
                ));
            }
        }

        let shrink_dir = dir.join(format!("shrink-{iter:03}"));
        match runner::shrink_program(&program, &shrink_dir, "shrunk", 96) {
            Ok(shrunk) => {
                detail.push_str(&format!(
                    "shrunk {} -> {} instructions in {} items\n",
                    program.instruction_count(),
                    shrunk.instruction_count(),
                    shrunk.items.len()
                ));
                match runner::run_program(&shrunk, &shrink_dir, "shrunk") {
                    Ok(shrunk_outcome) => {
                        detail.push_str(&format!("shrunk result: {}\n", shrunk_outcome.summary()));
                        match runner::locate_divergence(&shrunk, &shrunk_outcome.elf) {
                            Ok(Some(found)) => {
                                detail.push_str(&format!(
                                    "first divergence: {}\n",
                                    found.description
                                ));
                                if let Some(pc) = found.expected_pc {
                                    detail.push_str(&format!("qemu pc: {pc:#018x}\n"));
                                }
                                if let Some(pc) = found.actual_pc {
                                    detail.push_str(&format!("rox  pc: {pc:#018x}\n"));
                                }
                                if let Some(item) = found.item
                                    && let Some(entry) = shrunk.items.get(item)
                                {
                                    detail.push_str(&format!(
                                        "failing item {item}: {}\n",
                                        render_item_debug(entry)
                                    ));
                                }
                                if let Some(word) = found.word {
                                    detail.push_str(&format!("failing word: {word:#010x}\n"));
                                }
                                if let Some(text) = found.disasm {
                                    detail.push_str(&format!("disasm: {text}\n"));
                                }
                            }
                            Ok(None) => {
                                detail.push_str(
                                    "no instruction-level divergence found (dump/syscall difference)\n",
                                );
                            }
                            Err(error) => {
                                detail.push_str(&format!("locate divergence failed: {error}\n"));
                            }
                        }
                    }
                    Err(error) => {
                        detail.push_str(&format!("rerun of shrunk program failed: {error}\n"))
                    }
                }
            }
            Err(error) => detail.push_str(&format!("shrinking failed: {error}\n")),
        }
        println!(
            "iter {iter:03} {} ({})",
            outcome.summary(),
            outcome.source.display()
        );
        report.failures.push(Failure {
            iter,
            seed,
            summary: outcome.summary(),
            detail,
        });
    }
    if !options.keep {
        let dir = hex_dir(base_dir, options.seed);
        let _ = std::fs::remove_dir_all(dir.join("tmp"));
    }
    report.elapsed = start.elapsed();
    Ok(report)
}

fn render_item_debug(item: &crate::risu::Item) -> String {
    if let Some(branch) = item.branch {
        format!(
            "{branch:?} -> item {}",
            item.target
                .map(|target| target.to_string())
                .unwrap_or_else(|| "end".into())
        )
    } else {
        item.lines.join("; ")
    }
}
