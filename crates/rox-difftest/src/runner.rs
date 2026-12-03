//! Executing generated programs under both engines and shrinking failing sequences.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use rox_a64::{Persona, decode, disasm};

use crate::elf;
use crate::qemu_trace::QemuTrace;
use crate::risu::{Item, Program};
use crate::trace;

/// Whether the external tools needed by the differential runner are present.
#[derive(Clone, Copy, Debug, Default)]
pub struct Toolchain {
    /// aarch64-linux-gnu-gcc is available.
    pub gcc: bool,
    /// qemu-aarch64 is available.
    pub qemu: bool,
}

impl Toolchain {
    /// Probe PATH for the assembler and qemu.
    pub fn detect() -> Toolchain {
        Toolchain {
            gcc: have("aarch64-linux-gnu-gcc"),
            qemu: have("qemu-aarch64"),
        }
    }

    /// Both tools are present.
    pub fn ready(self) -> bool {
        self.gcc && self.qemu
    }
}

fn have(command: &str) -> bool {
    Command::new(command)
        .arg("--version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

/// Captured result of one execution.
#[derive(Clone, Debug, Default)]
pub struct ExecOutput {
    /// Standard output bytes.
    pub stdout: Vec<u8>,
    /// Standard error bytes, when captured.
    pub stderr: Vec<u8>,
    /// Process exit code; -1 when killed by a signal or unavailable.
    pub exit: i32,
    /// Harness-side note, for example a rox loader error.
    pub note: Option<String>,
}

/// One program executed under qemu and rox.
#[derive(Clone, Debug)]
pub struct ProgramOutcome {
    /// True when stdout and exit status match exactly.
    pub pass: bool,
    /// qemu reference run.
    pub qemu: ExecOutput,
    /// rox run.
    pub rox: ExecOutput,
    /// Generated assembly source.
    pub source: PathBuf,
    /// Linked ELF.
    pub elf: PathBuf,
    /// Number of rox reruns caused by a short guest write (normally zero).
    pub rox_retries: u32,
}

impl ProgramOutcome {
    /// One-line summary suitable for the CLI.
    pub fn summary(&self) -> String {
        if self.pass {
            if self.rox_retries == 0 {
                format!("PASS ({} dump bytes)", self.qemu.stdout.len())
            } else {
                format!(
                    "PASS ({} dump bytes, rox capture retried {}x)",
                    self.qemu.stdout.len(),
                    self.rox_retries
                )
            }
        } else if self.qemu.stdout.len() != self.rox.stdout.len() {
            format!(
                "FAIL (qemu {} bytes, rox {} bytes, exits {} / {})",
                self.qemu.stdout.len(),
                self.rox.stdout.len(),
                self.qemu.exit,
                self.rox.exit
            )
        } else {
            let at = self
                .qemu
                .stdout
                .iter()
                .zip(self.rox.stdout.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            let line = at / 17;
            format!(
                "FAIL (first byte {at}, line {line}, exits {} / {})",
                self.qemu.exit, self.rox.exit
            )
        }
    }
}

fn wait_with_timeout(mut child: Child, timeout: Duration) -> Result<Output, String> {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                return child
                    .wait_with_output()
                    .map_err(|error| format!("wait for child: {error}"));
            }
            Ok(None) => {}
            Err(error) => return Err(format!("poll child: {error}")),
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("command timed out after {}s", timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn capture(mut command: Command, timeout: Duration) -> Result<Output, String> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let child = command
        .spawn()
        .map_err(|error| format!("spawn {:?}: {error}", command.get_program()))?;
    wait_with_timeout(child, timeout)
}

/// Assemble one generated source file into a static ELF.
pub fn assemble(source: &Path, elf: &Path) -> Result<(), String> {
    assemble_with_args(source, elf, &[])
}

/// Compile a hosted (dynamically linked) guest, without the freestanding flags.
///
/// The glibc memcpy differential needs the real shared libc and its IFUNC dispatch; this
/// helper leaves the default link (PT_INTERP, PIE) alone.
pub fn compile_dynamic(source: &Path, elf: &Path, extra: &[&str]) -> Result<(), String> {
    let output = capture(
        {
            let mut command = Command::new("aarch64-linux-gnu-gcc");
            command.args(extra);
            command
                .args(["-Wl,--build-id=none", "-o"])
                .arg(elf)
                .arg(source);
            command
        },
        Duration::from_secs(60),
    )?;
    if !output.status.success() {
        return Err(format!(
            "compile {} failed: {}",
            source.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

/// Assemble one source file into a static ELF, adding extra compiler arguments.
///
/// SVE fixtures pass `-march=armv8-a+sve` here.
pub fn assemble_with_args(source: &Path, elf: &Path, extra: &[&str]) -> Result<(), String> {
    let output = capture(
        {
            let mut command = Command::new("aarch64-linux-gnu-gcc");
            command.args(extra);
            command
                .args(["-nostdlib", "-static", "-Wl,--build-id=none", "-o"])
                .arg(elf)
                .arg(source);
            command
        },
        Duration::from_secs(30),
    )?;
    if !output.status.success() {
        return Err(format!(
            "assemble {} failed: {}",
            source.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

/// Run an ELF under qemu-aarch64 with output captured.
pub fn run_qemu(elf: &Path) -> Result<ExecOutput, String> {
    run_qemu_with_cpu(elf, None)
}

/// Run an ELF under qemu-aarch64 with an explicit `-cpu` model, or the default when `None`.
pub fn run_qemu_with_cpu(elf: &Path, cpu: Option<&str>) -> Result<ExecOutput, String> {
    let mut args: Vec<&str> = Vec::new();
    if let Some(cpu) = cpu {
        args.extend_from_slice(&["-cpu", cpu]);
    }
    run_qemu_with_args(elf, &args)
}

/// Run an ELF under qemu-aarch64 with explicit leading arguments (for `-L sysroot` etc).
pub fn run_qemu_with_args(elf: &Path, args: &[&str]) -> Result<ExecOutput, String> {
    let output = capture(
        {
            let mut command = Command::new("qemu-aarch64");
            command.args(args);
            command.arg(elf);
            command
        },
        Duration::from_secs(120),
    )?;
    Ok(ExecOutput {
        stdout: output.stdout,
        stderr: output.stderr,
        exit: output.status.code().unwrap_or(-1),
        note: None,
    })
}

/// Run an ELF under rox's T0 interpreter with stdout/stderr redirected to files.
pub fn run_rox(elf: &Path, _scratch: &Path) -> Result<ExecOutput, String> {
    let run = crate::trace::emulate(
        elf,
        &["guest".to_string()],
        None,
        2_000_000,
        None,
        false,
        false,
    );
    match run {
        Ok(run) => Ok(ExecOutput {
            stdout: run.stdout,
            stderr: run.stderr,
            exit: run.exit.code,
            note: None,
        }),
        Err(error) => Ok(ExecOutput {
            stdout: Vec::new(),
            stderr: error.to_string().into_bytes(),
            exit: 2,
            note: Some(error.to_string()),
        }),
    }
}
/// Whether rox captured a strict prefix of qemu's otherwise complete output with a clean exit.
///
/// This is the narrow retry condition for an interrupted or short host write. A wrong value, a
/// crash, or a different exit code never qualifies.
pub fn capture_is_short_prefix(qemu: &ExecOutput, rox: &ExecOutput) -> bool {
    rox.exit == 0
        && !qemu.stdout.is_empty()
        && rox.stdout.len() < qemu.stdout.len()
        && qemu.stdout.starts_with(&rox.stdout)
}

/// Build a tiny LD_PRELOAD shared object that gives qemu a fixed clock.
///
/// This is used only by the opt-in deterministic trace mode. The guest-visible time is fixed at
/// 1.000000000s, matching trace::emulate's fixed-clock syscall handling. Returns the .so path.
pub fn build_clock_preload(dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|error| format!("create {}: {error}", dir.display()))?;
    let source = dir.join("rox-clock.c");
    let object = dir.join("rox-clock.so");
    std::fs::write(
        &source,
        r#"#define _GNU_SOURCE
#include <time.h>
#include <sys/time.h>
#include <stddef.h>

int clock_gettime(clockid_t id, struct timespec *ts) {
    (void)id;
    if (ts) { ts->tv_sec = 1; ts->tv_nsec = 0; }
    return 0;
}
int gettimeofday(struct timeval *tv, void *tz) {
    (void)tz;
    if (tv) { tv->tv_sec = 1; tv->tv_usec = 0; }
    return 0;
}
time_t time(time_t *t) {
    if (t) { *t = 1; }
    return 1;
}
"#,
    )
    .map_err(|error| format!("write {}: {error}", source.display()))?;
    let output = capture(
        {
            let mut command = Command::new("cc");
            command
                .args(["-shared", "-fPIC", "-O2", "-o"])
                .arg(&object)
                .arg(&source);
            command
        },
        Duration::from_secs(30),
    )?;
    if !output.status.success() {
        return Err(format!(
            "building clock preload failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(object)
}

/// Generate, assemble and run one program under both engines.
pub fn run_program(program: &Program, dir: &Path, name: &str) -> Result<ProgramOutcome, String> {
    std::fs::create_dir_all(dir).map_err(|error| format!("create {}: {error}", dir.display()))?;
    let source = dir.join(format!("{name}.s"));
    let elf = dir.join(format!("{name}.elf"));
    std::fs::write(&source, program.source())
        .map_err(|error| format!("write {}: {error}", source.display()))?;
    assemble(&source, &elf)?;
    let qemu = run_qemu(&elf)?;
    let mut rox = run_rox(&elf, &dir.join("tmp"))?;
    let mut rox_retries = 0;
    // A short write from the guest (for example an interrupted host write) would be reported as
    // an architectural mismatch even though both engines agree. Retry only when rox produced a
    // strict prefix of an otherwise complete dump and exited cleanly; a genuine wrong result
    // still fails after the retry budget.
    while rox_retries < 2 && capture_is_short_prefix(&qemu, &rox) {
        eprintln!(
            "difftest: rox wrote {}/{} dump bytes; retrying capture (attempt {})",
            rox.stdout.len(),
            qemu.stdout.len(),
            rox_retries + 1
        );
        rox = run_rox(&elf, &dir.join("tmp"))?;
        rox_retries += 1;
    }
    let pass = qemu.stdout == rox.stdout && qemu.exit == rox.exit;
    Ok(ProgramOutcome {
        pass,
        qemu,
        rox,
        source,
        elf,
        rox_retries,
    })
}

fn remove_range(items: &[Item], start: usize, end: usize) -> Vec<Item> {
    let removed = end.saturating_sub(start);
    let new_len = items.len().saturating_sub(removed);
    let mut out = Vec::with_capacity(new_len);
    for (index, item) in items.iter().enumerate() {
        if index >= start && index < end {
            continue;
        }
        let mut item = item.clone();
        if let Some(target) = item.target {
            let next = if target >= end {
                target - removed
            } else if target >= start {
                start
            } else {
                target
            };
            item.target = Some(next.min(new_len));
        }
        out.push(item);
    }
    out
}

/// Delta-debug a failing sequence by removing chunks of instructions.
///
/// The oracle returns true when the candidate still fails. Chunk sizes shrink from 16 down to
/// one, with a hard cap on the number of executions so a mismatch cannot make the harness hang.
/// Branch targets are re-pointed at the item that slid into the removed slot, so every candidate
/// remains a well-formed, forward-branching program.
pub fn shrink_items<F>(items: &[Item], max_runs: usize, mut fails: F) -> Result<Vec<Item>, String>
where
    F: FnMut(&[Item]) -> Result<bool, String>,
{
    let mut current = items.to_vec();
    let mut runs = 0usize;
    'phase: for chunk in [16usize, 8, 4, 2, 1] {
        let mut index = 0usize;
        while index < current.len() {
            if runs >= max_runs {
                break 'phase;
            }
            let end = (index + chunk).min(current.len());
            if end <= index {
                break;
            }
            let candidate = remove_range(&current, index, end);
            runs += 1;
            if fails(&candidate)? {
                current = candidate;
            } else {
                index = end;
            }
        }
    }
    Ok(current)
}

/// Shrink a failing program and return the smaller program that still fails.
pub fn shrink_program(
    program: &Program,
    dir: &Path,
    name: &str,
    max_runs: usize,
) -> Result<Program, String> {
    let shrunk = shrink_items(&program.items, max_runs, |items| {
        let candidate = program.with_items(items.to_vec());
        let outcome = run_program(&candidate, dir, name)?;
        Ok(!outcome.pass)
    })?;
    Ok(program.with_items(shrunk))
}

/// A first architectural divergence located inside a generated program.
#[derive(Clone, Debug)]
pub struct LocatedDivergence {
    /// One-line description, including snapshot index and expected/actual values.
    pub description: String,
    /// Failing sequence word, when the PC mapped into the generated sequence.
    pub word: Option<u32>,
    /// Disassembly of that word from rox-a64.
    pub disasm: Option<String>,
    /// Shrinkable sequence item index, when known.
    pub item: Option<usize>,
    /// Guest PC reported by qemu.
    pub expected_pc: Option<u64>,
    /// Guest PC reported by rox.
    pub actual_pc: Option<u64>,
}

/// Run both engines with per-instruction tracing and locate the first differing instruction.
///
/// Both engines execute the generated prologue, which canonicalizes every register, so the
/// comparison starts at the seq_start address rather than at the loader entry point.
pub fn locate_divergence(
    program: &Program,
    elf_path: &Path,
) -> Result<Option<LocatedDivergence>, String> {
    let Some(info) = elf::read_sequence(elf_path, "seq_start", "seq_end")? else {
        return Ok(None);
    };
    let Some(qemu) = trace::run_qemu_trace(elf_path, &[]).map_err(|error| error.to_string())?
    else {
        return Ok(None);
    };
    let rox = trace::run_rox_trace(elf_path, &[], None, 2_000_000)
        .map_err(|error| format!("rox trace: {error}"))?;
    let qstart = qemu.snapshots.iter().position(|s| s.pc == info.start);
    let rstart = rox.trace.snapshots.iter().position(|s| s.pc == info.start);
    let (Some(qstart), Some(rstart)) = (qstart, rstart) else {
        return Ok(None);
    };
    let expected = QemuTrace {
        snapshots: qemu.snapshots[qstart..].to_vec(),
    };
    let actual = QemuTrace {
        snapshots: rox.trace.snapshots[rstart..].to_vec(),
    };
    let Some(mismatch) = trace::first_divergence(&expected, &actual) else {
        return Ok(None);
    };
    let description = trace::describe_mismatch(&mismatch, &expected, &actual);
    let index = match &mismatch {
        trace::Mismatch::Length { .. } => None,
        trace::Mismatch::Pc { index, .. }
        | trace::Mismatch::Gpr { index, .. }
        | trace::Mismatch::Sp { index, .. }
        | trace::Mismatch::Nzcv { index, .. } => Some(*index),
    };
    // A register/flag divergence at snapshot i was produced by the instruction at snapshot i-1.
    // For a PC divergence the previous instruction is also the one that chose the wrong target.
    let producer = index.map(|i| i.saturating_sub(1));
    let expected_pc = producer
        .or(index)
        .and_then(|i| expected.snapshots.get(i).map(|s| s.pc));
    let actual_pc = producer
        .or(index)
        .and_then(|i| actual.snapshots.get(i).map(|s| s.pc));
    let word_index = actual_pc
        .or(expected_pc)
        .and_then(|pc| pc.checked_sub(info.start))
        .map(|offset| (offset / 4) as usize);
    let word = word_index.and_then(|i| info.words.get(i).copied());
    let rendered = word.map(|word| {
        let pc = expected_pc.unwrap_or(info.start);
        let inst = decode(word, pc, &Persona::baseline());
        let mut text = String::new();
        let _ = disasm::write_inst(&inst, &mut text);
        text
    });
    let item = word_index.and_then(|word_index| {
        let mut seen = 0usize;
        for (index, item) in program.items.iter().enumerate() {
            if word_index < seen + item.width() {
                return Some(index);
            }
            seen += item.width();
        }
        None
    });
    Ok(Some(LocatedDivergence {
        description,
        word,
        disasm: rendered,
        item,
        expected_pc,
        actual_pc,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::risu::{BranchKind, Item};

    fn branch(target: usize) -> Item {
        Item {
            lines: Vec::new(),
            branch: Some(BranchKind::B),
            target: Some(target),
        }
    }

    fn plain(text: &str) -> Item {
        Item {
            lines: vec![text.into()],
            branch: None,
            target: None,
        }
    }

    #[test]
    fn short_capture_detection_is_narrow() {
        let qemu = ExecOutput {
            stdout: b"abcdef".to_vec(),
            exit: 0,
            ..Default::default()
        };
        let short = ExecOutput {
            stdout: b"abc".to_vec(),
            exit: 0,
            ..Default::default()
        };
        let empty = ExecOutput {
            stdout: Vec::new(),
            exit: 0,
            ..Default::default()
        };
        let wrong = ExecOutput {
            stdout: b"abX".to_vec(),
            exit: 0,
            ..Default::default()
        };
        let crashed = ExecOutput {
            stdout: b"abc".to_vec(),
            exit: 132,
            ..Default::default()
        };
        assert!(capture_is_short_prefix(&qemu, &short));
        assert!(capture_is_short_prefix(&qemu, &empty));
        assert!(!capture_is_short_prefix(&qemu, &wrong));
        assert!(!capture_is_short_prefix(&qemu, &crashed));
    }

    #[test]
    fn removing_items_keeps_targets_forward() {
        let items = vec![branch(4), plain("a"), plain("b"), plain("c"), plain("d")];
        let reduced = remove_range(&items, 1, 3);
        assert_eq!(reduced.len(), 3);
        // Original target 4 (d) shifted down by two.
        assert_eq!(reduced[0].target, Some(2));
        assert_eq!(reduced[1].lines, vec!["c".to_string()]);
        assert_eq!(reduced[2].lines, vec!["d".to_string()]);
    }

    #[test]
    fn removing_the_target_points_at_the_successor() {
        let items = vec![branch(1), plain("a"), plain("b")];
        let reduced = remove_range(&items, 1, 2);
        assert_eq!(reduced[0].target, Some(1));
        assert_eq!(reduced[1].lines, vec!["b".to_string()]);
    }

    #[test]
    fn removing_the_tail_points_at_the_end_label() {
        let items = vec![branch(2), plain("a"), plain("b")];
        let reduced = remove_range(&items, 2, 3);
        assert_eq!(reduced[0].target, Some(2));
        assert_eq!(reduced.len(), 2);
    }

    #[test]
    fn shrinker_removes_irrelevant_items() {
        let items: Vec<Item> = vec![
            plain("keep1"),
            plain("noise1"),
            plain("keep2"),
            plain("noise2"),
            plain("keep3"),
        ];
        let shrunk = shrink_items(&items, 64, |candidate| {
            Ok(candidate
                .iter()
                .any(|item| item.lines.iter().any(|line| line == "keep2")))
        })
        .unwrap();
        assert_eq!(shrunk.len(), 1);
        assert_eq!(shrunk[0].lines, vec!["keep2".to_string()]);
    }

    #[test]
    fn shrinker_stops_at_the_run_budget() {
        let items: Vec<Item> = (0..100).map(|i| plain(&format!("i{i}"))).collect();
        let mut calls = 0usize;
        let shrunk = shrink_items(&items, 3, |_candidate| {
            calls += 1;
            Ok(true)
        })
        .unwrap();
        assert_eq!(calls, 3);
        assert_eq!(shrunk.len(), 100 - 48);
    }
}
