//! Debug-only: compare the first N T0 instruction states against a qemu CPU trace.
//!
//! Run with:
//!   ROX_TRACE_ELF=target/guests/coremark_fixed cargo test -p rox-linux-user --test trace_diff -- --ignored --nocapture
//!
//! The ELF should set SP to a fixed address early (see target/coremark_fixed.S) so that qemu and
//! rox agree on stack addresses.

use std::fs;
use std::process::Command;

use rox_a64::Persona;
use rox_interp::{Trap, step_with};
use rox_linux_user::syscall::SyscallResult;
use rox_linux_user::{FdTable, ProcessState, Syscalls, load_elf};
use rox_mem::Memory;

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
struct Snap {
    pc: u64,
    x: [u64; 31],
    sp: u64,
    nzcv: u32,
}

fn parse(text: &str) -> Vec<Snap> {
    let mut out = Vec::new();
    let mut cur = Snap::default();
    let mut have_pc = false;
    let mut have_sp = false;
    for line in text.lines() {
        let line = line.trim_start();
        if line.starts_with("PC=") && have_pc {
            if have_sp {
                out.push(cur);
            }
            cur = Snap::default();
            have_pc = false;
            have_sp = false;
        }
        for tok in line.split_whitespace() {
            let Some((k, v)) = tok.split_once('=') else {
                continue;
            };
            let hex = |s: &str| u64::from_str_radix(s, 16).ok();
            match k {
                "PC" => {
                    if let Some(v) = hex(v) {
                        cur.pc = v;
                        have_pc = true;
                    }
                }
                "SP" => {
                    if let Some(v) = hex(v) {
                        cur.sp = v;
                        have_sp = true;
                    }
                }
                "PSTATE" => {
                    if let Some(v) = hex(v) {
                        cur.nzcv = (v as u32) & 0xf000_0000;
                    }
                }
                _ if k.starts_with('X') => {
                    if let Ok(i) = k[1..].parse::<usize>()
                        && i < 31
                        && let Some(v) = hex(v)
                    {
                        cur.x[i] = v;
                    }
                }
                _ => {}
            }
        }
        if line.starts_with("PSTATE=") && have_pc {
            out.push(cur);
            cur = Snap::default();
            have_pc = false;
            have_sp = false;
        }
    }
    out
}

#[test]
#[ignore]
fn first_divergence_against_qemu_trace() {
    let elf = std::env::var("ROX_TRACE_ELF").expect("set ROX_TRACE_ELF");
    let log = std::env::temp_dir().join(format!("rox-trace-{}.log", std::process::id()));
    let status = Command::new("qemu-aarch64")
        .args(["-one-insn-per-tb", "-d", "cpu,nochain", "-D"])
        .arg(&log)
        .arg(&elf)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .expect("qemu-aarch64");
    assert!(status.code().is_some());
    let expected = parse(&fs::read_to_string(&log).unwrap_or_default());
    let _ = fs::remove_file(&log);
    eprintln!("qemu trace: {} snapshots", expected.len());

    let bytes = fs::read(&elf).unwrap();
    let args: Vec<String> = vec![elf.clone()];
    let image = load_elf(&bytes, &args, &[]).expect("load");
    let mut state = image.state;
    let mut mem = image.mem;
    let persona = Persona::baseline();
    let mut syscalls = Syscalls {
        fds: FdTable::new(),
        process: ProcessState::default(),
    };
    let mut actual: Vec<Snap> = Vec::new();
    let limit = expected.len().min(2_000_000);
    while actual.len() < limit {
        actual.push(Snap {
            pc: state.pc,
            x: state.x,
            sp: state.sp,
            nzcv: state.nzcv,
        });
        match step_with(&mut state, &mut mem, &persona) {
            Ok(()) => {}
            Err(Trap::Syscall { pc, nr }) => {
                state.pc = pc.wrapping_add(4);
                state.exclusive_valid = false;
                let a = [
                    state.x[0], state.x[1], state.x[2], state.x[3], state.x[4], state.x[5],
                ];
                match syscalls.dispatch(&mut mem, nr, a) {
                    SyscallResult::Value(v) => state.x[0] = v,
                    SyscallResult::Errno(e) => state.x[0] = (-(e as i64)) as u64,
                    SyscallResult::Exit(_) => break,
                }
            }
            Err(other) => {
                eprintln!("rox trap after {} steps: {other:?}", actual.len());
                break;
            }
        }
    }
    eprintln!("rox trace: {} snapshots", actual.len());
    let start = 8; // _start sets SP/x0/x1 in its first instructions; compare after that.
    let end = expected.len().min(actual.len());
    for i in start..end {
        if expected[i] != actual[i] {
            let word = mem.fetch(expected[i].pc).unwrap_or(0);
            let inst = rox_a64::decode(word, expected[i].pc, &persona);
            let mut text = String::new();
            let _ = rox_a64::disasm::write_inst(&inst, &mut text);
            eprintln!(
                "first divergence at step {i}: pc={:#x} word={word:#010x} {text}",
                expected[i].pc
            );
            if i > 0 {
                let prev_pc = expected[i - 1].pc;
                let prev_word = mem.fetch(prev_pc).unwrap_or(0);
                let prev_inst = rox_a64::decode(prev_word, prev_pc, &persona);
                let mut prev_text = String::new();
                let _ = rox_a64::disasm::write_inst(&prev_inst, &mut prev_text);
                eprintln!(
                    "culprit is the previous step: pc={prev_pc:#x} word={prev_word:#010x} {prev_text}"
                );
            }
            eprintln!(
                "expected: pc={:#x} sp={:#x} nzcv={:#010x}",
                expected[i].pc, expected[i].sp, expected[i].nzcv
            );
            eprintln!(
                "actual:   pc={:#x} sp={:#x} nzcv={:#010x}",
                actual[i].pc, actual[i].sp, actual[i].nzcv
            );
            for r in 0..31 {
                if expected[i].x[r] != actual[i].x[r] {
                    eprintln!(
                        "  x{r}: expected {:#018x} actual {:#018x}",
                        expected[i].x[r], actual[i].x[r]
                    );
                }
            }
            return;
        }
    }
    eprintln!("no divergence in the first {end} steps");
}
