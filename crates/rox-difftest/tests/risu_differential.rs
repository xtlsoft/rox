//! End-to-end tests for the RISU-lite generator and the qemu/rox differential runner.
//!
//! These tests need aarch64-linux-gnu-gcc and qemu-aarch64. When either is missing they print a
//! clear skip message and return, matching the rest of the repository's fixture policy.

use std::path::{Path, PathBuf};

use rox_a64::{Op, Persona, decode};
use rox_difftest::elf;
use rox_difftest::risu::Program;
use rox_difftest::runner::{self, Toolchain};

fn test_dir(name: &str) -> PathBuf {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/difftest-tests");
    base.join(format!("{name}-{}", std::process::id()))
}

fn toolchain() -> Option<Toolchain> {
    let tools = Toolchain::detect();
    if !tools.ready() {
        eprintln!(
            "skipping: need aarch64-linux-gnu-gcc and qemu-aarch64 (gcc={}, qemu={})",
            tools.gcc, tools.qemu
        );
        return None;
    }
    Some(tools)
}

fn build(name: &str, seed: u64) -> Option<(Program, PathBuf, PathBuf)> {
    toolchain()?;
    let dir = test_dir(name);
    std::fs::create_dir_all(&dir).unwrap();
    let program = Program::generate(seed);
    let source = dir.join("program.s");
    let elf = dir.join("program.elf");
    std::fs::write(&source, program.source()).unwrap();
    runner::assemble(&source, &elf).unwrap();
    Some((program, source, elf))
}

#[test]
fn generated_program_runs_under_qemu_and_dumps_the_fixed_format() {
    let Some((_program, _source, elf)) = build("format", 5) else {
        return;
    };
    let output = runner::run_qemu(&elf).unwrap();
    assert_eq!(output.exit, 0, "qemu exit");
    assert_eq!(
        output.stdout.len(),
        rox_difftest::risu::DUMP_BYTES,
        "dump length"
    );
    assert_eq!(output.stdout.len() % 17, 0);
    for (line, chunk) in output.stdout.chunks_exact(17).enumerate() {
        assert_eq!(chunk[16], b'\n', "line {line} newline");
        for byte in &chunk[..16] {
            assert!(
                byte.is_ascii_digit() || (b'a'..=b'f').contains(byte),
                "line {line}: non-lowercase-hex byte {byte:#04x}"
            );
        }
    }
}

#[test]
fn generated_words_are_valid_and_decode_to_implemented_ops() {
    if toolchain().is_none() {
        return;
    }
    for seed in [1u64, 2, 3, 42, 0x1234, 0xdead_beef] {
        let dir = test_dir(&format!("words-{seed}"));
        std::fs::create_dir_all(&dir).unwrap();
        let program = Program::generate(seed);
        let source = dir.join("program.s");
        let elf = dir.join("program.elf");
        std::fs::write(&source, program.source()).unwrap();
        runner::assemble(&source, &elf).unwrap();
        let info = elf::read_sequence(&elf, "seq_start", "seq_end")
            .unwrap()
            .unwrap_or_else(|| panic!("seed {seed}: seq_start/seq_end symbols missing"));
        assert_eq!(
            info.words.len(),
            program.instruction_count(),
            "seed {seed}: assembled word count"
        );
        for (index, word) in info.words.iter().enumerate() {
            let inst = decode(*word, info.start + (index as u64) * 4, &Persona::baseline());
            assert!(
                !matches!(inst.op, Op::Unallocated),
                "seed {seed} word {index} {word:#010x} decoded as unallocated"
            );
        }
    }
}

#[test]
fn three_generated_programs_match_between_qemu_and_rox() {
    if toolchain().is_none() {
        return;
    }
    let dir = test_dir("differential");
    for (index, seed) in [7u64, 99, 0x1234_5678].into_iter().enumerate() {
        let program = Program::generate(seed);
        let outcome = runner::run_program(&program, &dir, &format!("iter-{index}")).unwrap();
        assert!(
            outcome.pass,
            "seed {seed}: {} (qemu exit {}, rox exit {}, rox stderr {})",
            outcome.summary(),
            outcome.qemu.exit,
            outcome.rox.exit,
            String::from_utf8_lossy(&outcome.rox.stderr)
        );
    }
}

#[test]
fn failure_path_shrinks_and_locates_the_diverging_word() {
    if toolchain().is_none() {
        return;
    }
    use rox_difftest::risu::Item;

    // MIDR_EL1 is deliberately different between qemu-user and rox's persona, so this is a
    // deterministic divergence that does not depend on any suspected T0 instruction bug.
    let program = Program {
        seed: 0,
        init: [0; 31],
        nzcv: 0,
        data: [0; 512],
        items: vec![Item {
            lines: vec!["mrs x0, midr_el1".into()],
            branch: None,
            target: None,
        }],
    };
    let dir = test_dir("failure-path");
    let outcome = runner::run_program(&program, &dir, "midr").unwrap();
    assert!(!outcome.pass, "MIDR should differ between qemu and rox");
    assert_eq!(outcome.qemu.stdout.len(), rox_difftest::risu::DUMP_BYTES);
    assert_eq!(outcome.rox.stdout.len(), rox_difftest::risu::DUMP_BYTES);

    let shrunk = runner::shrink_program(&program, &dir, "shrunk", 16).unwrap();
    assert_eq!(shrunk.items.len(), 1);
    let rerun = runner::run_program(&shrunk, &dir, "shrunk").unwrap();
    assert!(!rerun.pass);
    let found = runner::locate_divergence(&shrunk, &rerun.elf)
        .unwrap()
        .expect("a located divergence");
    assert_eq!(found.item, Some(0));
    let word = found.word.expect("failing word");
    assert_eq!(word, 0xd538_0000, "MRS x0, MIDR_EL1 encoding");
    assert!(
        found.disasm.as_deref().unwrap_or("").contains("midr"),
        "disasm: {:?}",
        found.disasm
    );
}

#[test]
fn exact_cls_extr_bfi_bfxil_forms_match_qemu() {
    if toolchain().is_none() {
        return;
    }
    use rox_difftest::risu::Item;

    // The exact forms cited when the T0/decoder gaps were fixed. Using seeded random source
    // registers makes a mis-placed bitfield or swapped EXTR operand visible in the dump.
    let mut base = Program::generate(0x5eed_cafe);
    // Force non-zero high halves so a W-form EXTR that fails to truncate Rm before
    // concatenation is visible in the low 32 bits.
    base.init[6] = 0xdead_beef_1234_5678;
    base.init[15] = 0xcccc_0000_dead_beef;
    base.init[26] = 0xbbbb_0000_9abc_def0;
    base.init[27] = 0x1111_2222_3333_4444;
    base.init[28] = 0x5555_6666_7777_8888;
    base.init[29] = 0x9999_aaaa_bbbb_cccc;
    let forms = [
        "bfxil w12, w13, #15, #16",
        "bfxil w18, w19, #8, #8",
        "bfxil x14, x15, #8, #8",
        "bfi x16, x17, #20, #12",
        "cls x20, x21",
        "cls w22, w23",
        "extr x24, x25, x26, #40",
        "extr x27, x28, x29, #7",
        "extr w15, w6, w26, #3",
        "extr w27, w28, w29, #7",
    ];
    let items = forms
        .iter()
        .map(|line| Item {
            lines: vec![(*line).into()],
            branch: None,
            target: None,
        })
        .collect();
    let program = base.with_items(items);
    let dir = test_dir("fixed-forms");
    let outcome = runner::run_program(&program, &dir, "forms").unwrap();
    assert!(
        outcome.pass,
        "{} (qemu exit {}, rox exit {}, rox stderr {})",
        outcome.summary(),
        outcome.qemu.exit,
        outcome.rox.exit,
        String::from_utf8_lossy(&outcome.rox.stderr)
    );
}
