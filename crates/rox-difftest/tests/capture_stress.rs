use std::path::{Path, PathBuf};

use rox_difftest::risu::Program;
use rox_difftest::runner;

fn dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/capture-stress")
        .join(format!("{name}-{}", std::process::id()))
}

#[test]
fn repeated_rox_capture_is_stable() {
    let d = dir("stable");
    std::fs::create_dir_all(&d).unwrap();
    let program = Program::generate(0x1787_d017_dbd8_d5cf);
    let source = d.join("p.s");
    let elf = d.join("p.elf");
    std::fs::write(&source, program.source()).unwrap();
    runner::assemble(&source, &elf).unwrap();
    for i in 0..5000 {
        let out = runner::run_rox(&elf, &d.join("tmp")).unwrap();
        assert_eq!(
            out.stdout.len(),
            561,
            "iteration {i}: exit {} note {:?} stderr {}",
            out.exit,
            out.note,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.exit, 0);
    }
}

#[test]
fn concurrent_rox_capture_does_not_clobber_dumps() {
    let d = dir("concurrent");
    std::fs::create_dir_all(&d).unwrap();
    let program = Program::generate(0x1787_d017_dbd8_d5cf);
    let source = d.join("p.s");
    let elf = d.join("p.elf");
    std::fs::write(&source, program.source()).unwrap();
    runner::assemble(&source, &elf).unwrap();
    let mut handles = Vec::new();
    for thread in 0..8 {
        let elf = elf.clone();
        let d = d.join("tmp");
        handles.push(std::thread::spawn(move || {
            for i in 0..200 {
                let out = runner::run_rox(&elf, &d).unwrap();
                assert_eq!(
                    out.stdout.len(),
                    561,
                    "thread {thread} iteration {i}: exit {} note {:?}",
                    out.exit,
                    out.note
                );
                assert_eq!(out.exit, 0);
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
}
