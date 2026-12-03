//! `rox doctor` reports every category and succeeds on a host that can run rox.

use std::process::Command;

#[test]
fn doctor_reports_all_categories() {
    let out = Command::new(env!("CARGO_BIN_EXE_rox"))
        .arg("doctor")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "doctor failed:\n{text}");
    for section in ["cpu:", "sysroot:", "binfmt:", "code cache:", "qemu:", "system mode:"] {
        assert!(text.contains(section), "missing section {section}:\n{text}");
    }
    assert!(text.contains("  OK  cpu avx2"), "{text}");
    assert!(
        text.lines()
            .any(|l| l.starts_with("  OK  ") || l.starts_with("  !   "))
    );
    assert!(text.contains("binfmt"), "{text}");
    assert!(text.contains("qemu-aarch64"), "{text}");
}
