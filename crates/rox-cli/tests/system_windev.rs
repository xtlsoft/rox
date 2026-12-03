//! Linux guest gates for the Windows-on-Arm devices (`--nvme`, `--usb`).
//!
//! Each test runs tests/system/windev-guest.sh, which boots the Alpine virt kernel with a
//! custom init and checks that the stock nvme / xhci_hcd + usbhid + usb-storage drivers bind
//! and move data. It skips (exit 2) when the Alpine kernel, initramfs or modloop are missing.

use std::path::Path;
use std::process::Command;

fn gate(mode: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let work = root.join(format!("target/tmp/windev-test-{mode}"));
    let out = Command::new("bash")
        .arg(root.join("tests/system/windev-guest.sh"))
        .arg(mode)
        .env("ROX", env!("CARGO_BIN_EXE_rox"))
        .env("ROX_WINDEV_WORK", &work)
        .output()
        .expect("run windev-guest.sh");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    match out.status.code() {
        Some(0) => assert!(text.contains(&format!("{mode} PASS")), "{text}"),
        Some(2) => eprintln!("skipping windev {mode} gate: {text}"),
        _ => panic!("windev {mode} gate failed:\n{text}"),
    }
}

#[test]
fn linux_nvme_driver_mounts_and_writes() {
    gate("nvme");
}

#[test]
fn linux_xhci_binds_hid_and_usb_storage() {
    gate("xhci");
}
