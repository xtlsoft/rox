//! `rox system --bios`: UEFI firmware boot (EDK2 ArmVirtQemu) through the CLI.
//!
//! Both tests are skipped, not failed, when the firmware is missing. The firmware is looked
//! up in `$ROX_EDK2`, the cache `rox system --bios edk2` fills, and the distribution paths
//! (Ubuntu/Debian `qemu-efi-aarch64`). The Linux test also needs the Alpine images the
//! `--alpine` option caches (see system_cli.rs).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn rox() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rox"))
}

fn cache_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
}

fn firmware() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(path) = std::env::var_os("ROX_EDK2") {
        candidates.push(PathBuf::from(path));
    }
    if let Some(cache) = cache_dir() {
        candidates.push(cache.join("rox/system/edk2/edk2-aarch64-code.fd"));
    }
    candidates.push(PathBuf::from("/usr/share/qemu-efi-aarch64/QEMU_EFI.fd"));
    candidates.push(PathBuf::from("/usr/share/AAVMF/AAVMF_CODE.fd"));
    candidates.into_iter().find(|path| path.is_file())
}

fn alpine_images() -> Option<(PathBuf, PathBuf)> {
    let mut dirs = Vec::new();
    if let Some(dir) = std::env::var_os("ROX_SYSTEM_IMAGES") {
        dirs.push(PathBuf::from(dir));
    }
    dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images"));
    if let Some(cache) = cache_dir() {
        dirs.push(cache.join("rox/system/alpine-3.20.9"));
    }
    dirs.into_iter().find_map(|dir| {
        let kernel = dir.join("Image");
        let initrd = dir.join("initramfs-virt");
        (kernel.is_file() && initrd.is_file()).then_some((kernel, initrd))
    })
}

/// Run rox with `args`; whenever the console shows a trigger, send its reply. Returns the
/// console text, stderr and exit status. The run stops at `limit` (rox's own --timeout).
fn drive(
    args: &[&std::ffi::OsStr],
    script: &[(&str, &[u8])],
    limit: u64,
) -> (String, String, Option<i32>) {
    let mut child = rox()
        .arg("system")
        .arg("--timeout")
        .arg(limit.to_string())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let reader = std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        while let Ok(n) = stdout.read(&mut buf) {
            if n == 0 || tx.send(buf[..n].to_vec()).is_err() {
                return;
            }
        }
    });
    let mut stdin = child.stdin.take().unwrap();
    let mut console = Vec::new();
    let mut step = 0;
    let deadline = Instant::now() + Duration::from_secs(limit + 30);
    while Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(bytes) => console.extend_from_slice(&bytes),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if let Some((trigger, reply)) = script.get(step)
            && String::from_utf8_lossy(&console).contains(trigger)
        {
            let _ = stdin.write_all(reply);
            let _ = stdin.flush();
            step += 1;
        }
    }
    let status = child.wait().unwrap();
    reader.join().unwrap();
    let mut err = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut err)
        .unwrap();
    (
        String::from_utf8_lossy(&console).into_owned(),
        err,
        status.code(),
    )
}

fn tail(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    chars[chars.len().saturating_sub(2500)..].iter().collect()
}

/// EDK2 runs from flash, finds no boot device and reaches its boot manager prompt; a key
/// opens the Boot Manager menu. Ctrl-A x then quits.
#[test]
fn edk2_reaches_the_boot_manager() {
    let Some(bios) = firmware() else {
        eprintln!("skipping edk2_reaches_the_boot_manager: no EDK2 firmware (set ROX_EDK2)");
        return;
    };
    let (console, err, status) = drive(
        &["--bios".as_ref(), bios.as_os_str()],
        &[
            ("Press any key to enter the Boot Manager Menu", b"\r"),
            ("Please select boot device", b"\x01x"),
        ],
        400,
    );
    assert!(
        console.contains("BdsDxe: No bootable option or device was found"),
        "stderr: {err}\n{}",
        tail(&console)
    );
    assert!(console.contains("EFI Internal Shell"), "{}", tail(&console));
    assert_eq!(status, Some(0), "stderr: {err}");
}

/// EDK2 loads the kernel and initrd from fw_cfg and boots Linux, which takes the ACPI path
/// (no device tree): the tables rox builds are listed, the PL011 comes from the SPCR and the
/// PCIe root bridge from the DSDT. The shell answers and the guest powers off through PSCI.
#[test]
fn linux_boots_through_uefi_with_acpi() {
    let (Some(bios), Some((kernel, initrd))) = (firmware(), alpine_images()) else {
        eprintln!("skipping linux_boots_through_uefi_with_acpi: no EDK2 firmware or Alpine images");
        return;
    };
    let (console, err, status) = drive(
        &[
            "--bios".as_ref(),
            bios.as_os_str(),
            "--kernel".as_ref(),
            kernel.as_os_str(),
            "--initrd".as_ref(),
            initrd.as_os_str(),
            "--append".as_ref(),
            "console=ttyAMA0 earlycon panic=-1".as_ref(),
        ],
        &[(
            "~ # ",
            b"echo UEFI_ACPI_$((6*7)) $(ls /sys/firmware/acpi/tables | tr '\\n' ' '); poweroff -f\n",
        )],
        900,
    );
    for needle in [
        "EFI stub: Booting Linux Kernel",
        "ACPI: SPCR: console: pl011",
        "ACPI: PCI Root Bridge [PCI0]",
        "UEFI_ACPI_42",
    ] {
        assert!(
            console.contains(needle),
            "missing {needle:?}; stderr: {err}\n{}",
            tail(&console)
        );
    }
    let listing = console
        .lines()
        .find(|line| line.starts_with("UEFI_ACPI_42"))
        .unwrap_or_default();
    for table in [
        "APIC", "DSDT", "FACP", "GTDT", "IORT", "MCFG", "PPTT", "SPCR",
    ] {
        assert!(listing.contains(table), "{table} missing from {listing:?}");
    }
    assert!(
        !console.contains("Machine model:"),
        "booted with a device tree"
    );
    assert_eq!(status, Some(0), "stderr: {err}\n{}", tail(&console));
}
