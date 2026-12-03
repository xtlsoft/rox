//! `rox system`: the full-system front end, driven through the CLI binary.
//!
//! The fast tests need no images: a tiny bare-metal ELF prints over the PL011 and powers off
//! through PSCI, which exercises loading, the console bridge and the exit status. The Alpine
//! test boots the pinned Alpine kernel + initramfs (the files `rox system --alpine` caches, or
//! testdata/images from tools/fetch-system-images.sh) to its shell, types a command through
//! stdin and expects a clean poweroff. It is skipped, not failed, when the images are absent.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn rox() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rox"))
}

fn scratch(name: &str) -> PathBuf {
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("system-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A minimal ET_EXEC AArch64 ELF whose one PT_LOAD holds `code` at 0x4000_0000.
fn bare_metal_elf(code: &[u32]) -> Vec<u8> {
    const BASE: u64 = 0x4000_0000;
    const CODE_OFFSET: u64 = 0x78; // ELF header (64) + one program header (56)
    let mut elf = Vec::new();
    elf.extend_from_slice(b"\x7fELF");
    elf.extend_from_slice(&[2, 1, 1, 0]); // 64-bit, little endian, version 1, SysV ABI
    elf.extend_from_slice(&[0; 8]);
    elf.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf.extend_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&(BASE + CODE_OFFSET).to_le_bytes()); // e_entry
    elf.extend_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    elf.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf.extend_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf.extend_from_slice(&1u16.to_le_bytes()); // e_phnum
    elf.extend_from_slice(&[0; 6]); // e_shentsize, e_shnum, e_shstrndx
    let size = CODE_OFFSET + 4 * code.len() as u64;
    elf.extend_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf.extend_from_slice(&5u32.to_le_bytes()); // R+X
    elf.extend_from_slice(&0u64.to_le_bytes()); // p_offset
    elf.extend_from_slice(&BASE.to_le_bytes()); // p_vaddr
    elf.extend_from_slice(&BASE.to_le_bytes()); // p_paddr
    elf.extend_from_slice(&size.to_le_bytes()); // p_filesz
    elf.extend_from_slice(&size.to_le_bytes()); // p_memsz
    elf.extend_from_slice(&0x1000u64.to_le_bytes()); // p_align
    assert_eq!(elf.len() as u64, CODE_OFFSET);
    for word in code {
        elf.extend_from_slice(&word.to_le_bytes());
    }
    elf
}

/// Print "OK\n" on the PL011, then PSCI SYSTEM_OFF (or SYSTEM_RESET with `reset`).
fn hello_payload(reset: bool) -> Vec<u8> {
    bare_metal_elf(&[
        0xd2a1_2001, // movz x1, #0x0900, lsl #16    (PL011 data register)
        0x5280_09e2, // movz w2, #'O'
        0x3900_0022, // strb w2, [x1]
        0x5280_0962, // movz w2, #'K'
        0x3900_0022, // strb w2, [x1]
        0x5280_0142, // movz w2, #'\n'
        0x3900_0022, // strb w2, [x1]
        if reset { 0x5280_0120 } else { 0x5280_0100 }, // movz w0, #9 / #8
        0x72b0_8000, // movk w0, #0x8400, lsl #16    (PSCI SYSTEM_RESET / SYSTEM_OFF)
        0xd400_0002, // hvc #0
        0x1400_0000, // b .
    ])
}

#[test]
fn bare_metal_payload_prints_and_powers_off() {
    let dir = scratch("hello");
    let elf = dir.join("hello.elf");
    std::fs::write(&elf, hello_payload(false)).unwrap();
    for engine in ["jit", "interp"] {
        let out = rox()
            .args(["system", "--engine", engine, "--mem", "64M", "--kernel"])
            .arg(&elf)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "{engine}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout), "OK\n", "{engine}");
    }
    // A reboot request also ends the run cleanly, with a note on stderr.
    std::fs::write(&elf, hello_payload(true)).unwrap();
    let out = rox()
        .args(["system", "--mem", "64M", "--kernel"])
        .arg(&elf)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stderr).contains("reboot"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn timeout_stops_a_spinning_guest() {
    let dir = scratch("spin");
    let elf = dir.join("spin.elf");
    std::fs::write(&elf, bare_metal_elf(&[0x1400_0000])).unwrap(); // b .
    let start = Instant::now();
    let out = rox()
        .args(["system", "--mem", "64M", "--timeout", "0.5", "--kernel"])
        .arg(&elf)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(124));
    assert!(start.elapsed() < Duration::from_secs(20));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--timeout"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ctrl_a_x_quits_from_piped_input() {
    let dir = scratch("quit");
    let elf = dir.join("spin.elf");
    std::fs::write(&elf, bare_metal_elf(&[0x1400_0000])).unwrap();
    let mut child = rox()
        .args(["system", "--mem", "64M", "--timeout", "60", "--kernel"])
        .arg(&elf)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"\x01x").unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stderr).contains("terminated"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn friendly_errors_for_bad_kernels_and_options() {
    let dir = scratch("errors");
    let run = |args: &[&str]| {
        let out = rox().arg("system").args(args).output().unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let missing = dir.join("nope");
    let (code, err) = run(&["--kernel", missing.to_str().unwrap()]);
    assert_eq!(code, Some(127), "{err}");
    assert!(err.contains("kernel") && err.contains("nope"), "{err}");

    let xz = dir.join("Image.xz");
    let mut bytes = vec![0xfd, b'7', b'z', b'X', b'Z', 0];
    bytes.resize(4096, 0);
    std::fs::write(&xz, bytes).unwrap();
    let (code, err) = run(&["--kernel", xz.to_str().unwrap()]);
    assert_eq!(code, Some(126), "{err}");
    assert!(err.contains("xz -d"), "{err}");

    let vmlinux = dir.join("vmlinux");
    let mut elf = bare_metal_elf(&[0]);
    elf[24..32].copy_from_slice(&0xffff_8000_8000_0000u64.to_le_bytes());
    std::fs::write(&vmlinux, elf).unwrap();
    let (code, err) = run(&["--kernel", vmlinux.to_str().unwrap()]);
    assert_eq!(code, Some(126), "{err}");
    assert!(err.contains("vmlinux") && err.contains("Image"), "{err}");

    let image = dir.join("hello.elf");
    std::fs::write(&image, hello_payload(false)).unwrap();
    let image = image.to_str().unwrap();
    for (args, needle) in [
        (vec!["--smp", "17"], "--smp 17"),
        (vec!["--mem", "1T"], "--mem"),
        (vec!["--mem", "8M"], "--mem"),
        (vec!["--net", "tap"], "user"),
        (vec!["--share", "/definitely/not/here"], "not a directory"),
        (vec!["--timeout", "0"], "--timeout"),
    ] {
        let mut all = vec!["--kernel", image];
        all.extend(args);
        let (code, err) = run(&all);
        assert_eq!(code, Some(125), "{all:?}: {err}");
        assert!(err.contains(needle), "{all:?}: {err}");
    }
    // No kernel and no --alpine: clap explains what is missing.
    let (code, err) = run(&[]);
    assert_eq!(code, Some(125));
    assert!(err.contains("--kernel"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn help_is_visible_and_documents_the_console() {
    let out = rox().args(["system", "--help"]).output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    for needle in [
        "--kernel",
        "--initrd",
        "--alpine",
        "Ctrl-A x",
        "Exit status",
        "--net",
    ] {
        assert!(text.contains(needle), "missing {needle}:\n{text}");
    }
    let top = rox().arg("--help").output().unwrap();
    assert!(String::from_utf8_lossy(&top.stdout).contains("system"));
}

#[test]
fn dtb_out_writes_the_device_tree() {
    let dir = scratch("dtb");
    let elf = dir.join("hello.elf");
    std::fs::write(&elf, hello_payload(false)).unwrap();
    let dtb = dir.join("virt.dtb");
    let out = rox()
        .args(["system", "--mem", "64M", "--smp", "2", "--kernel"])
        .arg(&elf)
        .arg("--dtb-out")
        .arg(&dtb)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let blob = std::fs::read(&dtb).unwrap();
    assert_eq!(&blob[..4], &[0xd0, 0x0d, 0xfe, 0xed], "FDT magic");
    let size = u32::from_be_bytes(blob[4..8].try_into().unwrap()) as usize;
    assert_eq!(size, blob.len());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The pinned Alpine kernel + initramfs, if present.
fn alpine_images() -> Option<(PathBuf, PathBuf)> {
    let mut dirs = Vec::new();
    if let Some(dir) = std::env::var_os("ROX_SYSTEM_IMAGES") {
        dirs.push(PathBuf::from(dir));
    }
    dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images"));
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")));
    if let Some(cache) = cache {
        dirs.push(cache.join("rox/system/alpine-3.20.9"));
    }
    dirs.into_iter().find_map(|dir| {
        let kernel = dir.join("Image");
        let initrd = dir.join("initramfs-virt");
        (kernel.is_file() && initrd.is_file()).then_some((kernel, initrd))
    })
}

/// Boot Alpine through the CLI, wait for its shell on stdout, type a command on stdin and
/// expect the marker and a clean poweroff (exit status 0).
#[test]
fn alpine_boots_to_a_shell_and_powers_off() {
    let Some((kernel, initrd)) = alpine_images() else {
        eprintln!(
            "skipping alpine_boots_to_a_shell_and_powers_off: no Alpine images (run \
             `rox system --alpine` once, or tools/fetch-system-images.sh)"
        );
        return;
    };
    let mut child = rox()
        .args(["system", "--timeout", "600", "--kernel"])
        .arg(&kernel)
        .arg("--initrd")
        .arg(&initrd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let reader = std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        loop {
            match stdout.read(&mut buf) {
                Ok(0) | Err(_) => return,
                Ok(n) => {
                    if tx.send(buf[..n].to_vec()).is_err() {
                        return;
                    }
                }
            }
        }
    });
    let mut console = Vec::new();
    let mut stdin = child.stdin.take().unwrap();
    let deadline = Instant::now() + Duration::from_secs(600);
    let mut typed = false;
    while Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(bytes) => console.extend_from_slice(&bytes),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if !typed && console.windows(4).any(|w| w == b"~ # ") {
            stdin
                .write_all(b"echo SYSTEM_CLI_$((6*7)); uname -m; poweroff -f\n")
                .unwrap();
            typed = true;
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
    let text = String::from_utf8_lossy(&console);
    let tail: String = text
        .chars()
        .rev()
        .take(2000)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    assert!(
        typed,
        "never saw the Alpine shell prompt; stderr: {err}\n{tail}"
    );
    assert!(
        text.contains("SYSTEM_CLI_42"),
        "marker missing; stderr: {err}\n{tail}"
    );
    assert!(text.contains("aarch64"), "{tail}");
    assert_eq!(status.code(), Some(0), "stderr: {err}\n{tail}");
}

/// A kernel that panics (here: no init and no root filesystem) makes rox exit 1 with a note.
#[test]
fn guest_kernel_panic_exits_one() {
    let Some((kernel, initrd)) = alpine_images() else {
        eprintln!("skipping guest_kernel_panic_exits_one: no Alpine images");
        return;
    };
    let out = rox()
        .args(["system", "--timeout", "300", "--kernel"])
        .arg(&kernel)
        .arg("--initrd")
        .arg(&initrd)
        .args([
            "--append",
            "console=ttyAMA0 panic=-1 rdinit=/does/not/exist root=/dev/nonexistent",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let console = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(console.contains("Kernel panic"), "{err}\n{console}");
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("panicked"), "{err}");
}

/// A guest `sleep` returns and the guest powers off under the host-thread backend at 1, 2 and
/// 4 vCPUs. The backend only serviced a generic timer whose `ISTATUS` was clear, and that bit
/// is sticky across the guest's `CTL`/`CVAL` reprogramming, so once every vCPU was idle no
/// deadline was armed: `sleep 3` never returned and smp 4 hung at poweroff.
#[test]
fn guest_sleep_returns_under_parallel_vcpu_threads() {
    let Some((kernel, initrd)) = alpine_images() else {
        eprintln!("skipping guest_sleep_returns_under_parallel_vcpu_threads: no Alpine images");
        return;
    };
    for smp in ["1", "2", "4"] {
        let out = rox()
            .args(["system", "--threads", "parallel", "--smp", smp, "--timeout", "120"])
            .arg("--kernel")
            .arg(&kernel)
            .arg("--initrd")
            .arg(&initrd)
            .args([
                "--append",
                "console=ttyAMA0 panic=-1 rdinit=/bin/busybox -- sh -c \
                 \"/bin/busybox sleep 3; echo SLEPT-OK; /bin/busybox poweroff -f\"",
            ])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let console = String::from_utf8_lossy(&out.stdout);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            console.lines().any(|line| line.trim_end() == "SLEPT-OK"),
            "smp {smp}: the guest sleep did not return\n{err}\n{console}"
        );
        assert_eq!(out.status.code(), Some(0), "smp {smp}: {err}");
    }
}
