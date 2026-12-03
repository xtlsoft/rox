//! Identity-mapped host address space tests.
//!
//! The classic static fixtures are run twice, once on the sparse `VmSpace` used by T0 and once
//! on the identity-mapped `HostSpace` that T1-generated code needs, and the results must agree.
//! A dynamic glibc binary is then run on the identity space as well, which exercises the loader,
//! syscalls and TLS through real host pages.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard};

use rox_linux_user::{HostSpace, RunOptions, load_elf_host, run_static_host, run_static_with};
use rox_mem::Memory;

const SYSROOT: &str = "/usr/aarch64-linux-gnu";

/// Only one HostSpace can be alive per process, so tests that create one are serialized.
static HOST_SPACE_LOCK: Mutex<()> = Mutex::new(());

fn host_space_guard() -> MutexGuard<'static, ()> {
    HOST_SPACE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests")
}

fn fixture(name: &str) -> Option<PathBuf> {
    let path = fixtures().join(name);
    if path.is_file() {
        Some(path)
    } else {
        eprintln!(
            "skipping: {} is missing; run cargo xtask guest-tests",
            path.display()
        );
        None
    }
}

fn capture(mut options: RunOptions, out: &Path) -> RunOptions {
    let file = std::fs::File::create(out).unwrap();
    options.fds.redirect_file(1, file);
    options
}

fn run_vmspace(path: &Path) -> (Vec<u8>, i32) {
    let out = std::env::temp_dir().join(format!("rox-id-vm-{}.out", std::process::id()));
    let options = capture(RunOptions::default(), &out);
    let status = run_static_with(
        &path.to_string_lossy(),
        &[path.to_string_lossy().into_owned()],
        &[],
        options,
    )
    .unwrap();
    let bytes = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_file(&out);
    (bytes, status.code)
}

fn run_host(path: &Path) -> (Vec<u8>, i32) {
    let out = std::env::temp_dir().join(format!("rox-id-host-{}.out", std::process::id()));
    let options = capture(RunOptions::default(), &out);
    let status = run_static_host(
        &path.to_string_lossy(),
        &[path.to_string_lossy().into_owned()],
        &[],
        options,
    )
    .unwrap();
    let bytes = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_file(&out);
    (bytes, status.code)
}

#[test]
fn static_fixtures_agree_between_spaces() {
    let _guard = host_space_guard();
    for name in ["hello", "exit42", "arith", "fp", "mem"] {
        let Some(path) = fixture(name) else {
            return;
        };
        let (vm_out, vm_code) = run_vmspace(&path);
        let (host_out, host_code) = run_host(&path);
        assert_eq!(
            String::from_utf8_lossy(&host_out),
            String::from_utf8_lossy(&vm_out),
            "stdout differs between VmSpace and HostSpace for {name}"
        );
        assert_eq!(host_code, vm_code, "exit status differs for {name}");
    }
}

#[test]
fn identity_space_addresses_are_host_addresses() {
    let _guard = host_space_guard();
    let Some(path) = fixture("hello") else {
        return;
    };
    let bytes = std::fs::read(&path).unwrap();
    let image = load_elf_host(&bytes, &[String::from("hello")], &[]).unwrap();
    let mem = &image.mem;
    assert!(mem.reserved_bytes() > 0);
    assert_eq!(
        mem.zone_start(),
        rox_linux_user::HostSpace::new().zone_start()
    );
    eprintln!(
        "identity zone reserved {:#x} bytes, {} host holes",
        mem.reserved_bytes(),
        mem.unavailable_ranges().len()
    );
    // The entry point is executable and the instruction word is visible through both views.
    let word = mem.fetch(image.entry).unwrap();
    // SAFETY: identity mapping means the guest entry address is valid host memory.
    let raw = unsafe { core::ptr::read_unaligned(image.entry as *const u32) };
    assert_eq!(word, raw);
    // A mapped writable page is genuinely writable through the host pointer.
    let writable = mem
        .vmas()
        .iter()
        .find(|vma| vma.perms.can_write())
        .copied()
        .expect("a writable segment exists");
    let probe = writable.start + 0x100;
    // SAFETY: the VMA says this page is writable guest memory at the same host address.
    unsafe { core::ptr::write_unaligned(probe as *mut u32, 0xdead_beef) };
    assert_eq!(mem.read_u32(probe).unwrap(), 0xdead_beef);
}

#[test]
fn dynamic_glibc_runs_on_identity_space() {
    let _guard = host_space_guard();
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping: guest sysroot {SYSROOT} is missing");
        return;
    }
    let have_gcc = Command::new("sh")
        .args(["-c", "command -v aarch64-linux-gnu-gcc >/dev/null 2>&1"])
        .status()
        .map(|status| status.success())
        .unwrap_or(false);
    let have_qemu = Command::new("sh")
        .args(["-c", "command -v qemu-aarch64 >/dev/null 2>&1"])
        .status()
        .map(|status| status.success())
        .unwrap_or(false);
    if !have_gcc || !have_qemu {
        eprintln!("skipping: cross toolchain or qemu-aarch64 is missing");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rox-identity-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("hello.c");
    std::fs::write(
        &source,
        "#include <stdio.h>\nint main(void){printf(\"identity hello\\n\");return 0;}\n",
    )
    .unwrap();
    let image = dir.join("hello-dyn");
    let compiled = Command::new("aarch64-linux-gnu-gcc")
        .arg(&source)
        .arg("-o")
        .arg(&image)
        .arg("-O1")
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "cross compiler failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let reference = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .arg(&image)
        .output()
        .unwrap();
    let (out, code) = run_host(&image);
    assert_eq!(
        String::from_utf8_lossy(&out),
        String::from_utf8_lossy(&reference.stdout)
    );
    assert_eq!(code, reference.status.code().unwrap_or(-1));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn host_space_reports_its_zone() {
    let _guard = host_space_guard();
    let space = HostSpace::new();
    assert!(space.zone_start() > 0);
    assert!(space.zone_end() > space.zone_start());
    eprintln!(
        "HostSpace reserved {:#x} of {:#x} bytes with {} holes",
        space.reserved_bytes(),
        space.zone_end() - space.zone_start(),
        space.unavailable_ranges().len()
    );
}
