//! Real-toolchain coverage for a pure-BSS RW `PT_LOAD` segment.
//!
//! GNU ld gives aarch64 binaries a 64 KiB maximum page size. When a static executable's RW data
//! is only `.bss`, it emits that segment with `p_filesz == 0`, `p_memsz > 0` and `p_offset`
//! at the next 64 KiB boundary, which is past the end of the file. The loader must map the
//! zero-filled pages instead of rejecting the image as truncated. This test builds such a
//! fixture with the real cross toolchain, checks its program-header shape, and runs it to a
//! zero exit status (also compared against qemu-aarch64).

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{ElfFile, RunOptions, run_static_with};

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

/// A static executable with a 64 KiB `.bss` array and no other RW data.
const SOURCE: &str = r#"
static volatile unsigned long values[8192];

static long sys_exit(long code) {
    register long x8 __asm__("x8") = 94;
    register long x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
    __builtin_unreachable();
}

void _start(void) {
    for (unsigned long i = 0; i < 8192; i++)
        values[i] = i * 3 + 7;
    sys_exit(values[8191] == 24580 ? 0 : 1);
}
"#;

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn workdir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-bss-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn build(dir: &Path) -> PathBuf {
    let source = dir.join("bss-only.c");
    std::fs::write(&source, SOURCE).unwrap();
    let image = dir.join("bss-only");
    let output = Command::new(CROSS_CC)
        .arg(&source)
        .arg("-o")
        .arg(&image)
        // -nostdlib keeps the RW segment down to .bss; the default 64 KiB maximum page size is
        // what pushes the segment's file offset past EOF.
        .args([
            "-O2",
            "-nostdlib",
            "-static",
            "-Wl,-e,_start",
            "-Wl,--build-id=none",
        ])
        .output()
        .expect("run the aarch64 cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    image
}

#[test]
fn runs_a_compiler_built_binary_with_a_pure_bss_rw_segment() {
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} is missing; install gcc-aarch64-linux-gnu");
        return;
    }
    let dir = workdir();
    let image = build(&dir);
    let bytes = std::fs::read(&image).unwrap();
    let elf = ElfFile::parse(&bytes).expect("the loader must parse a BSS-only RW segment");
    let bss = elf
        .phdrs
        .iter()
        .find(|ph| ph.p_type == rox_linux_user::elf::PT_LOAD && ph.p_filesz == 0 && ph.p_memsz > 0)
        .copied()
        .expect("the fixture must contain a pure-BSS PT_LOAD");
    assert!(
        bss.p_offset > bytes.len() as u64,
        "fixture regression: p_offset {:#x} is not past EOF ({:#x})",
        bss.p_offset,
        bytes.len()
    );
    assert_eq!(bss.p_memsz, 0x1_0000);
    assert_ne!(bss.p_flags & rox_linux_user::elf::PF_W, 0);

    let out = dir.join("stdout");
    let mut options = RunOptions::default();
    options
        .fds
        .redirect_file(1, std::fs::File::create(&out).unwrap());
    let status = run_static_with(
        &image.to_string_lossy(),
        &[String::from("bss-only")],
        &[],
        options,
    )
    .unwrap();
    assert_eq!(status.code, 0, "the BSS-only fixture must exit 0");
    assert_eq!(status.signal, None);

    if have("qemu-aarch64") {
        let reference = Command::new("qemu-aarch64").arg(&image).output().unwrap();
        assert_eq!(reference.status.code(), Some(0));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
