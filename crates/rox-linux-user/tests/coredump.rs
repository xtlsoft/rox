//! ELF core dumps for fatal guest signals.
//!
//! A guest raises RLIMIT_CORE, puts a known string in its heap and dereferences a null
//! pointer. The test then parses the core file the emulator wrote: the arm64 ELF header, the
//! PT_NOTE records (NT_PRSTATUS, NT_PRFPREG, NT_AUXV and NT_FILE) and the PT_LOAD segment
//! that carries the heap contents. readelf validates the file when it is installed, and
//! gdb-multiarch is used as an extra check when available.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const MAGIC: &[u8] = b"ROX-CORE-MAGIC-0123456789";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping core guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping core guest: {CROSS_CC} is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-core-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str) -> PathBuf {
    compile_with(dir, name, source, &[])
}

fn compile_with(dir: &Path, name: &str, source: &str, flags: &[&str]) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-static", "-pthread", "-Wall", "-Wno-unused-result"])
        .args(flags)
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

fn rox(image: &Path, core_pattern: &str) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: 50_000_000,
        sysroot: Some(PathBuf::from(SYSROOT)),
        core_pattern: Some(core_pattern.as_bytes().to_vec()),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path = image.to_string_lossy().into_owned();
    let status = run_static_with(&path, std::slice::from_ref(&path), &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

const CRASH: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

int main(void) {
    struct rlimit limit;
    limit.rlim_cur = 8 * 1024 * 1024;
    limit.rlim_max = 8 * 1024 * 1024;
    if (setrlimit(RLIMIT_CORE, &limit) != 0) {
        perror("setrlimit");
        return 3;
    }
    char *heap = malloc(64 * 1024);
    if (heap == NULL) {
        return 4;
    }
    strcpy(heap, "ROX-CORE-MAGIC-0123456789");
    printf("pid=%d\n", (int)getpid());
    // Read the buffer back so the compiler cannot discard the store as dead.
    printf("magic=%s\n", heap);
    fflush(stdout);
    volatile int *bad = (volatile int *)0;
    *bad = 0x1234;
    return 0;
}
"##;

const TWO_THREAD_CRASH: &str = r##"#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

static volatile int worker_ready;
static volatile int worker_tid;

static void *worker(void *arg) {
    (void)arg;
    worker_tid = (int)syscall(SYS_gettid);
    worker_ready = 1;
    for (;;) {
        __asm__ __volatile__("yield" ::: "memory");
    }
    return NULL;
}

int main(void) {
    struct rlimit limit;
    limit.rlim_cur = 8 * 1024 * 1024;
    limit.rlim_max = 8 * 1024 * 1024;
    if (setrlimit(RLIMIT_CORE, &limit) != 0) {
        perror("setrlimit");
        return 3;
    }
    int fd = open("/proc/self/coredump_filter", O_WRONLY);
    if (fd >= 0) {
        if (write(fd, "0x3f\n", 5) != 5) {
            return 6;
        }
        close(fd);
    }
    pthread_t thread;
    if (pthread_create(&thread, NULL, worker, NULL) != 0) {
        return 4;
    }
    while (!worker_ready) {
        sched_yield();
    }
    char *heap = malloc(64 * 1024);
    if (heap == NULL) {
        return 5;
    }
    strcpy(heap, "ROX-CORE-MAGIC-0123456789");
    printf("pid=%d\n", (int)getpid());
    printf("worker=%d\n", (int)worker_tid);
    printf("magic=%s\n", heap);
    fflush(stdout);
    volatile int *bad = (volatile int *)0;
    *bad = 0x1234;
    return 0;
}
"##;

const SVE_ZA_CRASH: &str = r##"#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

static void seed_sve_za_and_crash(void) {
    __asm__ __volatile__(
        "ptrue p0.b\n\t"
        "mov w8, #1\n\t"
        "mov w9, #2\n\t"
        "dup z0.b, w8\n\t"
        "dup z1.b, w9\n\t"
        "setffr\n\t"
        ".inst 0xd503457f\n\t" /* smstart za */
        ".inst 0xc00800ff\n\t" /* zero {za} */
        ::: "z0", "z1", "p0", "x8", "x9", "memory");
    volatile int *bad = (volatile int *)0;
    *bad = 0x1234;
}

int main(void) {
    struct rlimit limit;
    limit.rlim_cur = 8 * 1024 * 1024;
    limit.rlim_max = 8 * 1024 * 1024;
    if (setrlimit(RLIMIT_CORE, &limit) != 0) {
        perror("setrlimit");
        return 3;
    }
    char *heap = malloc(64 * 1024);
    if (heap == NULL) {
        return 4;
    }
    strcpy(heap, "ROX-CORE-MAGIC-0123456789");
    printf("pid=%d\n", (int)getpid());
    printf("magic=%s\n", heap);
    fflush(stdout);
    seed_sve_za_and_crash();
    return 0;
}
"##;

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[derive(Clone, Copy, Debug)]
struct Phdr {
    kind: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
}

struct Core {
    bytes: Vec<u8>,
    phdrs: Vec<Phdr>,
}

impl Core {
    fn parse(path: &Path) -> Core {
        let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("read core: {error}"));
        assert!(bytes.len() > 64, "core is too short");
        assert_eq!(&bytes[..4], b"\x7fELF");
        assert_eq!(bytes[4], 2, "core must be ELFCLASS64");
        assert_eq!(bytes[5], 1, "core must be little-endian");
        assert_eq!(u16_at(&bytes, 16), 4, "e_type must be ET_CORE");
        assert_eq!(u16_at(&bytes, 18), 183, "e_machine must be EM_AARCH64");
        assert_eq!(u32_at(&bytes, 20), 1, "e_version");
        assert_eq!(u64_at(&bytes, 24), 0, "e_entry of a core is zero");
        assert_eq!(u64_at(&bytes, 32), 64, "e_phoff");
        assert_eq!(u16_at(&bytes, 52), 64, "e_ehsize");
        assert_eq!(u16_at(&bytes, 54), 56, "e_phentsize");
        assert_eq!(u64_at(&bytes, 40), 0, "a core has no section headers");
        let phnum = u16_at(&bytes, 56) as usize;
        assert!(phnum >= 2, "a core needs PT_NOTE and at least one PT_LOAD");
        let mut phdrs = Vec::with_capacity(phnum);
        for index in 0..phnum {
            let at = 64 + index * 56;
            phdrs.push(Phdr {
                kind: u32_at(&bytes, at),
                flags: u32_at(&bytes, at + 4),
                offset: u64_at(&bytes, at + 8),
                vaddr: u64_at(&bytes, at + 16),
                filesz: u64_at(&bytes, at + 32),
                memsz: u64_at(&bytes, at + 40),
                align: u64_at(&bytes, at + 48),
            });
        }
        Core { bytes, phdrs }
    }

    fn notes(&self) -> Vec<(u32, Vec<u8>)> {
        let note = self.phdrs.iter().find(|ph| ph.kind == 4).expect("PT_NOTE");
        let start = note.offset as usize;
        let end = start + note.filesz as usize;
        assert!(end <= self.bytes.len(), "PT_NOTE lies outside the file");
        let mut out = Vec::new();
        let mut at = start;
        while at + 12 <= end {
            let namesz = u32_at(&self.bytes, at) as usize;
            let descsz = u32_at(&self.bytes, at + 4) as usize;
            let kind = u32_at(&self.bytes, at + 8);
            let name_at = at + 12;
            let desc_at = name_at + namesz.div_ceil(4) * 4;
            let desc_end = desc_at + descsz;
            assert!(desc_end <= end, "note {kind:#x} overruns PT_NOTE");
            assert_eq!(
                &self.bytes[name_at..name_at + 5],
                b"CORE\0",
                "every core note is owned by CORE"
            );
            out.push((kind, self.bytes[desc_at..desc_end].to_vec()));
            at = desc_end.div_ceil(4) * 4;
        }
        out
    }

    fn note(&self, kind: u32) -> Vec<u8> {
        self.notes_of(kind)
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("missing core note {kind:#x}"))
    }

    fn notes_of(&self, kind: u32) -> Vec<Vec<u8>> {
        self.notes()
            .into_iter()
            .filter(|(candidate, _)| *candidate == kind)
            .map(|(_, desc)| desc)
            .collect()
    }

    fn loads(&self) -> Vec<&Phdr> {
        self.phdrs.iter().filter(|ph| ph.kind == 1).collect()
    }
}

#[test]
fn a_guest_crash_writes_a_valid_arm64_core() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("valid");
    let image = compile(&dir, "crash", CRASH);
    let pattern = format!("{}/core.%p", dir.display());
    let (stdout, code) = rox(&image, &pattern);
    assert_eq!(code, 128 + 11, "guest must die from SIGSEGV");
    let text = String::from_utf8_lossy(&stdout);
    let pid: u32 = text
        .lines()
        .find_map(|line| line.strip_prefix("pid="))
        .expect("guest printed its pid")
        .parse()
        .unwrap();
    let path = dir.join(format!("core.{pid}"));
    assert!(path.is_file(), "core file {path:?} was not written");

    let core = Core::parse(&path);

    // PT_LOAD: only writable VMAs, page aligned, and the heap magic is inside one of them.
    let loads: Vec<&Phdr> = core.phdrs.iter().filter(|ph| ph.kind == 1).collect();
    assert!(!loads.is_empty(), "the core must dump writable memory");
    for load in &loads {
        assert_eq!(load.flags & 2, 2, "a dumped segment is writable");
        assert_eq!(load.align, 4096);
        assert_eq!(load.vaddr % 4096, 0);
        assert!(
            load.offset + load.filesz <= core.bytes.len() as u64,
            "segment data lies outside the file"
        );
        assert!(
            load.filesz <= load.memsz,
            "p_filesz must not exceed p_memsz"
        );
    }
    let magic_offset = core
        .bytes
        .windows(MAGIC.len())
        .position(|window| window == MAGIC)
        .expect("the heap magic must appear in the core");
    let magic_offset = magic_offset as u64;
    let carrying = loads
        .iter()
        .find(|load| magic_offset >= load.offset && magic_offset < load.offset + load.filesz);
    assert!(
        carrying.is_some(),
        "the heap magic must be inside a PT_LOAD segment"
    );

    // NT_PRSTATUS: arm64 struct elf_prstatus, x0..x30, sp, pc, pstate.
    let prstatus = core.note(1);
    assert_eq!(prstatus.len(), 392, "arm64 elf_prstatus is 392 bytes");
    assert_eq!(u32_at(&prstatus, 0), 11, "si_signo");
    assert_eq!(u16_at(&prstatus, 12), 11, "pr_cursig");
    assert_eq!(u32_at(&prstatus, 32), pid, "pr_pid");
    let sp = u64_at(&prstatus, 112 + 31 * 8);
    let pc = u64_at(&prstatus, 112 + 32 * 8);
    let pstate = u64_at(&prstatus, 112 + 33 * 8);
    assert_ne!(sp, 0, "pr_reg.sp");
    assert_ne!(pc, 0, "pr_reg.pc");
    assert_eq!(pstate & 0x1f, 0, "pstate must select EL0t");
    assert_eq!(u32_at(&prstatus, 384), 1, "pr_fpvalid");

    // NT_PRFPREG: 32 V registers, fpsr and fpcr.
    let prfpreg = core.note(2);
    assert_eq!(prfpreg.len(), 528, "arm64 user_fpsimd_state is 528 bytes");

    // NT_AUXV: pairs ending in AT_NULL, carrying AT_PAGESZ.
    let auxv = core.note(6);
    assert!(auxv.len().is_multiple_of(16), "auxv entries are 16 bytes");
    let entries: Vec<(u64, u64)> = auxv
        .chunks_exact(16)
        .map(|entry| (u64_at(entry, 0), u64_at(entry, 8)))
        .collect();
    assert_eq!(entries.last(), Some(&(0, 0)), "AT_NULL terminates auxv");
    assert!(
        entries.contains(&(6, 4096)),
        "AT_PAGESZ must be 4096 in the core"
    );

    // NT_FILE: a count, the page size, triples and file names.
    let nt_file = core.note(0x4649_4c45);
    let count = u64_at(&nt_file, 0) as usize;
    assert_eq!(u64_at(&nt_file, 8), 4096, "NT_FILE page size");
    if count > 0 {
        let name = image.file_name().unwrap().to_string_lossy().into_owned();
        assert!(
            nt_file
                .windows(name.len())
                .any(|window| window == name.as_bytes()),
            "NT_FILE names the crashing executable"
        );
        assert!(16 + count * 24 <= nt_file.len(), "NT_FILE names");
    }

    if have("readelf") {
        let output = Command::new("readelf")
            .args(["-h", "-l", "-n"])
            .arg(&path)
            .output()
            .expect("run readelf");
        assert!(
            output.status.success(),
            "readelf rejected the core: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            text.contains("CORE"),
            "readelf must see a core file: {text}"
        );
        assert!(
            text.contains("NT_PRSTATUS")
                && (text.contains("NT_PRFPREG") || text.contains("NT_FPREGSET")),
            "readelf must decode the core notes: {text}"
        );
    }

    if have("gdb-multiarch") {
        let output = Command::new("gdb-multiarch")
            .args(["-q", "-batch", "-ex", "info registers pc"])
            .arg(&image)
            .arg(&path)
            .output()
            .expect("run gdb-multiarch");
        assert!(
            output.status.success(),
            "gdb-multiarch rejected the core: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            text.contains("Core was generated by") || text.contains("Program terminated"),
            "gdb-multiarch did not recognize the core: {text}"
        );
    }
}

#[test]
fn a_two_thread_crash_dumps_each_live_thread_and_one_consistent_nt_file() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("threads");
    let image = compile(&dir, "crash_threads", TWO_THREAD_CRASH);
    let pattern = format!("{}/core.%p", dir.display());
    let (stdout, code) = rox(&image, &pattern);
    assert_eq!(code, 128 + 11, "guest must die from SIGSEGV");
    let pid: u32 = line_value(&stdout, "pid=").parse().unwrap();
    let worker: u32 = line_value(&stdout, "worker=").parse().unwrap();
    assert_ne!(pid, worker, "the guest must have two distinct threads");
    let core = Core::parse(&dir.join(format!("core.{pid}")));

    // One NT_PRSTATUS and one NT_PRFPREG per live thread, in thread-group order. The worker
    // did not take the fatal signal but is still part of the dump.
    let prstatuses = core.notes_of(1);
    assert_eq!(prstatuses.len(), 2, "one PRSTATUS per live thread");
    let mut tids: Vec<u32> = prstatuses
        .iter()
        .map(|desc| {
            assert_eq!(desc.len(), 392, "arm64 elf_prstatus is 392 bytes");
            assert_eq!(
                u32_at(desc, 0),
                11,
                "every thread reports the fatal si_signo"
            );
            assert_eq!(u16_at(desc, 12), 11, "every thread reports pr_cursig");
            assert_ne!(u64_at(desc, 112 + 31 * 8), 0, "saved sp");
            assert_ne!(u64_at(desc, 112 + 32 * 8), 0, "saved pc");
            u32_at(desc, 32)
        })
        .collect();
    tids.sort_unstable();
    let mut expected = vec![pid, worker];
    expected.sort_unstable();
    assert_eq!(tids, expected, "pr_pid must name every live thread");
    let fpregs = core.notes_of(2);
    assert_eq!(fpregs.len(), 2, "one PRFPREG per live thread");
    assert!(fpregs.iter().all(|desc| desc.len() == 528));

    // NT_FILE is process-wide: it follows every thread's notes exactly once, and its ranges
    // agree with the PT_LOAD segments the same dump wrote.
    let nt_file = core.notes_of(0x4649_4c45);
    assert_eq!(nt_file.len(), 1, "a thread group has one NT_FILE note");
    let nt_file = &nt_file[0];
    let count = u64_at(nt_file, 0) as usize;
    assert!(count > 0, "coredump_filter 0x3f must include the image");
    assert_eq!(u64_at(nt_file, 8), 4096, "NT_FILE page size");
    let loads = core.loads();
    for index in 0..count {
        let at = 16 + index * 24;
        let start = u64_at(nt_file, at);
        let end = u64_at(nt_file, at + 8);
        assert!(start < end, "mapping {index} must be non-empty");
        assert!(
            loads
                .iter()
                .any(|load| load.vaddr < end && start < load.vaddr + load.memsz),
            "NT_FILE range {start:#x}..{end:#x} must overlap a dumped PT_LOAD"
        );
    }
    let name = image.file_name().unwrap().to_string_lossy().into_owned();
    assert!(
        nt_file
            .windows(name.len())
            .any(|window| window == name.as_bytes()),
        "NT_FILE names the executable"
    );

    if have("readelf") {
        let output = Command::new("readelf")
            .args(["-h", "-l", "-n"])
            .arg(dir.join(format!("core.{pid}")))
            .output()
            .expect("run readelf");
        assert!(
            output.status.success(),
            "readelf rejected the two-thread core: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            text.matches("NT_PRSTATUS").count() >= 2,
            "readelf must decode one PRSTATUS per thread: {text}"
        );
    }
}

#[test]
fn an_sve_and_za_crash_dumps_the_architected_register_sets() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("sve-za");
    let image = compile_with(&dir, "crash_sve_za", SVE_ZA_CRASH, &["-march=armv8-a+sve"]);
    let pattern = format!("{}/core.%p", dir.display());
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: 50_000_000,
        sysroot: Some(PathBuf::from(SYSROOT)),
        core_pattern: Some(pattern.clone().into_bytes()),
        persona: rox_linux_user::sme_persona(),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path_string = image.to_string_lossy().into_owned();
    let status = run_static_with(
        &path_string,
        std::slice::from_ref(&path_string),
        &[],
        options,
    )
    .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    assert_eq!(status.code, 128 + 11, "guest must die from SIGSEGV");
    let stdout = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    let pid: u32 = line_value(&stdout, "pid=").parse().unwrap();
    let core = Core::parse(&dir.join(format!("core.{pid}")));

    // NT_ARM_SVE: user_sve_header followed by Z, P, FFR, FPSR and FPCR at the live VL.
    let sve = core.note(0x405);
    let size = u32_at(&sve, 0) as usize;
    let max_size = u32_at(&sve, 4) as usize;
    let vl = u16_at(&sve, 8) as usize;
    let max_vl = u16_at(&sve, 10) as usize;
    let flags = u16_at(&sve, 12);
    assert_eq!(size, sve.len(), "SVE header size must span the note");
    assert!(max_size >= size, "SVE max_size covers the current image");
    assert!(
        (16..=256).contains(&vl) && vl.is_multiple_of(16),
        "SVE vl {vl}"
    );
    assert!(
        max_vl >= vl && max_vl.is_multiple_of(16),
        "SVE max_vl {max_vl}"
    );
    assert_eq!(flags & 1, 1, "SVE_PT_REGS_SVE must be set");
    let z_at = 16;
    let p_at = z_at + 32 * vl;
    let ffr_at = p_at + 16 * (vl / 8);
    let fpsr_at = (ffr_at + vl / 8 + 15) & !15;
    let total = (fpsr_at + 8 + 15) & !15;
    assert_eq!(size, total, "the SVE note has the kernel's 16-byte layout");
    assert!(sve[z_at..z_at + vl].iter().all(|&byte| byte == 1), "Z0");
    assert!(
        sve[z_at + vl..z_at + 2 * vl].iter().all(|&byte| byte == 2),
        "Z1"
    );
    assert!(
        sve[p_at..p_at + vl / 8].iter().all(|&byte| byte == 0xff),
        "P0 carries ptrue's byte-lane bits"
    );
    assert!(
        sve[ffr_at..ffr_at + vl / 8]
            .iter()
            .all(|&byte| byte == 0xff),
        "FFR carries setffr's byte-lane bits"
    );

    // NT_ARM_ZA: user_za_header followed by the SVL x SVL matrix; zero {za} left it zeroed.
    let za = core.note(0x40c);
    assert_eq!(za.len(), 16 + 64 * 64, "ZA note size");
    assert_eq!(u32_at(&za, 0) as usize, za.len(), "ZA header size");
    assert_eq!(u16_at(&za, 8), 64, "ZA vl in bytes");
    assert_eq!(u16_at(&za, 10), 64, "ZA max_vl in bytes");
    assert!(
        za[16..].iter().all(|&byte| byte == 0),
        "zero {{za}} leaves an all-zero matrix"
    );

    // NT_ARM_ZT: the SME2 ZT0 table follows its own 16-byte header.
    let zt = core.note(0x40d);
    assert_eq!(zt.len(), 80, "user_zt_header plus ZT0");
    assert_eq!(u64_at(&zt, 0), 80, "ZT header size");
    assert_eq!(u64_at(&zt, 8), 80, "ZT header max_size");

    if have("readelf") {
        let output = Command::new("readelf")
            .args(["-h", "-l", "-n"])
            .arg(dir.join(format!("core.{pid}")))
            .output()
            .expect("run readelf");
        assert!(
            output.status.success(),
            "readelf rejected the SVE/ZA core: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            text.contains("NT_PRSTATUS") && text.contains("NT_ARM_SVE"),
            "readelf must name the architected notes: {text}"
        );
    }
}

#[test]
fn an_existing_core_is_not_overwritten_and_the_pid_suffix_is_used() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("excl");
    let image = compile(&dir, "crash", CRASH);
    let taken = dir.join("core");
    std::fs::write(&taken, b"sentinel").unwrap();
    let (stdout, code) = rox(&image, &taken.to_string_lossy());
    assert_eq!(code, 128 + 11);
    assert_eq!(
        std::fs::read(&taken).unwrap(),
        b"sentinel",
        "O_EXCL must leave an existing core untouched"
    );
    let pid: u32 = String::from_utf8_lossy(&stdout)
        .lines()
        .find_map(|line| line.strip_prefix("pid="))
        .expect("guest printed its pid")
        .parse()
        .unwrap();
    let fallback = dir.join(format!("core.{pid}"));
    assert!(
        fallback.is_file(),
        "the kernel-compatible .pid fallback must exist"
    );
    let core = Core::parse(&fallback);
    assert!(core.phdrs.iter().any(|ph| ph.kind == 1));
}

const PROCFS_CRASH: &str = r##"#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

static void read_line(const char *path, char *buf, size_t size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        snprintf(buf, size, "<open failed>");
        return;
    }
    ssize_t n = read(fd, buf, size - 1);
    close(fd);
    if (n < 0) {
        snprintf(buf, size, "<read failed>");
        return;
    }
    buf[n] = 0;
    buf[strcspn(buf, "\n")] = 0;
}

int main(void) {
    char buf[256];
    read_line("/proc/sys/kernel/core_pattern", buf, sizeof buf);
    printf("pattern=%s\n", buf);
    read_line("/proc/self/coredump_filter", buf, sizeof buf);
    printf("filter=%s\n", buf);
    int fd = open("/proc/self/coredump_filter", O_RDWR);
    if (fd < 0) {
        printf("filter-open=failed\n");
        return 5;
    }
    if (write(fd, "0x3f\n", 5) != 5) {
        printf("filter-write=failed\n");
        return 6;
    }
    lseek(fd, 0, SEEK_SET);
    ssize_t n = read(fd, buf, sizeof buf - 1);
    close(fd);
    if (n < 0) {
        printf("filter-read=failed\n");
        return 7;
    }
    buf[n] = 0;
    buf[strcspn(buf, "\n")] = 0;
    printf("filter2=%s\n", buf);
    struct rlimit limit;
    limit.rlim_cur = 8 * 1024 * 1024;
    limit.rlim_max = 8 * 1024 * 1024;
    if (setrlimit(RLIMIT_CORE, &limit) != 0) {
        perror("setrlimit");
        return 3;
    }
    char *heap = malloc(64 * 1024);
    if (heap == NULL) {
        return 4;
    }
    strcpy(heap, "ROX-CORE-MAGIC-0123456789");
    printf("pid=%d\n", (int)getpid());
    printf("magic=%s\n", heap);
    fflush(stdout);
    volatile int *bad = (volatile int *)0;
    *bad = 0x1234;
    return 0;
}
"##;

fn line_value<'a>(stdout: &'a [u8], key: &str) -> &'a str {
    let text = std::str::from_utf8(stdout).unwrap();
    text.lines()
        .find_map(|line| line.strip_prefix(key))
        .unwrap_or_else(|| panic!("guest did not print {key}: {text}"))
}

#[test]
fn procfs_reports_the_core_settings_and_the_filter_controls_the_dump() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("procfs");
    let image = compile(&dir, "crash", PROCFS_CRASH);
    let pattern = format!("{}/core.%p", dir.display());
    let (stdout, code) = rox(&image, &pattern);
    assert_eq!(code, 128 + 11);
    assert_eq!(line_value(&stdout, "pattern="), pattern);
    assert_eq!(line_value(&stdout, "filter="), "00000033");
    assert_eq!(line_value(&stdout, "filter2="), "0000003f");
    let pid: u32 = line_value(&stdout, "pid=").parse().unwrap();
    let core = Core::parse(&dir.join(format!("core.{pid}")));
    // 0x3f adds file-backed private mappings, so the image now contributes both a PT_LOAD
    // segment and an NT_FILE entry that names the executable.
    let nt_file = core.note(0x4649_4c45);
    let count = u64_at(&nt_file, 0);
    assert!(count > 0, "coredump_filter 0x3f must dump file mappings");
    let name = image.file_name().unwrap().to_string_lossy().into_owned();
    assert!(
        nt_file
            .windows(name.len())
            .any(|window| window == name.as_bytes()),
        "NT_FILE names the executable"
    );
}
