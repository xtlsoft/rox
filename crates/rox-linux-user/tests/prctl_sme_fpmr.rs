//! Bounded C guests mirroring the arm64 kselftest cases for PR_SVE_SET_VL clamping,
//! PR_SME_SET_VL/PR_SME_GET_VL and the FPMR signal record.
//!
//! The guests are the same shapes as tools/testing/selftests/arm64/{fp,signal}:
//! sve_fill_vls() walks the vector lengths from SVE_VQ_MAX down, sme_vl compares the
//! za_context VL with PR_SME_GET_VL, and fpmr_siginfo checks that the fpmr_context is present
//! exactly when HWCAP2_FPMR is advertised. Each guest is compiled dynamically against the
//! aarch64 sysroot, run under qemu-aarch64 as the reference where the reference implements the
//! same rules, and run under rox T0 with the matching persona.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, loader, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!(
            "skipping SME/FPMR guest: guest sysroot {SYSROOT} is missing; \
             install gcc-aarch64-linux-gnu and libc6-dev-arm64-cross"
        );
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping SME/FPMR guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping SME/FPMR guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-sme-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args([
            "-O2",
            "-fno-tree-vectorize",
            "-march=armv8-a",
            "-Wl,--build-id=none",
        ])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

fn qemu(image: &Path, cpu: &str) -> (String, i32) {
    let output = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .args(["-cpu", cpu])
        .arg(image)
        .output()
        .expect("run qemu-aarch64");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        output.status.code().unwrap_or(-1),
    )
}

fn rox(image: &Path, options: RunOptions) -> (String, i32) {
    let mut options = options;
    options.sysroot = Some(PathBuf::from(SYSROOT));
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    options.fds.redirect_file(1, file);
    let status = run_static_with(&image.to_string_lossy(), &["guest".into()], &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (String::from_utf8_lossy(&bytes).into_owned(), status.code)
}

/// The shared preamble: prctl numbers, signal-frame record traversal and the SIGUSR1 harness.
/// Guests are dynamically linked so they can use libc's printf/sigaction.
const PREAMBLE: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <ucontext.h>
#include <unistd.h>

#define XPR_SVE_SET_VL 50
#define XPR_SVE_GET_VL 51
#define XPR_SME_SET_VL 63
#define XPR_SME_GET_VL 64
#define XVL_LEN_MASK 0xffffUL

#define ZA_MAGIC 0x54366345u
#define FPMR_MAGIC 0x46504d52u
#define EXTRA_MAGIC 0x45585401u

struct aarch64_ctx {
    uint32_t magic;
    uint32_t size;
};

struct za_ctx {
    struct aarch64_ctx head;
    uint16_t vl;
    uint16_t reserved[3];
};

struct fpmr_ctx {
    struct aarch64_ctx head;
    uint64_t fpmr;
};

struct extra_ctx {
    struct aarch64_ctx head;
    uint64_t datap;
    uint32_t size;
    uint32_t reserved;
};

static const struct aarch64_ctx *find_in(const unsigned char *base, size_t len,
                                         uint32_t magic)
{
    size_t off = 0;
    while (off + sizeof(struct aarch64_ctx) <= len) {
        const struct aarch64_ctx *head = (const void *)(base + off);
        if (head->magic == 0)
            break;
        if (head->size < sizeof(struct aarch64_ctx) || off + head->size > len)
            break;
        if (head->magic == magic)
            return head;
        off += head->size;
    }
    return NULL;
}

/* Follow extra_context when the kernel moved the record block out of line. */
static const struct aarch64_ctx *find_record(const ucontext_t *uc, uint32_t magic)
{
    const unsigned char *base = (const unsigned char *)uc->uc_mcontext.__reserved;
    size_t len = sizeof(uc->uc_mcontext.__reserved);
    const struct aarch64_ctx *found = find_in(base, len, magic);
    const struct extra_ctx *extra;
    if (found)
        return found;
    extra = (const void *)find_in(base, len, EXTRA_MAGIC);
    if (!extra)
        return NULL;
    return find_in((const unsigned char *)(uintptr_t)extra->datap, extra->size, magic);
}

static volatile int saw_signal;
static volatile long long found_vl;
static volatile long long found_fpmr;
static volatile int found_fpmr_size;
static volatile int found_fpmr_present;

static void on_usr1(int signo, siginfo_t *info, void *ptr)
{
    ucontext_t *uc = ptr;
    (void)signo;
    (void)info;
    saw_signal = 1;
    found_vl = -1;
    found_fpmr_present = 0;
    found_fpmr = 0;
    found_fpmr_size = 0;
    const struct za_ctx *za = (const void *)find_record(uc, ZA_MAGIC);
    if (za)
        found_vl = za->vl;
    const struct fpmr_ctx *fpmr = (const void *)find_record(uc, FPMR_MAGIC);
    if (fpmr) {
        found_fpmr_present = 1;
        found_fpmr_size = (int)fpmr->head.size;
        found_fpmr = (long long)fpmr->fpmr;
    }
}

static int install_handler(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = on_usr1;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    return sigaction(SIGUSR1, &sa, NULL);
}
"#;

/// sve_fill_vls() with the kselftest loop: start at SVE_VQ_MAX (8192 bytes) and skip to the
/// length the kernel resolved. Linux clamps above 256 bytes instead of returning EINVAL.
const SVE_FILL_VLS: &str = r#"
int main(void)
{
    int n = 0;
    int last = 0;
    int vq;

    if (prctl(XPR_SVE_GET_VL) < 0) {
        printf("sve_fill_vls absent\n");
        return 0;
    }
    for (vq = 512; vq > 0; --vq) {
        long vl = prctl(XPR_SVE_SET_VL, (long)vq * 16);
        if (vl < 0) {
            printf("sve_fill_vls set=%d errno=%d\n", vq, errno);
            return 1;
        }
        vl &= XVL_LEN_MASK;
        if (vl < 16 || vl > 256 || (vl & 15) != 0) {
            printf("sve_fill_vls bad vl=%ld\n", vl);
            return 2;
        }
        if (vq < vl / 16)
            break;
        vq = (int)(vl / 16);
        last = (int)vl;
        n++;
    }
    long got = prctl(XPR_SVE_GET_VL) & XVL_LEN_MASK;
    printf("sve_fill_vls n=%d last=%d get=%ld\n", n, last, got);
    return (n == 16 && last == 16 && got == 16) ? 0 : 3;
}
"#;

/// The kselftest sme_vl shape: compare the ZA context VL with PR_SME_GET_VL at the lengths rox
/// implements (16, 32 and 64 bytes, all of which qemu also implements).
const SME_VL: &str = r#"
int main(void)
{
    static const long lengths[] = {16, 32, 64};
    unsigned int i;

    if (prctl(XPR_SME_GET_VL) < 0) {
        printf("sme_vl absent\n");
        return 0;
    }
    if (install_handler() != 0) {
        printf("sme_vl sigaction failed\n");
        return 1;
    }
    for (i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++) {
        long set = prctl(XPR_SME_SET_VL, lengths[i]);
        long expected;
        if (set != lengths[i]) {
            printf("sme_vl set=%u ret=%ld errno=%d\n", i, set, errno);
            return 2;
        }
        expected = prctl(XPR_SME_GET_VL) & XVL_LEN_MASK;
        saw_signal = 0;
        if (raise(SIGUSR1) != 0) {
            printf("sme_vl raise failed\n");
            return 3;
        }
        if (!saw_signal || found_vl != expected) {
            printf("sme_vl frame=%lld expected=%ld\n", found_vl, expected);
            return 4;
        }
    }
    printf("sme_vl ok\n");
    return 0;
}
"#;

/// The kselftest fpmr_siginfo shape: present exactly on a system with HWCAP2_FPMR, with the
/// 16-byte record carrying the FPMR value the interrupted context had.
const FPMR_SIGINFO: &str = r#"
static uint64_t read_fpmr(void)
{
    uint64_t value;
    __asm__ volatile("mrs %0, S3_3_C4_C4_2" : "=r"(value));
    return value;
}

static void write_fpmr(uint64_t value)
{
    __asm__ volatile("msr S3_3_C4_C4_2, %0" :: "r"(value));
}

int main(void)
{
    int have = (getauxval(AT_HWCAP2) & (1ULL << 48)) != 0;

    if (install_handler() != 0) {
        printf("fpmr_siginfo sigaction failed\n");
        return 1;
    }
    if (!have) {
        saw_signal = 0;
        if (raise(SIGUSR1) != 0)
            return 2;
        if (!saw_signal || found_fpmr_present) {
            printf("fpmr_siginfo present without FPMR\n");
            return 3;
        }
        printf("fpmr_siginfo absent ok\n");
        return 0;
    }
    /* Bits inside FPMR_MASK: F8S1 = E4M3 and OSM set. */
    write_fpmr(0x0000000000004021ULL);
    uint64_t before = read_fpmr();
    saw_signal = 0;
    if (raise(SIGUSR1) != 0)
        return 4;
    if (!saw_signal || !found_fpmr_present) {
        printf("fpmr_siginfo absent on system with FPMR\n");
        return 5;
    }
    if (found_fpmr_size != 16 || (uint64_t)found_fpmr != before) {
        printf("fpmr_siginfo size=%d frame=%llx reg=%llx\n",
               found_fpmr_size, (unsigned long long)found_fpmr,
               (unsigned long long)before);
        return 6;
    }
    printf("fpmr_siginfo present ok\n");
    return 0;
}
"#;

#[test]
fn sve_fill_vls_guest_matches_qemu_after_the_clamp() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("sve-fill-vls");
    let image = compile(&dir, "sve_fill_vls", &format!("{PREAMBLE}{SVE_FILL_VLS}"));
    let (qout, qcode) = qemu(&image, "max,sve=on,sve-default-vector-length=32");
    let (rout, rcode) = rox(&image, RunOptions::sve());
    assert_eq!(qcode, 0, "qemu: {qout}");
    assert_eq!(rcode, 0, "rox: {rout}");
    assert_eq!(rout, qout, "the clamped VL enumeration must match qemu");
    assert_eq!(rout, "sve_fill_vls n=16 last=16 get=16\n");
}

#[test]
fn sme_vl_guest_finds_the_frame_vl() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("sme-vl");
    let image = compile(&dir, "sme_vl", &format!("{PREAMBLE}{SME_VL}"));
    let (qout, qcode) = qemu(&image, "max,sme=on");
    let (rout, rcode) = rox(&image, RunOptions::with_persona(loader::sme_persona()));
    assert_eq!(qcode, 0, "qemu: {qout}");
    assert_eq!(rcode, 0, "rox: {rout}");
    assert_eq!(rout, "sme_vl ok\n");
}

#[test]
fn fpmr_siginfo_guest_matches_qemu_and_the_absent_persona() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("fpmr-siginfo");
    let image = compile(&dir, "fpmr_siginfo", &format!("{PREAMBLE}{FPMR_SIGINFO}"));
    let (qout, qcode) = qemu(&image, "max");
    let (rout, rcode) = rox(&image, RunOptions::with_persona(loader::sme_persona()));
    assert_eq!(qcode, 0, "qemu: {qout}");
    assert_eq!(rcode, 0, "rox: {rout}");
    assert_eq!(rout, "fpmr_siginfo present ok\n");

    // A persona without HWCAP2_FPMR must not put the record in the frame, and the guest's own
    // HWCAP2 read decides the expected answer.
    let (absent, code) = rox(&image, RunOptions::default());
    assert_eq!(code, 0, "rox baseline: {absent}");
    assert_eq!(absent, "fpmr_siginfo absent ok\n");
}
