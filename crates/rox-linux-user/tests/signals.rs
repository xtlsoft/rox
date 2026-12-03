//! Guest signal-delivery tests, differentially against qemu-aarch64.
//!
//! Every case compiles a small aarch64 C guest with aarch64-linux-gnu-gcc, runs it under
//! qemu-aarch64 (the reference) and under rox's T0 runner, and compares stdout and the exit
//! status. A qemu process that dies from the guest's fatal signal is normalized to 128 + signo,
//! which is the status a shell reports and the status rox returns.
//!
//! The guests cover: a SIGSEGV handler that skips the faulting instruction and edits the saved
//! register; siglongjmp out of a handler on an alternate stack; the rt_sigprocmask rules
//! (SIG_BLOCK/SIG_UNBLOCK/SIG_SETMASK, unblockable SIGKILL/SIGSTOP, deferred delivery,
//! SA_NODEFER); SA_RESETHAND; raise()'s siginfo; an alarm(1) handler; the default actions; and a
//! register-exact rt_sigreturn check. qemu-aarch64 8.2 ignores the frame's pstate on
//! rt_sigreturn, so NZCV restoration is checked against rox alone in a separate case.

use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;

use rox_linux_user::{RunOptions, run_static_with};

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
        eprintln!("skipping signal guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping signal guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping signal guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-sig-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str, extra: &[&str]) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-Wno-unused-variable", "-Wno-unused-function"])
        .args(extra)
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// 128 + signo for a process killed by a host signal, its exit code otherwise.
fn status_code(status: &std::process::ExitStatus) -> i32 {
    match status.code() {
        Some(code) => code,
        None => 128 + status.signal().unwrap_or(0),
    }
}

fn qemu(image: &Path, args: &[&str]) -> (Vec<u8>, i32) {
    let output = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .arg(image)
        .args(args)
        .output()
        .expect("run qemu-aarch64");
    (output.stdout, status_code(&output.status))
}

fn rox(image: &Path, args: &[&str], budget: u64) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: budget,
        sysroot: Some(PathBuf::from(SYSROOT)),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let status = run_static_with(
        &image.to_string_lossy(),
        &[image.to_string_lossy().into_owned()]
            .into_iter()
            .chain(args.iter().map(|arg| arg.to_string()))
            .collect::<Vec<_>>(),
        &[],
        options,
    )
    .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

/// Compile a guest and compare rox's stdout/exit with qemu's.
fn compare(label: &str, source: &str, extra: &[&str], args: &[&str], budget: u64) {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source, extra);
    let (want_out, want_code) = qemu(&image, args);
    let (got_out, got_code) = rox(&image, args, budget);
    assert_eq!(
        got_out,
        want_out,
        "{label}: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(
        got_code,
        want_code,
        "{label}: exit status differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
}

const SEGV_RECOVER: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <signal.h>
#include <ucontext.h>
#include <stdint.h>

__asm__(
".text\n"
".global faulting_load\n"
".type faulting_load, %function\n"
"faulting_load:\n"
"  mov x1, #0\n"
"  ldr x0, [x1]\n"
"  ret\n");

extern long faulting_load(void);

static volatile int handled;

static void handler(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = ucv;
    printf("caught signo=%d code=%d addr_null=%d\n", si->si_signo, si->si_code,
           si->si_addr == (void *)0);
    printf("pc_ok=%d\n", uc->uc_mcontext.pc == (uint64_t)(uintptr_t)faulting_load + 4);
    handled = 1;
    uc->uc_mcontext.pc += 4;
    uc->uc_mcontext.regs[0] = 0x1234;
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGSEGV, &sa, 0) != 0) { printf("sigaction failed\n"); return 2; }
    long v = faulting_load();
    printf("v=%#lx handled=%d\n", (unsigned long)v, handled);
    sigset_t cur;
    sigprocmask(SIG_SETMASK, 0, &cur);
    printf("segv_blocked=%d\n", sigismember(&cur, SIGSEGV));
    return (v == 0x1234 && handled) ? 0 : 1;
}
"##;

const SIGMASK: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <signal.h>

static volatile int count;
static volatile int self_blocked = -1;

static void h(int s) {
    count++;
    sigset_t cur;
    sigprocmask(SIG_SETMASK, 0, &cur);
    self_blocked = sigismember(&cur, s);
    printf("in_handler sig=%d count=%d\n", s, count);
}

static void h2(int s) {
    sigset_t cur;
    sigprocmask(SIG_SETMASK, 0, &cur);
    printf("in_nodefer_handler sig=%d self_blocked=%d\n", s, sigismember(&cur, s));
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = h;
    if (sigaction(SIGUSR1, &sa, 0) != 0) return 2;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = h2;
    sa.sa_flags = SA_NODEFER;
    if (sigaction(SIGUSR2, &sa, 0) != 0) return 2;

    sigset_t block, old, cur;
    sigemptyset(&block);
    sigaddset(&block, SIGUSR1);
    sigaddset(&block, SIGKILL);
    sigaddset(&block, SIGSTOP);
    if (sigprocmask(SIG_BLOCK, &block, &old) != 0) return 2;
    sigprocmask(SIG_SETMASK, 0, &cur);
    printf("blocked usr1=%d kill=%d stop=%d\n", sigismember(&cur, SIGUSR1),
           sigismember(&cur, SIGKILL), sigismember(&cur, SIGSTOP));

    if (raise(SIGUSR1) != 0) printf("raise failed\n");
    printf("after_raise count=%d\n", count);

    sigset_t un;
    sigemptyset(&un);
    sigaddset(&un, SIGUSR1);
    if (sigprocmask(SIG_UNBLOCK, &un, 0) != 0) return 2;
    printf("after_unblock count=%d self_blocked=%d\n", count, self_blocked);

    raise(SIGUSR2);
    printf("after_nodefer count=%d\n", count);

    sigprocmask(SIG_SETMASK, &old, 0);
    sigprocmask(SIG_SETMASK, 0, &cur);
    printf("restored usr1=%d\n", sigismember(&cur, SIGUSR1));

    if (sigprocmask(99, &un, 0) != -1) printf("badhow_ok=0\n"); else printf("badhow_ok=1\n");
    return 0;
}
"##;

const ALTSTACK: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <signal.h>
#include <ucontext.h>
#include <setjmp.h>
#include <sys/mman.h>
#include <stdint.h>

static char *alt;
static const size_t ALT = 65536;
static sigjmp_buf env;

static void handler(int sig, siginfo_t *si, void *ucv) {
    (void)ucv; (void)si;
    char probe;
    stack_t cur;
    sigaltstack(0, &cur);
    printf("in_handler sig=%d local_in_alt=%d onstack=%d\n", sig,
           &probe >= alt && &probe < alt + ALT, (cur.ss_flags & SS_ONSTACK) != 0);
    siglongjmp(env, 3);
}

int main(void) {
    setbuf(stdout, NULL);
    alt = mmap(0, ALT, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (alt == MAP_FAILED) return 2;
    stack_t ss;
    ss.ss_sp = alt;
    ss.ss_flags = 0;
    ss.ss_size = ALT;
    if (sigaltstack(&ss, 0) != 0) return 2;
    stack_t q;
    if (sigaltstack(0, &q) != 0) return 2;
    printf("alt_registered=%d size=%zu onstack=%d\n", q.ss_sp == alt,
           (size_t)q.ss_size, (q.ss_flags & SS_ONSTACK) != 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    if (sigaction(SIGSEGV, &sa, 0) != 0) return 2;
    int rc = sigsetjmp(env, 1);
    if (rc == 0) {
        int *p = 0;
        *p = 1;
        printf("not_reached\n");
    } else {
        printf("jumped=%d\n", rc);
    }
    stack_t after;
    sigaltstack(0, &after);
    printf("onstack_after=%d\n", (after.ss_flags & SS_ONSTACK) != 0);
    return 0;
}
"##;

const RESETHAND: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <signal.h>

static void h(int s) { printf("handler sig=%d\n", s); }

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = h;
    sa.sa_flags = SA_RESETHAND;
    if (sigaction(SIGUSR1, &sa, 0) != 0) return 2;
    raise(SIGUSR1);
    printf("after_first\n");
    raise(SIGUSR1);
    printf("after_second\n");
    return 0;
}
"##;

const RAISE: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>

static volatile sig_atomic_t seen;

static void handler(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    printf("handler signo=%d code=%d\n", si->si_signo, si->si_code);
    seen = sig;
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGUSR1, &sa, 0) != 0) return 2;
    if (raise(SIGUSR1) != 0) return 2;
    printf("after raise seen=%d\n", (int)seen);
    if (kill(getpid(), SIGUSR2) != 0) return 2;
    printf("not reached\n");
    return 0;
}
"##;

const ALARM: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>

static volatile sig_atomic_t got;

static void h(int s, siginfo_t *si, void *uc) {
    (void)uc;
    got = s;
    printf("alarm handler sig=%d code=%d\n", s, si->si_code);
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = h;
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGALRM, &sa, 0) != 0) return 2;
    unsigned left = alarm(1);
    printf("alarm_left=%u\n", left);
    while (!got) { }
    printf("got=%d\n", (int)got);
    return 7;
}
"##;

const DEFAULT_SIGSEGV: &str = r##"#include <stddef.h>
int main(void) {
    volatile int *p = 0;
    *p = 1;
    return 0;
}
"##;

const DEFAULT_SIGUSR1: &str = r##"#include <signal.h>
int main(void) {
    raise(SIGUSR1);
    return 0;
}
"##;

/// The register-exact rt_sigreturn guest.
///
/// x0..x30, sp, pc, fpsr, fpcr and the signal mask are saved by delivery and restored by
/// rt_sigreturn; the guest edits every saved register and checks the restored values in
/// assembly before the compiler can clobber them. NZCV restoration is only checked when the
/// guest is run with the "pstate" argument, because qemu-aarch64 8.2 ignores the saved pstate.
fn exact_source() -> String {
    let mut setup = String::new();
    for i in 2..30 {
        setup.push_str(&format!("\"  mov  x{i}, #{i}\\n\"\n"));
        setup.push_str(&format!("\"  lsl  x{i}, x{i}, #12\\n\"\n"));
    }
    let mut checks = String::new();
    for i in 0..=30 {
        let value = 0x100000 + i * 0x1000;
        checks.push_str(&format!("\"  cmp  x{i}, #{value}\\n\"\n"));
        checks.push_str("\"  b.ne .Lbad_gpr\\n\"\n");
    }
    let template = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <signal.h>
#include <ucontext.h>
#include <unistd.h>
#include <stdint.h>

extern void set_state_and_kill(long pid) __attribute__((noreturn));
extern void after_kill(void) __attribute__((visibility("hidden")));
extern void after_sigreturn(void) __attribute__((visibility("hidden")));
void check_mask_and_report(void) __attribute__((visibility("hidden")));

unsigned long rox_saved_sp __attribute__((visibility("hidden")));
unsigned long rox_expect_nzcv __attribute__((visibility("hidden"))) = 1;
const char rox_bad_msg[] __attribute__((visibility("hidden"))) = "sigreturn BAD\n";

static int pstate_mode;

/* x0 = pid, x1 = SIGUSR1, x2..x7 and x9..x29 = N*0x1000, x8 = 129 (kill number),
   x30 = &after_kill, nzcv = 0xa0000000, fpcr = 0x00800000, fpsr = 0xf. */
__asm__(
".text\n"
".hidden after_kill\n"
".global after_kill\n"
".hidden after_sigreturn\n"
".global after_sigreturn\n"
".global set_state_and_kill\n"
".type set_state_and_kill, %function\n"
"set_state_and_kill:\n"
"  movz x9, #0xa000, lsl #16\n"
"  msr  nzcv, x9\n"
"  mov  x9, #0x80\n"
"  lsl  x9, x9, #16\n"
"  msr  fpcr, x9\n"
"  mov  x9, #0xf\n"
"  msr  fpsr, x9\n"
"  adrp x9, rox_saved_sp\n"
"  add  x9, x9, :lo12:rox_saved_sp\n"
"  mov  x10, sp\n"
"  str  x10, [x9]\n"
"  adrp x30, after_kill\n"
"  add  x30, x30, :lo12:after_kill\n"
"  mov  x1, #10\n"
__SETUP__
"  mov  x8, #129\n"
"  svc  #0\n"
"after_kill:\n"
"  mov  x0, #99\n"
"  mov  x8, #94\n"
"  svc  #0\n"
".type after_sigreturn, %function\n"
"after_sigreturn:\n"
"  str x9, [sp, #-16]!\n"
"  mrs x9, nzcv\n"
"  str x9, [sp, #-16]!\n"
"  ldr x9, [sp, #16]\n"
__CHECKS__
"  b .Lchk_sp\n"
".Lbad_gpr:\n"
"  mov x0, #11\n"
"  b .Lreport\n"
".Lchk_sp:\n"
"  adrp x9, rox_saved_sp\n"
"  add  x9, x9, :lo12:rox_saved_sp\n"
"  ldr  x9, [x9]\n"
"  mov  x10, sp\n"
"  add  x10, x10, #32\n"
"  cmp  x10, x9\n"
"  b.eq .Lchk_nzcv\n"
"  mov x0, #12\n"
"  b .Lreport\n"
".Lchk_nzcv:\n"
"  adrp x9, rox_expect_nzcv\n"
"  add  x9, x9, :lo12:rox_expect_nzcv\n"
"  ldr  x10, [x9]\n"
"  cmp  x10, #1\n"
"  b.eq .Lchk_fpsr\n"
"  ldr  x9, [sp]\n"
"  cmp  x9, x10\n"
"  b.eq .Lchk_fpsr\n"
"  mov x0, #13\n"
"  b .Lreport\n"
".Lchk_fpsr:\n"
"  mrs  x9, fpsr\n"
"  cmp  x9, #0x1f\n"
"  b.eq .Lchk_fpcr\n"
"  mov x0, #14\n"
"  b .Lreport\n"
".Lchk_fpcr:\n"
"  mrs  x9, fpcr\n"
"  movz x10, #0xc0, lsl #16\n"
"  cmp  x9, x10\n"
"  b.eq .Lok\n"
"  mov x0, #15\n"
"  b .Lreport\n"
".Lok:\n"
"  bl check_mask_and_report\n"
".Lreport:\n"
"  mov x4, x0\n"
"  mov x0, #1\n"
"  adrp x1, rox_bad_msg\n"
"  add  x1, x1, :lo12:rox_bad_msg\n"
"  mov  x2, #14\n"
"  mov  x8, #64\n"
"  svc  #0\n"
"  mov  x0, x4\n"
"  mov  x8, #94\n"
"  svc  #0\n");

static int failures;

static void fail(const char *what, unsigned long got, unsigned long want) {
    printf("FAIL %s got=%#lx want=%#lx\n", what, got, want);
    failures++;
}

static void handler(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = ucv;
    mcontext_t *sc = &uc->uc_mcontext;
    unsigned long *res = (unsigned long *)((char *)sc + 288);
    unsigned magic = (unsigned)(res[0] & 0xffffffffu);
    unsigned size = (unsigned)(res[0] >> 32);
    unsigned fpsr = (unsigned)(res[1] & 0xffffffffu);
    unsigned fpcr = (unsigned)(res[1] >> 32);

    if (si->si_signo != 10) fail("si_signo", si->si_signo, 10);
    if (magic != 0x46508001) fail("fpsimd_magic", magic, 0x46508001);
    if (size != 528) fail("fpsimd_size", size, 528);
    for (int i = 0; i < 31; i++) {
        unsigned long want;
        if (i == 0) want = 0;
        else if (i == 1) want = 10;
        else if (i == 8) want = 129;
        else if (i == 30) want = (unsigned long)(uintptr_t)after_kill;
        else want = (unsigned long)i * 0x1000UL;
        if (sc->regs[i] != want) fail("reg", sc->regs[i], want);
    }
    if (sc->sp != rox_saved_sp) fail("saved_sp", sc->sp, rox_saved_sp);
    if (sc->pc != (unsigned long)(uintptr_t)after_kill)
        fail("saved_pc", sc->pc, (unsigned long)(uintptr_t)after_kill);
    if ((sc->pstate & 0xf0000000UL) != 0xa0000000UL) fail("pstate", sc->pstate, 0xa0000000UL);
    if (fpsr != 0xf) fail("fpsr", fpsr, 0xf);
    if (fpcr != 0x00800000) fail("fpcr", fpcr, 0x00800000);
    if (uc->uc_sigmask.__val[0] != 0) fail("sigmask", uc->uc_sigmask.__val[0], 0);

    printf("frame_ok failures=%d\n", failures);

    for (int i = 0; i < 31; i++) sc->regs[i] = 0x100000UL + (unsigned long)i * 0x1000UL;
    sc->pc = (unsigned long)(uintptr_t)after_sigreturn;
    if (pstate_mode) {
        sc->pstate = 0x70000000UL;
        rox_expect_nzcv = 0x70000000UL;
    }
    ((unsigned *)((char *)sc + 288))[2] = 0x1f;
    ((unsigned *)((char *)sc + 288))[3] = 0x00c00000;
    memset(&uc->uc_sigmask, 0, sizeof uc->uc_sigmask);
    uc->uc_sigmask.__val[0] = 1UL << (SIGUSR2 - 1);
}

void check_mask_and_report(void) {
    sigset_t cur;
    sigprocmask(SIG_SETMASK, 0, &cur);
    if (!sigismember(&cur, SIGUSR2)) fail("restored_mask_usr2", 0, 1);
    if (sigismember(&cur, SIGUSR1)) fail("restored_mask_usr1", 1, 0);
    printf("sigreturn %s failures=%d\n", failures ? "BAD" : "ok", failures);
    fflush(stdout);
    _exit(failures ? 1 : 0);
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    pstate_mode = argc > 1 && strcmp(argv[1], "pstate") == 0;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGUSR1, &sa, 0) != 0) { printf("sigaction failed\n"); return 2; }
    set_state_and_kill((long)getpid());
    printf("delivery missed\n");
    return 1;
}
"##;
    template
        .replace("__SETUP__", &setup)
        .replace("__CHECKS__", &checks)
}

#[test]
fn sigsegv_handler_recovers_and_edits_the_saved_register() {
    compare("segv_recover", SEGV_RECOVER, &[], &[], 50_000_000);
}

#[test]
fn sigsegv_handler_works_for_a_static_binary() {
    compare("segv_static", SEGV_RECOVER, &["-static"], &[], 50_000_000);
}

#[test]
fn sigprocmask_rules_match_the_kernel() {
    compare("sigmask", SIGMASK, &[], &[], 50_000_000);
}

#[test]
fn alternate_stack_and_siglongjmp() {
    compare("altstack", ALTSTACK, &[], &[], 50_000_000);
}

#[test]
fn sa_resethand_restores_the_default_action() {
    compare("resethand", RESETHAND, &[], &[], 50_000_000);
}

#[test]
fn raise_reports_tkill_siginfo_and_uncaught_signal_terminates() {
    compare("raise", RAISE, &[], &[], 50_000_000);
}

#[test]
fn alarm_handler_fires_with_si_kernel() {
    compare("alarm", ALARM, &[], &[], 1_000_000_000);
}

#[test]
fn default_sigsegv_action_terminates() {
    compare("default_segv", DEFAULT_SIGSEGV, &[], &[], 50_000_000);
}

#[test]
fn default_sigusr1_action_terminates() {
    compare("default_usr1", DEFAULT_SIGUSR1, &[], &[], 50_000_000);
}

#[test]
fn rt_sigreturn_restores_every_register_sp_pc_fpsr_fpcr_and_mask() {
    let source = exact_source();
    compare("exact", &source, &[], &[], 50_000_000);
}

#[test]
fn sigsegv_handler_recovers_on_the_identity_mapped_space() {
    // The CLI's T1/T2 paths load into HostSpace; T0 can run the same image there, so the frame
    // must also be written through host pages.
    #[cfg(target_os = "linux")]
    {
        let Some(()) = toolchain() else {
            return;
        };
        let dir = workdir("host");
        let image = compile(&dir, "segv_host", SEGV_RECOVER, &[]);
        let (want_out, want_code) = qemu(&image, &[]);
        let out_path = image.with_extension("host.out");
        let file = std::fs::File::create(&out_path).unwrap();
        let mut options = RunOptions {
            sysroot: Some(PathBuf::from(SYSROOT)),
            ..RunOptions::default()
        };
        options.fds.redirect_file(1, file);
        let status = rox_linux_user::run_static_host(
            &image.to_string_lossy(),
            &[image.to_string_lossy().into_owned()],
            &[],
            options,
        )
        .expect("run on HostSpace");
        let out = std::fs::read(&out_path).unwrap();
        let _ = std::fs::remove_file(&out_path);
        assert_eq!(
            String::from_utf8_lossy(&out),
            String::from_utf8_lossy(&want_out)
        );
        assert_eq!(status.code, want_code);
    }
}

#[test]
fn rt_sigreturn_restores_pstate_for_rox() {
    // qemu-aarch64 8.2 does not restore pstate from the frame, so this case is checked against
    // rox's own contract (the kernel restores SPSR_EL1) rather than differentially.
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("pstate");
    let image = compile(&dir, "exact", &exact_source(), &[]);
    let (out, code) = rox(&image, &["pstate"], 50_000_000);
    assert_eq!(
        String::from_utf8_lossy(&out),
        "frame_ok failures=0\nsigreturn ok failures=0\n"
    );
    assert_eq!(code, 0);
}
